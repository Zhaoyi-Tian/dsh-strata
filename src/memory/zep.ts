/**
 * Zep / Graphiti temporal knowledge graph (arXiv 2501.13956; getzep/graphiti main), docs/mechanisms.md §5.
 * Per eviction batch (one episode): one call extracts entities and dated edges, one call judges each new edge
 * against existing edges (duplicate / contradicted), and deterministic code from `resolve_edge_contradictions`
 * sets invalid_at (game day) and expired_at (seq) on superseded edges. Edges are never deleted.
 * The view is the `<FACTS>` / `<ENTITIES>` template with validity ranges.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryMethod } from './core.js'
import { dayValue, domainHint, entryText, isObject, jsonCall, lastChars, toEntries, WHAT_TO_REMEMBER } from './episodes.js'
import { Bm25Index } from './retrieve.js'

export interface ZepEntity { name: string; type: string }

export interface ZepEdge {
  id: string
  source: string
  target: string
  relation: string
  fact: string
  /** Event time line, in game days. */
  validAt: number | null
  invalidAt: number | null
  /** Ingestion time line, in session seqs. */
  createdSeq: number
  expiredSeq: number | null
  /** Episodes that stated this fact. */
  episodes: number[]
}

/** An episode is one evicted batch; its raw text stays in the session log, so only its span is kept. */
export interface ZepEpisode { id: number; seqs: [number, number]; day: number | null }

export interface ZepWrite {
  episode: number
  entities: number
  added: string[]
  duplicates: { new: string; edge: string }[]
  invalidated: { id: string; fact: string; invalidAt: number | null }[]
  writeError?: string
}

export interface ZepState {
  entities: ZepEntity[]
  edges: ZepEdge[]
  episodes: ZepEpisode[]
  /** Texts of the last prevEpisodes episodes, extraction context only. */
  recent: string[]
  nextEdge: number
  day: number | null
  last: ZepWrite | null
}

export const EXTRACT_SYSTEM = '你负责构建长期记忆：从当前经历中抽取实体和实体之间的事实。原文以后不会再出现，所以每条事实必须能独立成立，并且带上时间。'

export function extractPrompt(previous: string[], current: string, known: string[], day: number | null, domain: string): string {
  return `<PREVIOUS_EPISODES>
${previous.join('\n\n')}
</PREVIOUS_EPISODES>
<CURRENT_EPISODE>
${current}
</CURRENT_EPISODE>
<KNOWN_ENTITIES>
${known.join('、')}
</KNOWN_ENTITIES>
<REFERENCE_DAY>${day ?? '未知'}</REFERENCE_DAY>
游戏说明：${domain}
重点关注：
${WHAT_TO_REMEMBER}
规则：
1. 只抽取 CURRENT_EPISODE 中明确给出的事实；PREVIOUS_EPISODES 只用于消歧。
2. 每条事实连接两个不同的实体。单个实体的属性（如"短秤"），把属性值本身作为实体，用 HAS_TRAIT / SELLS 等关系连接。
3. 已知实体和 KNOWN_ENTITIES 里的是同一个时，必须用已知的名字。
4. relation 用英文大写下划线形式（LOCATED_IN、SELLS、HAS_TRAIT、WANTS 等）；fact 用中文转述，保留全部人名、村名、货物名和数值。
5. valid_at 填事实成立或被观察到的那一天；原文表达了终止或变化时填 invalid_at；看不出就填 null。
只输出 JSON，格式如下：
{"entities":[{"name":"樵夫","type":"人"},{"name":"柳溪","type":"村"},{"name":"铁","type":"货物"},{"name":"短秤","type":"性状"}],
 "edges":[{"source":"樵夫","target":"柳溪","relation":"LOCATED_IN","fact":"樵夫在柳溪摆摊","valid_at":2,"invalid_at":null},
          {"source":"樵夫","target":"铁","relation":"SELLS","fact":"樵夫摊上卖铁","valid_at":2,"invalid_at":null},
          {"source":"樵夫","target":"短秤","relation":"HAS_TRAIT","fact":"第2天在樵夫处买铁，被短秤","valid_at":2,"invalid_at":null}]}`
}

/** graphiti `resolve_edge`, translated; the system line plus the shared rules, then one block per new edge. */
export const RESOLVE_SYSTEM = '你是事实去重助手。除非新事实明确使旧事实为假，否则绝不要把事实标为矛盾。'

export const RESOLVE_RULES = `数值、日期或关键限定有差别的事实，绝不要标为重复。
只有当新事实与已有事实不可能同时为真时，才标为矛盾。
不要因为更新、更晚、或者同一实体出现了新事件就推断矛盾。

重要约束：
- duplicate_facts：只能取 EXISTING FACTS 里的 idx（绝不包括 FACT INVALIDATION CANDIDATES）
- contradicted_facts：可以取两个列表中的 idx
- 两个列表的 idx 连续编号（INVALIDATION CANDIDATES 接着 EXISTING FACTS 往下编）

1. 重复判断：新事实与 EXISTING FACTS 中某条事实信息完全相同时，把这些 idx 放进 duplicate_facts；没有就给空列表。
2. 矛盾判断：找出新事实直接矛盾的事实（两个列表都可能）。矛盾需要明确证据表明旧事实不再成立或已被取代，例如明确的终止、替换、转移，或互斥的当前状态。只有在同一断言被重新陈述且带有明确的不兼容变化时，EXISTING FACTS 中的一条才能既是重复又是矛盾。没有矛盾就给空列表。

<EXAMPLE>
已有事实：idx=0，"樵夫守信"
新事实："第9天在樵夫处买铁，被短秤"
结果：duplicate_facts=[]，contradicted_facts=[0]（两者不可能同时为真——矛盾）

已有事实：idx=1，"樵夫摊上卖铁"
新事实："樵夫摊上卖铁"
结果：duplicate_facts=[1]，contradicted_facts=[]（信息完全相同）

已有事实：idx=2，"第2天在樵夫处买铁，被短秤"
新事实："第3天渔夫守信"
结果：duplicate_facts=[]，contradicted_facts=[]（不同的人、不同的天——既不重复也不矛盾）
</EXAMPLE>`

export interface ResolveItem { fact: string; existing: string[]; candidates: string[] }

export function resolvePrompt(items: ResolveItem[]): string {
  const blocks = items.map((item, i) => {
    const existing = item.existing.map((fact, idx) => `idx=${idx}：${fact}`)
    const candidates = item.candidates.map((fact, idx) => `idx=${idx + item.existing.length}：${fact}`)
    return `### new=${i}
<EXISTING FACTS>
${existing.join('\n')}
</EXISTING FACTS>
<FACT INVALIDATION CANDIDATES>
${candidates.join('\n')}
</FACT INVALIDATION CANDIDATES>
<NEW FACT>
${item.fact}
</NEW FACT>`
  })
  return `${RESOLVE_RULES}

下面每个 new=i 是一条新事实及其比较对象，逐条判断：

${blocks.join('\n\n')}

只输出 JSON，每条新事实一项：
{"results":[{"new":0,"duplicate_facts":[0],"contradicted_facts":[]},{"new":1,"duplicate_facts":[],"contradicted_facts":[3]}]}`
}

/** Entity resolution is exact match after removing whitespace. */
export const normalize = (name: string) => name.replace(/\s+/g, '')
const active = (edge: ZepEdge) => edge.invalidAt === null && edge.expiredSeq === null
const edgeText = (edge: ZepEdge) => `${edge.fact} ${edge.source} ${edge.target}`

interface RawEdge { source: string; target: string; relation: string; fact: string; validAt: number | null; invalidAt: number | null }

function extracted(value: unknown): { entities: ZepEntity[]; edges: RawEdge[] } | undefined {
  if (!isObject(value) || !Array.isArray(value.edges)) return undefined
  const entities = (Array.isArray(value.entities) ? value.entities : []).filter(isObject).flatMap(entity =>
    typeof entity.name === 'string' && normalize(entity.name) !== ''
      ? [{ name: normalize(entity.name), type: typeof entity.type === 'string' ? entity.type.trim() : '' }] : [])
  const edges = value.edges.filter(isObject).flatMap((edge): RawEdge[] => {
    const source = typeof edge.source === 'string' ? normalize(edge.source) : ''
    const target = typeof edge.target === 'string' ? normalize(edge.target) : ''
    const fact = typeof edge.fact === 'string' ? edge.fact.trim() : ''
    if (source === '' || target === '' || source === target || fact === '') return []
    return [{ source, target, fact, relation: typeof edge.relation === 'string' ? edge.relation.trim() : 'RELATES_TO',
      validAt: dayValue(edge.valid_at), invalidAt: dayValue(edge.invalid_at) }]
  })
  return { entities, edges }
}

const indices = (value: unknown) => Array.isArray(value) ? value.filter((n): n is number => Number.isInteger(n)) : []
function judgements(value: unknown) {
  if (!isObject(value) || !Array.isArray(value.results)) return undefined
  return value.results.filter(isObject).map(result => ({
    new: Number.isInteger(result.new) ? result.new as number : -1,
    duplicates: indices(result.duplicate_facts),
    contradicted: indices(result.contradicted_facts),
  }))
}

/**
 * graphiti `_apply_temporal_invalidation` + `resolve_edge_contradictions` on game days: the resolved edge expires
 * if it arrived with an end or a contradicted edge starts later; each contradicted edge whose interval overlaps and
 * that started earlier gets invalid_at = the new valid_at. `sameDay` also lets an equal start day invalidate.
 * Mutates the given copies; returns the invalidated edges.
 */
export function applyInvalidation(resolved: ZepEdge, contradicted: ZepEdge[], now: number, sameDay = false): ZepEdge[] {
  const earlier = (a: number, b: number) => sameDay ? a <= b : a < b
  if (resolved.invalidAt !== null && resolved.expiredSeq === null) resolved.expiredSeq = now
  if (resolved.expiredSeq === null) {
    const sorted = [...contradicted].sort((a, b) => (a.validAt ?? Infinity) - (b.validAt ?? Infinity))
    for (const candidate of sorted) {
      if (candidate.validAt !== null && resolved.validAt !== null && candidate.validAt > resolved.validAt) {
        resolved.invalidAt = candidate.validAt
        resolved.expiredSeq = now
        break
      }
    }
  }
  const invalidated: ZepEdge[] = []
  for (const edge of contradicted) {
    if ((edge.invalidAt !== null && resolved.validAt !== null && edge.invalidAt <= resolved.validAt)
      || (edge.validAt !== null && resolved.invalidAt !== null && resolved.invalidAt <= edge.validAt)) continue
    if (edge.validAt !== null && resolved.validAt !== null && earlier(edge.validAt, resolved.validAt)) {
      edge.invalidAt = resolved.validAt
      edge.expiredSeq ??= now
      invalidated.push(edge)
    }
  }
  return invalidated
}

export function zepMethod(config: ResolvedConfig): MemoryMethod<ZepState> {
  const options = config.zep
  return {
    name: 'zep',
    init: () => ({ entities: [], edges: [], episodes: [], recent: [], nextEdge: 0, day: null, last: null }),

    async write(io, state, evicted) {
      const { entries, day: carried } = toEntries(evicted, state.day)
      if (entries.length === 0) return { ...state, day: carried }
      const now = evicted.at(-1)!.seq
      const day = entries.at(-1)!.day
      const text = entries.map(entryText).join('\n')
      const episode: ZepEpisode = { id: state.episodes.length, seqs: [evicted[0]!.seq, now], day }
      const last: ZepWrite = { episode: episode.id, entities: 0, added: [], duplicates: [], invalidated: [] }
      const base = {
        episodes: [...state.episodes, episode], day: carried,
        recent: options.prevEpisodes === 0 ? [] : [...state.recent, text].slice(-options.prevEpisodes),
      }

      // (b) Extraction of entities and dated edges, reusing known names found by BM25.
      const names = Bm25Index.from(state.entities.map(entity => [entity.name, entity.name] as const))
      const known = names.search(text, options.knownEntities).map(hit => hit.id)
      const reply = await jsonCall(io, {
        system: EXTRACT_SYSTEM,
        prompt: extractPrompt(state.recent, text, known, day, domainHint(io.session)),
        tag: 'extract',
      }, extracted)
      if ('error' in reply) return { ...state, ...base, last: { ...last, writeError: reply.error } }

      // (c) Exact entity resolution; endpoints the model did not list become untyped entities.
      const entities = new Map(state.entities.map(entity => [entity.name, entity]))
      const addEntity = (name: string, type = '') => {
        const existing = entities.get(name)
        if (existing === undefined) { entities.set(name, { name, type }); last.entities += 1 }
        else if (existing.type === '' && type !== '') entities.set(name, { name, type })
      }
      for (const entity of reply.value.entities) addEntity(entity.name, entity.type)
      const seen = new Set<string>()
      const fresh = reply.value.edges.filter(edge => {
        const key = `${edge.source}\u0000${edge.target}\u0000${edge.fact}`
        if (seen.has(key)) return false
        seen.add(key)
        addEntity(edge.source)
        addEntity(edge.target)
        return true
      })

      // (d) Comparison sets per new edge: valid edges between the same endpoints, and BM25-close valid edges
      // sharing either endpoint as invalidation candidates.
      const edges = state.edges.map(edge => ({ ...edge, episodes: [...edge.episodes] }))
      const valid = edges.filter(active)
      const index = Bm25Index.from(valid.map(edge => [edge.id, edgeText(edge)] as const))
      const byId = new Map(edges.map(edge => [edge.id, edge]))
      const sets = fresh.map(edge => {
        const existing = valid.filter(old => old.source === edge.source && old.target === edge.target)
        const shared = new Set(valid.filter(old => !existing.includes(old)
          && [old.source, old.target].some(name => name === edge.source || name === edge.target)).map(old => old.id))
        const ranked = index.search(`${edge.fact} ${edge.source} ${edge.target}`, index.size)
          .map(hit => hit.id).filter(id => shared.has(id))
        const rest = [...shared].filter(id => !ranked.includes(id)).reverse()
        const candidates = [...ranked, ...rest].slice(0, options.invalidationCandidates).map(id => byId.get(id)!)
        return { existing, candidates }
      })
      const asked = fresh.flatMap((_, i) => sets[i]!.existing.length + sets[i]!.candidates.length > 0 ? [i] : [])
      let results = new Map<number, { duplicates: number[]; contradicted: number[] }>()
      let writeError: string | undefined
      if (asked.length > 0) {
        const judged = await jsonCall(io, {
          system: RESOLVE_SYSTEM,
          prompt: resolvePrompt(asked.map(i => ({
            fact: fresh[i]!.fact, existing: sets[i]!.existing.map(edge => edge.fact), candidates: sets[i]!.candidates.map(edge => edge.fact),
          }))),
          tag: 'resolve',
        }, judgements)
        // On failure every new edge is kept unresolved: nothing deduped, nothing invalidated.
        if ('error' in judged) writeError = judged.error
        else results = new Map(judged.value.filter(result => asked[result.new] !== undefined).map(result => [asked[result.new]!, result]))
      }

      let nextEdge = state.nextEdge
      fresh.forEach((raw, i) => {
        const { existing, candidates } = sets[i]!
        const result = results.get(i)
        const duplicate = result?.duplicates.map(idx => existing[idx]).find(edge => edge !== undefined)
        const contradicted = [...new Set((result?.contradicted ?? []).map(idx => idx < existing.length ? existing[idx] : candidates[idx - existing.length]))]
          .filter((edge): edge is ZepEdge => edge !== undefined && edge !== duplicate)
        let resolved: ZepEdge
        if (duplicate !== undefined) {
          resolved = duplicate
          if (!resolved.episodes.includes(episode.id)) resolved.episodes.push(episode.id)
          last.duplicates.push({ new: raw.fact, edge: duplicate.id })
        } else {
          resolved = { id: `e${nextEdge++}`, ...raw, createdSeq: now, expiredSeq: null, episodes: [episode.id] }
          edges.push(resolved)
          last.added.push(resolved.id)
        }
        for (const edge of applyInvalidation(resolved, contradicted, now, options.invalidateSameDay)) {
          last.invalidated.push({ id: edge.id, fact: edge.fact, invalidAt: edge.invalidAt })
        }
      })
      return {
        ...base, entities: [...entities.values()], edges, nextEdge,
        last: writeError === undefined ? last : { ...last, writeError },
      }
    },

    render(_io, state, query) {
      if (state.edges.length === 0) return ''
      const q = lastChars(query)
      const hits = Bm25Index.from(state.edges.map(edge => [edge.id, edgeText(edge)] as const)).search(q, state.edges.length)
      // Min-max normalised BM25, plus neighborBoost for edges touching an entity named in the query.
      const max = hits[0]?.score ?? 0
      const min = hits.at(-1)?.score ?? 0
      const scores = new Map(hits.map(hit => [hit.id, max > min ? (hit.score - min) / (max - min) : 1]))
      const mentioned = new Set(state.entities.filter(entity => q.includes(entity.name)).map(entity => entity.name))
      const ranked = state.edges.flatMap(edge => {
        const boost = mentioned.has(edge.source) || mentioned.has(edge.target) ? options.neighborBoost : 0
        const score = scores.get(edge.id)
        return score === undefined && boost === 0 ? [] : [{ edge, score: (score ?? 0) + boost }]
      }).sort((a, b) => b.score - a.score)
      const picked: ZepEdge[] = []
      let invalid = 0
      for (const { edge } of ranked) {
        if (picked.length >= options.topK) break
        if (!active(edge)) { if (invalid >= options.maxInvalid) continue; invalid += 1 }
        picked.push(edge)
      }
      if (picked.length === 0) return ''
      const day = (value: number | null) => value === null ? '时间不详' : `第${value}天`
      const facts = [...picked.filter(active), ...picked.filter(edge => !active(edge))].map(edge =>
        `- ${edge.fact}（${day(edge.validAt)}—${edge.invalidAt !== null ? day(edge.invalidAt) : edge.expiredSeq !== null ? '已失效' : '至今'}）`)
      const types = new Map(state.entities.map(entity => [entity.name, entity.type]))
      const names = [...new Set(picked.flatMap(edge => [edge.source, edge.target]))]
        .map(name => `- ${name}${types.get(name) ? `（${types.get(name)}）` : ''}`)
      return ['FACTS 和 ENTITIES 是与当前情况相关的背景。每条事实带有效期（第几天起—第几天止；"至今"表示仍有效）。',
        '<FACTS>', ...facts, '</FACTS>', '<ENTITIES>', names.join(' '), '</ENTITIES>'].join('\n')
    },

    // Every write's full graph is in its memory-state record; the per-request dump keeps counts and the last write.
    dump: state => ({
      entities: state.entities.length, edges: state.edges.length,
      invalidEdges: state.edges.filter(edge => !active(edge)).length, episodes: state.episodes.length,
      day: state.day, last: state.last,
    }),
  }
}

export function registerZepMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, zepMethod(config))
}
