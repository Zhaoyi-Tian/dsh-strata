/**
 * hipporag (mechanisms.md §9): HippoRAG v1. One OpenIE call per eviction (entities + triples per passage)
 * builds an entity graph with synonym edges (bigram Dice >= tau); the view seeds Personalized PageRank at the
 * query entities (weighted by specificity 1/|P_i|) and ranks passages by P · ppr. passageNodeWeight > 0
 * switches to HippoRAG 2's passage nodes with BM25 passage seeds.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryIO, type MemoryMethod } from './core.js'
import { askJson, EXAMPLE_ITEMS, fitByScore, noteError, passageText, queryTail, toPassages, type WriteErrors } from './passages.js'
import { Bm25Index, tokenize } from './retrieve.js'

export type Triple = [string, string, string]

export interface HpPassage {
  seq: number
  day: number | null
  body: string
  /** [node id, occurrences in this passage]: one column of P. */
  entities: [number, number][]
  triples: Triple[]
}

export interface HpState extends WriteErrors {
  passages: HpPassage[]
  /** Node names (normalised); a node's id is its index. */
  nodes: string[]
  /** Relation edges `a,b` (a < b) -> occurrence count. */
  relations: Record<string, number>
  /** Synonym edges [a, b, dice]. */
  synonyms: [number, number, number][]
  day: number | null
  /** Query entities from the LLM NER of the latest eviction (queryNer: 'llm'). */
  queryEntities: string[] | null
  lastWrite: { passages: number[]; triples: Triple[]; newNodes: string[] }
}

type HpConfig = ResolvedConfig['hipporag']

export const HIPPO_HEADER = '与当前情况相关的早先记录（按图检索，按时间排序）：'

export const OPENIE_SYSTEM = [
  '你的任务是从给定段落中抽取命名实体，并据此构建 RDF 图：输出实体列表和三元组列表。',
  '要求：每个三元组至少包含一个、最好包含两个本段的命名实体；代词要还原成具体名字。',
  '',
  '示例输入：',
  `把下面每个段落转换成 JSON（实体列表 + 三元组列表）：\n${EXAMPLE_ITEMS[1]}`,
  '示例输出：',
  '{"passages":[{"id":43,"named_entities":["樵夫","铁","第2天"],"triples":[["樵夫","卖","铁"],["樵夫","被发现","短秤"],["樵夫","短秤于","第2天"]]}]}',
].join('\n')

export const openiePrompt = (items: readonly string[]) => `把下面每个段落转换成 JSON（实体列表 + 三元组列表）：\n${items.join('\n')}`

export const QUERY_NER_SYSTEM = '你是高效的实体抽取系统。请抽取对理解下面这段当前情况重要的全部命名实体。'
export const queryNerPrompt = (query: string) => `${query}\n只输出 JSON：{"named_entities":["…"]}`

/** Node name normal form: lowercase, no punctuation or spaces. */
export const normalize = (text: string) => text.toLowerCase().replace(/[\p{P}\p{S}\p{Z}\s]+/gu, '')

/** Dice coefficient of the bigram sets (§0.2), tokenised as in BM25. */
export function dice(a: string, b: string): number {
  return diceSets(new Set(tokenize(a)), new Set(tokenize(b)))
}
function diceSets(a: ReadonlySet<string>, b: ReadonlySet<string>): number {
  if (a.size + b.size === 0) return 0
  let shared = 0
  for (const term of a) if (b.has(term)) shared += 1
  return 2 * shared / (a.size + b.size)
}

/**
 * Personalized PageRank on an undirected weighted graph by power iteration:
 * r = (1 − d)·p + d·M·r, with dangling mass returned along p (as igraph's prpack does).
 */
export function personalizedPageRank(n: number, edges: readonly (readonly [number, number, number])[], reset: readonly number[],
  damping: number, maxIter = 50, tol = 1e-6): number[] {
  const total = reset.reduce((sum, x) => sum + x, 0)
  const p = total > 0 ? reset.map(x => x / total) : Array(n).fill(1 / n)
  const out = Array<number>(n).fill(0)
  const links = edges.filter(([a, b, w]) => a !== b && w > 0)
  for (const [a, b, w] of links) { out[a]! += w; out[b]! += w }
  let r = [...p]
  for (let iter = 0; iter < maxIter; iter += 1) {
    let dangling = 0
    for (let i = 0; i < n; i += 1) if (out[i] === 0) dangling += r[i]!
    const next = p.map(x => (1 - damping) * x + damping * dangling * x)
    for (const [a, b, w] of links) {
      next[b]! += damping * r[a]! * w / out[a]!
      next[a]! += damping * r[b]! * w / out[b]!
    }
    const diff = next.reduce((sum, x, i) => sum + Math.abs(x - r[i]!), 0)
    r = next
    if (diff < tol) break
  }
  return r
}

/** Query node ids by substring match, longest names first, without overlapping matches. */
export function matchEntities(nodes: readonly string[], query: string): number[] {
  const text = normalize(query)
  const covered = Array<boolean>(text.length).fill(false)
  const order = nodes.map((name, id) => ({ name, id })).filter(({ name }) => name !== '')
    .sort((x, y) => y.name.length - x.name.length || x.id - y.id)
  const found: number[] = []
  for (const { name, id } of order) {
    let hit = false
    for (let at = text.indexOf(name); at !== -1; at = text.indexOf(name, at + 1)) {
      if (covered.slice(at, at + name.length).some(Boolean)) continue
      covered.fill(true, at, at + name.length)
      hit = true
    }
    if (hit) found.push(id)
  }
  return found
}

/** Seed node ids for a query: LLM entities linked to their nearest node, substring matches, else top Dice. */
export function querySeeds(state: HpState, query: string, config: HpConfig): number[] {
  const sets = state.nodes.map(name => new Set(tokenize(name)))
  if (config.queryNer === 'llm' && state.queryEntities !== null && state.queryEntities.length > 0) {
    const linked = new Set<number>()
    for (const entity of state.queryEntities) {
      const name = normalize(entity)
      const exact = state.nodes.indexOf(name)
      if (exact !== -1) { linked.add(exact); continue }
      const target = new Set(tokenize(name))
      let best = -1, bestScore = 0
      sets.forEach((set, id) => { const score = diceSets(target, set); if (score > bestScore) { best = id; bestScore = score } })
      if (best !== -1) linked.add(best)
    }
    if (linked.size > 0) return [...linked]
  }
  const matched = matchEntities(state.nodes, query)
  if (matched.length > 0) return matched
  const target = new Set(tokenize(query))
  return sets.map((set, id) => ({ id, score: diceSets(target, set) })).filter(hit => hit.score > 0)
    .sort((x, y) => y.score - x.score || x.id - y.id).slice(0, config.linkTopK).map(hit => hit.id)
}

/** Passage indices with their PPR scores, best first. */
export function rankPassages(state: HpState, query: string, config: HpConfig): { index: number; score: number }[] {
  const n = state.nodes.length
  const withPassages = config.passageNodeWeight > 0
  const size = n + (withPassages ? state.passages.length : 0)
  const reset = Array<number>(size).fill(0)
  const passageCount = Array<number>(n).fill(0)
  for (const passage of state.passages) for (const [id] of passage.entities) passageCount[id]! += 1
  // Specificity s_i = 1 / |P_i|.
  for (const id of querySeeds(state, query, config)) reset[id] = 1 / Math.max(1, passageCount[id]!)
  const seeded = reset.reduce((sum, x) => sum + x, 0)
  if (seeded > 0) for (let i = 0; i < n; i += 1) reset[i] = reset[i]! / seeded
  const edges: [number, number, number][] = [
    ...Object.entries(state.relations).map(([key, w]): [number, number, number] => {
      const [a, b] = key.split(',').map(Number)
      return [a!, b!, w]
    }),
    ...state.synonyms,
  ]
  if (withPassages) {
    const hits = Bm25Index.from(state.passages.map((p, i) => [String(i), passageText(p)] as const)).search(query, state.passages.length)
    const top = hits[0]?.score ?? 0, low = hits.at(-1)?.score ?? 0
    for (const { id, score } of hits) {
      reset[n + Number(id)] = config.passageNodeWeight * (top === low ? 1 : (score - low) / (top - low))
    }
    state.passages.forEach((passage, i) => { for (const [id] of passage.entities) edges.push([id, n + i, 1]) })
  }
  if (reset.every(x => x === 0)) return []
  const ppr = personalizedPageRank(size, edges, reset, config.damping, config.pprMaxIter, config.pprTol)
  return state.passages.map((passage, index) => ({
    index,
    score: withPassages ? ppr[n + index]! : passage.entities.reduce((sum, [id, count]) => sum + ppr[id]! * count, 0),
  })).filter(hit => hit.score > 0).sort((x, y) => y.score - x.score || y.index - x.index)
}

export function renderHipporag(io: Pick<MemoryIO, 'tokens' | 'config'>, state: HpState, query: string): string {
  const config = io.config.hipporag
  const top = rankPassages(state, queryTail(query, config.queryChars), config).slice(0, config.topK)
    .sort((x, y) => x.index - y.index)
  const render = (kept: readonly { index: number }[]) =>
    kept.length === 0 ? '' : [HIPPO_HEADER, ...kept.map(({ index }) => passageText(state.passages[index]!))].join('\n')
  return render(fitByScore(top, hit => hit.score, render, text => io.tokens(text) <= io.config.memory.viewTokens))
}

const record = (value: unknown) => typeof value === 'object' && value !== null ? value as Record<string, unknown> : {}
const strings = (value: unknown) => Array.isArray(value) ? value.filter((x): x is string => typeof x === 'string') : []

type Extraction = Map<number, { entities: string[]; triples: Triple[] }>

function acceptOpenie(seqs: ReadonlySet<number>) {
  return (value: unknown): Extraction | undefined => {
    const list = record(value).passages
    if (!Array.isArray(list)) return undefined
    const out: Extraction = new Map()
    for (const item of list) {
      const { id, named_entities: entities, triples } = record(item)
      const seq = Number(id)
      if (!seqs.has(seq)) continue
      out.set(seq, {
        entities: strings(entities),
        triples: (Array.isArray(triples) ? triples : []).flatMap(triple =>
          Array.isArray(triple) && triple.length === 3 && triple.every(x => typeof x === 'string') ? [triple as Triple] : []),
      })
    }
    return out.size > 0 ? out : undefined
  }
}

/** Add one batch of extractions to the graph. */
export function addExtractions(state: HpState, passages: readonly { seq: number; day: number | null; body: string }[],
  extraction: Extraction, tau: number): HpState {
  const nodes = [...state.nodes]
  const ids = new Map(nodes.map((name, id) => [name, id]))
  const newNodes: number[] = []
  const nodeId = (name: string) => {
    let id = ids.get(name)
    if (id === undefined) { ids.set(name, id = nodes.push(name) - 1); newNodes.push(id) }
    return id
  }
  const relations = { ...state.relations }
  const added: HpPassage[] = []
  const triplesAdded: Triple[] = []
  for (const passage of passages) {
    const found = extraction.get(passage.seq) ?? { entities: [], triples: [] }
    const counts = new Map<number, number>()
    const triples: Triple[] = []
    for (const [s, p, o] of found.triples) {
      const a = normalize(s), b = normalize(o)
      if (a === '' || b === '') continue
      triples.push([s, p, o])
      const ia = nodeId(a), ib = nodeId(b)
      counts.set(ia, (counts.get(ia) ?? 0) + 1)
      counts.set(ib, (counts.get(ib) ?? 0) + 1)
      if (ia !== ib) {
        const key = `${Math.min(ia, ib)},${Math.max(ia, ib)}`
        relations[key] = (relations[key] ?? 0) + 1
      }
    }
    for (const entity of found.entities) {
      const name = normalize(entity)
      if (name === '') continue
      const id = nodeId(name)
      if (!counts.has(id)) counts.set(id, 1)
    }
    added.push({ ...passage, entities: [...counts], triples })
    triplesAdded.push(...triples)
  }
  const sets = nodes.map(name => new Set(tokenize(name)))
  const synonyms = [...state.synonyms]
  const fresh = new Set(newNodes)
  for (const a of newNodes) {
    for (let b = 0; b < nodes.length; b += 1) {
      if (b === a || (fresh.has(b) && b > a)) continue
      const score = diceSets(sets[a]!, sets[b]!)
      if (score >= tau) synonyms.push([Math.min(a, b), Math.max(a, b), score])
    }
  }
  return { ...state, passages: [...state.passages, ...added], nodes, relations, synonyms,
    lastWrite: { passages: added.map(p => p.seq), triples: triplesAdded.slice(0, 40), newNodes: newNodes.slice(0, 40).map(id => nodes[id]!) } }
}

export function hipporagMethod(config: ResolvedConfig): MemoryMethod<HpState> {
  const hp = config.hipporag
  return {
    name: 'hipporag',
    init: () => ({ passages: [], nodes: [], relations: {}, synonyms: [], day: null, queryEntities: null,
      lastWrite: { passages: [], triples: [], newNodes: [] }, writeErrors: 0, lastWriteError: null }),
    async write(io, state, evicted, query) {
      const { passages, day } = toPassages(evicted, state.day)
      let s: HpState = { ...state, day, lastWrite: { passages: [], triples: [], newNodes: [] } }
      if (passages.length > 0) {
        const found = await askJson(io, { system: OPENIE_SYSTEM, prompt: openiePrompt(passages.map(passageText)), tag: 'openie' },
          acceptOpenie(new Set(passages.map(p => p.seq))))
        s = found.ok ? addExtractions(s, passages, found.value, hp.synonymTau) : noteError(s, found.error)
      }
      if (hp.queryNer === 'llm') {
        const ner = await askJson(io, { system: QUERY_NER_SYSTEM, prompt: queryNerPrompt(queryTail(query, hp.queryChars)), tag: 'query-ner' },
          value => Array.isArray(record(value).named_entities) ? strings(record(value).named_entities) : undefined)
        s = ner.ok ? { ...s, queryEntities: ner.value } : { ...noteError(s, ner.error), queryEntities: null }
      }
      return s
    },
    render: (io, state, query) => renderHipporag(io, state, query),
    dump: state => ({
      passages: state.passages.length, nodes: state.nodes.length,
      relationEdges: Object.keys(state.relations).length, synonymEdges: state.synonyms.length,
      day: state.day, writeErrors: state.writeErrors, lastWriteError: state.lastWriteError,
      queryEntities: state.queryEntities, lastWrite: state.lastWrite,
    }),
  }
}

export function registerHipporagMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, hipporagMethod(config))
}
