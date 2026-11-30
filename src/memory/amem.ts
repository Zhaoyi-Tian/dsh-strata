/**
 * A-MEM (arXiv 2502.12110; agiresearch/A-mem `memory_system.py`), docs/mechanisms.md §8.
 * Each evicted step becomes a note. One batched call builds keywords / context / tags (Ps1); then, note by note,
 * BM25 finds k neighbours and one call decides links and evolution (the code's merged Ps2+Ps3): `strengthen`
 * links the new note and replaces its tags, `update_neighbor` rewrites neighbours' context and tags in order.
 * The view is the top-k notes plus a one-hop expansion along links.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryMethod } from './core.js'
import { isObject, jsonCall, lastChars, strings, toEntries } from './episodes.js'
import { Bm25Index } from './retrieve.js'

export interface AmemNote {
  id: string
  seq: number
  day: number | null
  /** The step as `动作：… → 结果：…`. */
  content: string
  keywords: string[]
  context: string
  tags: string[]
  links: string[]
  /** Replaced context/tags from evolution, newest last; capped, audit only. */
  history: { seq: number; context: string; tags: string[] }[]
}

export interface AmemWrite {
  seqs: [number, number]
  added: string[]
  links: [string, string][]
  /** Neighbours whose context/tags evolution rewrote. */
  evolved: string[]
  /** Evolution calls made (notes with at least one neighbour). */
  calls: number
  writeError?: string
}

export interface AmemState {
  notes: AmemNote[]
  nextId: number
  day: number | null
  last: AmemWrite | null
}

const HISTORY = 3

export function analyzePrompt(contents: string[]): string {
  return `请对下面每段内容做结构化分析：
1. 找出最关键的关键词（名词、动词、核心概念），至少 3 个，按重要性排序，不要太重复。
2. 用一句话概括它的主题和要点（context）。
3. 给出至少 3 个大类标签（tags），用于分类和以后检索。
${contents.map((content, i) => `[${i + 1}] ${content}`).join('\n')}
只输出 JSON：{"notes":[{"keywords":["…"],"context":"…","tags":["…"]}, …]}，顺序与输入一致。`
}

const neighbourLine = (note: AmemNote) =>
  `memory id:${note.id}\t${note.day === null ? '' : `第${note.day}天`}\tcontent: ${note.content}\tcontext: ${note.context}\tkeywords: ${JSON.stringify(note.keywords)}\ttags: ${JSON.stringify(note.tags)}`

/** `_evolution_system_prompt`, translated sentence by sentence. */
export function evolutionPrompt(note: AmemNote, neighbours: AmemNote[]): string {
  return `你是一个 AI 记忆演化代理，负责管理和演化一个知识库。
根据关键词和背景分析这条新的记忆笔记，同时参考它的若干个最近邻记忆。
对它的演化做出决定。

新记忆的背景：
${note.context}
内容：${note.content}
关键词：${JSON.stringify(note.keywords)}

最近邻记忆：
${neighbours.map(neighbourLine).join('\n')}

根据这些信息，确定：
1. 这条记忆是否应当演化？考虑它与其他记忆的关系。
2. 应当采取哪些具体动作（strengthen、update_neighbor）？
   2.1 如果选择加强连接，它应当连接到哪条记忆？能否给出这条记忆更新后的标签？
   2.2 如果选择 update_neighbor，你可以根据对这些记忆的理解更新它们的背景和标签。如果背景和标签没有更新，新的背景和标签应与原来的相同。按输入邻居的顺序生成新的背景和标签。
标签应当由这些记忆内容的特征决定，以便以后检索和分类。
注意 new_tags_neighborhood 的长度必须等于输入邻居的数量，new_context_neighborhood 的长度也必须等于输入邻居的数量。
邻居数量是 ${neighbours.length}。
以如下 JSON 结构返回你的决定：
{"should_evolve":true,"actions":["strengthen","update_neighbor"],"suggested_connections":["<邻居id>"],
 "tags_to_update":["…"],"new_context_neighborhood":["…"],"new_tags_neighborhood":[["…"]]}`
}

type Analysis = { keywords: string[]; context: string; tags: string[] }
const analyses = (value: unknown): Analysis[] | undefined => {
  if (!isObject(value) || !Array.isArray(value.notes)) return undefined
  return value.notes.map(note => isObject(note)
    ? { keywords: strings(note.keywords), context: typeof note.context === 'string' ? note.context.trim() : '', tags: strings(note.tags) }
    : { keywords: [], context: '', tags: [] })
}
const decision = (value: unknown) => isObject(value) && 'should_evolve' in value ? value : undefined
const truthy = (value: unknown) => value === true || (typeof value === 'string' && value.toLowerCase() === 'true')
const noteText = (note: AmemNote) => [note.content, ...note.keywords, ...note.tags, note.context].join(' ')

export function amemMethod(config: ResolvedConfig): MemoryMethod<AmemState> {
  const options = config.amem
  const capTags = (tags: string[]) => tags.slice(0, options.maxTagsPerNote)
  return {
    name: 'amem',
    init: () => ({ notes: [], nextId: 0, day: null, last: null }),

    async write(io, state, evicted) {
      const { entries, day } = toEntries(evicted, state.day)
      if (entries.length === 0) return { ...state, day }
      const last: AmemWrite = { seqs: [evicted[0]!.seq, evicted.at(-1)!.seq], added: [], links: [], evolved: [], calls: 0 }
      const errors: string[] = []

      // (1) Batched Ps1. On failure notes keep empty metadata, like analyze_content's fallback.
      const analysed = await jsonCall(io, { prompt: analyzePrompt(entries.map(entry => entry.body)), tag: 'analyze' }, analyses)
      if ('error' in analysed) errors.push(analysed.error)
      const meta = 'value' in analysed ? analysed.value : []

      const notes = new Map(state.notes.map(note => [note.id, note]))
      let nextId = state.nextId
      for (const [i, entry] of entries.entries()) {
        const analysis = meta[i] ?? { keywords: [], context: '', tags: [] }
        let note: AmemNote = { id: `n${nextId++}`, seq: entry.seq, day: entry.day, content: entry.body,
          keywords: analysis.keywords, context: analysis.context, tags: capTags(analysis.tags), links: [], history: [] }
        // (2) k neighbours by BM25 over content + keywords + tags + context, then one link + evolution call.
        const index = Bm25Index.from([...notes.values()].map(old => [old.id, noteText(old)] as const))
        const neighbours = index.search(noteText(note), options.neighborsK).map(hit => notes.get(hit.id)!)
        if (neighbours.length > 0) {
          last.calls += 1
          const reply = await jsonCall(io, { prompt: evolutionPrompt(note, neighbours), tag: 'evolve' }, decision)
          if ('error' in reply) errors.push(`${note.id} ${reply.error}`)
          else if (truthy(reply.value.should_evolve)) {
            const actions = strings(reply.value.actions)
            // (3) strengthen: bidirectional links to known notes, and the new note's tags replaced.
            if (actions.includes('strengthen')) {
              const targets = strings(reply.value.suggested_connections).map(id => id.replace(/^#/, ''))
                .filter(id => notes.has(id) && !note.links.includes(id))
              for (const id of targets) {
                const old = notes.get(id)!
                if (!old.links.includes(note.id)) notes.set(id, { ...old, links: [...old.links, note.id] })
                last.links.push([note.id, id])
              }
              const tags = strings(reply.value.tags_to_update)
              note = { ...note, links: [...note.links, ...targets], tags: tags.length > 0 ? capTags(tags) : note.tags }
            }
            // update_neighbor: by position, over min(neighbours, new_tags_neighborhood) as in the code.
            if (actions.includes('update_neighbor')) {
              const contexts = Array.isArray(reply.value.new_context_neighborhood) ? reply.value.new_context_neighborhood : []
              const tagLists = Array.isArray(reply.value.new_tags_neighborhood) ? reply.value.new_tags_neighborhood : []
              for (let j = 0; j < Math.min(neighbours.length, tagLists.length); j += 1) {
                const old = notes.get(neighbours[j]!.id)!
                const context = typeof contexts[j] === 'string' ? (contexts[j] as string).trim() : old.context
                const tags = capTags(strings(tagLists[j]))
                if (context === old.context && JSON.stringify(tags) === JSON.stringify(old.tags)) continue
                notes.set(old.id, { ...old, context, tags,
                  history: [...old.history, { seq: entry.seq, context: old.context, tags: old.tags }].slice(-HISTORY) })
                if (!last.evolved.includes(old.id)) last.evolved.push(old.id)
              }
            }
          }
        }
        notes.set(note.id, note)
        last.added.push(note.id)
      }
      return { notes: [...notes.values()], nextId, day,
        last: errors.length === 0 ? last : { ...last, writeError: errors.join('; ') } }
    },

    render(_io, state, query) {
      const notes = new Map(state.notes.map(note => [note.id, note]))
      const hits = Bm25Index.from(state.notes.map(note => [note.id, noteText(note)] as const))
        .search(lastChars(query), options.topK).map(hit => notes.get(hit.id)!)
      // One-hop expansion along links, in hit order, up to linkExpand extra notes.
      const shown = new Set(hits.map(note => note.id))
      const linked: AmemNote[] = []
      for (const note of hits) {
        for (const id of note.links) {
          if (linked.length >= options.linkExpand) break
          const other = notes.get(id)
          if (other === undefined || shown.has(id)) continue
          shown.add(id)
          linked.push(other)
        }
      }
      const line = (note: AmemNote) => `[#${note.id}${note.day === null ? '' : ` 第${note.day}天`}] ${note.content}`
        + (note.context === '' ? '' : `｜背景：${note.context}`)
        + (note.links.length === 0 ? '' : `｜关联：${note.links.map(id => `#${id}`).join(' ')}`)
      return hits.length === 0 ? '' : ['相关笔记：', ...hits.map(line), ...linked.length === 0 ? [] : ['关联笔记：', ...linked.map(line)]].join('\n')
    },

    // Every write's full note table is in its memory-state record; the per-request dump keeps the size and the last write.
    dump: state => ({ notes: state.notes.length, links: state.notes.reduce((sum, note) => sum + note.links.length, 0) / 2,
      day: state.day, last: state.last }),
  }
}

export function registerAmemMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, amemMethod(config))
}
