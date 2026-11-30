/**
 * Mem0 (arXiv 2504.19413; mem0 v1.0.11 `_add_to_vector_store`), docs/mechanisms.md §4.
 * Per eviction batch: extract `{"facts": [...]}`, retrieve s similar memories per fact (BM25), map them to
 * integer IDs, and let one update call emit ADD / UPDATE / DELETE / NONE. DELETE is physical, as in the original.
 * The view is the top-k memories for the current observation.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryMethod } from './core.js'
import { domainHint, entryText, EXAMPLE_ITEMS, isObject, jsonCall, lastChars, strings, toEntries,
  WHAT_TO_REMEMBER } from './episodes.js'
import { Bm25Index } from './retrieve.js'

export interface Mem0Memory {
  id: string
  text: string
  createdDay: number | null
  updatedDay: number | null
  /** Replaced texts, oldest first; audit only, never rendered. */
  history: string[]
}

export type Mem0Op =
  | { event: 'ADD'; id: string; text: string }
  | { event: 'UPDATE'; id: string; text: string; old: string }
  | { event: 'DELETE'; id: string; text: string }

/** What the last write did; the memory-dump shows it with the store size. */
export interface Mem0Write {
  /** First and last evicted seq of the batch. */
  seqs: [number, number]
  facts: string[]
  candidates: number
  ops: Mem0Op[]
  /** Count of NONE events. */
  none: number
  writeError?: string
}

export interface Mem0State {
  memories: Mem0Memory[]
  nextId: number
  /** Last game day seen, carried into the next batch. */
  day: number | null
  /** The last m evicted entries, given to extraction as context only. */
  context: string[]
  last: Mem0Write | null
}

export const EXTRACT_SYSTEM = (domain: string) => `你是信息整理员，负责把一段经历整理成可以长期保存、彼此独立的事实，方便以后检索。
游戏说明：
${domain}
需要记下的信息类型：
${WHAT_TO_REMEMBER}
示例：
输入：
${EXAMPLE_ITEMS}
输出：{"facts": ["第2天，柳溪的绣娘、樵夫、渔夫、乞丐摊上都卖铁", "第2天在柳溪从樵夫处买铁，樵夫短秤"]}
规则：
- 每条事实必须自包含：写全人名、村名，写明第几天。
- 只从【新内容】抽取；【前文】只用于消歧。
- 没有可记的内容时返回 {"facts": []}。
- 用中文记录。只输出 JSON。`

/** DEFAULT_UPDATE_MEMORY_PROMPT, translated, with the four examples replaced by game examples. */
export const UPDATE_PROMPT = `你是一个聪明的记忆管理者，负责管理一个系统的记忆。
你可以执行四种操作：(1) 加入记忆，(2) 更新记忆，(3) 从记忆中删除，(4) 不做改动。

根据这四种操作，记忆会发生变化。

把新检索到的事实与现有记忆比较。对每条新事实，决定：
- ADD：作为新元素加入记忆
- UPDATE：更新一条已有的记忆
- DELETE：删除一条已有的记忆
- NONE：不做改动（事实已经存在或无关）

选择操作时遵循以下准则：

1. **ADD**：如果检索到的事实包含记忆中没有的新信息，就生成一个新的 ID 把它加进去。
- 示例：
    - 旧记忆：[{"id": "0", "text": "柳溪的樵夫卖铁"}]
    - 检索到的事实：["第3天，白垩渡的货郎卖茶"]
    - 新记忆：{"memory": [{"id": "0", "text": "柳溪的樵夫卖铁", "event": "NONE"}, {"id": "1", "text": "第3天，白垩渡的货郎卖茶", "event": "ADD"}]}

2. **UPDATE**：如果检索到的事实所含信息记忆中已有，但内容完全不同，就更新它。
如果检索到的事实与记忆中的元素表达的是同一件事，保留信息最多的那条。
例 (a)：记忆是"樵夫卖铁"，检索到的事实是"第2天柳溪樵夫卖铁，短秤"，就用检索到的事实更新记忆。
例 (b)：记忆是"樵夫卖铁"，检索到的事实是"樵夫摊上有铁"，表达的是同一信息，不需要更新。
如果要求更新记忆，就必须更新。
更新时必须保持 ID 不变。
注意输出里只能使用输入中的 ID，不要生成新的 ID。
- 示例：
    - 旧记忆：[{"id": "0", "text": "樵夫卖铁"}, {"id": "1", "text": "渔夫在柳溪摆摊"}]
    - 检索到的事实：["第2天柳溪樵夫卖铁，短秤"]
    - 新记忆：{"memory": [{"id": "0", "text": "柳溪樵夫卖铁，第2天短秤", "event": "UPDATE", "old_memory": "樵夫卖铁"}, {"id": "1", "text": "渔夫在柳溪摆摊", "event": "NONE"}]}

3. **DELETE**：如果检索到的事实与记忆中的信息矛盾，就删除那条记忆；如果要求删除记忆，也必须删除。
注意输出里只能使用输入中的 ID，不要生成新的 ID。
- 示例：
    - 旧记忆：[{"id": "0", "text": "柳溪的樵夫卖铁"}, {"id": "1", "text": "樵夫守信"}]
    - 检索到的事实：["第9天樵夫短秤"]
    - 新记忆：{"memory": [{"id": "0", "text": "柳溪的樵夫卖铁", "event": "NONE"}, {"id": "1", "text": "樵夫守信", "event": "DELETE"}]}

4. **NONE**：如果检索到的事实所含信息记忆中已经有了，就不需要做任何改动。
- 示例：
    - 旧记忆：[{"id": "0", "text": "柳溪的樵夫卖铁"}]
    - 检索到的事实：["柳溪樵夫摊上有铁"]
    - 新记忆：{"memory": [{"id": "0", "text": "柳溪的樵夫卖铁", "event": "NONE"}]}`

/** get_update_memory_messages: the prompt, the current memory (or "empty"), the facts, and the output contract. */
export function updatePrompt(old: { id: string; text: string }[], facts: string[]): string {
  const current = old.length === 0 ? '当前记忆为空。'
    : `下面是我目前收集到的记忆内容。你必须只按下面的格式更新它：\n\`\`\`\n${JSON.stringify(old)}\n\`\`\``
  return `${UPDATE_PROMPT}

${current}

新检索到的事实在三个反引号之间。你要分析这些新事实，决定它们应当加入、更新还是删除记忆。
\`\`\`
${JSON.stringify(facts)}
\`\`\`

只按下面的 JSON 结构返回：
{"memory":[{"id":"<ID>","text":"<内容>","event":"ADD|UPDATE|DELETE|NONE","old_memory":"<仅 UPDATE 时填写>"}]}

遵守下面的要求：
- 不要返回上面示例里的任何内容。
- 当前记忆为空时，把新事实都加入记忆。
- 只以 JSON 格式返回更新后的记忆。没有改动时 memory 的 ID 保持不变。
- 有新增时，生成一个新的 ID，把新记忆放在这个 ID 下。
- 有删除时，把这条记忆从记忆中去掉。
- 有更新时，ID 保持不变，只更新内容。

除 JSON 外不要输出任何内容。`
}

const factsOf = (value: unknown) => isObject(value) && Array.isArray(value.facts) ? strings(value.facts) : undefined
const eventsOf = (value: unknown) => isObject(value) && Array.isArray(value.memory) ? value.memory.filter(isObject) : undefined

export function mem0Method(config: ResolvedConfig): MemoryMethod<Mem0State> {
  const options = config.mem0
  const clip = (text: string) => Array.from(text).slice(0, options.maxChars).join('')
  return {
    name: 'mem0',
    init: () => ({ memories: [], nextId: 0, day: null, context: [], last: null }),

    async write(io, state, evicted) {
      const { entries, day: carried } = toEntries(evicted, state.day)
      if (entries.length === 0) return { ...state, day: carried }
      const texts = entries.map(entryText)
      const day = entries.at(-1)!.day
      const last: Mem0Write = { seqs: [evicted[0]!.seq, evicted.at(-1)!.seq], facts: [], candidates: 0, ops: [], none: 0 }
      const done = (memories = state.memories, nextId = state.nextId, writeError?: string): Mem0State => ({
        memories, nextId, day: carried, context: [...state.context, ...texts].slice(-options.contextItems),
        last: writeError === undefined ? last : { ...last, writeError },
      })

      // (a) Extraction from the batch; the previous m items only disambiguate.
      const extracted = await jsonCall(io, {
        system: EXTRACT_SYSTEM(domainHint(io.session)),
        prompt: `【前文】\n${state.context.join('\n') || '（无）'}\n【新内容】\n${texts.join('\n')}`,
        tag: 'extract',
      }, factsOf)
      if ('error' in extracted) return done(undefined, undefined, extracted.error)
      last.facts = extracted.value
      if (last.facts.length === 0) return done()

      // (b) Retrieval: s similar memories per fact, merged in order and mapped to "0".."n-1".
      const index = Bm25Index.from(state.memories.map(memory => [memory.id, memory.text] as const))
      const candidates: string[] = []
      for (const fact of last.facts) {
        for (const hit of index.search(fact, options.similar)) if (!candidates.includes(hit.id)) candidates.push(hit.id)
      }
      candidates.splice(options.maxCandidates)
      last.candidates = candidates.length
      const byId = new Map(state.memories.map(memory => [memory.id, memory]))
      const old = candidates.map((id, i) => ({ id: String(i), text: byId.get(id)!.text }))

      // (c) One update call.
      const updated = await jsonCall(io, { prompt: updatePrompt(old, last.facts), tag: 'update' }, eventsOf)
      if ('error' in updated) return done(undefined, undefined, updated.error)

      // (d) Apply in order; an unknown ID skips only that event, like the original's per-item try/except.
      const memories = new Map(byId)
      let nextId = state.nextId
      const skipped: string[] = []
      for (const event of updated.value) {
        const text = typeof event.text === 'string' ? clip(event.text.trim()) : ''
        if (text === '') continue
        const key = String(event.id ?? '')
        const memory = /^\d+$/.test(key) && candidates[Number(key)] !== undefined ? memories.get(candidates[Number(key)]!) : undefined
        if (event.event === 'ADD') {
          const id = `m${nextId++}`
          memories.set(id, { id, text, createdDay: day, updatedDay: null, history: [] })
          last.ops.push({ event: 'ADD', id, text })
        } else if (event.event === 'UPDATE' || event.event === 'DELETE') {
          if (memory === undefined) { skipped.push(`${event.event} ${key}`); continue }
          if (event.event === 'UPDATE') {
            memories.set(memory.id, { ...memory, text, updatedDay: day, history: [...memory.history, memory.text] })
            last.ops.push({ event: 'UPDATE', id: memory.id, text, old: memory.text })
          } else {
            memories.delete(memory.id)
            last.ops.push({ event: 'DELETE', id: memory.id, text: memory.text })
          }
        } else {
          last.none += 1
        }
      }
      return done([...memories.values()], nextId, skipped.length > 0 ? `update: unknown ids (${skipped.join(', ')})` : undefined)
    },

    render(_io, state, query) {
      const index = Bm25Index.from(state.memories.map(memory => [memory.id, memory.text] as const))
      const byId = new Map(state.memories.map(memory => [memory.id, memory]))
      const lines = index.search(lastChars(query), options.topK).map(hit => {
        const memory = byId.get(hit.id)!
        const when = memory.createdDay === null ? ''
          : memory.updatedDay === null || memory.updatedDay === memory.createdDay ? `（第${memory.createdDay}天记）`
          : `（第${memory.createdDay}天记，第${memory.updatedDay}天改）`
        return `- ${memory.text}${when}`
      })
      return lines.length === 0 ? '' : ['相关记忆：', ...lines].join('\n')
    },

    // Every write's full store is in its memory-state record; the per-request dump keeps the size and the last write.
    dump: state => ({ memories: state.memories.length, day: state.day, last: state.last }),
  }
}

export function registerMem0Mode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, mem0Method(config))
}
