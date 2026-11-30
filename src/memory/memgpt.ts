/**
 * MemGPT / Letta 0.5.0 (docs/mechanisms.md §6). Core memory (self, world) is always in context through the
 * live channel, so an edit shows on the next request; archival memory is a BM25 store the model writes and
 * searches with tools; recall is the raw session history behind the existing history tools. Evicted items fold
 * into a recursive summary kept in the view, and a memory-pressure alert enters once per eviction cycle.
 */
import type { Context } from '@deepseek-ai/cordis'
import { createUserMessage, HarnessError } from '@deepseek-ai/dsh-llm'
import type { Session, SessionEvent } from '@deepseek-ai/dsh-session'
import { defineTool } from '@deepseek-ai/dsh-tools'
import type { ResolvedConfig } from '../config.js'
import { registerHistory } from '../notes/history.js'
import { textTokens } from '../tokens.js'
import { sessionFor, TEXT_OUTPUT } from '../tools.js'
import { foldWindow, initialWindowState, windowStateSchema } from '../window/windows.js'
import { messageText, registerMemoryMode, type EvictedItem, type MemoryMethod } from './core.js'
import { parseJsonBlock } from './llm.js'
import { Bm25Index } from './retrieve.js'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    /** @persistenceAttribution */
    'memgpt-alert': { kind: 'memgpt-alert' }
  }
}

const BLOCKS = ['self', 'world'] as const
type Block = typeof BLOCKS[number]

export interface MemgptState {
  core: Record<Block, string>
  archival: { text: string; day: number | null }[]
  /** Recursive summary of everything evicted so far. */
  summary: string
  /** Messages evicted to recall storage. */
  recall: number
  /** Day of the latest core or archival edit. */
  modified: number | null
  /** Latest tool operations, newest last, for the dump. */
  ops: { tool: string; ok: boolean; detail: string }[]
  writeError: string | null
}

type Settings = ResolvedConfig['memgpt']

const RECENT_OPS = 10
// The loop's snapshot source, as in core.ts.
const OBSERVATION: string = 'runtime-context'
const DAY = /第\s*(\d+)\s*天/

export const MEMGPT_GUIDE = [
  '记忆说明：你只能看到最近的一段经历，更早的会被移出上下文。你有三种记忆：',
  '- 核心记忆（<core>，有字数上限）：始终可见。self 块记你的目标、策略和状态，world 块记关于人、村、地区的要点。用 core_memory_append / core_memory_replace 编辑。',
  '- 档案记忆（容量无限）：不在上下文里，要用 archival_memory_search 检索才能看到；用 archival_memory_insert 写入。适合存放核心记忆放不下、但以后可能用到的细节。',
  '- 回忆记忆：完整的历史经历，可以用 history_search_contents / history_read_item 检索。',
  '核心记忆就在上下文里，不需要搜索。',
].join('\n')

export const MEMGPT_ALERT = '[系统提醒] 最近的经历很快会达到上限并被移出上下文。如果其中有以后要用的重要信息，现在就用 core_memory_append、core_memory_replace 或 archival_memory_insert 保存。'

const summarySystem = (limit: number) =>
  `你的任务是总结一段即将被移出的游戏经历。输入包括上一份摘要和新移出的条目。用第一人称把两者合并成一份新摘要，不超过 ${limit} 字。只输出摘要。\n输出 JSON：{"summary":"…"}`
const RETRY = '\n\n上次输出不是合法 JSON，只输出 JSON。'

const itemLine = (item: EvictedItem) => {
  const who = item.role === 'assistant' ? '动作' : item.role === 'tool' ? `结果(${item.tool ?? '?'})`
    : item.source === 'runtime-context' ? '画面' : '输入'
  return `#${item.seq} ${who}：${item.text}`
}

/** Metadata and both core blocks; shown on every request. */
export function coreText(state: MemgptState, settings: Settings, archived = state.archival.length): string {
  const modified = state.modified === null ? '' : `（最后修改：第${state.modified}天）`
  return [
    `### 记忆${modified}`,
    `回忆记忆中有 ${state.recall} 条更早的消息（用 history_search_contents 检索）；档案记忆中有 ${archived} 条（用 archival_memory_search 检索）。`,
    ...BLOCKS.map(name => `<core name="${name}" chars="${state.core[name].length}/${settings.coreCharLimit}">\n${state.core[name]}\n</core>`),
  ].join('\n')
}

export function memgptMethod(settings: Settings): MemoryMethod<MemgptState> {
  const limit = settings.coreCharLimit
  const op = (state: MemgptState, tool: string, ok: boolean, detail: string): MemgptState =>
    ({ ...state, ops: [...state.ops, { tool, ok, detail }].slice(-RECENT_OPS) })

  /** Apply one core edit; a refusal goes back to the model as the tool result. */
  const edit = (state: MemgptState, tool: string, name: string, change: (old: string) => string | Error,
    day: number | null): [MemgptState, string] => {
    const fail = (message: string): [MemgptState, string] => [op(state, tool, false, message), message]
    if (!(BLOCKS as readonly string[]).includes(name)) return fail(`编辑失败：没有名为 ${name} 的核心记忆块，只能是 self 或 world。`)
    const block = name as Block
    const value = change(state.core[block])
    if (value instanceof Error) return fail(value.message)
    if (value.length > limit) {
      return fail(`编辑失败：${block} 块超出 ${limit} 字上限（编辑后为 ${value.length} 字，当前剩余 ${limit - state.core[block].length} 字）。先用 core_memory_replace 精简，或把细节存进 archival_memory_insert。`)
    }
    const next = { ...state, core: { ...state.core, [block]: value }, modified: day ?? state.modified }
    return [op(next, tool, true, `${block} ${value.length}/${limit}`), `已更新 ${block} 块（${value.length}/${limit} 字）。`]
  }

  return {
    name: 'memgpt',
    init: () => ({ core: { self: '', world: '' }, archival: [], summary: '', recall: 0, modified: null, ops: [], writeError: null }),

    async write(io, state, evicted) {
      const recall = state.recall + evicted.length
      const items = evicted.filter(item => item.source !== 'memgpt-alert' && item.text !== '')
      if (!settings.recursiveSummary || items.length === 0) return { ...state, recall }
      const system = summarySystem(settings.summaryCharLimit)
      const prompt = `上一份摘要：\n${state.summary || '（无）'}\n\n新移出的条目：\n${items.map(itemLine).join('\n')}`
      const parse = (text: string) => {
        const value = parseJsonBlock(text) as { summary?: unknown } | undefined
        return typeof value?.summary === 'string' ? value.summary.trim() : undefined
      }
      const summary = parse(await io.llm({ system, prompt, tag: 'summarize' }))
        ?? parse(await io.llm({ system, prompt: prompt + RETRY, tag: 'summarize' }))
      return summary === undefined
        ? { ...state, recall, writeError: 'summarize: no valid JSON after one retry' }
        : { ...state, recall, summary, writeError: null }
    },

    render: (_io, state) => [MEMGPT_GUIDE, ...state.summary ? [`<summary>\n${state.summary}\n</summary>`] : []].join('\n'),

    live: (_io, state) => coreText(state, settings),

    tools: store => {
      const update = (session: Session, change: (state: MemgptState, day: number | null) => [MemgptState, string]) => {
        const [state, reply] = change(store.get(session), today(session))
        store.set(session, state)
        return reply
      }
      const name = { type: 'string', required: true, enum: [...BLOCKS], description: '要编辑的核心记忆块：self 或 world。' } as const
      return [
        defineTool({
          name: 'core_memory_append',
          description: 'Append to the contents of core memory. 在核心记忆的某块（self 或 world）末尾追加一行内容；下一次请求起可见。',
          parameters: {
            name,
            content: { type: 'string', required: true, description: '要写入的内容。' },
          },
          output: TEXT_OUTPUT,
          async execute(args, exec) {
            return update(sessionFor(exec), (state, day) => edit(state, 'core_memory_append', args.name,
              old => old === '' ? args.content : `${old}\n${args.content}`, day))
          },
        }),
        defineTool({
          name: 'core_memory_replace',
          description: 'Replace the contents of core memory. To delete memories, use an empty string for new_content. 替换核心记忆某块里的一段原文（所有出现处）；old_content 必须精确匹配，new_content 为空表示删除。',
          parameters: {
            name,
            old_content: { type: 'string', required: true, description: '要替换的原文，必须精确匹配。' },
            new_content: { type: 'string', required: true, description: '替换后的内容；空字符串表示删除。' },
          },
          output: TEXT_OUTPUT,
          async execute(args, exec) {
            return update(sessionFor(exec), (state, day) => edit(state, 'core_memory_replace', args.name, old =>
              args.old_content === '' || !old.includes(args.old_content)
                ? new Error(`编辑失败：${args.name} 块里没有找到 old_content「${args.old_content}」，它必须与原文精确匹配。`)
                : old.replaceAll(args.old_content, args.new_content), day))
          },
        }),
        defineTool({
          name: 'archival_memory_insert',
          description: 'Add to archival memory. Make sure to phrase the memory contents such that it can be easily queried later. 写入档案记忆（容量无限，不在上下文里），措辞要便于以后按关键词检索。',
          parameters: { content: { type: 'string', required: true, description: '要写入的内容。' } },
          output: TEXT_OUTPUT,
          async execute(args, exec) {
            return update(sessionFor(exec), (state, day) => {
              const text = args.content.trim()
              if (text === '') return [op(state, 'archival_memory_insert', false, 'empty'), '写入失败：内容为空。']
              const next = { ...state, archival: [...state.archival, { text, day }], modified: day ?? state.modified }
              return [op(next, 'archival_memory_insert', true, `#${state.archival.length} ${text.slice(0, 40)}`),
                `已写入档案记忆（共 ${next.archival.length} 条）。`]
            })
          },
        }),
        defineTool({
          name: 'archival_memory_search',
          description: `Search archival memory. 按关键词检索档案记忆（BM25），每页 ${settings.archivalPageSize} 条；page 只在翻页时用，默认 0（第一页）。`,
          parameters: {
            query: { type: 'string', required: true, description: '检索词。' },
            page: { type: 'integer', description: '页码，从 0 开始；只在翻页时用。' },
          },
          output: TEXT_OUTPUT,
          isConcurrencySafe: () => true,
          async execute(args, exec) {
            return searchArchival(store.get(sessionFor(exec)).archival, args.query, args.page ?? 0, settings.archivalPageSize)
          },
        }),
      ]
    },

    dump: state => ({
      core: state.core,
      archival: state.archival.length,
      summary: state.summary,
      recall: state.recall,
      ops: state.ops,
      writeError: state.writeError,
    }),
  }
}

/** One page of BM25 hits, best first. */
export function searchArchival(archival: MemgptState['archival'], query: string, page: number, size: number): string {
  if (page < 0) return '检索失败：page 不能为负数。'
  const hits = Bm25Index.from(archival.map((entry, i) => [String(i), entry.text] as const)).search(query, archival.length)
  if (hits.length === 0) return '没有匹配的档案记忆。'
  const pages = Math.ceil(hits.length / size)
  if (page >= pages) return `没有第 ${page} 页；共 ${hits.length} 条匹配，${pages} 页（page 从 0 开始）。`
  const lines = hits.slice(page * size, (page + 1) * size).map(({ id }) => {
    const entry = archival[Number(id)]!
    return `- ${entry.day === null ? '' : `[第${entry.day}天] `}${entry.text}`
  })
  return [`共 ${hits.length} 条匹配，第 ${page} 页（共 ${pages} 页，page 从 0 开始）：`, ...lines].join('\n')
}

/** Day of the latest observation on the surface, per the shared time convention; null before the game starts. */
function today(session: Session): number | null {
  for (const seq of session.surface.nodes.toReversed()) {
    const event = session.eventAt(seq)
    if (event?.type !== 'user/message' || event.data.source.kind !== OBSERVATION) continue
    const match = DAY.exec(messageText(event.data))
    if (match) return Number(match[1])
  }
  return null
}

const sourceOf = (event: SessionEvent | undefined) => event?.type === 'user/message' ? event.data.source.kind : undefined

export function registerMemgptMode(ctx: Context, config: ResolvedConfig): void {
  const settings = config.memgpt
  // Core memory is always in context; two full blocks must fit the live channel rather than be cut silently.
  const full: MemgptState = {
    ...memgptMethod(settings).init(),
    core: { self: '记'.repeat(settings.coreCharLimit), world: '记'.repeat(settings.coreCharLimit) },
    recall: 999_999, modified: 99_999,
  }
  if (textTokens(ctx, coreText(full, settings, 999_999)) > config.memory.liveTokens) {
    throw new HarnessError('memgpt: two full core blocks exceed memory.liveTokens; lower memgpt.coreCharLimit',
      'MEMGPT_CORE_TOO_LARGE')
  }
  registerMemoryMode(ctx, config, memgptMethod(settings))

  // Recall storage: the history tools read DSH's session query and label hits by context window, so they need
  // the window projection; memgpt never opens another window, so every hit is in w0.
  ctx.sessionProjections.register({
    key: 'contextWindow', stateSchema: windowStateSchema, stateVersion: 1, init: initialWindowState, apply: foldWindow,
  })
  registerHistory(ctx)

  // Memory pressure: alert once the recent window passes warnFrac, at most once per eviction cycle. Each eviction
  // appends a new view event, so an alert with a later seq than the view means this cycle was already alerted.
  ctx.on('agent/pre-step', async ({ agent }, next) => {
    const decision = await next()
    if (decision.kind === 'reject') return decision
    const session = agent.session
    const nodes = session.surface.nodes
    const viewAt = nodes.findIndex(seq => sourceOf(session.eventAt(seq)) === 'memory-view')
    if (viewAt === -1) return decision
    const after = nodes.slice(viewAt + 1)
    if (after.some(seq => seq > nodes[viewAt]! && sourceOf(session.eventAt(seq)) === 'memgpt-alert')) return decision
    const tokens = new Map(ctx.tokenMeter.measure(session).nodes.map(node => [node.seq, node.tokens]))
    const used = after.filter(seq => session.eventAt(seq)?.type !== 'system/message')
      .reduce((sum, seq) => sum + (tokens.get(seq) ?? 0), 0)
    if (used < settings.warnFrac * config.memory.recentTokens) return decision
    const alert = createUserMessage({ content: [{ type: 'text', text: MEMGPT_ALERT }], source: { kind: 'memgpt-alert' } })
    return { ...decision, messages: [...decision.messages, alert] }
  })
}
