/** Window-reset raw episode archival with cache-safe incremental tail BM25 recall. */
import { z } from 'zod'
import type { Context } from '@deepseek-ai/cordis'
import { createUserMessage, type Message, type UserMessage } from '@deepseek-ai/dsh-llm'
import { appendPluginRecord, pluginRecordOf, SessionSeq, type Session, type SessionEvent } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-session-projection'
import type { ResolvedConfig } from '../config.js'
import { formatPlainMessage, pruneWindowSpan, resolveResetThreshold } from '../reset/index.js'
import { requestTokens, textTokens } from '../tokens.js'
import { searchBm25 } from './bm25.js'

const ARCHIVE_RECORD = 'plugin:dsh-strata/rag-archive'
const RECALL_RECORD = 'plugin:dsh-strata/rag-recall'

export const RAG_RESET_NOTICE = `<context-reset>
Earlier conversation history was archived at the context limit; relevant past episodes are surfaced automatically as read-only reference logs at the tail of each step. Continue the ongoing task from the live inputs below by invoking native tools directly (never write tool calls or task actions as plain text, and do not stop early while the task is still in progress).
</context-reset>`

const RECALL_PREAMBLE = '(Read-only archived episodes from earlier windows for reference; act on the current live context via native tool calls.)'

const chunkSchema = z.object({
  id: z.number().int().nonnegative(),
  startSeq: z.number().int().nonnegative().transform(SessionSeq),
  endSeq: z.number().int().nonnegative().transform(SessionSeq),
  text: z.string(),
})
const archiveRecordSchema = z.object({
  version: z.literal(1),
  chunks: z.array(chunkSchema),
})
const recallRecordSchema = z.object({ version: z.literal(1), ids: z.array(z.number().int().nonnegative()).min(1) })
const ragStateSchema = z.object({
  chunks: z.array(chunkSchema),
  recalledIds: z.array(z.number().int().nonnegative()),
})

export type RagChunk = z.infer<typeof chunkSchema>
export type RagState = z.infer<typeof ragStateSchema>

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    /** @persistenceAttribution */
    'rag-recall': { kind: 'rag-recall'; ids: readonly number[] }
  }
}
declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    'plugin:dsh-strata/rag-archive': z.infer<typeof archiveRecordSchema>
    'plugin:dsh-strata/rag-recall': z.infer<typeof recallRecordSchema>
  }
}
declare module '@deepseek-ai/dsh-session-projection/types' {
  interface SessionProjectionStateMap { ragMemory: RagState }
}

const SYNTHETIC_SOURCES: ReadonlySet<string> = new Set(['context-reset', 'rag-recall', 'retry-notice'])
const RUNTIME_CONTEXT_HEADER = /^Current runtime context\.[^\n]*\n+/
const LAST_STEP_BLOCK = /<last-step>\n([\s\S]*?)\n<\/last-step>/

function foldRag(state: RagState, event: SessionEvent): RagState {
  const record = pluginRecordOf(event)
  if (record?.type === ARCHIVE_RECORD) {
    const parsed = archiveRecordSchema.safeParse(record.data)
    if (!parsed.success) return state
    return { chunks: [...state.chunks, ...parsed.data.chunks], recalledIds: [] }
  }
  if (record?.type === RECALL_RECORD) {
    const parsed = recallRecordSchema.safeParse(record.data)
    if (!parsed.success) return state
    const merged = new Set([...state.recalledIds, ...parsed.data.ids])
    return { ...state, recalledIds: [...merged] }
  }
  return state
}

function visibleMessageText(message: Message): string {
  const raw = formatPlainMessage(message)
  return message.role === 'user' && (message.source.kind as string) === 'runtime-context'
    ? raw.replace(RUNTIME_CONTEXT_HEADER, '').trim()
    : raw
}

function trailingSurfaceQuery(session: Session): string {
  const lastSeq = session.surface.nodes.at(-1)
  if (lastSeq === undefined) return ''
  const ev = session.eventAt(lastSeq)
  if (ev?.type === 'tool/result') return visibleMessageText(ev.data.message)
  if (ev?.type === 'user/message' && ev.data.source.kind === 'context-reset') {
    return LAST_STEP_BLOCK.exec(visibleMessageText(ev.data))?.[1]?.trim() ?? ''
  }
  return ''
}

/** Group a completed window's raw events into self-contained step episodes, skipping synthetic recalls and duplicate scene headers. */
export function extractEpisodes(session: Session, body: readonly SessionSeq[], baseId: number): RagChunk[] {
  const chunks: RagChunk[] = []
  let current: { startSeq: SessionSeq; endSeq: SessionSeq; parts: string[]; sawUser: boolean; sawAction: boolean } | null = null
  const flush = () => {
    if (current !== null && current.parts.length > 0) {
      chunks.push({ id: baseId + chunks.length, startSeq: current.startSeq, endSeq: current.endSeq, text: current.parts.join('\n') })
    }
    current = null
  }
  for (const seq of body) {
    const event = session.eventAt(seq)
    if (event === undefined) continue
    if (event.type === 'user/message') {
      const kind = event.data.source.kind as string
      if (SYNTHETIC_SOURCES.has(kind)) continue
      const text = visibleMessageText(event.data)
      if (text === '') continue
      if (current !== null && current.sawAction) flush()
      // When an explicit user message already opened this step, skip the redundant runtime-context echo before the action.
      if (current !== null && current.sawUser && kind === 'runtime-context') {
        current.endSeq = seq
        continue
      }
      if (current === null) current = { startSeq: seq, endSeq: seq, parts: [text], sawUser: kind === 'user', sawAction: false }
      else { current.endSeq = seq; current.parts.push(text); if (kind === 'user') current.sawUser = true }
    } else if (event.type === 'assistant/message') {
      const text = visibleMessageText(event.data.message)
      if (text === '') continue
      if (current === null) current = { startSeq: seq, endSeq: seq, parts: [text], sawUser: false, sawAction: true }
      else { current.endSeq = seq; current.parts.push(text); current.sawAction = true }
    } else if (event.type === 'tool/result') {
      const text = visibleMessageText(event.data.message)
      if (text === '') continue
      if (current === null) current = { startSeq: seq, endSeq: seq, parts: [text], sawUser: false, sawAction: true }
      else { current.endSeq = seq; current.parts.push(text); current.sawAction = true }
    }
  }
  flush()
  return chunks
}

function fitText(ctx: Context, text: string, budget: number): string {
  let tokens: number
  while (text !== '' && (tokens = textTokens(ctx, text)) > budget) {
    const cut = Math.min(text.length - 1, Math.floor(text.length * budget / tokens))
    const nl = text.lastIndexOf('\n', cut)
    text = text.slice(0, nl > 0 ? nl : cut)
  }
  return text
}

function recallMessage(ids: readonly number[], body: string): UserMessage {
  return createUserMessage({
    content: [{ type: 'text', text: `<retrieved-history>\n${RECALL_PREAMBLE}\n\n${body}\n</retrieved-history>` }],
    source: { kind: 'rag-recall', ids },
  })
}

async function archiveAndResetIfNeeded(
  ctx: Context,
  session: Session,
  route: { provider: string; model: string; maxTokens?: number },
  config: ResolvedConfig,
  signal: AbortSignal,
): Promise<void> {
  const nodes = [...session.surface.nodes]
  const body = session.eventAt(nodes[0]!)?.type === 'system/message' ? nodes.slice(1) : nodes
  if (body.length === 0) return
  const threshold = await resolveResetThreshold(ctx, route, config.rag.resetAtTokens, 'rag', 'RAG', signal)
  if (requestTokens(ctx, session) < threshold) return
  const state = ctx.sessionProjections.stateOf(session, 'ragMemory')!
  const chunks = extractEpisodes(session, body, state.chunks.length)
  // Validate pairing via pruneWindowSpan first so failed switches do not mutate the archive.
  pruneWindowSpan(ctx, session, body, 'rag', 'RAG', RAG_RESET_NOTICE)
  appendPluginRecord(session, ARCHIVE_RECORD, { version: 1, chunks })
}

/** Archive raw steps at window boundaries; append unseen BM25 hits at each step tail so prefix cache stays intact. */
export function registerRag(ctx: Context, config: ResolvedConfig): void {
  ctx.sessionProjections.register({
    key: 'ragMemory',
    stateSchema: ragStateSchema,
    stateVersion: 1,
    init: (): RagState => ({ chunks: [], recalledIds: [] }),
    apply: foldRag,
  })

  ctx.on('agent/pre-step', async ({ agent, signal }, next) => {
    const { session } = agent
    const route = session.requestHeader()?.config
    if (route !== undefined) {
      await archiveAndResetIfNeeded(ctx, session, route, config, signal)
    }
    const decision = await next()
    if (decision.kind === 'reject') return decision
    const state = ctx.sessionProjections.stateOf(session, 'ragMemory')!
    if (state.chunks.length === 0) return decision
    const query = [trailingSurfaceQuery(session), ...decision.messages.map(visibleMessageText)]
      .filter(Boolean).join('\n')
    if (query === '') return decision
    const hits = searchBm25(state.chunks, query, config.rag.topK, new Set(state.recalledIds))
    if (hits.length === 0) return decision
    // Select by relevance within budget, then present in chronological order.
    const selected: { id: number; startSeq: number; formatted: string }[] = []
    let used = textTokens(ctx, `<retrieved-history>\n${RECALL_PREAMBLE}\n\n\n</retrieved-history>`)
    for (const hit of hits) {
      const header = hit.startSeq === hit.endSeq ? `[#${hit.startSeq}]` : `[#${hit.startSeq}–#${hit.endSeq}]`
      const remaining = config.rag.maxRecallTokens - used
      if (remaining <= 0) break
      const entry = fitText(ctx, `${header}\n${hit.text}`, remaining)
      if (entry === '' || entry === header) continue
      const cost = textTokens(ctx, entry)
      if (selected.length > 0 && used + cost > config.rag.maxRecallTokens) continue
      selected.push({ id: hit.id, startSeq: hit.startSeq, formatted: entry })
      used += cost
    }
    if (selected.length === 0) return decision
    selected.sort((a, b) => a.startSeq - b.startSeq)
    const ids = selected.map(item => item.id)
    appendPluginRecord(session, RECALL_RECORD, { version: 1, ids })
    return {
      ...decision,
      messages: [...decision.messages, recallMessage(ids, selected.map(item => item.formatted).join('\n\n'))],
    }
  }, { prepend: true })

  // Recheck if the routed model changed to a smaller context window before input is committed.
  ctx.on('agent/request', async ({ agent, signal }, next) => {
    const route = await next()
    const header = agent.session.requestHeader()?.config
    if (header?.provider === route.provider && header.model === route.model && header.maxTokens === route.maxTokens) return route
    await archiveAndResetIfNeeded(ctx, agent.session, route, config, signal)
    return route
  }, { prepend: true })
}
