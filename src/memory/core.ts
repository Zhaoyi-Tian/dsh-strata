/**
 * Shared memory core. Context = system head + one `<memory>` view + recent raw items + this step's input.
 * Items older than memory.recentTokens leave the surface; the method writes them into its state and
 * renders the view from that state on every request.
 */
import { z } from 'zod'
import type { Context } from '@deepseek-ai/cordis'
import { createSystemMessage, createUserMessage, HarnessError, type LlmCallConfig, type Message, type UserMessage } from '@deepseek-ai/dsh-llm'
import { toolPairingBalancedAfter, toolPairingBalancedBefore } from '@deepseek-ai/dsh-compaction'
import { appendPluginRecord, pluginRecordOf, type Session, type SessionEvent, type SessionSeq } from '@deepseek-ai/dsh-session'
import type { ToolDefinition } from '@deepseek-ai/dsh-tools'
import type {} from '@deepseek-ai/dsh-agent'
import type {} from '@deepseek-ai/dsh-session-projection'
import type { ResolvedConfig } from '../config.js'
import { textTokens } from '../tokens.js'
import { callMemoryLlm, type MemoryLlmOptions } from './llm.js'

/** One conversation item that left the recent window. */
export interface EvictedItem {
  seq: SessionSeq
  role: 'user' | 'assistant' | 'tool'
  /** Model-visible text without reasoning; an assistant tool call reads `name(arguments)`. */
  text: string
  /** Source kind of a user message: 'user', or 'runtime-context' for the host-injected observation. */
  source?: string
  /** Tool name of a tool result. */
  tool?: string
}

/** Services for one request. Only write may call the model. */
export interface MemoryIO {
  readonly ctx: Context
  readonly session: Session
  readonly config: ResolvedConfig
  readonly signal: AbortSignal
  /** Heuristic token count of a text. */
  tokens(text: string): number
  /** Estimated tokens of the current surface. */
  contextTokens(): number
  /** One audited call on the agent's route; maxTokens defaults to memory.maxOutputTokens, then the route's. */
  llm(options: Omit<MemoryLlmOptions, 'signal'>): Promise<string>
}

/** Session state access for method tools; set persists a new state, which the view shows from the next eviction. */
export interface MemoryStore<S> {
  get(session: Session): S
  set(session: Session, state: S): void
}

/** One memory method. State must be plain JSON; treat it as immutable and return a new value to change it. */
export interface MemoryMethod<S> {
  name: string
  init(): S
  /** Receives items evicted from the recent window, oldest first, and the query the following render gets. */
  write?(io: MemoryIO, state: S, evicted: readonly EvictedItem[], query: string): Promise<S>
  /**
   * View text for the current query (new items since the model last spoke); cut to memory.viewTokens from the end.
   * Called on the first step and on each eviction only; the view stays byte-identical in between.
   */
  render(io: MemoryIO, state: S, query: string): string
  /**
   * Small text that must be fresh on every request, e.g. current goals; cut to memory.liveTokens from the end.
   * It enters at the tail with this step's input and its previous copy leaves the surface, so only one remains.
   */
  live?(io: MemoryIO, state: S, query: string): string
  /** Model-facing tools; registered once with the plugin. */
  tools?(store: MemoryStore<S>): ToolDefinition[]
  /** What the memory-dump record stores; the whole state by default. */
  dump?(state: S): unknown
}

const STATE = 'plugin:dsh-strata/memory-state'
const DUMP = 'plugin:dsh-strata/memory-dump'

declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    'plugin:dsh-strata/memory-state': { mode: string; state: unknown }
    'plugin:dsh-strata/memory-dump': {
      mode: string; turn: number; step: number
      /** Estimated tokens of the whole surface, and of the recent items after the view. */
      contextTokens: number; recentTokens: number
      evicted: SessionSeq[]; view: string; live: string; state: unknown
    }
  }
}
declare module '@deepseek-ai/dsh-session-projection/types' {
  interface SessionProjectionStateMap { dshStrataMemory: unknown }
}
declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    /** @persistenceAttribution */
    'memory-view': { kind: 'memory-view'; mode: string }
    /** @persistenceAttribution */
    'memory-live': { kind: 'memory-live'; mode: string }
  }
}

/** Thrown by a mode's register function until phase 2 fills it in. */
export const notImplemented = (mode: string) =>
  new HarnessError(`mode ${mode} not implemented yet`, 'DSH_STRATA_MODE_NOT_IMPLEMENTED')

export const frameView = (text: string) => ['<memory>', text, '</memory>'].filter(Boolean).join('\n')
export const frameLive = (text: string) => `<memory-live>\n${text}\n</memory-live>`

/** Cut text from the end, preferring line boundaries, until it fits the token budget. */
export function fitTokens(ctx: Context, text: string, budget: number): string {
  let tokens: number
  while (text !== '' && (tokens = textTokens(ctx, text)) > budget) {
    const target = Math.min(text.length - 1, Math.floor(text.length * budget / tokens))
    const newline = text.lastIndexOf('\n', target)
    text = text.slice(0, newline > 0 ? newline : target)
  }
  return text
}

/** Text blocks and `name(arguments)` tool calls; reasoning is left out. */
export function messageText(message: Message): string {
  return message.content.flatMap(block => block.type === 'text' ? [block.text]
    : block.type === 'tool-call' ? [`${block.name}(${block.arguments})`] : []).join('\n')
}

const isView = (event: SessionEvent | undefined) =>
  event?.type === 'user/message' && event.data.source.kind === 'memory-view'
const isLive = (event: SessionEvent | undefined) =>
  event?.type === 'user/message' && event.data.source.kind === 'memory-live'

function viewMessage(mode: string, text: string): UserMessage {
  return createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'memory-view', mode } })
}
function liveMessage(mode: string, text: string): UserMessage {
  return createUserMessage({ content: [{ type: 'text', text }], source: { kind: 'memory-live', mode } })
}

/** Register the recent window, state projection, view, dumps and tools of one method. */
export function registerMemoryMode<S>(ctx: Context, config: ResolvedConfig, method: MemoryMethod<S>): void {
  ctx.sessionProjections.register({
    key: 'dshStrataMemory',
    stateSchema: z.json(),
    stateVersion: 1,
    init: () => method.init() as z.infer<ReturnType<typeof z.json>>,
    apply(state, event) {
      const record = pluginRecordOf(event)
      if (record?.type !== STATE) return state
      const data = record.data as { mode?: unknown; state?: unknown } | null
      return data?.mode === method.name && data.state !== undefined ? data.state as typeof state : state
    },
  })
  const store: MemoryStore<S> = {
    get: session => ctx.sessionProjections.stateOf(session, 'dshStrataMemory') as S,
    set: (session, state) => { appendPluginRecord(session, STATE, { mode: method.name, state }) },
  }
  const io = (session: Session, signal: AbortSignal, route?: LlmCallConfig): MemoryIO => ({
    ctx, session, config, signal,
    tokens: text => textTokens(ctx, text),
    contextTokens: () => ctx.tokenMeter.measure(session).totalTokens,
    llm(options) {
      if (route === undefined) throw new HarnessError('memory: model calls are only available in write', 'MEMORY_NO_ROUTE')
      return callMemoryLlm(ctx, session, route, { maxTokens: config.memory.maxOutputTokens ?? undefined, ...options, signal })
    },
  })
  const view = (io: MemoryIO, query: string) =>
    frameView(fitTokens(ctx, method.render(io, store.get(io.session), query), config.memory.viewTokens))
  // Pre-step sees this step's input; the request hook after it applies the update.
  const pending = new WeakMap<Session, { query: string; view?: string; live: string }>()

  ctx.on('agent/pre-step', async ({ agent, turn, step, signal }, next) => {
    const decision = await next()
    if (decision.kind === 'reject') return decision
    const { session } = agent
    const query = currentQuery(session, decision.messages)
    const messages = [...decision.messages]
    let live = ''
    if (method.live !== undefined) {
      // The previous live copy becomes an empty system node, which derives no message.
      for (const seq of session.surface.nodes.filter(seq => isLive(session.eventAt(seq)))) {
        session.append('system/message', { turn, step, message: createSystemMessage('') }, pruneSpan(ctx, session, [seq]))
      }
      const text = fitTokens(ctx, method.live(io(session, signal), store.get(session), query), config.memory.liveTokens)
      if (text !== '') messages.push(liveMessage(method.name, live = frameLive(text)))
    }
    let first: string | undefined
    // The first view enters with this step's input, right after the system head.
    if (!session.surface.nodes.some(seq => isView(session.eventAt(seq)))) {
      messages.unshift(viewMessage(method.name, first = view(io(session, signal), query)))
    }
    pending.set(session, { query, live, ...first === undefined ? {} : { view: first } })
    return { ...decision, messages }
  }, { prepend: true })

  ctx.on('agent/request', async ({ agent, turn, step, signal }, next) => {
    const route = await next()
    const { session } = agent
    const memory = io(session, signal, route)
    const nodes = [...session.surface.nodes]
    const viewAt = nodes.findIndex(seq => isView(session.eventAt(seq)))
    const evicted = viewAt === -1 ? []
      : evictionSpan(ctx, session, nodes.slice(viewAt + 1), config.memory.recentTokens, config.memory.evictToTokens)
    const { query, view: firstView, live } = pending.get(session) ?? { query: currentQuery(session, []), live: '' }
    if (evicted.length > 0 && method.write !== undefined) {
      const generation = session.surface.contentGeneration
      const state = await method.write(memory, store.get(session), evictedItems(session, evicted), query)
      signal.throwIfAborted()
      if (session.surface.contentGeneration !== generation || session.surface.nodes.length !== nodes.length) {
        throw new HarnessError('memory: history changed during the write; preserving it', 'MEMORY_HISTORY_CHANGED')
      }
      if (state !== store.get(session)) store.set(session, state)
    }
    let text = firstView ?? ''
    if (evicted.length > 0) {
      // The view is re-rendered only with an eviction, so the prefix stays cacheable in between.
      text = view(memory, query)
      session.append('user/message', viewMessage(method.name, text),
        pruneSpan(ctx, session, nodes.slice(viewAt, viewAt + 1 + evicted.length)))
    } else if (viewAt !== -1) {
      const old = session.eventAt(nodes[viewAt]!)
      text = old?.type === 'user/message' ? messageText(old.data) : ''
    }
    const measurement = ctx.tokenMeter.measure(session)
    const after = session.surface.nodes.findIndex(seq => isView(session.eventAt(seq)))
    const recent = new Set(session.surface.nodes.slice(after + 1)
      .filter(seq => session.eventAt(seq)?.type !== 'system/message'))
    const state = store.get(session)
    appendPluginRecord(session, DUMP, {
      mode: method.name, turn, step,
      contextTokens: measurement.totalTokens,
      recentTokens: measurement.nodes.filter(node => recent.has(node.seq)).reduce((sum, node) => sum + node.tokens, 0),
      evicted, view: text, live, state: method.dump?.(state) ?? state,
    })
    return route
  }, { prepend: true })

  for (const tool of method.tools?.(store) ?? []) ctx.tools.register(tool)
}

/**
 * Once `body` exceeds `budget`, the oldest prefix to evict so the rest fits `target` (hysteresis):
 * never the newest assistant message or anything after it, and only at a cut no unanswered tool call
 * crosses. Best effort when nothing fits.
 */
export function evictionSpan(ctx: Context, session: Session, body: readonly SessionSeq[], budget: number,
  target = budget): SessionSeq[] {
  const tokens = new Map(ctx.tokenMeter.measure(session).nodes.map(node => [node.seq, node.tokens]))
  let total = body.reduce((sum, seq) => sum + (tokens.get(seq) ?? 0), 0)
  const newest = body.findLastIndex(seq => session.eventAt(seq)?.type === 'assistant/message')
  if (total <= budget || newest <= 0 || !toolPairingBalancedBefore(session, body[0]!)) return []
  let cut = -1
  for (let i = 0; i < newest; i += 1) {
    total -= tokens.get(body[i]!) ?? 0
    if (!toolPairingBalancedAfter(session, body[i]!)) continue
    cut = i
    if (total <= target) break
  }
  return body.slice(0, cut + 1)
}

/** Price a contiguous surface span with a prune record, as in reset.ts; append the replacement right after. */
function pruneSpan(ctx: Context, session: Session, span: readonly SessionSeq[]) {
  const shadowed = new Set(span)
  const prune = session.append('compaction/prune', {
    shadowedRange: { start: span[0]!, end: span.at(-1)! },
    shadowedSeqs: [...span],
    shadowedTokenCount: ctx.tokenMeter.measure(session).nodes
      .filter(node => shadowed.has(node.seq)).reduce((sum, node) => sum + node.heuristicTokens, 0),
  })
  return {
    surfaceOp: { op: 'replace' as const, startSeq: span[0]!, endSeq: span.at(-1)! },
    sourceEventSeqs: [prune.seq, ...span],
  }
}

function evictedItems(session: Session, seqs: readonly SessionSeq[]): EvictedItem[] {
  const tools = new Map<string, string>()
  return seqs.flatMap((seq): EvictedItem[] => {
    const event = session.eventAt(seq)
    const message = event === undefined || isLive(event) ? null : session.deriveEventMessage(event)
    if (message === null) return []
    const text = messageText(message)
    if (message.role === 'assistant') {
      for (const block of message.content) if (block.type === 'tool-call') tools.set(block.id, block.name)
      return [{ seq, role: 'assistant', text }]
    }
    if (message.role === 'user') return [{ seq, role: 'user', text, source: message.source.kind }]
    if (message.role === 'tool') {
      const tool = tools.get(message.toolCallId)
      return [{ seq, role: 'tool', text, ...tool === undefined ? {} : { tool } }]
    }
    return []
  })
}

// The loop's snapshot source; its type lives in dsh-agent-loop, which this plugin does not import.
const OBSERVATION: string = 'runtime-context'

/** New items since the model last spoke, with the latest observation snapshot even when unchanged. */
function currentQuery(session: Session, incoming: readonly Message[]): string {
  const nodes = session.surface.nodes
  const events = nodes.map(seq => session.eventAt(seq))
  const last = events.findLastIndex(event => event?.type === 'assistant/message')
  const recent = events.slice(last + 1)
  const observation = (event: SessionEvent | undefined) =>
    event?.type === 'user/message' && event.data.source.kind === OBSERVATION
  if (!incoming.some(message => message.role === 'user' && message.source.kind === OBSERVATION)
    && !recent.some(observation)) {
    const snapshot = events.findLast(observation)
    if (snapshot !== undefined) recent.unshift(snapshot)
  }
  const messages = recent.flatMap(event => {
    if (event === undefined || event.type === 'system/message' || isView(event) || isLive(event)) return []
    const message = session.deriveEventMessage(event)
    return message === null ? [] : [message]
  })
  return [...messages, ...incoming].map(messageText).filter(Boolean).join('\n')
}
