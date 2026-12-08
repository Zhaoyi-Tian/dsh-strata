/** Unified retry policy across model stream failures, compaction protocol violations, and premature plain-text stops. */
import type { Context } from '@deepseek-ai/cordis'
import { createUserMessage, type LlmFailure } from '@deepseek-ai/dsh-llm'
import { appendPluginRecord, type Session } from '@deepseek-ai/dsh-session'
import type { Agent } from '@deepseek-ai/dsh-agent'

export const RETRY_RECORD = 'plugin:dsh-strata/retry'

export interface RetryConfig {
  readonly maxAttempts: number
  readonly initialDelayMs: number
  readonly maxDelayMs: number
}

export interface RetryRecordData {
  readonly version: 1
  readonly scope: 'request' | 'compaction' | 'turn-continue'
  readonly attempt: number
  readonly maxAttempts: number
  readonly code: string
  readonly message: string
  readonly delayMs: number
}

export interface TurnContinueGuard {
  /** Return true once the host task has reached its legitimate completion state. */
  readonly isDone: (agent: Agent) => boolean
  /** Steering prompt injected when the model stops with plain text before completion. */
  readonly prompt: string
}

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    /** @persistenceAttribution */
    'retry-notice': { kind: 'retry-notice' }
  }
}

declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    'plugin:dsh-strata/retry': RetryRecordData
  }
}

/** Generation glitches resample immediately; transport/rate-limit/5xx errors use exponential backoff. */
const IMMEDIATE_RETRY_CODES: ReadonlySet<string> = new Set([
  'MALFORMED_RESPONSE',
  'EMPTY_RESPONSE',
])
const BACKOFF_RETRY_CODES: ReadonlySet<string> = new Set([
  'STREAM_CLOSED',
  'TIMEOUT',
  'TRANSPORT',
  'RATE_LIMIT',
  'SERVER',
])

export function classifyRetryableFailure(failure: Pick<LlmFailure, 'code'>): 'immediate' | 'backoff' | null {
  if (IMMEDIATE_RETRY_CODES.has(failure.code)) return 'immediate'
  if (BACKOFF_RETRY_CODES.has(failure.code) || /^HTTP_5\d\d$/.test(failure.code)) return 'backoff'
  return null
}

export function computeRetryDelayMs(
  kind: 'immediate' | 'backoff',
  attempt: number,
  config: RetryConfig,
  providerRetryAfterMs?: number,
): number {
  if (kind === 'immediate') return 0
  if (providerRetryAfterMs !== undefined && Number.isFinite(providerRetryAfterMs) && providerRetryAfterMs > 0) {
    return Math.min(Math.trunc(providerRetryAfterMs), config.maxDelayMs)
  }
  const exp = Math.min(attempt - 1, 30)
  return Math.min(config.initialDelayMs * 2 ** exp, config.maxDelayMs)
}

export function waitRetryDelay(delayMs: number, signal: AbortSignal): Promise<void> {
  signal.throwIfAborted()
  if (delayMs <= 0) return Promise.resolve()
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer)
      reject(signal.reason instanceof Error ? signal.reason : new Error('Retry delay aborted'))
    }
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort)
      resolve()
    }, delayMs)
    signal.addEventListener('abort', onAbort, { once: true })
  })
}

export function recordRetry(
  session: Session,
  entry: Omit<RetryRecordData, 'version'>,
): void {
  appendPluginRecord(session, RETRY_RECORD, { version: 1, ...entry })
}

/** Recover transient provider errors and malformed tool-JSON streams across all context modes. */
export function registerRequestRetry(ctx: Context, retry: RetryConfig): void {
  if (retry.maxAttempts <= 0) return
  const attempts = new WeakMap<Session, { turn: number; step: number; count: number }>()
  ctx.on('agent/request-error', async ({ agent, turn, step, failure, signal }, next) => {
    const kind = classifyRetryableFailure(failure)
    if (kind === null || signal.aborted) return next()
    let state = attempts.get(agent.session)
    if (state === undefined || state.turn !== turn || state.step !== step) {
      state = { turn, step, count: 0 }
      attempts.set(agent.session, state)
    }
    if (state.count >= retry.maxAttempts) return next()
    const attempt = ++state.count
    const delayMs = computeRetryDelayMs(kind, attempt, retry, failure.providerRetryAfterMs)
    recordRetry(agent.session, {
      scope: 'request',
      attempt,
      maxAttempts: retry.maxAttempts,
      code: failure.code,
      message: failure.message,
      delayMs,
    })
    await waitRetryDelay(delayMs, signal)
    return { kind: 'retry' }
  })
}

function latestToolCallSeq(session: Session): number {
  const events = session.snapshotEvents()
  for (let idx = events.length - 1; idx >= 0; idx--) {
    if (events[idx]!.type === 'tool/call') return events[idx]!.seq
  }
  return -1
}

function canSteerPrematureStop(session: Session): boolean {
  const events = session.snapshotEvents()
  for (let idx = events.length - 1; idx >= 0; idx--) {
    const ev = events[idx]!
    if (ev.type === 'assistant/message') {
      for (let sIdx = ev.data.stream.length - 1; sIdx >= 0; sIdx--) {
        const item = ev.data.stream[sIdx]!
        if (item.type === 'chunk' && item.chunk.type === 'finish') {
          if (item.chunk.reason.kind === 'max-tokens') return false
          break
        }
      }
      return ev.data.message.content.every(block => block.type !== 'tool-call')
    }
    if (ev.type === 'turn/start') break
  }
  return false
}

/**
 * Keep an active tool-driven turn open when the model replies with plain text instead of calling a tool.
 * Resets the retry counter as soon as any tool call lands; stops nudging once `retry.maxAttempts` is exhausted.
 */
export function registerTurnContinueGuard(ctx: Context, retry: RetryConfig, guard: TurnContinueGuard): void {
  if (retry.maxAttempts <= 0) return
  const states = new WeakMap<Session, { count: number; lastToolSeq: number }>()
  ctx.on('agent/turn-stopping', ({ agent, signal }) => {
    if (signal.aborted || guard.isDone(agent)) return
    if (!canSteerPrematureStop(agent.session)) return
    const currentToolSeq = latestToolCallSeq(agent.session)
    let state = states.get(agent.session)
    if (state === undefined || currentToolSeq > state.lastToolSeq) {
      state = { count: 0, lastToolSeq: currentToolSeq }
      states.set(agent.session, state)
    }
    if (state.count >= retry.maxAttempts) return
    const attempt = ++state.count
    recordRetry(agent.session, {
      scope: 'turn-continue',
      attempt,
      maxAttempts: retry.maxAttempts,
      code: 'MISSING_TOOL_CALL',
      message: 'Assistant stopped with plain text instead of calling a tool before task completion',
      delayMs: 0,
    })
    agent.steer(createUserMessage({
      content: [{ type: 'text', text: guard.prompt }],
      source: { kind: 'retry-notice' },
    }))
  })
}
