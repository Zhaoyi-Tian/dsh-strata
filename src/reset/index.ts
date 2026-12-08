/** Cache-friendly context reset: append until the threshold, then replace history while keeping a plain-text last step. */
import type { Context } from '@deepseek-ai/cordis'
import { toolPairingBalancedAfter, toolPairingBalancedBefore } from '@deepseek-ai/dsh-compaction'
import { createUserMessage, HarnessError, type Message, type UserMessage } from '@deepseek-ai/dsh-llm'
import type { Session, SessionSeq } from '@deepseek-ai/dsh-session'
import type {} from '@deepseek-ai/dsh-agent'
import type { ResolvedConfig } from '../config.js'
import { requestTokens } from '../tokens.js'

declare module '@deepseek-ai/dsh-llm' {
  interface MessageSourceMap {
    /** @persistenceAttribution */
    'context-reset': { kind: 'context-reset' }
  }
}

export const RESET_NOTICE = `<context-reset>
Earlier conversation history was cleared at the context limit. Continue the ongoing task from the live inputs below by invoking native tools directly (never write tool calls or task actions as plain text, and do not stop early with a text reply while the task is still in progress).
</context-reset>`

export function formatPlainMessage(message: Message, prefixAssistantText = true): string {
  return message.content.flatMap(block => {
    if (block.type === 'text') {
      const trimmed = block.text.trim()
      if (trimmed === '') return []
      return [message.role === 'assistant' && prefixAssistantText ? `[assistant] ${trimmed}` : trimmed]
    }
    if (block.type === 'tool-call') {
      return [`[tool-call ${block.name}] ${block.arguments}`]
    }
    return []
  }).join('\n').trim()
}

/**
 * Extract the latest completed assistant/tool exchange as compact plain text (stripping reasoning blocks
 * and synthetic context headers) so boundary tool results survive a window reset without carrying multi-kB thinking traces.
 */
export function extractLastStepText(session: Session, body: readonly SessionSeq[]): string {
  let idx = body.length - 1
  const tailSeqs: SessionSeq[] = []
  while (idx >= 0) {
    const ev = session.eventAt(body[idx]!)
    if (ev?.type === 'assistant/message' || ev?.type === 'tool/result') {
      tailSeqs.push(body[idx]!)
      idx--
      continue
    }
    if (ev?.type === 'tool/call') {
      idx--
      continue
    }
    break
  }
  if (tailSeqs.length === 0) return ''
  const lines: string[] = []
  for (const seq of tailSeqs.reverse()) {
    const ev = session.eventAt(seq)
    if (ev?.type === 'assistant/message' || ev?.type === 'tool/result') {
      const text = formatPlainMessage(ev.data.message)
      if (text !== '') lines.push(text)
    }
  }
  return lines.join('\n')
}

export function resetNoticeMessage(notice: string = RESET_NOTICE, lastStep: string = ''): UserMessage {
  const text = lastStep === '' ? notice : `${notice}\n\n<last-step>\n${lastStep}\n</last-step>`
  return createUserMessage({
    content: [{ type: 'text', text }],
    source: { kind: 'context-reset' },
  })
}

/** Resolve the token ceiling against the routed model's window and output reserve. */
export async function resolveResetThreshold(ctx: Context, route: { provider: string; model: string; maxTokens?: number },
  configuredLimit: number | null, label: string, codePrefix: string, signal: AbortSignal): Promise<number> {
  const info = await ctx.llm.resolveModelInfo(route.provider, route.model, signal)
  signal.throwIfAborted()
  const reserve = route.maxTokens ?? info.defaultMaxTokens ?? 0
  const threshold = Math.min(configuredLimit ?? Infinity, (info.context?.contextWindow ?? Infinity) - reserve)
  if (!Number.isFinite(threshold) || threshold <= 0) {
    throw new HarnessError(`${label}: no usable context threshold; configure ${label}.resetAtTokens or the model capacity`, `${codePrefix}_BUDGET_INVALID`)
  }
  return threshold
}

/** Replace `span` with a reset marker plus plain-text `<last-step>`, preserving the system head. */
export function pruneWindowSpan(
  ctx: Context,
  session: Session,
  span: readonly SessionSeq[],
  label: string,
  codePrefix: string,
  notice: string = RESET_NOTICE,
): void {
  const start = span[0]
  const end = span.at(-1)
  if (start === undefined || end === undefined) return
  if (!toolPairingBalancedBefore(session, start) || !toolPairingBalancedAfter(session, end)) {
    throw new HarnessError(`${label}: cannot replace history with unanswered tool calls`, `${codePrefix}_PAIRING`)
  }
  const lastStep = extractLastStepText(session, span)
  const spanSet = new Set(span)
  const shadowedTokenCount = ctx.tokenMeter.measure(session).nodes
    .filter(node => spanSet.has(node.seq)).reduce((sum, node) => sum + node.heuristicTokens, 0)
  const prune = session.append('compaction/prune', {
    shadowedRange: { start, end },
    shadowedSeqs: [...span],
    shadowedTokenCount,
  })
  session.append('user/message', resetNoticeMessage(notice, lastStep), {
    surfaceOp: { op: 'replace', startSeq: start, endSeq: end },
    sourceEventSeqs: [prune.seq, ...span],
  })
}

/** Clear conversation history at the configured threshold while preserving the latest exchange's plain-text outcome. */
export function registerReset(ctx: Context, config: ResolvedConfig): void {
  ctx.on('agent/request', async ({ agent, signal }, next) => {
    const route = await next()
    const { session } = agent
    const nodes = [...session.surface.nodes]
    const body = session.eventAt(nodes[0]!)?.type === 'system/message' ? nodes.slice(1) : nodes
    if (body.length === 0) return route
    const threshold = await resolveResetThreshold(ctx, route, config.reset.resetAtTokens, 'reset', 'RESET', signal)
    if (requestTokens(ctx, session) >= threshold) {
      pruneWindowSpan(ctx, session, body, 'reset', 'RESET')
    }
    return route
  }, { prepend: true })
}
