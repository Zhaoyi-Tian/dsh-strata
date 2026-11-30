/** One audited model call for memory writes, plus tolerant JSON extraction. */
import { randomUUID } from 'node:crypto'
import type { Context } from '@deepseek-ai/cordis'
import { BlockAssembler, createSystemMessage, HarnessError, type GenerateOptions, type LlmCallConfig, type StreamChunk } from '@deepseek-ai/dsh-llm'
import { appendPluginRecord, type Session } from '@deepseek-ai/dsh-session'

/** GenerateOptions closes purpose to host values; adapters only pass it through as metadata. */
export const MEMORY_PURPOSE = 'memory-write' as unknown as NonNullable<GenerateOptions['purpose']>

// Ignorable audit records, like the summary request and response.
declare module '@deepseek-ai/dsh-session/types' {
  interface PluginRecordMap {
    'plugin:dsh-strata/memory-request': { callId: string; tag: string; request: Omit<GenerateOptions, 'signal'> }
    'plugin:dsh-strata/memory-response': { callId: string; tag: string; stream: StreamChunk[] }
  }
}

export interface MemoryLlmOptions {
  system?: string
  prompt: string
  /** Output budget including reasoning; defaults to the route's. */
  maxTokens?: number
  signal: AbortSignal
  /** Short label of the write step, e.g. 'extract' or 'reflect'; kept in the audit records. */
  tag: string
}

/** Stream one text-only request on the agent's route and return its text; failures throw. */
export async function callMemoryLlm(ctx: Context, session: Session, route: LlmCallConfig,
  { system, prompt, maxTokens = route.maxTokens, signal, tag }: MemoryLlmOptions): Promise<string> {
  signal.throwIfAborted()
  const { maxTokens: _maxTokens, stop: _stop, ...controls } = route
  const request: Omit<GenerateOptions, 'signal'> = {
    ...controls,
    ...maxTokens === undefined ? {} : { maxTokens },
    messages: [
      ...system === undefined ? [] : [createSystemMessage(system)],
      { role: 'user', content: [{ type: 'text', text: prompt }] },
    ],
    sessionId: session.id,
    purpose: MEMORY_PURPOSE,
  }
  const callId = randomUUID()
  appendPluginRecord(session, 'plugin:dsh-strata/memory-request', { callId, tag, request })
  const assembler = new BlockAssembler()
  const stream: StreamChunk[] = []
  try {
    for await (const chunk of ctx.llm.stream({ ...request, signal })) {
      stream.push(chunk)
      assembler.push(chunk)
    }
  } finally {
    appendPluginRecord(session, 'plugin:dsh-strata/memory-response', { callId, tag, stream })
  }
  signal.throwIfAborted()
  const finish = stream.findLast(chunk => chunk.type === 'finish')?.reason
  if (finish?.kind === 'error' || finish?.kind === 'aborted') {
    throw new HarnessError(`memory ${tag}: ${finish.failure.message}`, finish.failure.code)
  }
  if (finish?.kind !== 'stop') {
    throw new HarnessError(`memory ${tag}: incomplete response (${finish?.kind ?? 'missing finish'})`, 'MEMORY_INCOMPLETE')
  }
  return assembler.blocks().flatMap(block => block.type === 'text' ? [block.text] : []).join('\n')
}

/** Parse the first JSON value in model text: a fenced block, the whole text, or the outermost {…}/[…]; undefined if none. */
export function parseJsonBlock(text: string): unknown {
  const candidates = [...text.matchAll(/```(?:json)?\s*\n?([\s\S]*?)```/g)].map(match => match[1]!)
  candidates.push(text)
  for (const candidate of candidates) {
    const trimmed = candidate.trim()
    for (const [open, close] of [['{', '}'], ['[', ']']] as const) {
      const start = trimmed.indexOf(open)
      const end = trimmed.lastIndexOf(close)
      if (start === -1 || end < start) continue
      for (const slice of [trimmed, trimmed.slice(start, end + 1)]) {
        try { return JSON.parse(slice) } catch { /* try the next candidate */ }
      }
    }
  }
  return undefined
}
