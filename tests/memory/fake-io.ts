/** Direct write/render tests for mem0, zep and amem: a scripted MemoryIO and strata-like evicted items. */
import type { SessionSeq } from '@deepseek-ai/dsh-session'
import type { EvictedItem, MemoryIO } from '../../src/memory/core.ts'

export interface Call { system?: string; prompt: string; tag: string }

/** A MemoryIO whose llm answers from `reply`; an Error is thrown as a failed call. */
export function fakeIo(reply: (call: Call, index: number) => string | Error) {
  const calls: Call[] = []
  const io = {
    session: { surface: { nodes: [] } },
    signal: new AbortController().signal,
    async llm(options: Call) {
      calls.push(options)
      const answer = reply(options, calls.length - 1)
      if (answer instanceof Error) throw answer
      return answer
    },
  } as unknown as MemoryIO
  return { io, calls }
}

/** One strata_step call (seq) and its result (seq + 1), optionally preceded by an observation (seq - 1). */
export function step(seq: number, action: string, result: string, observation?: string): EvictedItem[] {
  return [
    ...observation === undefined ? [] : [{ seq: (seq - 1) as SessionSeq, role: 'user' as const, text: observation, source: 'runtime-context' }],
    { seq: seq as SessionSeq, role: 'assistant', text: `strata_step(${JSON.stringify({ action })})` },
    { seq: (seq + 1) as SessionSeq, role: 'tool', text: result, tool: 'strata_step' },
  ]
}

export const json = (value: unknown) => `\`\`\`json\n${JSON.stringify(value)}\n\`\`\``
