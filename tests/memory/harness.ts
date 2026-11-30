/** Shared helpers for memory-mode specs: a strata-like loop, routed scripts and dump reading. */
import type { Context } from '@deepseek-ai/cordis'
import type { GenerateOptions, Message, StreamChunk } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { registerMemoryMode, type MemoryMethod } from '../../src/memory/core.ts'
import { MEMORY_PURPOSE } from '../../src/memory/llm.ts'
import { TEXT_OUTPUT } from '../../src/tools.ts'
import { harness, settings, textResponse, toolCallResponse } from '../window/harness.ts'

export { harness, send, settings, textResponse, toolCallResponse } from '../window/harness.ts'

export const FILLER = '远处的村子传来消息，'.repeat(12)

/** A strata-like loop: rules, one `work` tool, and an observation injected as runtime context that each step changes. */
export async function game(script: Parameters<typeof harness>[0], config: Parameters<typeof settings>[0] = {}) {
  const setup = await harness(script, config)
  let observation = 'observation 0'
  setup.ctx.systemPrompt.section({ name: 'rules', order: 0, interpolate: false, text: 'GAME RULES' })
  setup.ctx.systemPrompt.context({ name: 'obs', order: 0, required: true, interpolate: false, text: () => observation })
  setup.ctx.tools.register(defineTool({
    name: 'work', description: 'work', parameters: { i: { type: 'integer', required: true } },
    output: TEXT_OUTPUT,
    async execute({ i }) {
      observation = `observation ${i + 1}`
      return `RESULT-${i} ${i === 3 ? 'NEEDLE ' : ''}${FILLER}`
    },
  }))
  return setup
}

/** Load a test method on top of full mode, which registers nothing by default. */
export async function withMethod<S>(ctx: Context, method: MemoryMethod<S>, config: Parameters<typeof settings>[0] = {}) {
  await ctx.plugin({
    name: 'memory-test', inject: ['tokenMeter', 'llm', 'sessionProjections', 'tools', 'sessions'],
    apply: (ctx: Context) => registerMemoryMode(ctx, settings(config), method),
  })
}

/** Agent responses in order; memory-write calls are answered separately. */
export function routed(agent: StreamChunk[][], memory: (request: GenerateOptions) => StreamChunk[]) {
  return Array.from({ length: agent.length * 3 }, () => (request: GenerateOptions) =>
    request.purpose === MEMORY_PURPOSE ? memory(request) : agent.shift()!)
}

/** n `work` calls, then a final answer. */
export const steps = (n: number) => [...Array.from({ length: n }, (_, i) => toolCallResponse(`c${i}`, 'work', { i })), textResponse('done')]
export const text = (message: Message) => message.content.flatMap(block => block.type === 'text' ? [block.text] : []).join('\n')
export const views = (request: GenerateOptions) => request.messages.filter(message => text(message).startsWith('<memory>'))
export const dumps = (session: Session) => session.snapshotEvents().filter(event => event.type === 'plugin:dsh-strata/memory-dump')
  .map(event => event.data as { mode: string; recentTokens: number; contextTokens: number; evicted: number[]; view: string; live: string; state: unknown })
export const agentRequests = (requests: GenerateOptions[]) => requests.filter(request => request.purpose !== MEMORY_PURPOSE)

/** Every tool result follows its call, and every call is answered, within one request. */
export function balanced(request: GenerateOptions): boolean {
  const open = new Set<string>()
  for (const message of request.messages) {
    if (message.role === 'assistant') {
      for (const block of message.content) if (block.type === 'tool-call') open.add(block.id)
    } else if (message.role === 'tool') {
      if (!open.delete(message.toolCallId)) return false
    }
  }
  return open.size === 0
}
