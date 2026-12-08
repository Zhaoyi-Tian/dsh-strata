import { describe, expect, it } from 'vitest'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { Config, registerTurnContinueGuard, resolveConfig, RETRY_RECORD } from '../src/index.ts'
import { harness, requestText, send, textResponse, toolCallResponse, withUsage } from './window/harness.ts'

describe('unified retry & prompt safeguards', () => {
  it('validates retry defaults and rejects initialDelayMs > maxDelayMs', () => {
    expect(resolveConfig(Config({})).retry).toEqual({
      maxAttempts: 3,
      initialDelayMs: 500,
      maxDelayMs: 4000,
    })
    expect(() => resolveConfig(Config({ retry: { initialDelayMs: 5000, maxDelayMs: 1000 } }))).toThrow(/initialDelayMs <= maxDelayMs/)
  })

  it('recovers from MALFORMED_RESPONSE (unterminated tool JSON string) via agent/request-error without polluting surface', async () => {
    const { ctx, agent, adapter } = await harness([
      [{ type: 'finish', reason: { kind: 'error', failure: { code: 'MALFORMED_RESPONSE', message: 'DeepSeek Messages stream: tool input is invalid JSON' } } }],
      toolCallResponse('n1', 'notes_write_file', { path: 'memo.md', text: 'clean note' }),
      textResponse('note saved'),
    ], { mode: 'notes', retry: { maxAttempts: 2, initialDelayMs: 0, maxDelayMs: 0 } })
    try {
      await send(agent, 'save a checkpoint note')
      expect(adapter.requests).toHaveLength(3)
      // The second request (resample) does not carry any failed assistant message on the surface.
      expect(adapter.requests[1]!.messages).toEqual(adapter.requests[0]!.messages)
      const events = agent.session.snapshotEvents()
      expect(events.findLast(event => event.type === 'turn/end')?.data.reason.kind).toBe('completed')
      const retries = events.filter(event => event.type === RETRY_RECORD)
      expect(retries).toHaveLength(1)
      expect(retries[0]!.data).toMatchObject({
        scope: 'request',
        attempt: 1,
        maxAttempts: 2,
        code: 'MALFORMED_RESPONSE',
        delayMs: 0,
      })
    } finally { await ctx.fiber.dispose() }
  })

  it('does not retry non-retryable AUTH errors', async () => {
    const { ctx, agent, adapter } = await harness([
      [{ type: 'finish', reason: { kind: 'error', failure: { code: 'AUTH', message: 'invalid api key' } } }],
    ], { mode: 'full', retry: { maxAttempts: 3, initialDelayMs: 0, maxDelayMs: 0 } })
    try {
      await send(agent, 'hello')
      expect(adapter.requests).toHaveLength(1)
      const events = agent.session.snapshotEvents()
      expect(events.findLast(event => event.type === 'turn/end')?.data.reason.kind).toBe('error')
      expect(events.filter(event => event.type === RETRY_RECORD)).toHaveLength(0)
    } finally { await ctx.fiber.dispose() }
  })

  it('steers premature plain-text replies back to tool calls and resets the counter after each successful tool call', async () => {
    let stepsDone = 0
    const { ctx, agent, adapter } = await harness([
      textResponse('找 小褚'), // slip-up #1
      toolCallResponse('s1', 'strata_step', { action: '找 小褚' }), // recovers -> resets counter!
      textResponse('strata_step({"action":"不做"})'), // slip-up #2 on a later step
      textResponse('还是纯文字'), // slip-up #2b (2nd consecutive within maxAttempts=2)
      toolCallResponse('s2', 'strata_step', { action: '不做' }), // recovers & finishes game!
      textResponse('整局已结束'),
    ], { mode: 'full', retry: { maxAttempts: 2, initialDelayMs: 0, maxDelayMs: 0 } })
    try {
      ctx.tools.register(defineTool({
        name: 'strata_step', description: 'Step', parameters: { action: { type: 'string', required: true } },
        output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
        async execute() {
          stepsDone++
          return stepsDone >= 2 ? '整局结束。' : '第 2 天，今天怎么办？'
        },
      }))
      registerTurnContinueGuard(ctx, { maxAttempts: 2, initialDelayMs: 0, maxDelayMs: 0 }, {
        isDone: () => stepsDone >= 2,
        prompt: '请调用 strata_step 工具提交动作。',
      })
      await send(agent, '开始这一局')
      expect(stepsDone).toBe(2)
      expect(adapter.requests).toHaveLength(6)
      const retries = agent.session.snapshotEvents().filter(event => event.type === RETRY_RECORD)
      expect(retries).toHaveLength(3)
      expect(retries.map(r => r.data)).toMatchObject([
        { scope: 'turn-continue', attempt: 1, maxAttempts: 2, code: 'MISSING_TOOL_CALL' },
        { scope: 'turn-continue', attempt: 1, maxAttempts: 2, code: 'MISSING_TOOL_CALL' },
        { scope: 'turn-continue', attempt: 2, maxAttempts: 2, code: 'MISSING_TOOL_CALL' },
      ])
    } finally { await ctx.fiber.dispose() }
  })

  it('does not steer a turn that stopped due to max-tokens', async () => {
    const { ctx, agent, adapter } = await harness([
      textResponse('truncated output').map(chunk => chunk.type === 'finish' ? { type: 'finish', reason: { kind: 'max-tokens' } } : chunk),
    ], { mode: 'full', retry: { maxAttempts: 3, initialDelayMs: 0, maxDelayMs: 0 } })
    try {
      registerTurnContinueGuard(ctx, { maxAttempts: 3, initialDelayMs: 0, maxDelayMs: 0 }, {
        isDone: () => false,
        prompt: 'continue',
      })
      await send(agent, 'start')
      expect(adapter.requests).toHaveLength(1)
      expect(agent.session.snapshotEvents().findLast(e => e.type === 'turn/end')?.data.reason.kind).toBe('max-tokens')
      expect(agent.session.snapshotEvents().filter(e => e.type === RETRY_RECORD)).toHaveLength(0)
    } finally { await ctx.fiber.dispose() }
  })

  it('formats archived tool calls in reset and rag as structured tags rather than call(...) pseudo-code', async () => {
    const { ctx, agent, adapter } = await harness([
      toolCallResponse('t1', 'strata_step', { action: '找 小褚' }),
      withUsage(textResponse('acknowledged'), 1500),
      textResponse('next window step'),
    ], { mode: 'rag', rag: { resetAtTokens: 1000 } })
    try {
      ctx.tools.register(defineTool({
        name: 'strata_step', description: 'Step', parameters: { action: { type: 'string', required: true } },
        output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
        async execute() { return '小褚足秤交货（石门）。' },
      }))
      await send(agent, '第 1 天，石门，小褚摊位。')
      await send(agent, '第 10 天，石门，小褚摊位。')
      const postResetText = requestText(adapter.requests[2]!)
      expect(postResetText).toContain('[tool-call strata_step]')
      expect(postResetText).not.toContain('strata_step(')
    } finally { await ctx.fiber.dispose() }
  })
})
