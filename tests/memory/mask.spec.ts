import { describe, expect, it } from 'vitest'
import { createMessage, createToolResultMessage, createUserMessage, ToolCallId, type UserMessage } from '@deepseek-ai/dsh-llm'
import type { Session } from '@deepseek-ai/dsh-session'
import type { EvictedItem, MemoryIO } from '../../src/memory/core.ts'
import { MASKED, maskMethod, renderMasked, type MaskState } from '../../src/memory/mask.ts'
import { textTokens } from '../../src/tokens.ts'
import { balanced, dumps, game, harness, send, settings, steps, text, views } from './harness.ts'

describe('mask writes', () => {
  it('keeps actions with the day, drops results and observations, caps the list from the oldest', async () => {
    const { ctx, agent } = await harness([], { mode: 'full' })
    try {
      const session: Session = agent.session
      session.append('step/start', { turn: 1, step: 1 })
      const user = (body: string, kind: string) => session.append('user/message',
        createUserMessage({ content: [{ type: 'text', text: body }], source: { kind } as UserMessage['source'] }), { surfaceOp: 'append' })
      const call = (id: string, action: string, thought = '') => session.append('assistant/message', {
        turn: 1, step: 1, stream: [],
        message: createMessage({ role: 'assistant', content: [
          ...thought ? [{ type: 'text' as const, text: thought }] : [],
          { type: 'tool-call' as const, id: ToolCallId(id), name: 'strata_step', arguments: JSON.stringify({ action }) },
        ], source: { kind: 'model', provider: 'mock', model: 'mock' } }),
      }, { surfaceOp: 'append' })
      const result = (id: string, body: string) => session.append('tool/result', {
        turn: 1, step: 1, message: createToolResultMessage({ callId: ToolCallId(id), content: [{ type: 'text', text: body }], isError: false }),
      }, { surfaceOp: 'append' })
      const events = [
        user('开始', 'user'),
        user('第2天 清晨，你在家里。', 'runtime-context'),
        call('a', '去 柳溪'),
        result('a', '你沿着田埂走到柳溪。绣娘的摊上摆着铁。'),
        call('b', '找 樵夫', '先试试\n樵夫'),
        result('b', '他短秤。第3天 到了。'),
        call('c', '回家'),
        result('c', '你回到家。'),
      ]
      const items: EvictedItem[] = events.map(event => {
        const message = session.deriveEventMessage(event)!
        const body = message.content.flatMap(block => block.type === 'text' ? [block.text]
          : block.type === 'tool-call' ? [`${block.name}(${block.arguments})`] : []).join('\n')
        return message.role === 'user' ? { seq: event.seq, role: 'user', text: body, source: message.source.kind }
          : message.role === 'tool' ? { seq: event.seq, role: 'tool', text: body, tool: 'strata_step' }
          : { seq: event.seq, role: 'assistant', text: body }
      })
      const io = (viewTokens: number) => ({
        ctx, session, config: settings({ mode: 'mask', memory: { viewTokens } }),
        tokens: (body: string) => textTokens(ctx, body),
      }) as unknown as MemoryIO
      const state = await maskMethod.write!(io(1536), maskMethod.init(), items)
      const [u, , a, , b, , c] = events.map(event => event.seq)
      expect(state).toEqual({ day: 3, entries: [
        { seq: u, day: null, action: '用户：开始', masked: false },
        { seq: a, day: 2, action: '去 柳溪', masked: true },
        { seq: b, day: 2, action: '先试试 樵夫；找 樵夫', masked: true },
        { seq: c, day: 3, action: '回家', masked: true },
      ] } satisfies MaskState)
      const view = maskMethod.render(io(1536), state, '')
      expect(view).toBe([
        '更早的动作（结果已省略）：',
        `#${u} 用户：开始`,
        `#${a} [第2天] 去 柳溪 → ${MASKED}`,
        `#${b} [第2天] 先试试 樵夫；找 樵夫 → ${MASKED}`,
        `#${c} [第3天] 回家 → ${MASKED}`,
      ].join('\n'))
      expect(view).not.toMatch(/短秤|柳溪。|清晨/)
      // A later batch continues the day and appends; a tight cap drops the oldest lines first.
      const tight = textTokens(ctx, renderMasked(state.entries.slice(2)))
      const capped = await maskMethod.write!(io(tight), state, [])
      expect(capped.entries.map(entry => entry.seq)).toEqual([b, c])
      expect(textTokens(ctx, maskMethod.render(io(tight), capped, ''))).toBeLessThanOrEqual(tight)
      expect(await maskMethod.write!(io(0), state, [])).toEqual({ day: 3, entries: [] })
      expect(maskMethod.render(io(0), { day: 3, entries: [] }, '')).toBe('')
    } finally { await ctx.fiber.dispose() }
  })
})

describe('mask in AgentLoop', () => {
  it('replaces evicted results with placeholders, keeps actions and pairing, within the equal budget', async () => {
    // Total 200 + 60 + 100 = 360; the masked list takes viewTokens (60), the raw window the other 300.
    const memory = { recentTokens: 200, viewTokens: 60, liveTokens: 100 }
    const { ctx, agent, adapter } = await game(steps(12), { mode: 'mask', memory })
    try {
      await send(agent, 'start the game')
      for (const request of adapter.requests) {
        expect(balanced(request)).toBe(true)
        expect(views(request)).toHaveLength(1)
        expect(text(request.messages[0]!)).toBe('GAME RULES')
      }
      const records = dumps(agent.session)
      expect(records).toHaveLength(adapter.requests.length)
      expect(records.every(record => record.mode === 'mask' && record.recentTokens <= 300 && record.live === '')).toBe(true)
      expect(records.some(record => record.recentTokens > 200)).toBe(true)
      const evictions = records.filter(record => record.evicted.length > 0)
      expect(evictions.length).toBeGreaterThan(1)
      expect(evictions.every(record => record.recentTokens <= 150)).toBe(true)

      const last = adapter.requests.at(-1)!
      const view = text(views(last)[0]!)
      expect(view).toMatch(/^<memory>\n更早的动作（结果已省略）：\n/)
      expect(textTokens(ctx, view.slice('<memory>\n'.length, -'\n</memory>'.length))).toBeLessThanOrEqual(60)
      // Masked actions are in the view; their results are nowhere in the request.
      const shown = [...view.matchAll(/work\(\{"i":(\d+)\}\) → <MASKED>/g)].map(match => Number(match[1]))
      expect(shown.length).toBeGreaterThan(0)
      const body = JSON.stringify(last.messages)
      for (const i of shown) expect(body).not.toContain(`RESULT-${i} `)
      expect(body).toContain('RESULT-11')
      // The list is capped: the oldest actions, and the first user message, have been dropped.
      expect(shown[0]).toBeGreaterThan(0)
      expect(view).not.toContain('start the game')
      expect(views(adapter.requests.find((_, i) => records[i]!.evicted.length > 0)!).map(text)[0]).toContain('用户：start the game')

      // Dumps: the state is exactly the shown list, and each view matches the request.
      const final = records.at(-1)!
      expect(final.view).toBe(view)
      expect(renderMasked((final.state as MaskState).entries)).toBe(view.slice('<memory>\n'.length, -'\n</memory>'.length))
      expect(records.map(record => record.view)).toEqual(adapter.requests.map(request => text(views(request)[0]!)))

      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(restored.deriveMessages()).toEqual(agent.session.deriveMessages())
      expect(ctx.sessionProjections.stateOf(restored, 'dshStrataMemory')).toEqual(final.state)
    } finally { await ctx.fiber.dispose() }
  })

  it('takes an explicit mask.recentTokens', async () => {
    const { ctx, agent } = await game(steps(3), { mode: 'mask', mask: { recentTokens: 300 } })
    try {
      await send(agent, 'go')
      expect(dumps(agent.session).every(record => record.recentTokens <= 300)).toBe(true)
    } finally { await ctx.fiber.dispose() }
    expect(settings({ mode: 'mask' }).mask.recentTokens ?? null).toBeNull()
  })
})
