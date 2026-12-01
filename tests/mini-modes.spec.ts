import { describe, expect, it } from 'vitest'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { Config, resolveConfig } from '../src/index.ts'
import { harness, send, textResponse, toolCallResponse, requestText, withUsage } from './window/harness.ts'

describe('mini context modes (reset, state, rag)', () => {
  it('resolves defaults and preserves null thresholds', () => {
    const defaults = resolveConfig(Config({}))
    expect(defaults.reset).toEqual({ resetAtTokens: 81920 })
    expect(defaults.state).toEqual({ compactAtTokens: 81920, maxOutputTokens: null })
    expect(defaults.rag).toEqual({ resetAtTokens: 81920, topK: 8, maxRecallTokens: 2048 })
    const unbounded = resolveConfig(Config({
      mode: 'rag',
      reset: { resetAtTokens: null },
      state: { compactAtTokens: null },
      rag: { resetAtTokens: null, topK: 3, maxRecallTokens: 512 },
    }))
    expect(unbounded.reset.resetAtTokens).toBeNull()
    expect(unbounded.state.compactAtTokens).toBeNull()
    expect(unbounded.rag).toEqual({ resetAtTokens: null, topK: 3, maxRecallTokens: 512 })
  })

  it('reset: keeps prefix intact within a window, clears history, and preserves plain-text <last-step> without reasoning bloat', async () => {
    const { ctx, agent, adapter } = await harness([
      withUsage(textResponse('first reply'), 400),
      withUsage([
        { type: 'block-start', index: 0, blockType: 'reasoning' },
        { type: 'reasoning-delta', index: 0, text: 'HUGE_THINKING_TRACE_'.repeat(200) },
        { type: 'block-end', index: 0, block: { type: 'reasoning', text: 'HUGE_THINKING_TRACE_'.repeat(200) } },
        { type: 'block-start', index: 1, blockType: 'text' },
        { type: 'text-delta', index: 1, text: 'second reply boundary_keep' },
        { type: 'block-end', index: 1, block: { type: 'text', text: 'second reply boundary_keep' } },
        { type: 'usage', usage: { inputTokens: 10, outputTokens: 20 } },
        { type: 'finish', reason: { kind: 'stop' } },
      ], 1200),
      textResponse('fresh reply'),
    ], { mode: 'reset', reset: { resetAtTokens: 1000 } })
    try {
      ctx.systemPrompt.section({ name: 'test-rules', order: 0, complete: true, interpolate: false, text: 'SYSTEM_RULES' })
      await send(agent, 'turn one secret_alpha')
      await send(agent, 'turn two boundary_input')
      expect(adapter.requests[1]!.messages.slice(0, adapter.requests[0]!.messages.length))
        .toEqual(adapter.requests[0]!.messages)
      expect(requestText(adapter.requests[1]!)).toContain('secret_alpha')

      await send(agent, 'turn three after reset')
      expect(adapter.requests).toHaveLength(3) // zero auxiliary model calls
      const postReset = adapter.requests[2]!
      expect(postReset.messages[0]).toEqual(adapter.requests[0]!.messages[0]) // system head preserved
      expect(requestText(postReset)).toContain('<context-reset>')
      expect(requestText(postReset)).toContain('<last-step>')
      expect(requestText(postReset)).not.toContain('secret_alpha') // older turn pruned
      expect(requestText(postReset)).toContain('boundary_keep') // latest plain-text reply preserved
      expect(JSON.stringify(postReset.messages)).not.toContain('HUGE_THINKING_TRACE_') // reasoning stripped!
      expect(requestText(postReset)).toContain('turn three after reset')
      expect(agent.session.snapshotEvents().some(event => event.type === 'compaction/prune')).toBe(true)

      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(restored.deriveMessages()).toEqual(agent.session.deriveMessages())
    } finally { await ctx.fiber.dispose() }
  })

  it('state: compacts the complete window (including latest step) into a unified structured ledger', async () => {
    const { ctx, agent, adapter } = await harness([
      withUsage(textResponse('acted day 1'), 400),
      withUsage(textResponse('acted day 5'), 1500),
      request => {
        expect(request.purpose).toBe('compaction')
        expect(requestText(request)).toContain('persistent ledger')
        expect(requestText(request)).toContain('第1天：张三足秤')
        expect(requestText(request)).toContain('第5天：李四传话给船娘')
        return textResponse('[待办]\n- 李四传话给船娘\n[人物档案]\n- 张三: 第1天买铁足秤')
      },
      withUsage(textResponse('acted day 20'), 1500),
      request => {
        expect(request.purpose).toBe('compaction')
        const input = requestText(request)
        expect(input).toContain('<state-memory>\n[待办]\n- 李四传话给船娘\n[人物档案]\n- 张三: 第1天买铁足秤\n</state-memory>')
        expect(input).toContain('第20天：张三短秤')
        return textResponse('[待办]\n- 李四传话给船娘\n[人物档案]\n- 张三: 第1天足秤；第20天短秤')
      },
      textResponse('final decision'),
    ], { mode: 'state', state: { compactAtTokens: 1000 } })
    try {
      await send(agent, '第1天：张三足秤，东家要买铁')
      await send(agent, '第5天：李四传话给船娘')
      await send(agent, '第20天：张三短秤')
      await send(agent, '第30天：现在选谁？')
      expect(adapter.requests).toHaveLength(6)
      const afterFirstSwitch = requestText(adapter.requests[3]!)
      expect(afterFirstSwitch).toContain('<state-memory>\n[待办]\n- 李四传话给船娘\n[人物档案]\n- 张三: 第1天买铁足秤\n</state-memory>')
      const finalPrompt = requestText(adapter.requests[5]!)
      expect(finalPrompt).toContain('张三: 第1天足秤；第20天短秤')
    } finally { await ctx.fiber.dispose() }
  })

  it('rag: archives all episodes, keeps <last-step> plain text, suppresses high-DF boilerplate, and recalls incrementally', async () => {
    const { ctx, agent, adapter } = await harness([
      toolCallResponse('c1', 'strata_step', { action: '找 更夫' }),
      withUsage(textResponse('done day 2'), 250),
      toolCallResponse('c2', 'strata_step', { action: '找 绣娘' }),
      withUsage(textResponse('done day 5'), 250),
      toolCallResponse('c3', 'strata_step', { action: '找 更夫' }),
      withUsage(textResponse('done day 9'), 250),
      toolCallResponse('c4', 'strata_step', { action: '找 书生' }),
      withUsage(textResponse('done day 10'), 250),
      toolCallResponse('c5', 'strata_step', { action: '找 樵夫' }),
      withUsage(textResponse('done day 12'), 1500), // crosses resetAtTokens=1000 before next turn
      withUsage(textResponse('picked merchant in 柳溪'), 400),
      withUsage(textResponse('stayed in 柳溪'), 400),
      textResponse('answered iron reference'),
    ], { mode: 'rag', rag: { resetAtTokens: 1000, topK: 5, maxRecallTokens: 2048 } })
    try {
      let stepIndex = 0
      const toolOutputs = [
        '结果：更夫足秤交货（铁）。',
        '结果：绣娘短秤（茶）。',
        '结果：更夫短秤（铁）。',
        '结果：书生足秤（茶）。',
        '结果：樵夫足秤（盐）。晨报：大王托你带话给阿钱。',
      ]
      ctx.tools.register(defineTool({
        name: 'strata_step', description: 'Step', parameters: { action: { type: 'string', required: true } },
        output: { schema: { type: 'string' }, render: (_args, value) => [{ type: 'text', text: value }] },
        async execute() { return toolOutputs[stepIndex++]! },
      }))

      await send(agent, '第 2 天，石门。当前订单：守信。摊上摆着：更夫。')
      await send(agent, '第 5 天，柳溪。当前订单：守信。摊上摆着：绣娘。')
      await send(agent, '第 9 天，石门。当前订单：守信。摊上摆着：更夫。')
      await send(agent, '第 10 天，鸦岭。当前订单：守信。摊上摆着：书生。')
      await send(agent, '第 12 天，铜坳。当前订单：守信。摊上摆着：樵夫。')
      expect(adapter.requests).toHaveLength(10)

      // Next turn triggers reset: all 5 episodes archived, Day 12 morning errand kept in <last-step>,
      // and ONLY 柳溪 / 绣娘 (not boilerplate '当前订单：守信。摊上摆着' from 石门/鸦岭!) is recalled!
      await send(agent, '第 50 天，柳溪。当前订单：守信。摊上摆着：绣娘。')
      expect(adapter.requests).toHaveLength(11)
      const w1Turn1 = adapter.requests[10]!
      expect(requestText(w1Turn1)).toContain('archived at the context limit')
      expect(requestText(w1Turn1)).toContain('大王托你带话给阿钱')
      expect(requestText(w1Turn1)).toContain('<retrieved-history>')
      expect(requestText(w1Turn1)).toContain('绣娘短秤')
      expect(requestText(w1Turn1)).not.toContain('书生足秤') // boilerplate terms suppressed!

      // Repeating 柳溪 / 绣娘 in the same window must NOT re-inject the already-recalled chunk,
      // and must keep w1Turn1's messages + reply as an exact prefix of w1Turn2!
      const prefixAfterW1Turn1 = agent.session.deriveMessages()
      await send(agent, '第 51 天，柳溪。当前订单：守信。摊上摆着：绣娘。')
      const w1Turn2 = adapter.requests[11]!
      expect(w1Turn2.messages.slice(0, prefixAfterW1Turn1.length)).toEqual(prefixAfterW1Turn1)
      const w1Turn2Tail = w1Turn2.messages.slice(prefixAfterW1Turn1.length)
      expect(w1Turn2Tail.map(m => m.content.map(b => b.type === 'text' ? b.text : '').join('')).join('\n'))
        .not.toContain('绣娘短秤')

      // Asking about 石门 / 更夫 recalls BOTH Day 2 and Day 9 episodes in chronological order.
      const prefixAfterW1Turn2 = agent.session.deriveMessages()
      await send(agent, '第 52 天，石门。当前订单：守信。摊上摆着：更夫。')
      const w1Turn3 = adapter.requests[12]!
      expect(w1Turn3.messages.slice(0, prefixAfterW1Turn2.length)).toEqual(prefixAfterW1Turn2)
      const tailText = w1Turn3.messages.slice(prefixAfterW1Turn2.length)
        .flatMap(m => m.content).flatMap(b => b.type === 'text' ? [b.text] : []).join('\n')
      expect(tailText).toContain('第 2 天，石门')
      expect(tailText).toContain('更夫足秤交货')
      expect(tailText).toContain('第 9 天，石门')
      expect(tailText).toContain('更夫短秤')
    } finally { await ctx.fiber.dispose() }
  })

  it('rag: does not re-index synthetic reset or recall blocks across multiple window switches', async () => {
    const { ctx, agent, adapter } = await harness([
      withUsage(textResponse('recorded alpha'), 1500),
      withUsage(textResponse('used alpha in w1'), 1500),
      textResponse('used alpha in w2'),
    ], { mode: 'rag', rag: { resetAtTokens: 1000 } })
    try {
      await send(agent, '第 1 天：石门铁匠铺秘密口令青松')
      await send(agent, '第 10 天：请问石门铁匠铺口令？')
      await send(agent, '第 20 天：再问石门铁匠铺口令？')
      expect(adapter.requests).toHaveLength(3)
      const w2Prompt = requestText(adapter.requests[2]!)
      expect(w2Prompt.match(/<retrieved-history>/g)).toHaveLength(1)
      expect(w2Prompt).toContain('秘密口令青松')
    } finally { await ctx.fiber.dispose() }
  })
})
