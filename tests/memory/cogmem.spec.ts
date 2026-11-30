import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { SessionSeq } from '@deepseek-ai/dsh-session'
import { stepText, toSteps } from '../../src/memory/items.ts'
import { beliefOf, beliefText, cardText, historyOf, initState, periodOf, writeFact, type CogState, type FactInput, type Show } from '../../src/memory/cogmem/table.ts'
import { MEMORY_PURPOSE } from '../../src/memory/llm.ts'
import { agentRequests, dumps, game, routed, send, steps, text, textResponse, toolCallResponse, views } from './harness.ts'

const SHOW: Show = { source: true, time: true, parents: true, verdicts: true, historyShown: 2, staleFactor: 1 }

function table(facts: (Partial<FactInput> & Pick<FactInput, 'entity' | 'attr' | 'value'>)[]): CogState {
  let state = initState()
  facts.forEach((fact, i) => { state = writeFact(state, { source: 'observed', day: null, ...fact }, i, 'agent').state })
  return state
}

/** 樵夫 ← 柳溪 ← 灰盐原; 樵夫 changed on days 1 → 4 → 10, 柳溪 seen unchanged on 3 and 12. */
const chain = () => table([
  { entity: '柳溪', attr: '守不守信', value: '守信', day: 3, parent: '灰盐原' },
  { entity: '樵夫', attr: '守不守信', value: '守信', day: 1, parent: '柳溪' },
  { entity: '樵夫', attr: '守不守信', value: '短秤', day: 4 },
  { entity: '樵夫', attr: '守不守信', value: '守信', day: 10 },
  { entity: '柳溪', attr: '守不守信', value: '守信', day: 12, source: 'inferred' },
])

const toolResults = (request: GenerateOptions) => request.messages.filter(message => message.role === 'tool').map(text)
const toolNames = (request: GenerateOptions) => (request.tools ?? []).map(tool => tool.name).sort()
const liveText = (request: GenerateOptions) => request.messages.map(text).filter(body => body.startsWith('<memory-live>'))
const memoryCalls = (requests: GenerateOptions[]) => requests.filter(request => request.purpose === MEMORY_PURPOSE)
const FACTS = '{"facts":[{"entity":"村子","attr":"消息","value":"NEEDLE","source":"observed","day":5,"parent":"远处"},{"entity":"村子","attr":"消息","value":"NEEDLE","source":"observed","day":5},{"bad":1}]}'

describe('cogmem table (M3) and belief (M5)', () => {
  it('keeps every version, dedupes identical ones and records parent declarations', () => {
    let state = initState()
    const write = (fact: FactInput, seq: number) => writeFact(state, fact, seq, 'agent')
    let step = write({ entity: '樵夫', attr: '守不守信', value: '守信', source: 'told', day: 1, parent: '柳溪' }, 1)
    state = step.state
    expect(step.added).toBe(true)
    state = write({ entity: '樵夫', attr: '守不守信', value: '短秤', source: 'observed', day: 2 }, 2).state
    step = write({ entity: '樵夫', attr: '守不守信', value: '短秤', source: 'observed', day: 2 }, 3)
    expect(step.added).toBe(false)
    expect(step.state.versions).toBe(state.versions)
    state = write({ entity: '樵夫', attr: '守不守信', value: '短秤', source: 'observed', day: 5, parent: '柳溪' }, 4).state
    state = write({ entity: '樵夫', attr: '卖什么', value: '铁', source: 'observed', day: 3, parent: '河湾' }, 5).state
    expect(historyOf(state, '樵夫', '守不守信').map(v => [v.value, v.day])).toEqual([['守信', 1], ['短秤', 2], ['短秤', 5]])
    expect(state.entities['樵夫']).toMatchObject({ parent: '河湾', parentHistory: [{ parent: '柳溪' }, { parent: '河湾' }] })
    expect(Object.keys(state.entities).sort()).toEqual(['柳溪', '樵夫', '河湾'].sort())
    // A parent that would close a cycle is ignored.
    expect(writeFact(state, { entity: '河湾', attr: 'x', value: 'y', source: null, day: 1, parent: '樵夫' }, 6, 'agent').state.entities['河湾']!.parent).toBeNull()
    // Newest attribute first, with source, day, confirmations, age, stale mark (rough period 1 < age 2) and the earlier value.
    expect(cardText(state, '樵夫', 7, SHOW)).toBe(
      '樵夫（属 河湾）：守不守信=短秤（第5天 observed，再确认1次，距今2天，可能已过期，此前：守信（第1天））｜卖什么=铁（第3天 observed，距今4天）')
    expect(cardText(state, '樵夫', 7, { ...SHOW, verdicts: false })).not.toContain('可能已过期')
    expect(cardText(state, '樵夫', 7, { ...SHOW, source: false, time: false, parents: false })).toBe(
      '樵夫：守不守信=短秤（再确认1次，此前：守信）｜卖什么=铁')
  })

  it('estimates the change period from version history', () => {
    const v = (value: string, day: number) => ({ entity: 'e', attr: 'a', value, source: null, day, seq: day, by: 'agent' as const })
    expect(periodOf([])).toMatchObject({ period: null, changes: 0 })
    expect(periodOf([v('x', 2), v('x', 9)])).toEqual({ period: null, changes: 0, span: 7, rough: false })
    expect(periodOf([v('x', 2), v('y', 12)])).toEqual({ period: 10, changes: 1, span: 10, rough: true })
    // Changes on days 4, 10, 13, 21: gaps 6, 3, 8 -> median 6.
    expect(periodOf([v('a', 1), v('b', 4), v('b', 6), v('c', 10), v('d', 13), v('e', 21)])).toMatchObject({ period: 6, changes: 4, rough: false })
    expect(periodOf([v('a', 1), v('b', 4), v('c', 10)])).toMatchObject({ period: 6, changes: 2 })
  })

  it('judges staleness per layer and falls back to the nearest fresh ancestor', () => {
    const state = chain()
    // Own period: changes on 4 and 10 -> 6 days. Day 14: age 4, fresh. Day 20: age 10 > 6, stale.
    expect(beliefOf(state, '樵夫', '守不守信', 14, 1)).toMatchObject({ chain: ['樵夫', '柳溪', '灰盐原'], verdict: 'fresh', fallback: null })
    const stale = beliefOf(state, '樵夫', '守不守信', 20, 1)
    expect(stale.verdict).toBe('stale')
    expect(stale.fallback?.entity).toBe('柳溪')
    expect(stale.layers.map(layer => layer.stale)).toEqual([true, null, null])
    expect(beliefOf(state, '樵夫', '守不守信', 20, 2).verdict).toBe('fresh')
    const { text: answer } = beliefText(state, '樵夫', '守不守信', 20, SHOW)
    expect(answer).toBe([
      '樵夫 ← 柳溪 ← 灰盐原',
      '- 樵夫.守不守信 = 守信｜第10天 observed｜距今10天｜周期：约每 6 天变一次（2 次变化） → 可能已过期',
      '- 柳溪.守不守信 = 守信｜第12天 inferred｜距今8天｜周期：已观察 9 天未变 → 无法判断',
      '- 灰盐原.守不守信：无记录',
      '提示：樵夫 的记录可能已过期；上层 柳溪 的记录未判为过期（守信）。本层若有自己的值，以本层为准。',
    ].join('\n'))
    // Missing own value: the hint names the ancestor and lists the attributes the entity does have.
    const missing = beliefText(state, '樵夫', '卖什么', 20, SHOW)
    expect(missing.belief.verdict).toBe('missing')
    expect(missing.text).toContain('樵夫 已有的属性：守不守信')
    expect(missing.text).toContain('- 柳溪.卖什么：无记录')
    // Without time, only values per layer remain.
    const plain = beliefText(state, '樵夫', '守不守信', 20, { ...SHOW, time: false, source: false }).text
    expect(plain).not.toMatch(/第\d+天|距今|周期|过期/)
    expect(plain).toContain('- 樵夫.守不守信 = 守信')
  })

  it('renders evicted items as #seq [第d天] 动作 → 结果 with a running day', () => {
    const s = (n: number) => SessionSeq(n)
    const { steps, day } = toSteps([
      { seq: s(3), role: 'user', text: '今天是第2天', source: 'runtime-context' },
      { seq: s(4), role: 'assistant', text: 'work({"i":0})' },
      { seq: s(5), role: 'tool', text: '买到铁', tool: 'work' },
      { seq: s(6), role: 'assistant', text: 'work({"i":1})' },
      { seq: s(7), role: 'tool', text: '第3天，\n天亮了', tool: 'work' },
    ], 1, /第\s*(\d+)\s*天/)
    expect(steps.map(stepText).join('\n')).toBe([
      '#4 [第2天] 动作：work({"i":0}) → 结果：买到铁',
      '#6 [第2天] 动作：work({"i":1}) → 结果：第3天， 天亮了',
    ].join('\n'))
    expect(day).toBe(3)
  })
})

describe('cogmem in AgentLoop', () => {
  it('serves goal, fact and belief tools; live goals are fresh on the next request', async () => {
    const agent = [
      toolCallResponse('g1', 'goal_set', { text: '找守信的人买盐' }),
      toolCallResponse('f1', 'fact_write', { entity: '柳溪', attr: '守不守信', value: '守信', source: 'inferred', day: 3, parent: '灰盐原' }),
      toolCallResponse('f2', 'fact_write', { entity: '樵夫', attr: '守不守信', value: '守信', source: 'observed', day: 1, parent: '柳溪' }),
      toolCallResponse('f3', 'fact_write', { entity: '樵夫', attr: '守不守信', value: '短秤', source: 'observed', day: 2 }),
      toolCallResponse('f4', 'fact_write', { entity: '樵夫', attr: '守不守信', value: '短秤', source: 'observed', day: 2 }),
      toolCallResponse('b1', 'belief', { entity: '樵夫', attr: '守不守信' }),
      toolCallResponse('g2', 'goal_done', { id: 'g1', result: '买到了' }),
      textResponse('done'),
    ]
    const { ctx, agent: loop, adapter } = await game(agent, { mode: 'cogmem' })
    try {
      await send(loop, '第5天 开始')
      const requests = adapter.requests
      expect(toolNames(requests[0]!)).toEqual(['belief', 'fact_write', 'goal_done', 'goal_set', 'history_list_items',
        'history_read_item', 'history_search_contents', 'work'].sort())
      expect(liveText(requests[0]!)).toEqual([])
      expect(liveText(requests[1]!)).toEqual(['<memory-live>\n<goals>\n- [g1] 找守信的人买盐（第5天起）\n</goals>\n</memory-live>'])
      expect(liveText(requests[7]!)).toEqual([])
      const results = toolResults(requests.at(-1)!)
      expect(results[0]).toBe('已记下目标 g1')
      expect(results[1]).toBe('已记录 柳溪.守不守信=守信（第3天，inferred）')
      expect(results[3]).toBe('已记录 樵夫.守不守信=短秤（第2天，observed）；此前：守信（第1天，observed）')
      expect(results[4]).toBe('已有相同记录：樵夫.守不守信=短秤（第2天，observed）')
      // Changed on day 2 after first seen on day 1: rough period 1; age 3 > 1 on day 5.
      expect(results[5]).toContain('樵夫 ← 柳溪 ← 灰盐原')
      expect(results[5]).toContain('距今3天｜周期：粗估约每 1 天变一次（1 次变化） → 可能已过期')
      expect(results[5]).toContain('提示：樵夫 的记录可能已过期；上层 柳溪 的记录未判为过期（守信）')
      expect(results[6]).toBe('目标 g1 已结束')
      const last = dumps(loop.session).at(-1)!.state as Record<string, unknown>
      expect(last).toMatchObject({
        goals: [], doneGoals: 1, table: { entities: 3, versions: 3 },
        beliefs: [{ entity: '樵夫', attr: '守不守信', today: 5, verdict: 'stale', fallback: '柳溪' }],
      })
      expect(last.sinceEviction).toEqual(['柳溪.守不守信=守信@3(inferred,agent)', '樵夫.守不守信=守信@1(observed,agent)', '樵夫.守不守信=短秤@2(observed,agent)'])
      // The first view carries the guidance and an empty table.
      const view = text(views(requests[0]!)[0]!)
      expect(view).toContain('goal_set')
      expect(view).toContain('belief')
      expect(view).toContain('<facts>\n</facts>')
    } finally { await ctx.fiber.dispose() }
  })

  it('consolidates evicted items into the table, retrying bad JSON once and recording a write error', async () => {
    const replies = ['not json at all', FACTS, 'still not json', 'nope']
    const memory: GenerateOptions[] = []
    const { ctx, agent, adapter } = await game(routed(steps(10), request => {
      memory.push(request)
      return textResponse(replies.shift() ?? '{"facts": []}')
    }), { mode: 'cogmem', memory: { recentTokens: 400 } })
    try {
      await send(agent, '第5天 开始')
      expect(memory.length).toBeGreaterThanOrEqual(4)
      expect(memory[0]!.messages.map(message => message.role)).toEqual(['system', 'user'])
      const system = text(memory[0]!.messages[0]!)
      expect(system).toContain('GAME RULES')
      expect(system).toContain('只写原文直接给出的信息')
      expect(text(memory[0]!.messages[1]!)).toMatch(/^#\d+ 用户：第5天 开始\n#\d+ \[第5天\] /)
      expect(text(memory[0]!.messages[1]!)).toMatch(/动作：work\(\{"i":0\}\) → 结果：RESULT-0/)
      expect(text(memory[1]!.messages[1]!)).toContain('上次输出不是合法 JSON')
      const records = dumps(agent.session)
      const evictions = records.filter(record => record.evicted.length > 0)
      const first = evictions[0]!.state as Record<string, unknown>
      expect(first).toMatchObject({ writeError: null, table: { entities: 2, versions: 1 } })
      expect(first.changed).toEqual([expect.stringMatching(/^村子\.消息=NEEDLE@5\(observed,consolidate\)$/)])
      expect(first.parents).toEqual(['村子<远处'])
      expect(evictions[1]!.state).toMatchObject({ writeError: expect.stringContaining('consolidate: unparseable output'), changed: [] })
      // The tool results mention 村子, so its card shows in the next view with its parent.
      expect(evictions[0]!.view).toContain('村子（属 远处）：消息=NEEDLE（第5天 observed')
      const later = agentRequests(adapter.requests).at(-1)!
      expect(text(views(later)[0]!)).toContain('村子')
      // The second batch's prompt lists existing entities for name reuse.
      expect(text(memory[2]!.messages[0]!)).toContain('村子(远处) 消息=NEEDLE（第5天）')
    } finally { await ctx.fiber.dispose() }
  })
  it('M2: history tools find evicted text without the notes window', async () => {
    const agent = [...steps(8).slice(0, -1), toolCallResponse('h', 'history_search_contents', { query: 'RESULT-0' }), textResponse('done')]
    const { ctx, agent: loop, adapter } = await game(routed(agent, () => textResponse('{"facts": []}')), { mode: 'cogmem', memory: { recentTokens: 400 } })
    try {
      await send(loop, '开始')
      const requests = agentRequests(adapter.requests)
      expect(JSON.stringify(requests.at(-1)!.messages.slice(2, -3))).not.toContain('RESULT-0 ')
      expect(toolResults(requests.at(-1)!).at(-1)).toMatch(/^#\d+ \[w0\] tool\/result: RESULT-0 /)
    } finally { await ctx.fiber.dispose() }
  })
})

describe('cogmem ablations', () => {
  const run = async (ablate: Record<string, unknown>, agent = steps(10)) => {
    const memory: GenerateOptions[] = []
    const setup = await game(routed(agent, request => { memory.push(request); return textResponse(FACTS) }),
      { mode: 'cogmem', memory: { recentTokens: 400 }, cogmem: { ablate } })
    await send(setup.agent, '第5天 开始')
    return { ...setup, memory, requests: agentRequests(setup.adapter.requests) }
  }
  const lastView = (requests: GenerateOptions[]) => text(views(requests.at(-1)!)[0]!)

  it('full CogMem shows source, day, age and parent; belief tool registered', async () => {
    const { ctx, requests, memory } = await run({})
    try {
      expect(memory.length).toBeGreaterThan(0)
      expect(toolNames(requests[0]!)).toContain('belief')
      expect(lastView(requests)).toMatch(/村子（属 远处）：消息=NEEDLE（第5天 observed，.*距今\d+天/)
    } finally { await ctx.fiber.dispose() }
  })

  it('goals=false removes the goal tools, live goals and their guidance', async () => {
    const { ctx, requests } = await run({ goals: false })
    try {
      expect(toolNames(requests[0]!)).not.toContain('goal_set')
      expect(toolNames(requests[0]!)).not.toContain('goal_done')
      expect(requests.every(request => liveText(request).length === 0)).toBe(true)
      expect(lastView(requests)).not.toContain('goal_set')
    } finally { await ctx.fiber.dispose() }
  })

  it('source=false drops the source parameter and every shown source', async () => {
    const agent = [toolCallResponse('f', 'fact_write', { entity: '村子', attr: '来源测试', value: 'v', day: 5 }), ...steps(10)]
    const { ctx, requests } = await run({ source: false }, agent)
    try {
      const schema = requests[0]!.tools!.find(tool => tool.name === 'fact_write')!
      expect(JSON.stringify(schema)).not.toContain('"source"')
      expect(toolResults(requests[1]!)).toEqual(['已记录 村子.来源测试=v（第5天）'])
      expect(lastView(requests)).toContain('村子')
      expect(lastView(requests)).not.toMatch(/observed|told|inferred/)
    } finally { await ctx.fiber.dispose() }
  })

  it('time=false hides days, ages, periods and goal days but still stores days', async () => {
    const agent = [toolCallResponse('g', 'goal_set', { text: '买盐' }), ...steps(10)]
    const { ctx, agent: loop, requests } = await run({ time: false }, agent)
    try {
      expect(lastView(requests)).toContain('村子（属 远处）：消息=NEEDLE（observed')
      expect(lastView(requests)).not.toMatch(/第\d+天|距今|周期|过期/)
      expect(liveText(requests[1]!)).toEqual(['<memory-live>\n<goals>\n- [g1] 买盐\n</goals>\n</memory-live>'])
      expect((dumps(loop.session).at(-1)!.state as { facts: string[] }).facts).toContain('村子.消息=NEEDLE@5(observed,consolidate)')
    } finally { await ctx.fiber.dispose() }
  })

  it('belief=false removes the tool, parents and stale marks from the view', async () => {
    const { ctx, requests } = await run({ belief: false })
    try {
      expect(toolNames(requests[0]!)).not.toContain('belief')
      expect(lastView(requests)).toMatch(/村子：消息=NEEDLE/)
      expect(lastView(requests)).not.toContain('属 远处')
      expect(lastView(requests)).not.toContain('belief')
    } finally { await ctx.fiber.dispose() }
  })

  it("beliefMode='text' removes the tool but keeps parents and raw ages for the model to judge", async () => {
    const { ctx, requests } = await run({ beliefMode: 'text' })
    try {
      expect(toolNames(requests[0]!)).not.toContain('belief')
      expect(lastView(requests)).toMatch(/村子（属 远处）：消息=NEEDLE（第5天 observed，.*距今\d+天/)
      expect(lastView(requests)).toContain('由你自己判断')
      expect(lastView(requests)).not.toContain('可能已过期')
    } finally { await ctx.fiber.dispose() }
  })

  it('consolidate=false makes no memory-write call; the table holds only agent writes', async () => {
    const agent = [toolCallResponse('f', 'fact_write', { entity: '村子', attr: '自记', value: 'v', source: 'observed', day: 5 }), ...steps(10)]
    const { ctx, agent: loop, memory, requests } = await run({ consolidate: false }, agent)
    try {
      expect(memory).toHaveLength(0)
      expect(dumps(loop.session).some(record => record.evicted.length > 0)).toBe(true)
      expect((dumps(loop.session).at(-1)!.state as { facts: string[] }).facts).toEqual(['村子.自记=v@5(observed,agent)'])
      expect(lastView(requests)).toContain('不会自动保存')
      expect(lastView(requests)).toContain('村子：自记=v')
    } finally { await ctx.fiber.dispose() }
  })
})
