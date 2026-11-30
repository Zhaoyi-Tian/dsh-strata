import { describe, expect, it } from 'vitest'
import type { GenerateOptions, Message } from '@deepseek-ai/dsh-llm'
import { MEMGPT_ALERT, MEMGPT_GUIDE, registerMemgptMode, searchArchival, type MemgptState } from '../../src/memory/memgpt.ts'
import { agentRequests, balanced, dumps, game, harness, routed, send, settings, steps, text, textResponse,
  toolCallResponse, views } from './harness.ts'

const live = (request: GenerateOptions) => request.messages.filter(message => text(message).startsWith('<memory-live>'))
const liveText = (request: GenerateOptions) => text(live(request)[0]!)
/** Text of the tool result answering one call, from the request after it. */
const result = (requests: GenerateOptions[], id: string) => {
  const message = requests.flatMap(request => request.messages)
    .find((message): message is Extract<Message, { role: 'tool' }> => message.role === 'tool' && message.toolCallId === id)
  return message === undefined ? undefined : text(message)
}
const call = (id: string, name: string, args: Record<string, unknown>) => toolCallResponse(id, name, args)
const state = (ctx: Awaited<ReturnType<typeof harness>>['ctx'], agent: Awaited<ReturnType<typeof harness>>['agent']) =>
  ctx.sessionProjections.stateOf(agent.session, 'dshStrataMemory') as MemgptState

describe('memgpt config', () => {
  it('defaults per spec and refuses a core that cannot fit the live channel', async () => {
    expect(settings({ mode: 'memgpt' }).memgpt).toEqual({
      coreCharLimit: 800, warnFrac: 0.7, archivalPageSize: 5, recursiveSummary: true, summaryCharLimit: 200,
    })
    const { ctx } = await harness([], { mode: 'full' })
    try {
      expect(() => registerMemgptMode(ctx, settings({ mode: 'memgpt', memory: { liveTokens: 300 } })))
        .toThrow('exceed memory.liveTokens')
    } finally { await ctx.fiber.dispose() }
  })
})

describe('memgpt tools', () => {
  it('edits core memory, shows edits live on the next request and returns errors to the model', async () => {
    const script = [
      call('a1', 'core_memory_append', { name: 'self', content: 'GOAL-A' }),
      call('a2', 'core_memory_append', { name: 'world', content: '柳溪的樵夫短秤' }),
      call('r1', 'core_memory_replace', { name: 'world', old_content: '樵夫短秤', new_content: '樵夫守信' }),
      call('e1', 'core_memory_append', { name: 'self', content: 'x'.repeat(30) }),
      call('e2', 'core_memory_replace', { name: 'self', old_content: 'MISSING', new_content: 'y' }),
      call('d1', 'core_memory_replace', { name: 'self', old_content: 'GOAL-A', new_content: '' }),
      textResponse('done'),
    ]
    const { ctx, agent, adapter } = await game(script, { mode: 'memgpt', memgpt: { coreCharLimit: 30 } })
    try {
      await send(agent, 'start')
      const requests = adapter.requests
      for (const request of requests) {
        expect(live(request)).toHaveLength(1)
        expect(request.messages.at(-1)).toBe(live(request)[0])
        expect(views(request)).toHaveLength(1)
        expect(text(views(request)[0]!)).toBe(`<memory>\n${MEMGPT_GUIDE}\n</memory>`)
      }
      expect(liveText(requests[0]!)).toContain('<core name="self" chars="0/30">\n\n</core>')
      // Each edit is visible on the very next request.
      expect(liveText(requests[1]!)).toContain('<core name="self" chars="6/30">\nGOAL-A\n</core>')
      expect(liveText(requests[2]!)).toContain('<core name="world" chars="7/30">\n柳溪的樵夫短秤\n</core>')
      expect(liveText(requests[3]!)).toContain('柳溪的樵夫守信')
      expect(liveText(requests[3]!)).not.toContain('短秤')
      expect(result(requests, 'a1')).toBe('已更新 self 块（6/30 字）。')
      // Refusals are tool results, not thrown errors, and leave the block unchanged.
      expect(result(requests, 'e1')).toMatch(/^编辑失败：self 块超出 30 字上限（编辑后为 37 字，当前剩余 24 字）/)
      expect(result(requests, 'e2')).toMatch(/^编辑失败：self 块里没有找到 old_content「MISSING」/)
      expect(liveText(requests[5]!)).toContain('<core name="self" chars="6/30">\nGOAL-A\n</core>')
      // An empty new_content deletes.
      expect(liveText(requests[6]!)).toContain('<core name="self" chars="0/30">\n\n</core>')
      const final = state(ctx, agent)
      expect(final.core).toEqual({ self: '', world: '柳溪的樵夫守信' })
      expect(final.ops.map(op => [op.tool, op.ok])).toEqual([
        ['core_memory_append', true], ['core_memory_append', true], ['core_memory_replace', true],
        ['core_memory_append', false], ['core_memory_replace', false], ['core_memory_replace', true],
      ])
      expect(dumps(agent.session).at(-1)!.state).toMatchObject({ core: final.core, archival: 0, ops: final.ops })
      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(ctx.sessionProjections.stateOf(restored, 'dshStrataMemory')).toEqual(final)
    } finally { await ctx.fiber.dispose() }
  })

  it('inserts into archival memory and searches it with BM25, five per page', async () => {
    const facts = ['柳溪的樵夫卖铁，短秤两成', '东河的渔夫卖盐，守信', ...Array.from({ length: 6 }, (_, i) => `柳溪杂记 ${i}`)]
    const script = [
      ...facts.map((content, i) => call(`i${i}`, 'archival_memory_insert', { content })),
      call('s0', 'archival_memory_search', { query: '樵夫短秤' }),
      call('s1', 'archival_memory_search', { query: '柳溪', page: 1 }),
      call('s2', 'archival_memory_search', { query: '柳溪', page: 5 }),
      call('s3', 'archival_memory_search', { query: '不相干' }),
      textResponse('done'),
    ]
    const { ctx, agent, adapter } = await game(script, { mode: 'memgpt' })
    try {
      await send(agent, 'start')
      const requests = adapter.requests
      expect(result(requests, 'i7')).toBe('已写入档案记忆（共 8 条）。')
      expect(liveText(requests.at(-1)!)).toContain('档案记忆中有 8 条')
      expect(result(requests, 's0')!.split('\n')[1]).toBe('- 柳溪的樵夫卖铁，短秤两成')
      // 7 entries mention 柳溪: page 1 holds the last two.
      expect(result(requests, 's1')).toMatch(/^共 7 条匹配，第 1 页（共 2 页/)
      expect(result(requests, 's1')!.split('\n')).toHaveLength(3)
      expect(result(requests, 's2')).toMatch(/^没有第 5 页/)
      expect(result(requests, 's3')).toBe('没有匹配的档案记忆。')
      expect(state(ctx, agent).archival.map(entry => entry.text)).toEqual(facts)
      expect(dumps(agent.session).at(-1)!.state).toMatchObject({ archival: 8 })
    } finally { await ctx.fiber.dispose() }
  })

  it('labels archival hits with the day of the observation at insert time', () => {
    const archival = [{ text: '樵夫短秤', day: 3 }, { text: '樵夫守信', day: null }]
    expect(searchArchival(archival, '樵夫', 0, 5).split('\n').slice(1)).toEqual(['- [第3天] 樵夫短秤', '- 樵夫守信'])
    expect(searchArchival(archival, '樵夫', -1, 5)).toMatch(/^检索失败/)
  })
})

describe('memgpt eviction', () => {
  it('alerts once per eviction cycle, folds evicted items into a recursive summary and keeps them in recall', async () => {
    const prompts: string[] = []
    let calls = 0
    // 12 work steps, a recall search for the evicted NEEDLE (RESULT-3), then done.
    const agentScript = [
      ...steps(12).slice(0, 12),
      call('h', 'history_search_contents', { query: 'NEEDLE', event_type: 'tool/result' }),
      textResponse('done'),
    ]
    const { ctx, agent, adapter } = await game(routed(agentScript, request => {
      prompts.push(text(request.messages.at(-1)!))
      // The first reply is not JSON, which costs one retry.
      return textResponse(calls++ === 0 ? 'no json' : `{"summary": "SUM-${calls}"}`)
    }), { mode: 'memgpt', memory: { recentTokens: 500 } })
    try {
      await send(agent, 'start the game')
      const requests = agentRequests(adapter.requests)
      for (const request of requests) expect(balanced(request)).toBe(true)
      const records = dumps(agent.session)
      const evictions = records.flatMap((record, i) => record.evicted.length > 0 ? [i] : [])
      expect(evictions.length).toBeGreaterThan(1)

      // Pressure alert: one per cycle between evictions, the first before any eviction.
      const alerts = requests.map(request => request.messages.filter(message => text(message) === MEMGPT_ALERT).length)
      const alertSteps = alerts.flatMap((count, i) => count > 0 && (i === 0 || alerts[i - 1]! < count) ? [i] : [])
      expect(alertSteps.length).toBeGreaterThan(0)
      expect(alertSteps[0]).toBeLessThan(evictions[0]!)
      const cycles = [-1, ...evictions, requests.length]
      for (let c = 0; c + 1 < cycles.length; c += 1) {
        expect(alertSteps.filter(i => i > cycles[c]! && i <= cycles[c + 1]!).length).toBeLessThanOrEqual(1)
      }
      const alertEvents = agent.session.snapshotEvents()
        .filter(event => event.type === 'user/message' && event.data.source.kind === 'memgpt-alert')
      expect(alertEvents.length).toBe(alertSteps.length)
      expect(alertEvents.length).toBeLessThanOrEqual(evictions.length + 1)
      // The flag resets with each eviction, so the alert fires again in a later cycle.
      expect(alertEvents.length).toBeGreaterThan(1)

      // Recursive summary: the retry fixes the first, each later call sees the previous summary.
      expect(prompts[0]).toContain('上一份摘要：\n（无）')
      expect(prompts[0]).toContain('输入：start the game')
      expect(prompts[0]).toMatch(/动作：work\(\{"i":0\}\)/)
      expect(prompts[0]).toMatch(/结果\(work\)：RESULT-0/)
      expect(prompts[0]).not.toContain(MEMGPT_ALERT)
      expect(prompts[1]).toBe(`${prompts[0]}\n\n上次输出不是合法 JSON，只输出 JSON。`)
      expect(prompts[2]).toContain('上一份摘要：\nSUM-2')
      expect(prompts).toHaveLength(evictions.length + 1)
      const last = text(views(requests.at(-1)!)[0]!)
      expect(last).toContain(MEMGPT_GUIDE)
      expect(last).toContain(`<summary>\nSUM-${calls}\n</summary>`)
      const final = state(ctx, agent)
      expect(final.summary).toBe(`SUM-${calls}`)
      expect(final.writeError).toBeNull()
      // Evicted seqs also hold empty placeholders of old live copies, which carry no message.
      expect(final.recall).toBeGreaterThan(12)
      expect(final.recall).toBeLessThan(records.reduce((sum, record) => sum + record.evicted.length, 0))
      // Live renders before the request's own eviction, so it may lag that write by one request.
      const shown = Number(/回忆记忆中有 (\d+) 条更早的消息/.exec(liveText(requests.at(-1)!))![1])
      expect(shown).toBeGreaterThan(0)
      expect(shown).toBeLessThanOrEqual(final.recall)
      for (const record of records) expect(record.recentTokens).toBeLessThanOrEqual(500)

      // Recall: the evicted raw text comes back through the history tools.
      const lastRequest = JSON.stringify(requests.at(-2)!.messages)
      expect(lastRequest).not.toContain('RESULT-3 NEEDLE')
      expect(result(requests, 'h')).toMatch(/^#\d+ \[w0\] tool\/result: RESULT-3 NEEDLE /)
    } finally { await ctx.fiber.dispose() }
  })

  it('records a write error when the summary is not JSON after one retry', async () => {
    const { ctx, agent } = await game(routed(steps(10), () => textResponse('still not json')),
      { mode: 'memgpt', memory: { recentTokens: 500 } })
    try {
      await send(agent, 'start')
      const final = state(ctx, agent)
      expect(final.recall).toBeGreaterThan(0)
      expect(final.summary).toBe('')
      expect(final.writeError).toMatch(/no valid JSON/)
    } finally { await ctx.fiber.dispose() }
  })

  it('evicts without a model call when the recursive summary is off', async () => {
    const { ctx, agent, adapter } = await game(steps(10), { mode: 'memgpt', memory: { recentTokens: 500 }, memgpt: { recursiveSummary: false } })
    try {
      await send(agent, 'start')
      expect(agentRequests(adapter.requests)).toHaveLength(adapter.requests.length)
      expect(state(ctx, agent).recall).toBeGreaterThan(0)
    } finally { await ctx.fiber.dispose() }
  })
})
