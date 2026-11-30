import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { GA_HEADER, genagentMethod, recency, renderGenagent, retrieve, type GaNode, type GaState } from '../../src/memory/genagent.ts'
import { agentRequests, dumps, routed, send, settings, text, textResponse, views } from './harness.ts'
import { fakeIo, strataGame, strataSteps } from './strata-game.ts'

type Dump = { observations: number; thoughts: number; importanceSum: number; writeErrors: number; lastWriteError: string | null;
  reflected: boolean; newThoughts: { text: string; evidence: number[] }[]; view: number[] }

const prompt = (request: GenerateOptions) => text(request.messages.at(-1)!)
const numbered = (body: string) => [...body.matchAll(/^(\d+)\. /gm)].length

/** Scripted memory model: importance by item count, three questions, one insight citing statements 1 and 2. */
function memoryModel(score: number) {
  const calls: string[] = []
  const reply = (request: GenerateOptions) => {
    const body = prompt(request)
    if (body.includes('打分')) {
      calls.push(body.includes('想法：') ? 'importance-thought' : 'importance')
      return textResponse(JSON.stringify({ scores: Array(numbered(body)).fill(score) }))
    }
    if (body.includes('高层问题')) {
      calls.push('questions')
      return textResponse('```json\n{"questions":["谁短秤？","谁守信？","柳溪怎么样？"]}\n```')
    }
    calls.push('insights')
    return textResponse(JSON.stringify({ insights: [{ text: `结论${calls.length}：樵夫不可靠`, evidence: [1, 2, 99] }] }))
  }
  return { calls, reply }
}

const node = (id: number, fields: Partial<GaNode>): GaNode => ({
  id, kind: 'observation', seq: id * 2, day: 1, text: `step ${id}`, importance: 1,
  createdTick: id + 1, lastAccessTick: id + 1, lastAccessDay: 1, evidence: [], ...fields,
})
const stateOf = (nodes: GaNode[], extra: Partial<GaState> = {}): GaState => ({
  nodes, nextId: nodes.length, tick: nodes.length, day: 5, importanceSum: 0, lastReflectId: -1, view: [],
  lastWrite: { added: [], thoughts: [], reflected: false }, writeErrors: 0, lastWriteError: null, ...extra,
})

describe('genagent retrieval', () => {
  const config = settings({}).genagent

  it('decays recency per game day since last access, falling back to steps', () => {
    expect(recency(node(0, { lastAccessDay: 3 }), 5, 9, config)).toBeCloseTo(0.887 ** 2)
    expect(recency(node(0, { lastAccessDay: null, lastAccessTick: 4 }), 5, 9, config)).toBeCloseTo(0.995 ** 5)
    expect(recency(node(0, { lastAccessDay: 3, lastAccessTick: 7 }), null, 9, config)).toBeCloseTo(0.995 ** 2)
  })

  it('sums min-max normalised recency, importance and relevance with the configured weights', () => {
    const state = stateOf([
      node(0, { text: '樵夫 短秤', importance: 2, lastAccessDay: 1 }),
      node(1, { text: '绣娘 分量足', importance: 9, lastAccessDay: 1 }),
      node(2, { text: '歇了一天', importance: 1, lastAccessDay: 5 }),
    ])
    // 樵夫: rel 1, imp 1/8, rec 0 -> 1.125; 绣娘: imp 1 -> 1; rest: rec 1 -> 1.
    const hits = retrieve(state, '樵夫', 3, 5, config)
    expect(hits[0]).toMatchObject({ id: 0 })
    expect(hits[0]!.score).toBeCloseTo(1.125)
    const code = { ...config, weights: { recency: 0.5, relevance: 3, importance: 2 } }
    expect(retrieve(state, '绣娘', 1, 5, code)[0]).toMatchObject({ id: 1, score: 5 })
    // Expired thoughts drop out only when thoughtExpireDays is set.
    const withThought = stateOf([...state.nodes, node(3, { kind: 'thought', seq: null, day: 1, text: '樵夫 不可靠' })])
    expect(retrieve(withThought, '樵夫', 9, 40, config).map(hit => hit.id)).toContain(3)
    expect(retrieve(withThought, '樵夫', 9, 40, { ...config, thoughtExpireDays: 30 }).map(hit => hit.id)).not.toContain(3)
  })

  it('renders the chosen nodes in time order, with thought evidence as observation seqs', () => {
    const state = stateOf([
      node(0, { seq: 43, day: 2, text: '动作：找 樵夫 → 结果：他短秤' }),
      node(1, { seq: 57, day: 3, text: '动作：找 樵夫 → 结果：又短秤' }),
      node(2, { kind: 'thought', seq: null, day: 9, text: '柳溪的樵夫不可靠', evidence: [0, 1], createdTick: 3 }),
      node(3, { kind: 'thought', seq: null, day: 9, text: '别找樵夫', evidence: [2], createdTick: 3 }),
    ], { view: [3, 0, 2] })
    expect(renderGenagent(state).split('\n')).toEqual([GA_HEADER,
      '[观察 #43 第2天] 动作：找 樵夫 → 结果：他短秤',
      '[想法 第9天] 柳溪的樵夫不可靠（依据 #43, #57）',
      '[想法 第9天] 别找樵夫（依据 #43, #57）'])
    expect(renderGenagent(stateOf([]))).toBe('')
    expect(genagentMethod(settings({})).render(fakeIo(), state, 'q')).toBe(renderGenagent(state))
  })
})

describe('genagent mode', () => {
  it('scores evicted steps in one batched call per eviction and shows retrieved observations', async () => {
    const model = memoryModel(2)
    const prompts: string[] = []
    const { ctx, agent, adapter } = await strataGame(routed(strataSteps(10), request => {
      prompts.push(prompt(request))
      return model.reply(request)
    }), { mode: 'genagent', memory: { recentTokens: 500, viewTokens: 400 } })
    try {
      await send(agent, 'start the game')
      const records = dumps(agent.session)
      const writes = records.filter(record => record.evicted.length > 0).length
      expect(writes).toBeGreaterThan(1)
      expect(model.calls).toEqual(Array(writes).fill('importance'))
      expect(prompts[0]).toContain('GAME RULES')
      expect(prompts[0]).toMatch(/^1\. #\d+ 用户：start the game\n2\. #\d+ \[第1天\] 动作：找 樵夫 → 结果：/m)
      const last = records.at(-1)!.state as Dump
      expect(last.observations).toBeGreaterThan(3)
      expect(last.thoughts).toBe(0)
      expect(last.importanceSum).toBe(2 * last.observations)
      expect(last.view.length).toBeGreaterThan(0)
      const view = text(views(agentRequests(adapter.requests).at(-1)!)[0]!)
      expect(view).toContain(GA_HEADER)
      expect(view).toMatch(/\[观察 #\d+ 第\d+天\] 动作：找/)
      expect(view.length).toBeLessThan(400 * 4)
      const tags = agent.session.snapshotEvents().filter(event => event.type === 'plugin:dsh-strata/memory-request')
        .map(event => (event.data as { tag: string }).tag)
      expect(tags).toEqual(Array(writes).fill('importance'))
    } finally { await ctx.fiber.dispose() }
  })

  it('reflects once accumulated importance crosses the threshold and stores insights as thoughts with evidence', async () => {
    const model = memoryModel(10)
    const { ctx, agent, adapter } = await strataGame(routed(strataSteps(10), model.reply),
      { mode: 'genagent', memory: { recentTokens: 500, viewTokens: 1000 }, genagent: { importanceThreshold: 20 } })
    try {
      await send(agent, 'start the game')
      const first = model.calls.indexOf('questions')
      expect(first).toBeGreaterThan(0)
      expect(model.calls.slice(first, first + 5)).toEqual(['questions', 'insights', 'insights', 'insights', 'importance-thought'])
      const records = dumps(agent.session)
      const reflected = records.find(record => (record.state as Dump).reflected)!.state as Dump
      expect(reflected.importanceSum).toBe(0)
      expect(reflected.newThoughts).toHaveLength(3)
      // Evidence indices map to retrieved nodes; out-of-range ones are dropped.
      expect(reflected.newThoughts.every(thought => thought.evidence.length === 2)).toBe(true)
      expect((records.at(-1)!.state as Dump).thoughts).toBeGreaterThanOrEqual(3)
      const view = text(views(agentRequests(adapter.requests).at(-1)!)[0]!)
      expect(view).toMatch(/\[想法 第\d+天\] 结论\d+：樵夫不可靠（依据 #\d+/)
    } finally { await ctx.fiber.dispose() }
  })

  it('retries once on unparsable output, then records a write error and keeps playing', async () => {
    let calls = 0
    const { ctx, agent, adapter } = await strataGame(routed(strataSteps(10), () => { calls += 1; return textResponse('not json') }),
      { mode: 'genagent', memory: { recentTokens: 500 } })
    try {
      await send(agent, 'start the game')
      expect(text(agent.session.deriveMessages().at(-1)!)).toBe('done')
      const records = dumps(agent.session)
      const writes = records.filter(record => record.evicted.length > 0).length
      expect(writes).toBeGreaterThan(0)
      expect(calls).toBe(2 * writes)
      const retries = adapter.requests.filter(request => prompt(request).endsWith('上次输出不是合法 JSON，只输出 JSON。'))
      expect(retries).toHaveLength(writes)
      const last = records.at(-1)!.state as Dump
      expect(last).toMatchObject({ observations: 0, writeErrors: writes, lastWriteError: 'importance: unparseable output' })
    } finally { await ctx.fiber.dispose() }
  })
})
