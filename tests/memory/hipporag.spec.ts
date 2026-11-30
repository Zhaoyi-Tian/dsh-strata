import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { addExtractions, dice, HIPPO_HEADER, matchEntities, normalize, OPENIE_SYSTEM, personalizedPageRank, querySeeds,
  rankPassages, renderHipporag, type HpState, type Triple } from '../../src/memory/hipporag.ts'
import { agentRequests, dumps, routed, send, settings, text, textResponse, views } from './harness.ts'
import { fakeIo, PEOPLE, strataGame, strataSteps } from './strata-game.ts'

const empty = (): HpState => ({ passages: [], nodes: [], relations: {}, synonyms: [], day: null, queryEntities: null,
  lastWrite: { passages: [], triples: [], newNodes: [] }, writeErrors: 0, lastWriteError: null })

/** Graph from passages given as [seq, triples]. */
function graph(passages: [number, Triple[]][], tau = 0.8): HpState {
  return addExtractions(empty(), passages.map(([seq]) => ({ seq, day: 1, body: `passage ${seq}` })),
    new Map(passages.map(([seq, triples]) => [seq, { entities: [], triples }])), tau)
}

describe('personalized PageRank', () => {
  it('matches the closed form on a three-node path seeded at one end', () => {
    // r = 0.5·p + 0.5·M·r on a–b–c with p = e_a: r = (7/12, 1/3, 1/12).
    const r = personalizedPageRank(3, [[0, 1, 1], [1, 2, 1]], [1, 0, 0], 0.5, 200, 1e-12)
    expect(r[0]).toBeCloseTo(7 / 12, 8)
    expect(r[1]).toBeCloseTo(1 / 3, 8)
    expect(r[2]).toBeCloseTo(1 / 12, 8)
  })

  it('follows edge weights, returns dangling mass to the seeds and sums to one', () => {
    const r = personalizedPageRank(4, [[0, 1, 3], [0, 2, 1]], [1, 0, 0, 0], 0.5, 200, 1e-12)
    expect(r[1]! / r[2]!).toBeCloseTo(3, 8)
    expect(r[3]).toBe(0)
    expect(r.reduce((sum, x) => sum + x, 0)).toBeCloseTo(1, 10)
    expect(personalizedPageRank(2, [], [0, 0], 0.5)).toEqual([0.5, 0.5])
  })
})

describe('hipporag graph and retrieval', () => {
  it('builds nodes, relation counts, P columns and Dice synonym edges', () => {
    const state = graph([[10, [['樵夫', '卖', '铁'], ['樵夫', '住在', '柳溪']]], [12, [['柳溪樵夫', '卖', '铁']]]], 0.5)
    expect(state.nodes).toEqual(['樵夫', '铁', '柳溪', '柳溪樵夫'])
    expect(state.relations).toEqual({ '0,1': 1, '0,2': 1, '1,3': 1 })
    expect(state.passages[0]!.entities).toEqual([[0, 2], [1, 1], [2, 1]])
    expect(dice('柳溪', '柳溪樵夫')).toBeCloseTo(0.5)
    expect(state.synonyms.map(([a, b]) => [a, b])).toEqual([[0, 3], [2, 3]])
    expect(graph([[10, [['樵夫', '卖', '铁']]], [12, [['樵夫甲', '卖', '铁']]]]).synonyms).toEqual([])
    expect(normalize(' 樵夫， ')).toBe('樵夫')
  })

  it('links query entities longest first, falling back to Dice', () => {
    expect(matchEntities(['铁', '铁匠', '柳溪'], '铁匠在柳溪卖茶')).toEqual([1, 2])
    expect(matchEntities(['铁', '铁匠'], '铁匠卖铁')).toEqual([1, 0])
    const state = graph([[10, [['樵夫', '卖', '铁']]]])
    const config = settings({}).hipporag
    expect(querySeeds(state, '樵夫来了', config)).toEqual([0])
    expect(querySeeds({ ...state, nodes: ['樵夫甲', '铁'] }, '樵夫来了', config)).toEqual([0])
    expect(querySeeds({ ...state, queryEntities: ['铁器'] }, '樵夫来了', { ...config, queryNer: 'llm' })).toEqual([0])
    expect(querySeeds({ ...state, queryEntities: ['铁'] }, '樵夫来了', { ...config, queryNer: 'llm' })).toEqual([1])
  })

  it('reaches passages two hops away through shared nodes and ranks unconnected ones out', () => {
    const state = graph([
      [10, [['樵夫', '住在', '柳溪']]],
      [12, [['绣娘', '住在', '柳溪'], ['绣娘', '卖', '铁']]],
      [14, [['渔夫', '住在', '石门']]],
    ])
    const config = settings({}).hipporag
    const ranked = rankPassages(state, '今天绣娘在摊上', config)
    expect(ranked.map(hit => state.passages[hit.index]!.seq)).toEqual([12, 10])
    expect(rankPassages(state, '完全无关', config)).toEqual([])
    // HippoRAG 2 passage nodes: BM25 seeds on passages also pull in the matching passage.
    const v2 = rankPassages(state, '石门', { ...config, passageNodeWeight: 0.05 })
    expect(v2.map(hit => state.passages[hit.index]!.seq)[0]).toBe(14)
    const view = renderHipporag(fakeIo({ hipporag: { topK: 1 } }), state, '今天绣娘在摊上')
    expect(view.split('\n')).toEqual([HIPPO_HEADER, '#12 [第1天] passage 12'])
    expect(renderHipporag(fakeIo({ memory: { viewTokens: 10 } }), state, '今天绣娘在摊上')).toBe('')
  })
})

const prompt = (request: GenerateOptions) => text(request.messages.at(-1)!)

/** OpenIE replies for each `#seq` in the prompt: the person sells iron and lives in 柳溪. */
function openie(request: GenerateOptions) {
  const passages = [...prompt(request).matchAll(/^#(\d+)(.*)$/gm)].map(([, seq, body]) => {
    const who = PEOPLE.find(name => body!.includes(`找 ${name}`))
    return { id: Number(seq), named_entities: who === undefined ? [] : [who, '铁', '柳溪'],
      triples: who === undefined ? [] : [[who, '卖', '铁'], [who, '住在', '柳溪']] }
  })
  return textResponse(`\`\`\`json\n${JSON.stringify({ passages })}\n\`\`\``)
}

describe('hipporag mode', () => {
  it('extracts a graph per eviction with one OpenIE call and shows graph-ranked passages', async () => {
    const systems: string[] = []
    const { ctx, agent, adapter } = await strataGame(routed(strataSteps(10), request => {
      systems.push(text(request.messages[0]!))
      return openie(request)
    }), { mode: 'hipporag', memory: { recentTokens: 500, viewTokens: 600 } })
    try {
      await send(agent, 'start the game')
      const records = dumps(agent.session)
      const writes = records.filter(record => record.evicted.length > 0).length
      expect(writes).toBeGreaterThan(1)
      expect(systems).toEqual(Array(writes).fill(OPENIE_SYSTEM))
      const last = records.at(-1)!.state as { passages: number; nodes: number; relationEdges: number; writeErrors: number;
        lastWrite: { triples: Triple[] } }
      expect(last.passages).toBeGreaterThan(3)
      expect(last.nodes).toBeGreaterThanOrEqual(5)
      expect(last.relationEdges).toBeGreaterThanOrEqual(5)
      expect(last.writeErrors).toBe(0)
      expect(JSON.stringify(records.at(-1)!.state).length).toBeLessThan(2000)
      // The query (feedback naming 柳溪) spreads over the 柳溪 hub to every extracted step.
      const view = text(views(agentRequests(adapter.requests).at(-1)!)[0]!)
      expect(view).toContain(HIPPO_HEADER)
      const seqs = [...view.matchAll(/^#(\d+) \[第\d+天\] 动作：找/gm)].map(match => Number(match[1]))
      expect(seqs.length).toBeGreaterThan(1)
      expect(seqs.length).toBeLessThanOrEqual(5)
      expect(seqs).toEqual([...seqs].sort((a, b) => a - b))
    } finally { await ctx.fiber.dispose() }
  })

  it('tolerates unparsable OpenIE output: one retry, then the batch is dropped with a write error', async () => {
    let calls = 0
    const { ctx, agent } = await strataGame(routed(strataSteps(10), request => (calls += 1) === 1 ? textResponse('oops') : openie(request)),
      { mode: 'hipporag', memory: { recentTokens: 500 } })
    try {
      await send(agent, 'start the game')
      const writes = dumps(agent.session).filter(record => record.evicted.length > 0).length
      expect(calls).toBe(writes + 1)
      expect((dumps(agent.session).at(-1)!.state as { writeErrors: number }).writeErrors).toBe(0)
    } finally { await ctx.fiber.dispose() }
    calls = 0
    const failing = await strataGame(routed(strataSteps(10), () => { calls += 1; return textResponse('{"passages": "nope"}') }),
      { mode: 'hipporag', memory: { recentTokens: 500 } })
    try {
      await send(failing.agent, 'start the game')
      const records = dumps(failing.agent.session)
      const writes = records.filter(record => record.evicted.length > 0).length
      expect(calls).toBe(2 * writes)
      expect(records.at(-1)!.state).toMatchObject({ passages: 0, writeErrors: writes, lastWriteError: 'openie: unparseable output' })
      expect(text(failing.agent.session.deriveMessages().at(-1)!)).toBe('done')
    } finally { await failing.ctx.fiber.dispose() }
  })

  it('with queryNer llm, extracts query entities at each eviction', async () => {
    const tags: string[] = []
    const { ctx, agent } = await strataGame(routed(strataSteps(10), request => {
      if (text(request.messages[0]!) === OPENIE_SYSTEM) { tags.push('openie'); return openie(request) }
      tags.push('ner')
      return textResponse('{"named_entities":["柳溪"]}')
    }), { mode: 'hipporag', memory: { recentTokens: 500 }, hipporag: { queryNer: 'llm' } })
    try {
      await send(agent, 'start the game')
      expect(tags.length).toBeGreaterThan(2)
      expect(tags.filter(tag => tag === 'ner').length).toBe(tags.filter(tag => tag === 'openie').length)
      expect(dumps(agent.session).at(-1)!.state).toMatchObject({ queryEntities: ['柳溪'] })
    } finally { await ctx.fiber.dispose() }
  })
})
