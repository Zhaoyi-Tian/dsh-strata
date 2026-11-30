import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { applyInvalidation, zepMethod, type ZepEdge, type ZepState } from '../../src/memory/zep.ts'
import { textTokens } from '../../src/tokens.ts'
import { agentRequests, balanced, dumps, game, routed, send, settings, steps, text, textResponse, views } from './harness.ts'
import { fakeIo, json, step, type Call } from './fake-io.ts'

const method = zepMethod(settings({ mode: 'zep' }))
const edge = (id: string, source: string, target: string, fact: string, validAt: number | null, extra: Partial<ZepEdge> = {}): ZepEdge =>
  ({ id, source, target, relation: 'R', fact, validAt, invalidAt: null, createdSeq: 1, expiredSeq: null, episodes: [0], ...extra })
const seeded = (): ZepState => ({
  entities: [{ name: '樵夫', type: '人' }, { name: '守信', type: '性状' }, { name: '铁', type: '货物' }, { name: '柳溪', type: '村' }],
  edges: [edge('e0', '樵夫', '守信', '樵夫守信', 1), edge('e1', '樵夫', '铁', '樵夫摊上卖铁', 2)],
  episodes: [{ id: 0, seqs: [1, 20], day: 2 }], recent: ['#3 [第2天] 动作：去 柳溪 → 结果：到了。'], nextEdge: 2, day: 8, last: null,
})
const batch = step(41, '找 樵夫', '第9天，你从樵夫手里买下铁，回去过秤，少了两成——他短秤。', '第9天 柳溪')
const extraction = {
  entities: [{ name: '樵夫', type: '人' }, { name: '短 秤', type: '性状' }],
  edges: [
    { source: '樵夫', target: '短秤', relation: 'HAS_TRAIT', fact: '第9天在樵夫处买铁，被短秤', valid_at: 9, invalid_at: null },
    { source: '樵夫', target: '铁', relation: 'SELLS', fact: '樵夫摊上卖铁', valid_at: '9', invalid_at: null },
    { source: '樵夫', target: '樵夫', relation: 'SELF', fact: '自环', valid_at: 9, invalid_at: null },
  ],
}

/** Answer resolve calls from rules keyed by new fact: which listed facts are duplicates / contradicted. */
function resolver(rules: Record<string, { duplicate?: string; contradicted?: string }>) {
  return (call: Call) => {
    const results = [...call.prompt.matchAll(/### new=(\d+)\n([\s\S]*?)<NEW FACT>\n(.*)\n<\/NEW FACT>/g)].map(([, n, lists, fact]) => {
      const idx = new Map([...lists!.matchAll(/idx=(\d+)：(.*)/g)].map(([, i, body]) => [body!, Number(i)]))
      const rule = rules[fact!] ?? {}
      return { new: Number(n), duplicate_facts: rule.duplicate ? [idx.get(rule.duplicate)] : [], contradicted_facts: rule.contradicted ? [idx.get(rule.contradicted)] : [] }
    })
    return json({ results })
  }
}

describe('zep write', () => {
  it('extracts dated edges, dedupes and invalidates contradicted edges without deleting them', async () => {
    const resolve = resolver({ '第9天在樵夫处买铁，被短秤': { contradicted: '樵夫守信' }, '樵夫摊上卖铁': { duplicate: '樵夫摊上卖铁' } })
    const { io, calls } = fakeIo(call => call.tag === 'extract' ? json(extraction) : resolve(call))
    const state = await method.write!(io, seeded(), batch)
    expect(calls.map(call => call.tag)).toEqual(['extract', 'resolve'])
    expect(calls[0]!.prompt).toContain('<CURRENT_EPISODE>\n#41 [第9天] 动作：找 樵夫')
    expect(calls[0]!.prompt).toContain('<PREVIOUS_EPISODES>\n#3 [第2天]')
    expect(calls[0]!.prompt).toContain('<REFERENCE_DAY>9</REFERENCE_DAY>')
    expect(calls[0]!.prompt).toMatch(/<KNOWN_ENTITIES>\n.*樵夫/)
    // The invalidation candidate list continues the idx numbering after EXISTING FACTS.
    expect(calls[1]!.prompt).toContain('<NEW FACT>\n第9天在樵夫处买铁，被短秤')
    expect(calls[1]!.prompt).toMatch(/<EXISTING FACTS>\nidx=0：樵夫摊上卖铁\n<\/EXISTING FACTS>\n<FACT INVALIDATION CANDIDATES>\nidx=1：樵夫守信/)
    // Old edge expired, never deleted; duplicate adds only the episode; the self-loop is dropped.
    expect(state.edges.map(item => item.id)).toEqual(['e0', 'e1', 'e2'])
    expect(state.edges[0]).toMatchObject({ fact: '樵夫守信', validAt: 1, invalidAt: 9, expiredSeq: 42 })
    expect(state.edges[1]).toMatchObject({ invalidAt: null, expiredSeq: null, episodes: [0, 1] })
    expect(state.edges[2]).toMatchObject({ source: '樵夫', target: '短秤', relation: 'HAS_TRAIT', validAt: 9, createdSeq: 42, episodes: [1] })
    expect(state.entities.find(entity => entity.name === '短秤')).toEqual({ name: '短秤', type: '性状' })
    expect(state.episodes.at(-1)).toEqual({ id: 1, seqs: [40, 42], day: 9 })
    expect(state.last).toEqual({ episode: 1, entities: 1, added: ['e2'],
      duplicates: [{ new: '樵夫摊上卖铁', edge: 'e1' }], invalidated: [{ id: 'e0', fact: '樵夫守信', invalidAt: 9 }] })
    expect(seeded().edges[0]!.invalidAt).toBeNull()

    const view = method.render({} as never, state, '樵夫 守信 短秤 卖铁')
    expect(view).toContain('<FACTS>\n- ')
    expect(view).toContain('- 第9天在樵夫处买铁，被短秤（第9天—至今）')
    expect(view).toContain('- 樵夫守信（第1天—第9天）')
    // Valid edges come first, the expired one last.
    expect(view.indexOf('樵夫守信（')).toBeGreaterThan(view.indexOf('樵夫摊上卖铁（'))
    expect(view).toMatch(/<ENTITIES>\n.*- 樵夫（人）/)
    expect(method.dump!(state)).toMatchObject({ edges: 3, invalidEdges: 1, episodes: 2 })
  })

  it('follows the deterministic temporal rules', () => {
    const now = 99
    // An older contradicted edge expires at the new edge's start.
    const old = edge('a', 'x', 'y', 'old', 3)
    expect(applyInvalidation(edge('n', 'x', 'z', 'new', 5), [old], now)).toEqual([old])
    expect(old).toMatchObject({ invalidAt: 5, expiredSeq: now })
    // Same day: graphiti compares strictly, unless invalidateSameDay.
    const tie = edge('b', 'x', 'y', 'old', 5)
    expect(applyInvalidation(edge('n', 'x', 'z', 'new', 5), [tie], now)).toEqual([])
    expect(applyInvalidation(edge('n', 'x', 'z', 'new', 5), [tie], now, true)).toEqual([tie])
    // A contradicted edge that starts later supersedes the new one instead.
    const later = edge('c', 'x', 'y', 'later', 8)
    const fresh = edge('n', 'x', 'z', 'new', 5)
    expect(applyInvalidation(fresh, [later], now)).toEqual([])
    expect(fresh).toMatchObject({ invalidAt: 8, expiredSeq: now })
    expect(later.invalidAt).toBeNull()
    // Non-overlapping intervals and undated edges are left alone.
    const ended = edge('d', 'x', 'y', 'ended', 1, { invalidAt: 2 })
    expect(applyInvalidation(edge('n', 'x', 'z', 'new', 5), [ended], now)).toEqual([])
    expect(applyInvalidation(edge('n', 'x', 'z', 'new', null), [edge('e', 'x', 'y', 'o', 1)], now)).toEqual([])
    // An edge that arrives with an end is historical at once.
    const closed = edge('n', 'x', 'z', 'new', 2, { invalidAt: 4 })
    applyInvalidation(closed, [], now)
    expect(closed.expiredSeq).toBe(now)
  })

  it('keeps edges unresolved when the resolve output is bad, and loses only the batch when extraction fails', async () => {
    const bad = fakeIo(call => call.tag === 'extract' ? json(extraction) : 'no idea')
    const kept = await method.write!(bad.io, seeded(), batch)
    expect(bad.calls.map(call => call.tag)).toEqual(['extract', 'resolve', 'resolve'])
    expect(kept.edges).toHaveLength(4)
    expect(kept.edges.every(item => item.invalidAt === null)).toBe(true)
    expect(kept.last?.writeError).toBe('resolve: unparseable output')

    const failed = fakeIo(() => '{"edges": "oops"')
    const lost = await method.write!(failed.io, seeded(), batch)
    expect(failed.calls).toHaveLength(2)
    expect(lost.edges).toEqual(seeded().edges)
    expect(lost.episodes).toHaveLength(2)
    expect(lost.last?.writeError).toBe('extract: unparseable output')

    // No comparable edges: no resolve call at all.
    const lone = fakeIo(() => json({ entities: [], edges: [{ source: '渔夫', target: '茶', relation: 'SELLS', fact: '渔夫卖茶', valid_at: 9 }] }))
    const added = await method.write!(lone.io, seeded(), batch)
    expect(lone.calls).toHaveLength(1)
    expect(added.edges.at(-1)).toMatchObject({ fact: '渔夫卖茶', validAt: 9 })
    expect(added.entities.map(entity => entity.name)).toContain('渔夫')
  })

  it('caps invalid edges in the view and boosts edges of mentioned entities', () => {
    const edges = [
      ...Array.from({ length: 6 }, (_, i) => edge(`x${i}`, '樵夫', `旧${i}`, `樵夫旧事${i}`, i, { invalidAt: i + 1, expiredSeq: 5 })),
      edge('v', '樵夫', '铁', '樵夫卖铁', 7),
      edge('w', '渔夫', '茶', '渔夫卖茶', 7),
    ]
    const state: ZepState = { ...seeded(), edges, entities: [{ name: '樵夫', type: '人' }, { name: '渔夫', type: '人' }] }
    const view = method.render({} as never, state, '樵夫')
    expect(view.match(/（第\d天—第\d天）/g)).toHaveLength(4)
    expect(view).toContain('樵夫卖铁（第7天—至今）')
    expect(view).not.toContain('渔夫卖茶')
    // Edges of an entity named in the query are included.
    const boosted = method.render({} as never, { ...state, edges: [edge('w', '渔夫', '茶', '卖茶', 7)] }, '渔夫')
    expect(boosted).toContain('- 卖茶（第7天—至今）')
    expect(method.render({} as never, method.init(), 'x')).toBe('')
  })
})

describe('zep in AgentLoop', () => {
  it('builds the graph from evicted steps and renders FACTS within budget', async () => {
    let episodes = 0
    const memoryReply = (request: GenerateOptions) => {
      const prompt = text(request.messages.at(-1)!)
      if (prompt.includes('<CURRENT_EPISODE>')) {
        const n = episodes++
        return textResponse(json({ entities: [], edges: [{ source: 'RESULT', target: `物${n}`, relation: 'HAS', fact: `RESULT 有 物${n}`, valid_at: n, invalid_at: null }] }))
      }
      return textResponse(json({ results: [] }))
    }
    const viewTokens = 60
    const { ctx, agent, adapter } = await game(routed(steps(10), memoryReply), { mode: 'zep', memory: { recentTokens: 400, viewTokens } })
    try {
      await send(agent, 'start')
      const requests = agentRequests(adapter.requests)
      expect(episodes).toBeGreaterThan(1)
      for (const request of requests) {
        expect(views(request)).toHaveLength(1)
        expect(balanced(request)).toBe(true)
        expect(textTokens(ctx, text(views(request)[0]!))).toBeLessThanOrEqual(viewTokens + 10)
      }
      expect(text(views(requests.at(-1)!)[0]!)).toMatch(/<FACTS>\n- RESULT 有 物\d（第\d天—至今）/)
      const state = ctx.sessionProjections.stateOf(agent.session, 'dshStrataMemory') as ZepState
      expect(state.edges).toHaveLength(episodes)
      expect(dumps(agent.session).at(-1)!.state).toMatchObject({ edges: episodes, episodes })
      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(ctx.sessionProjections.stateOf(restored, 'dshStrataMemory')).toEqual(state)
    } finally { await ctx.fiber.dispose() }
  })
})
