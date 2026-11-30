import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { amemMethod, type AmemNote, type AmemState } from '../../src/memory/amem.ts'
import { textTokens } from '../../src/tokens.ts'
import { agentRequests, balanced, dumps, game, routed, send, settings, steps, text, textResponse, views } from './harness.ts'
import { fakeIo, json, step, type Call } from './fake-io.ts'

const method = amemMethod(settings({ mode: 'amem' }))
const note = (id: string, content: string, extra: Partial<AmemNote> = {}): AmemNote =>
  ({ id, seq: 1, day: 2, content, keywords: [], context: `${content}的背景`, tags: ['旧'], links: [], history: [], ...extra })
const seeded = (): AmemState => ({
  notes: [note('n0', '动作：去 柳溪 → 结果：樵夫摊上卖铁'), note('n1', '动作：找 渔夫 → 结果：渔夫卖茶')],
  nextId: 2, day: 2, last: null,
})
const batch = step(41, '找 樵夫', '第9天，你从樵夫手里买下铁，他短秤。', '第9天 柳溪')
const neighbourIds = (call: Call) => [...call.prompt.matchAll(/^memory id:(n\d+)\t/gm)].map(match => match[1]!)
const analysis = (n: number) => json({ notes: Array.from({ length: n }, (_, i) => ({ keywords: ['樵夫', '铁', `k${i}`], context: `樵夫短秤 ${i}`, tags: ['交易', '樵夫', '短秤'] })) })

describe('amem write', () => {
  it('builds notes, links both ways and evolves neighbours in order', async () => {
    let order: string[] = []
    const { io, calls } = fakeIo(call => {
      if (call.tag === 'analyze') return analysis(1)
      order = neighbourIds(call)
      return json({
        should_evolve: true, actions: ['strengthen', 'update_neighbor'], suggested_connections: ['n0', 'n77'],
        tags_to_update: ['樵夫', '短秤', '柳溪', 'a', 'b', 'c', 'd'],
        new_context_neighborhood: order.map(id => `${id} 新背景`),
        new_tags_neighborhood: order.map(id => [`${id}-tag`]),
      })
    })
    const state = await method.write!(io, seeded(), batch)
    expect(calls.map(call => call.tag)).toEqual(['analyze', 'evolve'])
    expect(calls[0]!.prompt).toContain('[1] 动作：找 樵夫 → 结果：第9天，你从樵夫手里买下铁，他短秤。')
    expect(calls[1]!.prompt).toContain('邻居数量是 2。')
    expect([...order].sort()).toEqual(['n0', 'n1'])
    const [n0, n1, n2] = state.notes
    expect(n2).toMatchObject({ id: 'n2', seq: 41, day: 9, keywords: ['樵夫', '铁', 'k0'], context: '樵夫短秤 0', links: ['n0'] })
    // tags_to_update replaces the new note's tags, capped at maxTagsPerNote.
    expect(n2!.tags).toEqual(['樵夫', '短秤', '柳溪', 'a', 'b', 'c'])
    expect(n0).toMatchObject({ links: ['n2'], context: 'n0 新背景', tags: ['n0-tag'] })
    expect(n0!.history).toEqual([{ seq: 41, context: '动作：去 柳溪 → 结果：樵夫摊上卖铁的背景', tags: ['旧'] }])
    expect(n1).toMatchObject({ context: 'n1 新背景', tags: ['n1-tag'], links: [] })
    expect(state.last).toEqual({ seqs: [40, 42], added: ['n2'], links: [['n2', 'n0']], evolved: order, calls: 1 })
    expect(state.day).toBe(9)
    expect(method.dump!(state)).toEqual({ notes: 3, links: 1, day: 9, last: state.last })
  })

  it('applies only min(neighbours, new_tags_neighborhood) updates and respects should_evolve', async () => {
    const short = fakeIo(call => call.tag === 'analyze' ? analysis(1) : json({
      should_evolve: true, actions: ['update_neighbor'], suggested_connections: [], tags_to_update: [],
      new_context_neighborhood: ['甲', '乙'], new_tags_neighborhood: [['t']],
    }))
    const state = await method.write!(short.io, seeded(), batch)
    const first = neighbourIds(short.calls[1]!)[0]!
    expect(state.last?.evolved).toEqual([first])
    expect(state.notes.find(item => item.id === first)).toMatchObject({ context: '甲', tags: ['t'] })
    expect(state.notes.filter(item => item.context === '乙')).toHaveLength(0)

    const no = fakeIo(call => call.tag === 'analyze' ? analysis(1) : json({ should_evolve: 'False', actions: ['strengthen'], suggested_connections: ['n0'] }))
    const unchanged = await method.write!(no.io, seeded(), batch)
    expect(unchanged.notes.slice(0, 2)).toEqual(seeded().notes)
    expect(unchanged.notes[2]!.links).toEqual([])
  })

  it('processes a batch note by note, the first note of an empty store without an evolution call', async () => {
    const { io, calls } = fakeIo(call => call.tag === 'analyze' ? analysis(2)
      : json({ should_evolve: true, actions: ['strengthen'], suggested_connections: neighbourIds(call), tags_to_update: [] }))
    const state = await method.write!(io, method.init(), [...step(1, '找 樵夫', '樵夫卖铁'), ...step(3, '找 樵夫', '樵夫又卖铁')])
    expect(calls.map(call => call.tag)).toEqual(['analyze', 'evolve'])
    expect(state.notes.map(item => [item.id, item.links])).toEqual([['n0', ['n1']], ['n1', ['n0']]])
    expect(state.notes[1]!.tags).toEqual(['交易', '樵夫', '短秤'])
  })

  it('keeps notes with empty metadata when analysis fails, and records evolution failures', async () => {
    const { io, calls } = fakeIo(call => call.tag === 'analyze' ? 'garbage' : new Error('timeout'))
    const state = await method.write!(io, seeded(), batch)
    expect(calls.map(call => call.tag)).toEqual(['analyze', 'analyze', 'evolve', 'evolve'])
    expect(state.notes[2]).toMatchObject({ content: '动作：找 樵夫 → 结果：第9天，你从樵夫手里买下铁，他短秤。', keywords: [], context: '', tags: [], links: [] })
    expect(state.last?.writeError).toBe('analyze: unparseable output; n2 evolve: timeout')
    expect(state.notes.slice(0, 2)).toEqual(seeded().notes)
  })

  it('renders the top-k notes plus a capped one-hop link expansion', () => {
    const notes = [
      note('n0', '樵夫卖铁', { links: ['n1', 'n2', 'n3'] }),
      note('n1', '渔夫卖茶', { links: ['n0'] }),
      note('n2', '乞丐卖盐', { links: ['n0'] }),
      note('n3', '绣娘卖布', { links: ['n0'] }),
    ]
    const state: AmemState = { notes, nextId: 4, day: 2, last: null }
    const view = method.render({} as never, state, '樵夫')
    expect(view.split('\n')).toEqual([
      '相关笔记：',
      '[#n0 第2天] 樵夫卖铁｜背景：樵夫卖铁的背景｜关联：#n1 #n2 #n3',
      '关联笔记：',
      '[#n1 第2天] 渔夫卖茶｜背景：渔夫卖茶的背景｜关联：#n0',
      '[#n2 第2天] 乞丐卖盐｜背景：乞丐卖盐的背景｜关联：#n0',
      '[#n3 第2天] 绣娘卖布｜背景：绣娘卖布的背景｜关联：#n0',
    ])
    const capped = amemMethod(settings({ mode: 'amem', amem: { linkExpand: 1 } })).render({} as never, state, '樵夫')
    expect(capped.split('\n')).toHaveLength(4)
    expect(method.render({} as never, state, '无关')).toBe('')
  })
})

describe('amem in AgentLoop', () => {
  it('writes notes from evicted steps and shows them within budget', async () => {
    let notes = 0
    const memoryReply = (request: GenerateOptions) => {
      const prompt = text(request.messages.at(-1)!)
      if (prompt.startsWith('请对下面每段内容')) {
        const n = [...prompt.matchAll(/^\[\d+\] /gm)].length
        notes += n
        return textResponse(analysis(n))
      }
      return textResponse(json({ should_evolve: true, actions: ['strengthen'], suggested_connections: neighbourIds({ prompt } as Call).slice(0, 1), tags_to_update: [] }))
    }
    const viewTokens = 80
    const { ctx, agent, adapter } = await game(routed(steps(10), memoryReply), { mode: 'amem', memory: { recentTokens: 400, viewTokens } })
    try {
      await send(agent, 'start')
      const requests = agentRequests(adapter.requests)
      for (const request of requests) {
        expect(views(request)).toHaveLength(1)
        expect(balanced(request)).toBe(true)
        expect(textTokens(ctx, text(views(request)[0]!))).toBeLessThanOrEqual(viewTokens + 10)
      }
      expect(text(views(requests.at(-1)!)[0]!)).toMatch(/相关笔记：\n\[#n\d+\] 动作：work/)
      const state = ctx.sessionProjections.stateOf(agent.session, 'dshStrataMemory') as AmemState
      expect(notes).toBeGreaterThan(1)
      expect(state.notes).toHaveLength(notes)
      expect(state.notes.some(item => item.links.length > 0)).toBe(true)
      expect(dumps(agent.session).at(-1)!.state).toMatchObject({ notes })
      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(ctx.sessionProjections.stateOf(restored, 'dshStrataMemory')).toEqual(state)
    } finally { await ctx.fiber.dispose() }
  })
})
