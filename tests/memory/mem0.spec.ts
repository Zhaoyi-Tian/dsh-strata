import { describe, expect, it } from 'vitest'
import type { GenerateOptions } from '@deepseek-ai/dsh-llm'
import { mem0Method, type Mem0State } from '../../src/memory/mem0.ts'
import { RETRY_SUFFIX, toEntries, entryText } from '../../src/memory/episodes.ts'
import { textTokens } from '../../src/tokens.ts'
import { agentRequests, balanced, dumps, game, routed, send, settings, steps, text, textResponse, views } from './harness.ts'
import { fakeIo, json, step, type Call } from './fake-io.ts'

const method = mem0Method(settings({ mode: 'mem0' }))
const memory = (id: string, body: string, createdDay: number | null = 1) => ({ id, text: body, createdDay, updatedDay: null, history: [] })
const seeded = (): Mem0State => ({
  memories: [memory('m0', '樵夫守信'), memory('m1', '柳溪樵夫卖铁'), memory('m2', '渔夫在柳溪摆摊')],
  nextId: 3, day: 8, context: ['#10 [第8天] 动作：去 柳溪 → 结果：到了柳溪。'], last: null,
})
const batch = [...step(41, '找 樵夫', '第9天，你从樵夫手里买下铁，回去过秤，少了两成——他短秤。', '第9天 柳溪')]

/** Old memories as the update prompt lists them: integer id -> text. */
function listed(call: Call): Map<string, string> {
  const match = call.prompt.match(/```\n(\[.*\])\n```/)
  return new Map(match === null ? [] : (JSON.parse(match[1]!) as { id: string; text: string }[]).map(item => [item.text, item.id]))
}

describe('shared entry rendering', () => {
  it('pairs calls with results, carries the day and skips observations', () => {
    const { entries, day } = toEntries([
      ...step(5, '去 柳溪', '你走到柳溪。', '第2天 清晨'),
      ...step(7, '找 樵夫', '他短秤。'),
      { seq: 9 as never, role: 'assistant', text: '想一想' },
      ...step(10, '留下', '第3天到了。'),
    ], null)
    expect(entries.map(entryText)).toEqual([
      '#5 [第2天] 动作：去 柳溪 → 结果：你走到柳溪。',
      '#7 [第2天] 动作：找 樵夫 → 结果：他短秤。',
      '#9 [第2天] 助手：想一想',
      '#10 [第3天] 动作：留下 → 结果：第3天到了。',
    ])
    expect(day).toBe(3)
    expect(toEntries(step(1, 'x', 'y'), null).entries[0]!.day).toBeNull()
  })
})

describe('mem0 write', () => {
  it('extracts facts, maps candidates to integer ids and applies ADD / UPDATE / DELETE / NONE', async () => {
    const { io, calls } = fakeIo(call => {
      if (call.tag === 'extract') return json({ facts: ['第9天柳溪樵夫卖铁，短秤', '第9天樵夫短秤'] })
      const ids = listed(call)
      return json({ memory: [
        { id: ids.get('柳溪樵夫卖铁'), text: '柳溪樵夫卖铁，第9天短秤', event: 'UPDATE', old_memory: '柳溪樵夫卖铁' },
        { id: ids.get('樵夫守信'), text: '樵夫守信', event: 'DELETE' },
        { id: '7', text: '第9天柳溪物价上涨', event: 'ADD' },
        ...ids.has('渔夫在柳溪摆摊') ? [{ id: ids.get('渔夫在柳溪摆摊'), text: '渔夫在柳溪摆摊', event: 'NONE' }] : [],
        { id: '99', text: '幻觉', event: 'UPDATE' },
      ] })
    })
    const state = await method.write!(io, seeded(), batch)
    expect(calls.map(call => call.tag)).toEqual(['extract', 'update'])
    expect(calls[0]!.prompt).toBe('【前文】\n#10 [第8天] 动作：去 柳溪 → 结果：到了柳溪。\n【新内容】\n#41 [第9天] 动作：找 樵夫 → 结果：第9天，你从樵夫手里买下铁，回去过秤，少了两成——他短秤。')
    expect(calls[0]!.system).toContain('{"facts": []}')
    // Only integer ids reach the model.
    expect(calls[1]!.prompt).not.toMatch(/"m\d"/)
    expect([...listed(calls[1]!).values()].every(id => /^\d+$/.test(id))).toBe(true)
    expect(state.memories.map(item => [item.id, item.text])).toEqual([
      ['m1', '柳溪樵夫卖铁，第9天短秤'], ['m2', '渔夫在柳溪摆摊'], ['m3', '第9天柳溪物价上涨'],
    ])
    expect(state.memories[0]).toMatchObject({ createdDay: 1, updatedDay: 9, history: ['柳溪樵夫卖铁'] })
    expect(state.memories[2]).toMatchObject({ createdDay: 9, updatedDay: null })
    expect(state.nextId).toBe(4)
    expect(state.day).toBe(9)
    expect(state.context.at(-1)).toMatch(/^#41 \[第9天\]/)
    expect(state.last).toMatchObject({
      seqs: [40, 42], facts: ['第9天柳溪樵夫卖铁，短秤', '第9天樵夫短秤'],
      ops: [
        { event: 'UPDATE', id: 'm1', text: '柳溪樵夫卖铁，第9天短秤', old: '柳溪樵夫卖铁' },
        { event: 'DELETE', id: 'm0', text: '樵夫守信' },
        { event: 'ADD', id: 'm3', text: '第9天柳溪物价上涨' },
      ],
      writeError: 'update: unknown ids (UPDATE 99)',
    })
    expect(method.dump!(state)).toEqual({ memories: 3, day: 9, last: state.last })
  })

  it('adds everything to an empty store and skips the update call when nothing is extracted', async () => {
    const empty = method.init()
    const { io, calls } = fakeIo(call => call.tag === 'extract' ? json({ facts: ['A'] })
      : json({ memory: [{ id: '0', text: '第9天樵夫短秤', event: 'ADD' }] }))
    const state = await method.write!(io, empty, batch)
    expect(calls[1]!.prompt).toContain('当前记忆为空。')
    expect(state.memories.map(item => item.text)).toEqual(['第9天樵夫短秤'])
    const none = fakeIo(() => json({ facts: [] }))
    const unchanged = await method.write!(none.io, state, step(50, '不做', '无事。'))
    expect(none.calls).toHaveLength(1)
    expect(unchanged.memories).toEqual(state.memories)
    expect(unchanged.last).toMatchObject({ facts: [], ops: [] })
  })

  it('retries bad JSON once, then records writeError without crashing', async () => {
    const flaky = fakeIo((call, i) => i === 0 ? 'not json' : call.tag === 'extract' ? json({ facts: ['F'] }) : json({ memory: [{ id: '0', text: 'F', event: 'ADD' }] }))
    const recovered = await method.write!(flaky.io, method.init(), batch)
    expect(flaky.calls[1]!.prompt.endsWith(RETRY_SUFFIX)).toBe(true)
    expect(recovered.memories).toHaveLength(1)
    expect(recovered.last?.writeError).toBeUndefined()

    const broken = fakeIo(() => 'sorry, no')
    const failed = await method.write!(broken.io, seeded(), batch)
    expect(broken.calls).toHaveLength(2)
    expect(failed.memories).toEqual(seeded().memories)
    expect(failed.last?.writeError).toBe('extract: unparseable output')
    expect(failed.day).toBe(9)

    const thrown = fakeIo(call => call.tag === 'extract' ? json({ facts: ['F'] }) : new Error('network down'))
    const lost = await method.write!(thrown.io, seeded(), batch)
    expect(thrown.calls.map(call => call.tag)).toEqual(['extract', 'update', 'update'])
    expect(lost.last?.writeError).toBe('update: network down')
    expect(lost.memories).toEqual(seeded().memories)
  })

  it('renders the top-k memories for the query with their days', () => {
    const state = { ...seeded(), memories: [...seeded().memories, { ...memory('m3', '白垩渡货郎卖茶', 2), updatedDay: 5 }] }
    const view = method.render({} as never, state, '去 白垩渡 找 货郎')
    expect(view).toBe('相关记忆：\n- 白垩渡货郎卖茶（第2天记，第5天改）')
    expect(method.render({} as never, state, '樵夫')).toContain('- 樵夫守信（第1天记）')
    expect(method.render({} as never, method.init(), 'x')).toBe('')
    const few = mem0Method(settings({ mode: 'mem0', mem0: { topK: 1 } }))
    expect(few.render({} as never, state, '樵夫 柳溪').split('\n')).toHaveLength(2)
  })
})

describe('mem0 in AgentLoop', () => {
  it('writes evicted steps, shows facts in the view within budget, dumps ops and survives replay', async () => {
    let facts = 0
    const memoryReply = (request: GenerateOptions) => {
      const prompt = text(request.messages.at(-1)!)
      if (request.messages[0]!.role === 'system') {
        expect(text(request.messages[0]!)).toContain('GAME RULES')
        return textResponse(json({ facts: [`RESULT 记忆 ${facts++}`] }))
      }
      const fact = JSON.parse(prompt.match(/```\n(\[".*"\])\n```/)![1]!) as string[]
      return textResponse(json({ memory: fact.map(body => ({ id: 'new', text: body, event: 'ADD' })) }))
    }
    const viewTokens = 40
    const { ctx, agent, adapter } = await game(routed(steps(10), memoryReply), { mode: 'mem0', memory: { recentTokens: 400, viewTokens } })
    try {
      await send(agent, 'start')
      const requests = agentRequests(adapter.requests)
      expect(facts).toBeGreaterThan(1)
      for (const request of requests) {
        expect(views(request)).toHaveLength(1)
        expect(balanced(request)).toBe(true)
        expect(textTokens(ctx, text(views(request)[0]!))).toBeLessThanOrEqual(viewTokens + 10)
      }
      expect(text(views(requests.at(-1)!)[0]!)).toMatch(/RESULT 记忆 \d/)
      const records = dumps(agent.session)
      expect(records.every(record => record.mode === 'mem0' && record.recentTokens <= 400)).toBe(true)
      const written = records.filter(record => record.evicted.length > 0)
      expect(written.length).toBe(facts)
      expect(written.at(-1)!.state).toMatchObject({ memories: facts, last: { ops: [{ event: 'ADD' }] } })
      const state = ctx.sessionProjections.stateOf(agent.session, 'dshStrataMemory') as Mem0State
      expect(state.memories).toHaveLength(facts)
      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(ctx.sessionProjections.stateOf(restored, 'dshStrataMemory')).toEqual(state)
    } finally { await ctx.fiber.dispose() }
  })

  it('has spec defaults', () => {
    expect(settings({}).mem0).toEqual({ contextItems: 10, similar: 10, maxCandidates: 30, topK: 10, maxChars: 200 })
  })
})
