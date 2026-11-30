import { describe, expect, it } from 'vitest'
import { createMessage, createToolResultMessage, createUserMessage, ToolCallId, type GenerateOptions } from '@deepseek-ai/dsh-llm'
import { defineTool } from '@deepseek-ai/dsh-tools'
import { Config } from '../../src/index.ts'
import { MODES } from '../../src/config.ts'
import { evictionSpan, fitTokens, type MemoryMethod } from '../../src/memory/core.ts'
import { parseJsonBlock } from '../../src/memory/llm.ts'
import { REGISTRY } from '../../src/memory/registry.ts'
import { sessionFor, TEXT_OUTPUT } from '../../src/tools.ts'
import { textTokens } from '../../src/tokens.ts'
import { agentRequests, balanced, dumps, FILLER, game, harness, routed, send, settings, steps, text, textResponse,
  toolCallResponse, views, withMethod } from './harness.ts'

describe('memory config and registry', () => {
  it('adds the memory modes with shared and per-mode defaults', () => {
    for (const mode of MODES) expect(Config({ mode }).mode).toBe(mode)
    expect(settings({}).memory).toEqual({ recentTokens: 6144, evictToTokens: 3072, viewTokens: 1536, liveTokens: 512, topK: 8, maxOutputTokens: null })
    expect(settings({ memory: { recentTokens: 1001 } }).memory.evictToTokens).toBe(500)
    expect(settings({ memory: { recentTokens: 1000, evictToTokens: 0 } }).memory.evictToTokens).toBe(0)
    expect(() => settings({ memory: { recentTokens: 1000, evictToTokens: 1000 } })).toThrow('evictToTokens < recentTokens')
    expect(settings({ memory: { maxOutputTokens: null } }).memory.maxOutputTokens).toBeNull()
    expect(settings({ mode: 'cogmem' }).cogmem.ablate).toEqual({ goals: true, source: true, time: true, belief: true, consolidate: true, beliefMode: 'tool' })
    expect(() => Config({ memory: { recentTokens: 0 } })).toThrow()
    expect(Object.keys(REGISTRY).sort()).toEqual([...MODES].sort())
  })

  it.each(['mask', 'rag', 'mem0', 'zep', 'memgpt', 'genagent', 'amem', 'hipporag'] as const)(
    'reports %s as not implemented yet', async mode => {
      const { ctx } = await harness([], { mode: 'full' })
      try {
        expect(() => REGISTRY[mode](ctx, settings({ mode }))).toThrow(`mode ${mode} not implemented yet`)
      } finally { await ctx.fiber.dispose() }
    })
})

describe('memory core in AgentLoop', () => {
  it('window mode keeps recent items under budget with one view per request', async () => {
    const recentTokens = 400
    const { ctx, agent, adapter } = await game(steps(8), { mode: 'window', memory: { recentTokens } })
    try {
      await send(agent, 'start the game')
      expect(adapter.requests).toHaveLength(9)
      for (const request of adapter.requests) {
        expect(views(request)).toHaveLength(1)
        expect(text(request.messages[0]!)).toBe('GAME RULES')
        expect(request.messages[1]).toBe(views(request)[0])
        expect(text(views(request)[0]!)).toBe('<memory>\n</memory>')
        expect(balanced(request)).toBe(true)
      }
      const last = JSON.stringify(adapter.requests.at(-1)!.messages)
      expect(last).not.toContain('start the game')
      expect(last).not.toContain('RESULT-0')
      expect(last).toContain('RESULT-7')
      expect(last).toContain('observation 8')
      const records = dumps(agent.session)
      expect(records).toHaveLength(9)
      expect(records.every(record => record.mode === 'window' && record.recentTokens <= recentTokens)).toBe(true)
      // Hysteresis: each eviction goes down to evictToTokens (half), so evictions are spaced out.
      const evictions = records.filter(record => record.evicted.length > 0)
      expect(evictions.length).toBeGreaterThan(0)
      expect(evictions.length).toBeLessThan(records.length - 4)
      expect(evictions.every(record => record.recentTokens <= recentTokens / 2)).toBe(true)
      // Between evictions every request extends the previous one, so the prompt prefix stays cacheable.
      for (let i = 1; i < records.length; i += 1) {
        const previous = adapter.requests[i - 1]!.messages
        if (records[i]!.evicted.length === 0) expect(adapter.requests[i]!.messages.slice(0, previous.length)).toEqual(previous)
      }
      expect(agent.session.snapshotEvents().filter(event => event.type === 'compaction/prune').length).toBeGreaterThan(0)
      // Native replay reconstructs the same surface.
      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(restored.deriveMessages()).toEqual(agent.session.deriveMessages())
    } finally { await ctx.fiber.dispose() }
  })

  it('evicts nothing below budget and leaves full, summary and notes without a view', async () => {
    for (const mode of ['full', 'summary', 'notes'] as const) {
      const { ctx, agent, adapter } = await game(steps(2), { mode })
      try {
        await send(agent, 'start')
        expect(adapter.requests.every(request => views(request).length === 0)).toBe(true)
        expect(dumps(agent.session)).toHaveLength(0)
      } finally { await ctx.fiber.dispose() }
    }
    const { ctx, agent, adapter } = await game(steps(2), { mode: 'window' })
    try {
      await send(agent, 'start')
      expect(JSON.stringify(adapter.requests.at(-1)!.messages)).toContain('start')
      expect(dumps(agent.session).every(record => record.evicted.length === 0)).toBe(true)
    } finally { await ctx.fiber.dispose() }
  })

  it('never splits a tool call from its results, nor evicts the newest step', async () => {
    const { ctx, agent } = await harness([], { mode: 'full' })
    try {
      const session = agent.session
      session.append('step/start', { turn: 1, step: 1 })
      const user = (body: string) => session.append('user/message', createUserMessage({ content: [{ type: 'text', text: body }], source: { kind: 'user' } }), { surfaceOp: 'append' })
      const assistant = (ids: string[], body = '') => session.append('assistant/message', {
        turn: 1, step: 1, stream: [],
        message: createMessage({ role: 'assistant', content: [
          ...body ? [{ type: 'text' as const, text: body }] : [],
          ...ids.map(id => ({ type: 'tool-call' as const, id: ToolCallId(id), name: 'work', arguments: '{}' })),
        ], source: { kind: 'model', provider: 'mock', model: 'mock' } }),
      }, { surfaceOp: 'append' })
      const result = (id: string) => session.append('tool/result', {
        turn: 1, step: 1, message: createToolResultMessage({ callId: ToolCallId(id), content: [{ type: 'text', text: FILLER }], isError: false }),
      }, { surfaceOp: 'append' })
      const seqs = [user(FILLER), assistant(['a', 'b']), result('a'), result('b'), assistant(['c']), result('c')].map(event => event.seq)
      // A one-token budget still keeps the newest step and cuts only after both results of the first call.
      expect(evictionSpan(ctx, session, seqs, 1)).toEqual(seqs.slice(0, 4))
      expect(evictionSpan(ctx, session, seqs.slice(0, 3), 1)).toEqual(seqs.slice(0, 1))
      expect(evictionSpan(ctx, session, seqs, 1_000_000)).toEqual([])
      expect(evictionSpan(ctx, session, seqs.slice(4), 1)).toEqual([])
      // Over budget, eviction continues down to the target.
      const total = ctx.tokenMeter.measure(session).nodes.reduce((sum, node) => sum + node.tokens, 0)
      expect(evictionSpan(ctx, session, seqs, total - 1)).toEqual(seqs.slice(0, 1))
      expect(evictionSpan(ctx, session, seqs, total - 1, 1)).toEqual(seqs.slice(0, 4))
    } finally { await ctx.fiber.dispose() }
  })

  it('writes evicted items through an audited call, persists state, serves tools and survives replay', async () => {
    type State = { facts: string[]; pinned: string[] }
    const method: MemoryMethod<State> = {
      name: 'test',
      init: () => ({ facts: [], pinned: [] }),
      async write(io, state, evicted) {
        const reply = parseJsonBlock(await io.llm({ system: 'extract', prompt: evicted.map(item => `${item.role}:${item.tool ?? item.source ?? ''}:${item.text}`).join('\n'), tag: 'extract' }))
        return { ...state, facts: [...state.facts, ...(reply as { facts: string[] }).facts] }
      },
      render: (_io, state, query) => { queries.push(query); return [...state.pinned, ...state.facts].join('\n') },
      tools: store => [defineTool({
        name: 'pin', description: 'pin', parameters: { text: { type: 'string', required: true } }, output: TEXT_OUTPUT,
        async execute({ text }, exec) {
          const session = sessionFor(exec)
          store.set(session, { ...store.get(session), pinned: [...store.get(session).pinned, text] })
          return 'pinned'
        },
      })],
      dump: state => ({ facts: state.facts.length }),
    }
    let writes = 0
    const prompts: string[] = []
    const queries: string[] = []
    const agentScript = [toolCallResponse('p', 'pin', { text: 'PINNED' }), ...steps(8)]
    const { ctx, agent, adapter } = await game(routed(agentScript, request => {
      prompts.push(text(request.messages.at(-1)!))
      expect(request.tools).toBeUndefined()
      expect(request.messages.map(message => message.role)).toEqual(['system', 'user'])
      return textResponse(`Here you go:\n\`\`\`json\n{"facts": ["FACT-${writes++}"]}\n\`\`\``)
    }), { mode: 'full' })
    try {
      await withMethod(ctx, method, { memory: { recentTokens: 400 } })
      await send(agent, 'start the game')
      expect(writes).toBeGreaterThan(0)
      expect(prompts[0]).toContain('user:user:start the game')
      expect(prompts.join('\n')).toMatch(/tool:work:RESULT-0/)
      expect(prompts.join('\n')).toMatch(/assistant::work\(\{"i":0\}\)/)
      const requests = agentRequests(adapter.requests)
      const last = text(views(requests.at(-1)!)[0]!)
      expect(last).toContain('PINNED')
      expect(last).toContain('FACT-0')
      // Rendered on the first step and on each eviction, with the latest tool result and observation as query.
      expect(queries.length).toBe(1 + writes)
      expect(queries.slice(1).every(query => /RESULT-\d/.test(query) && /observation \d/.test(query))).toBe(true)
      for (const request of requests) expect(views(request)).toHaveLength(1)
      const events = agent.session.snapshotEvents()
      expect(events.filter(event => event.type === 'plugin:dsh-strata/memory-request')).toHaveLength(writes)
      expect(events.filter(event => event.type === 'plugin:dsh-strata/memory-response')).toHaveLength(writes)
      const state = ctx.sessionProjections.stateOf(agent.session, 'dshStrataMemory') as State
      expect(state.facts).toHaveLength(writes)
      expect(dumps(agent.session).at(-1)).toMatchObject({ mode: 'test', state: { facts: writes } })
      const restored = ctx.sessions.create(undefined, { seed: events })
      expect(ctx.sessionProjections.stateOf(restored, 'dshStrataMemory')).toEqual(state)
    } finally { await ctx.fiber.dispose() }
  })

  it('keeps the view byte-identical until the next eviction, even when tools change the state', async () => {
    const method: MemoryMethod<number> = {
      name: 'counter', init: () => 0, render: (_io, state) => `count ${state}`,
      tools: store => [defineTool({
        name: 'bump', description: 'bump', parameters: {}, output: TEXT_OUTPUT,
        async execute(_args, exec) { store.set(sessionFor(exec), store.get(sessionFor(exec)) + 1); return 'ok' },
      })],
    }
    const { ctx, agent, adapter } = await game([toolCallResponse('a', 'bump', {}), toolCallResponse('b', 'bump', {}), ...steps(6)], { mode: 'full' })
    try {
      await withMethod(ctx, method, { memory: { recentTokens: 400 } })
      await send(agent, 'go')
      const shown = adapter.requests.map(request => text(views(request)[0]!))
      const first = dumps(agent.session).findIndex(record => record.evicted.length > 0)
      expect(first).toBeGreaterThan(2)
      expect(shown.slice(0, first)).toEqual(Array(first).fill('<memory>\ncount 0\n</memory>'))
      expect(shown.slice(first).every(view => view === '<memory>\ncount 2\n</memory>')).toBe(true)
      expect(dumps(agent.session).map(record => record.view)).toEqual(shown)
    } finally { await ctx.fiber.dispose() }
  })

  it('puts fresh live text at the tail of every request, keeping one copy on the surface', async () => {
    const bump = (id: string) => toolCallResponse(id, 'bump', {})
    const method: MemoryMethod<number> = {
      name: 'goals', init: () => 0, render: (_io, state) => `view ${state}`, live: (_io, state) => `goal ${state}`,
      tools: store => [defineTool({
        name: 'bump', description: 'bump', parameters: {}, output: TEXT_OUTPUT,
        async execute(_args, exec) { store.set(sessionFor(exec), store.get(sessionFor(exec)) + 1); return 'ok' },
      })],
    }
    const work = (i: number) => toolCallResponse(`c${i}`, 'work', { i })
    const { ctx, agent, adapter } = await game([bump('a'), work(0), work(1), bump('b'), ...[2, 3, 4, 5, 6].map(work), textResponse('done')], { mode: 'full' })
    try {
      await withMethod(ctx, method, { memory: { recentTokens: 400 } })
      await send(agent, 'go')
      const live = (request: GenerateOptions) => request.messages.filter(message => text(message).startsWith('<memory-live>'))
      for (const request of adapter.requests) expect(live(request)).toHaveLength(1)
      expect(adapter.requests.map(request => text(live(request)[0]!))).toEqual(
        [0, 1, 1, 1, 2, 2, 2, 2, 2, 2].map(n => `<memory-live>\ngoal ${n}\n</memory-live>`))
      const records = dumps(agent.session)
      expect(records.map(record => record.live)).toEqual(adapter.requests.map(request => text(live(request)[0]!)))
      expect(records.some(record => record.evicted.length > 0)).toBe(true)
      for (let i = 1; i < records.length; i += 1) {
        if (records[i]!.evicted.length > 0) continue
        // Live text is last, after this step's input; everything before the old copy is unchanged.
        const request = adapter.requests[i]!.messages
        expect(request.at(-1)).toBe(live(adapter.requests[i]!)[0])
        // After a work step the new observation precedes it; a bump leaves the observation unchanged.
        if (text(request.at(-2)!) !== 'ok') expect(text(request.at(-2)!)).toMatch(/observation \d$/)
        const previous = adapter.requests[i - 1]!.messages.slice(0, -1)
        expect(request.slice(0, previous.length)).toEqual(previous)
      }
      const liveNodes = agent.session.surface.nodes.filter(seq => {
        const event = agent.session.eventAt(seq)
        return event?.type === 'user/message' && event.data.source.kind === 'memory-live'
      })
      expect(liveNodes).toHaveLength(1)
      expect(agent.session.deriveMessages().filter(message => text(message).startsWith('<memory-live>'))).toHaveLength(1)
      const restored = ctx.sessions.create(undefined, { seed: agent.session.snapshotEvents() })
      expect(restored.deriveMessages()).toEqual(agent.session.deriveMessages())
    } finally { await ctx.fiber.dispose() }
  })

  it('cuts the view to memory.viewTokens', async () => {
    const lines = Array.from({ length: 200 }, (_, i) => `line ${i} ${FILLER}`)
    const { ctx, agent, adapter } = await harness([textResponse('done')], { mode: 'full' })
    try {
      await withMethod(ctx, { name: 'long', init: () => null, render: () => lines.join('\n') }, { memory: { viewTokens: 300 } })
      await send(agent, 'go')
      const view = text(views(adapter.requests[0]!)[0]!)
      expect(view).toContain('line 0 ')
      expect(view).not.toContain('line 199')
      expect(textTokens(ctx, view.slice('<memory>\n'.length, -'\n</memory>'.length))).toBeLessThanOrEqual(300)
      expect(fitTokens(ctx, 'short', 300)).toBe('short')
      expect(fitTokens(ctx, FILLER, 0)).toBe('')
    } finally { await ctx.fiber.dispose() }
  })
})

describe('parseJsonBlock', () => {
  it('reads fenced, bare and embedded JSON and gives undefined otherwise', () => {
    expect(parseJsonBlock('```json\n{"a": 1}\n```')).toEqual({ a: 1 })
    expect(parseJsonBlock('[1, 2]')).toEqual([1, 2])
    expect(parseJsonBlock('Result: {"ops": [{"op": "ADD"}]} done.')).toEqual({ ops: [{ op: 'ADD' }] })
    expect(parseJsonBlock('```\n[{"x": "y"}]\n```')).toEqual([{ x: 'y' }])
    expect(parseJsonBlock('no json here')).toBeUndefined()
    expect(parseJsonBlock('{broken')).toBeUndefined()
  })
})
