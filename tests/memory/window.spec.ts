import { describe, expect, it } from 'vitest'
import { rawWindowConfig, totalTokens } from '../../src/memory/window.ts'
import { balanced, dumps, game, send, settings, steps, views, text } from './harness.ts'

describe('window equal budget', () => {
  it('gives the raw window recent + view + live and scales the eviction target', () => {
    const config = settings({ mode: 'window' })
    expect(config.window.recentTokens ?? null).toBeNull()
    expect(totalTokens(config)).toBe(8192)
    expect(rawWindowConfig(config, 8192, { viewTokens: 0, liveTokens: 0 }).memory)
      .toMatchObject({ recentTokens: 8192, evictToTokens: 4096, viewTokens: 0, liveTokens: 0 })
    const custom = settings({ memory: { recentTokens: 1000, evictToTokens: 250 } })
    expect(rawWindowConfig(custom, 4000, { viewTokens: 0, liveTokens: 0 }).memory.evictToTokens).toBe(1000)
  })

  it('keeps the raw window under the whole budget, above memory.recentTokens', async () => {
    const memory = { recentTokens: 200, viewTokens: 120, liveTokens: 80 }
    const { ctx, agent, adapter } = await game(steps(10), { mode: 'window', memory })
    try {
      await send(agent, 'start the game')
      for (const request of adapter.requests) {
        expect(balanced(request)).toBe(true)
        expect(views(request).map(text)).toEqual(['<memory>\n</memory>'])
      }
      const records = dumps(agent.session)
      expect(records.every(record => record.recentTokens <= 400)).toBe(true)
      expect(records.some(record => record.recentTokens > 200)).toBe(true)
      const evictions = records.filter(record => record.evicted.length > 0)
      expect(evictions.length).toBeGreaterThan(0)
      expect(evictions.every(record => record.recentTokens <= 200)).toBe(true)
      expect(records.every(record => record.state === null && record.live === '')).toBe(true)
    } finally { await ctx.fiber.dispose() }
  })

  it('takes an explicit window.recentTokens', async () => {
    const { ctx, agent } = await game(steps(10), { mode: 'window', window: { recentTokens: 300 } })
    try {
      await send(agent, 'start the game')
      const records = dumps(agent.session)
      expect(records.some(record => record.evicted.length > 0)).toBe(true)
      expect(records.every(record => record.recentTokens <= 300)).toBe(true)
    } finally { await ctx.fiber.dispose() }
  })
})
