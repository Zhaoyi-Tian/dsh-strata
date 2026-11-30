import { describe, expect, it } from 'vitest'
import { SessionSeq } from '@deepseek-ai/dsh-session'
import type { EvictedItem } from '../../src/memory/core.ts'
import { toPassages, passageText, lastDay } from '../../src/memory/passages.ts'
import { renderRag, RAG_HEADER, type RagState } from '../../src/memory/rag.ts'
import { agentRequests, balanced, dumps, send, text, views } from './harness.ts'
import { fakeIo, strataGame, strataSteps } from './strata-game.ts'

const item = (seq: number, role: EvictedItem['role'], body: string, extra: Partial<EvictedItem> = {}): EvictedItem =>
  ({ seq: SessionSeq(seq), role, text: body, ...extra })

describe('passages (§0.1)', () => {
  it('pairs each call with its result and dates it by the day in force when acting', () => {
    const { passages, day } = toPassages([
      item(1, 'user', '开始游戏', { source: 'user' }),
      item(2, 'user', '第 2 天，你在石门醒来。', { source: 'runtime-context' }),
      item(3, 'assistant', '去柳溪看看\nstrata_step({"action":"去 柳溪"})'),
      item(4, 'tool', '你沿着田埂走到柳溪。\n绣娘的摊上摆着铁。', { tool: 'strata_step' }),
      item(5, 'assistant', 'strata_step({"action":"找 樵夫"})'),
      item(6, 'tool', '你从樵夫手里买下铁，他短秤。\n第 3 天，你在柳溪醒来。', { tool: 'strata_step' }),
      item(7, 'assistant', 'other({"x":1})'),
      item(8, 'tool', 'ok', { tool: 'other' }),
    ], null)
    expect(passages.map(passageText)).toEqual([
      '#1 用户：开始游戏',
      '#3 [第2天] 动作：去 柳溪 → 结果：你沿着田埂走到柳溪。 绣娘的摊上摆着铁。',
      '#5 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，他短秤。 第 3 天，你在柳溪醒来。',
      '#7 [第3天] 动作：other({"x":1}) → 结果：ok',
    ])
    expect(day).toBe(3)
    expect(lastDay('第 1 天 … 第12天')).toBe(12)
    expect(lastDay('nothing')).toBeUndefined()
  })
})

describe('rag mode', () => {
  it('chunks evicted steps without model calls and shows the relevant ones in time order within budget', async () => {
    const { ctx, agent, adapter } = await strataGame(strataSteps(10), { mode: 'rag', memory: { recentTokens: 500, viewTokens: 300, topK: 3 } })
    try {
      await send(agent, 'start the game')
      expect(agentRequests(adapter.requests)).toHaveLength(adapter.requests.length)
      const records = dumps(agent.session)
      const last = records.at(-1)!.state as { chunks: number; lastAdded: number[] }
      expect(last.chunks).toBeGreaterThan(3)
      expect(records.filter(record => record.evicted.length > 0).length).toBeGreaterThan(1)
      for (const request of adapter.requests) {
        expect(views(request)).toHaveLength(1)
        expect(balanced(request)).toBe(true)
      }
      const view = text(views(adapter.requests.at(-1)!)[0]!)
      expect(view).toContain(RAG_HEADER)
      const seqs = [...view.matchAll(/^#(\d+) \[第(\d+)天\]/gm)].map(match => Number(match[1]))
      expect(seqs.length).toBeGreaterThan(0)
      expect(seqs.length).toBeLessThanOrEqual(3)
      expect(seqs).toEqual([...seqs].sort((a, b) => a - b))
      expect(view).toMatch(/动作：找 \S+ → 结果：你从/)
    } finally { await ctx.fiber.dispose() }
  })

  it('ranks by the query, dedupes identical steps and drops the lowest scores first over budget', () => {
    const chunk = (seq: number, day: number, body: string) => ({ seq, day, body })
    const state: RagState = {
      day: 5, lastAdded: [],
      chunks: [
        chunk(10, 1, '动作：找 樵夫 → 结果：樵夫短秤'),
        chunk(12, 2, '动作：找 绣娘 → 结果：绣娘分量足'),
        chunk(14, 3, '动作：不做 → 结果：歇了一天'),
        chunk(16, 4, '动作：找 樵夫 → 结果：樵夫短秤'),
        chunk(18, 4, '动作：找 渔夫 → 结果：渔夫卖鱼，樵夫路过'),
      ],
    }
    const view = renderRag(fakeIo({ memory: { topK: 3 } }), state, '今天樵夫和绣娘都在摊上')
    expect(view.split('\n')).toEqual([RAG_HEADER,
      '#12 [第2天] 动作：找 绣娘 → 结果：绣娘分量足',
      '#16 [第4天] 动作：找 樵夫 → 结果：樵夫短秤',
      '#18 [第4天] 动作：找 渔夫 → 结果：渔夫卖鱼，樵夫路过'])
    // A budget that fits two lines keeps the two best: the duplicated 樵夫 step and 绣娘.
    const tight = renderRag(fakeIo({ memory: { topK: 3, viewTokens: RAG_HEADER.length + 70 } }), state, '今天樵夫和绣娘都在摊上')
    expect(tight.split('\n')).toHaveLength(3)
    expect(tight).not.toContain('#18')
    expect(renderRag(fakeIo(), state, '完全无关')).toBe('')
    // Chunks are cut before indexing, so text past chunkMaxChars is neither shown nor searchable.
    const cut = renderRag(fakeIo({ rag: { chunkMaxChars: 17 } }), state, '樵夫短秤')
    expect(cut).toContain('#16 [第4天] 动作：找 樵夫…')
    expect(cut).not.toContain('短秤')
  })
})
