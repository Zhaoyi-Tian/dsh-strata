import { describe, expect, it } from 'vitest'
import { Bm25Index, tokenize } from '../../src/memory/retrieve.ts'

describe('shared BM25 retriever', () => {
  it('tokenizes Chinese into character bigrams and ASCII into lowercase words', () => {
    expect(tokenize('去东村找李四')).toEqual(['去东', '东村', '村找', '找李', '李四'])
    expect(tokenize('Day 3：王 买了 Salt_2')).toEqual(['day', '3', '王', '买了', 'salt_2'])
    expect(tokenize('，。！')).toEqual([])
  })

  it('ranks the relevant Chinese passage first and supports removal and replacement', () => {
    const index = Bm25Index.from([
      ['a', '第3天 东村 李四 收购 盐，价格很高'],
      ['b', '第4天 西村 王五 只卖 布匹'],
      ['c', '第5天 南村 天气晴朗，没有人交易'],
      ['d', '李四 搬去了 北村，以后在北村收购'],
    ])
    expect(index.size).toBe(4)
    expect(index.search('谁收购盐？', 2).map(hit => hit.id)).toEqual(['a', 'd'])
    expect(index.search('王五在哪个村', 1)[0]!.id).toBe('b')
    expect(index.search('完全无关的词语', 5)).toEqual([])
    index.remove('a')
    expect(index.search('收购 盐', 3).map(hit => hit.id)).toEqual(['d'])
    index.add('d', '王五 卖 布匹')
    expect(index.search('李四', 3)).toEqual([])
    expect(index.search('布匹', 3).map(hit => hit.id).sort()).toEqual(['b', 'd'])
    expect(index.search('布匹', 0)).toEqual([])
  })

  it('gives rarer terms more weight', () => {
    const index = Bm25Index.from([['common', '集市 集市'], ['rare', '集市 铁匠'], ['other', '集市 渔夫']])
    const [first] = index.search('集市 铁匠', 3)
    expect(first).toMatchObject({ id: 'rare' })
    expect(first!.score).toBeGreaterThan(index.search('集市', 1)[0]!.score)
  })
})
