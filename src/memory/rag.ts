/** rag (mechanisms.md §3): each evicted step is one chunk; the view is the BM25 top-k for the current observation, in time order. */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryIO, type MemoryMethod } from './core.js'
import { fitByScore, passageText, queryTail, toPassages, type Passage } from './passages.js'
import { Bm25Index } from './retrieve.js'

export interface RagState {
  chunks: Passage[]
  /** Latest game day seen, carried into the next batch. */
  day: number | null
  /** Seqs of the chunks added by the latest write. */
  lastAdded: number[]
}

export const RAG_HEADER = '与当前情况相关的早先记录（按时间排序）：'

/** Chunk text as indexed and shown: the item text, cut to chunkMaxChars. */
export function chunkText(chunk: Passage, maxChars: number): string {
  const text = passageText(chunk)
  return text.length > maxChars ? `${text.slice(0, maxChars)}…` : text
}

export function ragMethod(config: ResolvedConfig): MemoryMethod<RagState> {
  return {
    name: 'rag',
    init: () => ({ chunks: [], day: null, lastAdded: [] }),
    async write(_io, state, evicted) {
      const { passages, day } = toPassages(evicted, state.day)
      return { chunks: [...state.chunks, ...passages], day, lastAdded: passages.map(passage => passage.seq) }
    },
    render: (io, state, query) => renderRag(io, state, query),
    dump: state => ({ chunks: state.chunks.length, day: state.day, lastAdded: state.lastAdded }),
  }
}

export function renderRag(io: Pick<MemoryIO, 'tokens' | 'config'>, state: RagState, query: string): string {
  const { chunkMaxChars, queryChars } = io.config.rag
  const texts = state.chunks.map(chunk => chunkText(chunk, chunkMaxChars))
  const hits = Bm25Index.from(texts.map((text, i) => [String(i), text] as const))
    .search(queryTail(query, queryChars), texts.length)
  // Chunks with the same action and result count once; the newest copy stays.
  const seen = new Map<string, { index: number; score: number }>()
  for (const { id, score } of hits) {
    const index = Number(id)
    const body = state.chunks[index]!.body
    const kept = seen.get(body)
    if (kept === undefined || index > kept.index) seen.set(body, { index, score: Math.max(score, kept?.score ?? 0) })
  }
  const top = [...seen.values()].sort((x, y) => y.score - x.score || y.index - x.index)
    .slice(0, io.config.memory.topK).sort((x, y) => x.index - y.index)
  const render = (kept: readonly { index: number }[]) =>
    kept.length === 0 ? '' : [RAG_HEADER, ...kept.map(({ index }) => texts[index]!)].join('\n')
  // Over budget, the lowest-scored chunks go first.
  return render(fitByScore(top, hit => hit.score, render, text => io.tokens(text) <= io.config.memory.viewTokens))
}

export function registerRagMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, ragMethod(config))
}
