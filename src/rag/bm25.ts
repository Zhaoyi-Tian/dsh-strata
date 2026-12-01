/** Lightweight Okapi BM25 over mixed CJK (unigrams + bigrams) and ASCII word tokens. */

export interface IndexedDoc {
  readonly id: number
  readonly startSeq: number
  readonly endSeq: number
  readonly text: string
}

interface CorpusIndex {
  readonly docs: readonly { readonly tf: ReadonlyMap<string, number>; readonly len: number }[]
  readonly df: ReadonlyMap<string, number>
  readonly avgLen: number
}

const K1 = 1.2
const B = 0.75
const MIN_SCORE_RATIO = 0.3
const BOILERPLATE_DF_RATIO = 0.8
const WORD_RE = /[a-z0-9_]+/g
const HAN_RE = /[\p{Script=Han}]+/gu
const cache = new WeakMap<readonly IndexedDoc[], CorpusIndex>()

/** Extract ASCII identifiers plus CJK characters and bigrams so single-char nouns and multi-char names both match. */
export function tokenize(text: string): string[] {
  const lower = text.toLowerCase()
  const tokens: string[] = []
  for (const match of lower.matchAll(WORD_RE)) tokens.push(match[0])
  for (const match of lower.matchAll(HAN_RE)) {
    const run = Array.from(match[0])
    for (let i = 0; i < run.length; i++) {
      tokens.push(run[i]!)
      if (i + 1 < run.length) tokens.push(run[i]! + run[i + 1]!)
    }
  }
  return tokens
}

function indexCorpus(chunks: readonly IndexedDoc[]): CorpusIndex {
  const existing = cache.get(chunks)
  if (existing !== undefined) return existing
  const df = new Map<string, number>()
  let totalLen = 0
  const docs = chunks.map(chunk => {
    const terms = tokenize(chunk.text)
    const tf = new Map<string, number>()
    for (const term of terms) tf.set(term, (tf.get(term) ?? 0) + 1)
    for (const term of tf.keys()) df.set(term, (df.get(term) ?? 0) + 1)
    totalLen += terms.length
    return { tf, len: terms.length }
  })
  const built: CorpusIndex = { docs, df, avgLen: chunks.length > 0 ? totalLen / chunks.length : 1 }
  cache.set(chunks, built)
  return built
}

/** Rank unseen archived episodes by BM25; ties prefer more recent sequence numbers. */
export function searchBm25<T extends IndexedDoc>(
  chunks: readonly T[],
  query: string,
  limit: number,
  excludeIds: ReadonlySet<number>,
): T[] {
  if (chunks.length === 0 || limit <= 0) return []
  const queryTerms = [...new Set(tokenize(query))]
  if (queryTerms.length === 0) return []
  const { docs, df, avgLen } = indexCorpus(chunks)
  const n = chunks.length
  const maxDf = n >= 5 ? Math.ceil(n * BOILERPLATE_DF_RATIO) : n
  const scored: { chunk: T; score: number }[] = []
  for (let i = 0; i < n; i++) {
    const chunk = chunks[i]!
    const doc = docs[i]!
    if (doc.len === 0) continue
    let score = 0
    for (const term of queryTerms) {
      const tf = doc.tf.get(term)
      if (tf === undefined) continue
      const freq = df.get(term) ?? 0
      // Suppress session-wide template boilerplate present across nearly every episode.
      if (n >= 3 && freq >= maxDf) continue
      const idf = Math.log(1 + (n - freq + 0.5) / (freq + 0.5))
      score += idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * (doc.len / avgLen)))
    }
    if (score > 0) scored.push({ chunk, score })
  }
  scored.sort((a, b) => b.score - a.score || b.chunk.startSeq - a.chunk.startSeq)
  const cutoff = (scored[0]?.score ?? 0) * MIN_SCORE_RATIO
  return scored
    .filter(entry => entry.score >= cutoff && !excludeIds.has(entry.chunk.id))
    .slice(0, limit)
    .map(entry => entry.chunk)
}
