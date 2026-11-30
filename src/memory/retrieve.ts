/** The shared retriever: BM25 over Chinese character bigrams and ASCII words, no embeddings. */

/** Lowercased ASCII words, plus bigrams of every other letter run (a lone character stands alone). */
export function tokenize(text: string): string[] {
  const terms: string[] = []
  for (const [run] of text.toLowerCase().matchAll(/[a-z0-9_]+|[^\p{P}\p{S}\p{Z}\p{C}a-z0-9_]+/gu)) {
    if (/^[a-z0-9_]/.test(run)) { terms.push(run); continue }
    const chars = Array.from(run)
    if (chars.length === 1) terms.push(run)
    for (let i = 0; i + 1 < chars.length; i += 1) terms.push(chars[i]! + chars[i + 1]!)
  }
  return terms
}

export interface Hit { id: string; score: number }

/** In-memory Okapi BM25; cheap enough to rebuild from method state on each request. */
export class Bm25Index {
  private docs = new Map<string, { tf: Map<string, number>; length: number }>()
  private postings = new Map<string, Set<string>>()
  private totalLength = 0

  constructor(private k1 = 1.2, private b = 0.75) {}

  /** Build from [id, text] pairs. */
  static from(entries: Iterable<readonly [string, string]>): Bm25Index {
    const index = new Bm25Index()
    for (const [id, text] of entries) index.add(id, text)
    return index
  }

  get size(): number { return this.docs.size }

  /** Add or replace one document. */
  add(id: string, text: string): void {
    this.remove(id)
    const terms = tokenize(text)
    const tf = new Map<string, number>()
    for (const term of terms) tf.set(term, (tf.get(term) ?? 0) + 1)
    for (const term of tf.keys()) {
      let ids = this.postings.get(term)
      if (ids === undefined) this.postings.set(term, ids = new Set())
      ids.add(id)
    }
    this.docs.set(id, { tf, length: terms.length })
    this.totalLength += terms.length
  }

  remove(id: string): void {
    const doc = this.docs.get(id)
    if (doc === undefined) return
    for (const term of doc.tf.keys()) {
      const ids = this.postings.get(term)!
      ids.delete(id)
      if (ids.size === 0) this.postings.delete(term)
    }
    this.docs.delete(id)
    this.totalLength -= doc.length
  }

  /** Top k documents with positive score, best first; ties keep insertion order. */
  search(query: string, k: number): Hit[] {
    const n = this.docs.size
    if (n === 0 || k <= 0) return []
    const average = this.totalLength / n || 1
    const scores = new Map<string, number>()
    for (const term of new Set(tokenize(query))) {
      const ids = this.postings.get(term)
      if (ids === undefined) continue
      const idf = Math.log(1 + (n - ids.size + 0.5) / (ids.size + 0.5))
      for (const id of ids) {
        const doc = this.docs.get(id)!
        const f = doc.tf.get(term)!
        const norm = f * (this.k1 + 1) / (f + this.k1 * (1 - this.b + this.b * doc.length / average))
        scores.set(id, (scores.get(id) ?? 0) + idf * norm)
      }
    }
    const order = new Map([...this.docs.keys()].map((id, i) => [id, i]))
    return [...scores].map(([id, score]) => ({ id, score }))
      .sort((x, y) => y.score - x.score || order.get(x.id)! - order.get(y.id)!)
      .slice(0, k)
  }
}
