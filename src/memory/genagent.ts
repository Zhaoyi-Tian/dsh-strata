/**
 * genagent (mechanisms.md §7): Generative Agents memory stream. Evicted steps become observations with an
 * LLM importance score; retrieval is recency + importance + relevance, each min-max normalised; once the
 * importance since the last reflection crosses a threshold, questions -> insights with evidence become thoughts.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryIO, type MemoryMethod } from './core.js'
import { askJson, domainHint, fitByScore, noteError, passageText, queryTail, todayOf, toPassages,
  type WriteErrors } from './passages.js'
import { Bm25Index } from './retrieve.js'

export interface GaNode {
  id: number
  kind: 'observation' | 'thought'
  /** Session seq of an observation; null for a thought. */
  seq: number | null
  day: number | null
  /** Observation body (`动作：… → 结果：…`) or the insight. */
  text: string
  importance: number
  /** Step counter at creation and at the last retrieval; recency falls back to it when no day is known. */
  createdTick: number
  lastAccessTick: number
  lastAccessDay: number | null
  /** Node ids a thought rests on. */
  evidence: number[]
}

export interface GaState extends WriteErrors {
  nodes: GaNode[]
  nextId: number
  /** Observations written so far; one per step. */
  tick: number
  day: number | null
  importanceSum: number
  /** Highest node id covered by the last reflection. */
  lastReflectId: number
  /** Node ids shown in the view, chosen at the latest write. */
  view: number[]
  lastWrite: { added: number[]; thoughts: number[]; reflected: boolean }
}

type GaConfig = ResolvedConfig['genagent']

export const GA_HEADER = '相关记忆（按时间排序）：'

export const importancePrompt = (hint: string, items: readonly string[]) => [
  '下面是你（游戏中的行商）的处境说明：',
  hint,
  '请按 1 到 10 给下面每段经历打分：1 表示完全平常（例如赶路、歇息），10 表示极其重要（例如生死、重大得失）。评估的是每段经历对你的重要程度。',
  ...items.map((item, i) => `${i + 1}. ${item}`),
  '只输出 JSON：{"scores":[<整数>, …]}，顺序和数量与输入一致。',
].join('\n')

export const questionsPrompt = (statements: readonly string[], n: number) =>
  `${statements.join('\n')}\n只根据上面的信息，针对其中涉及的对象，我们能回答的最重要的 ${n} 个高层问题是什么？`
  + `只输出 JSON：{"questions":[${Array(n).fill('"…"').join(',')}]}`

export const insightsPrompt = (statements: readonly string[], n: number) =>
  `${statements.map((statement, i) => `${i + 1}. ${statement}`).join('\n')}\n`
  + `从上面的陈述中，你能推出哪 ${n} 条高层结论？每条注明依据的陈述编号。只输出 JSON：{"insights":[{"text":"…","evidence":[1,5,3]}]}`

const record = (value: unknown) => typeof value === 'object' && value !== null ? value as Record<string, unknown> : {}

function acceptScores(n: number) {
  return (value: unknown) => {
    const scores = record(value).scores
    if (!Array.isArray(scores) || scores.length !== n) return undefined
    const numbers = scores.map(Number)
    return numbers.every(Number.isFinite) ? numbers.map(score => Math.min(10, Math.max(1, Math.round(score)))) : undefined
  }
}

/** Statement text of a node as the model sees it in prompts. */
export function statement(node: GaNode): string {
  return node.kind === 'observation'
    ? passageText({ seq: node.seq ?? node.id, day: node.day, body: node.text })
    : `想法${node.day === null ? '' : `（第${node.day}天）`}：${node.text}`
}

const minMax = (values: readonly number[]) => {
  const low = Math.min(...values)
  const range = Math.max(...values) - low
  // The reference code maps a constant column to the middle of the range.
  return values.map(value => range === 0 ? 0.5 : (value - low) / range)
}

/** Recency of a node: per game day when both days are known, else per step. */
export function recency(node: GaNode, today: number | null, tick: number, config: GaConfig): number {
  return today !== null && node.lastAccessDay !== null
    ? config.decayPerDay ** Math.max(0, today - node.lastAccessDay)
    : config.decayPerStep ** Math.max(0, tick - node.lastAccessTick)
}

/** Nodes by retrieval score, best first: weighted sum of min-max normalised recency, importance and relevance. */
export function retrieve(state: GaState, query: string, k: number, today: number | null, config: GaConfig) {
  const expire = config.thoughtExpireDays
  const candidates = state.nodes.filter(node => !(expire > 0 && node.kind === 'thought' && today !== null
    && node.day !== null && today - node.day > expire))
  if (candidates.length === 0) return []
  const hits = new Map(Bm25Index.from(candidates.map(node => [String(node.id), statement(node)] as const))
    .search(query, candidates.length).map(hit => [Number(hit.id), hit.score]))
  const rec = minMax(candidates.map(node => recency(node, today, state.tick, config)))
  const imp = minMax(candidates.map(node => node.importance))
  const rel = minMax(candidates.map(node => hits.get(node.id) ?? 0))
  const { weights } = config
  return candidates.map((node, i) => ({
    id: node.id, score: weights.recency * rec[i]! + weights.importance * imp[i]! + weights.relevance * rel[i]!,
  })).sort((x, y) => y.score - x.score || y.id - x.id).slice(0, k)
}

/** Mark nodes as retrieved now. */
function touch(state: GaState, ids: readonly number[], today: number | null): GaState {
  const set = new Set(ids)
  return { ...state, nodes: state.nodes.map(node => set.has(node.id)
    ? { ...node, lastAccessDay: today ?? node.lastAccessDay, lastAccessTick: state.tick } : node) }
}

/** Observation seqs a thought rests on, following thoughts back to their evidence. */
function evidenceSeqs(state: GaState, node: GaNode): number[] {
  const byId = new Map(state.nodes.map(n => [n.id, n]))
  const seqs = new Set<number>()
  const visit = (id: number, depth: number) => {
    const n = byId.get(id)
    if (n === undefined || depth > 8) return
    if (n.kind === 'observation') seqs.add(n.seq ?? n.id)
    else for (const e of n.evidence) visit(e, depth + 1)
  }
  for (const e of node.evidence) visit(e, 0)
  return [...seqs].sort((a, b) => a - b)
}

/** View line of one node. */
export function viewLine(state: GaState, node: GaNode): string {
  const day = node.day === null ? '' : ` 第${node.day}天`
  if (node.kind === 'observation') return `[观察 #${node.seq ?? node.id}${day}] ${node.text}`
  const seqs = evidenceSeqs(state, node)
  return `[想法${day}] ${node.text}${seqs.length === 0 ? '' : `（依据 ${seqs.map(seq => `#${seq}`).join(', ')}）`}`
}

export function renderGenagent(state: GaState, ids: readonly number[] = state.view): string {
  const byId = new Map(state.nodes.map(node => [node.id, node]))
  const nodes = ids.flatMap(id => byId.get(id) ?? []).sort((x, y) => x.createdTick - y.createdTick || x.id - y.id)
  return nodes.length === 0 ? '' : [GA_HEADER, ...nodes.map(node => viewLine(state, node))].join('\n')
}

/** Questions, then insights per question with evidence, scored and added as thoughts. */
async function reflect(io: MemoryIO, state: GaState, config: GaConfig): Promise<GaState> {
  const today = state.day
  const window = config.reflectWindow
  const recent = window === 'since' ? state.nodes.filter(node => node.id > state.lastReflectId) : state.nodes.slice(-window)
  let s = state
  const done = (next: GaState, thoughts: number[]): GaState =>
    ({ ...next, importanceSum: 0, lastReflectId: next.nextId - 1, lastWrite: { ...next.lastWrite, thoughts, reflected: true } })
  const asked = await askJson(io, { prompt: questionsPrompt(recent.map(statement), config.questions), tag: 'reflect-questions' },
    value => {
      const questions = record(value).questions
      return Array.isArray(questions) && questions.some(q => typeof q === 'string' && q.trim() !== '')
        ? questions.filter((q): q is string => typeof q === 'string' && q.trim() !== '').slice(0, config.questions) : undefined
    })
  if (!asked.ok) return done(noteError(s, asked.error), [])
  const insights: { text: string; evidence: number[] }[] = []
  for (const question of asked.value) {
    const hits = retrieve(s, question, config.retrievePerQuestion, today, config)
    if (hits.length === 0) continue
    s = touch(s, hits.map(hit => hit.id), today)
    const byId = new Map(s.nodes.map(node => [node.id, node]))
    const found = await askJson(io, { prompt: insightsPrompt(hits.map(hit => statement(byId.get(hit.id)!)), config.insightsPerQuestion),
      tag: 'reflect-insights' }, value => {
      const list = record(value).insights
      if (!Array.isArray(list)) return undefined
      const parsed = list.flatMap(item => {
        const { text, evidence } = record(item)
        if (typeof text !== 'string' || text.trim() === '') return []
        const ids = Array.isArray(evidence) ? evidence.map(Number)
          .filter(i => Number.isInteger(i) && i >= 1 && i <= hits.length).map(i => hits[i - 1]!.id) : []
        return [{ text: text.trim(), evidence: [...new Set(ids)] }]
      })
      return parsed.length > 0 ? parsed.slice(0, config.insightsPerQuestion) : undefined
    })
    if (found.ok) insights.push(...found.value)
    else s = noteError(s, found.error)
  }
  if (insights.length === 0) return done(s, [])
  const scored = await askJson(io, { prompt: importancePrompt(domainHint(io), insights.map(insight => `想法：${insight.text}`)),
    tag: 'importance-thought' }, acceptScores(insights.length))
  if (!scored.ok) return done(noteError(s, scored.error), [])
  const thoughts = insights.map((insight, i): GaNode => ({
    id: s.nextId + i, kind: 'thought', seq: null, day: today, text: insight.text, importance: scored.value[i]!,
    createdTick: s.tick, lastAccessTick: s.tick, lastAccessDay: today, evidence: insight.evidence,
  }))
  return done({ ...s, nodes: [...s.nodes, ...thoughts], nextId: s.nextId + thoughts.length }, thoughts.map(t => t.id))
}

export function genagentMethod(config: ResolvedConfig): MemoryMethod<GaState> {
  const ga = config.genagent
  return {
    name: 'genagent',
    init: () => ({ nodes: [], nextId: 0, tick: 0, day: null, importanceSum: 0, lastReflectId: -1, view: [],
      lastWrite: { added: [], thoughts: [], reflected: false }, writeErrors: 0, lastWriteError: null }),
    async write(io, state, evicted, query) {
      const { passages, day } = toPassages(evicted, state.day)
      let s: GaState = { ...state, day, lastWrite: { added: [], thoughts: [], reflected: false } }
      if (passages.length > 0) {
        const scored = await askJson(io, { prompt: importancePrompt(domainHint(io), passages.map(passageText)), tag: 'importance' },
          acceptScores(passages.length))
        if (!scored.ok) s = noteError(s, scored.error)
        else {
          const nodes = passages.map((passage, i): GaNode => ({
            id: s.nextId + i, kind: 'observation', seq: passage.seq, day: passage.day, text: passage.body,
            importance: scored.value[i]!, createdTick: s.tick + i + 1, lastAccessTick: s.tick + i + 1,
            lastAccessDay: passage.day, evidence: [],
          }))
          s = { ...s, nodes: [...s.nodes, ...nodes], nextId: s.nextId + nodes.length, tick: s.tick + nodes.length,
            importanceSum: s.importanceSum + scored.value.reduce((sum, score) => sum + score, 0),
            lastWrite: { ...s.lastWrite, added: nodes.map(node => node.id) } }
        }
      }
      if (s.importanceSum >= ga.importanceThreshold) s = await reflect(io, s, ga)
      // Retrieval for the view happens here, where the state can record the access.
      const today = todayOf(query, s.day)
      const hits = retrieve(s, queryTail(query, ga.queryChars), ga.topK, today, ga)
      const kept = fitByScore(hits, hit => hit.score, kept => renderGenagent(s, kept.map(hit => hit.id)),
        text => io.tokens(text) <= io.config.memory.viewTokens)
      return { ...touch(s, kept.map(hit => hit.id), today), view: kept.map(hit => hit.id) }
    },
    render: (_io, state) => renderGenagent(state),
    dump: state => ({
      observations: state.nodes.filter(node => node.kind === 'observation').length,
      thoughts: state.nodes.filter(node => node.kind === 'thought').length,
      day: state.day, importanceSum: state.importanceSum, writeErrors: state.writeErrors, lastWriteError: state.lastWriteError,
      added: state.lastWrite.added.flatMap(id => state.nodes.filter(node => node.id === id)
        .map(node => ({ seq: node.seq, importance: node.importance }))),
      reflected: state.lastWrite.reflected,
      newThoughts: state.lastWrite.thoughts.flatMap(id => state.nodes.filter(node => node.id === id)
        .map(node => ({ text: node.text, importance: node.importance, evidence: node.evidence }))),
      view: state.view,
    }),
  }
}

export function registerGenagentMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, genagentMethod(config))
}
