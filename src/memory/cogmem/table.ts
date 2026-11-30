/**
 * CogMem state as plain JSON: goals (M1), a versioned semantic table with declared parents (M3),
 * and hierarchical belief over it (M5). Everything here is pure; cogmem.ts wires it to the core.
 */

export type Source = 'observed' | 'told' | 'inferred'
export const SOURCES: readonly Source[] = ['observed', 'told', 'inferred']

/** One append-only value of entity.attr; day is the game day it held or was seen. */
export interface Version {
  entity: string; attr: string; value: string
  source: Source | null; day: number | null; seq: number; by: 'agent' | 'consolidate'
}
/** The latest declared parent wins; earlier declarations stay in parentHistory. */
export interface Entity { name: string; parent: string | null; parentHistory: { parent: string; day: number | null; seq: number }[] }
export interface Goal { id: string; text: string; setDay: number | null; doneDay: number | null; result: string | null }
export interface BeliefQuery { entity: string; attr: string; today: number | null; verdict: string; fallback: string | null }

export interface CogState {
  goals: Goal[]
  nextGoal: number
  entities: Record<string, Entity>
  versions: Version[]
  /** Latest game day seen in evicted items; fills missing days in consolidation. */
  day: number | null
  /** versions[mark[0]..mark[1]) were written since the eviction before the latest one, through its consolidation. */
  mark: [number, number]
  beliefs: BeliefQuery[]
  writeError: string | null
}

export const initState = (): CogState => ({
  goals: [], nextGoal: 1, entities: {}, versions: [], day: null, mark: [0, 0], beliefs: [], writeError: null,
})

/** What each module contributes to model-facing text. */
export interface Show { source: boolean; time: boolean; parents: boolean; verdicts: boolean; historyShown: number; staleFactor: number }

export interface FactInput {
  entity: string; attr: string; value: string; source: Source | null; day: number | null; parent?: string | null
}

const keyOf = (entity: string, attr: string) => `${entity}\u0000${attr}`
const later = (x: Version, y: Version) => (x.day ?? -Infinity) - (y.day ?? -Infinity) || x.seq - y.seq

/** Versions of entity.attr, oldest first by day then write order. */
export function historyOf(state: CogState, entity: string, attr: string): Version[] {
  return state.versions.filter(v => v.entity === entity && v.attr === attr).sort(later)
}

/** Append one fact; an identical (entity, attr, value, day) is a duplicate and changes nothing. */
export function writeFact(state: CogState, fact: FactInput, seq: number, by: Version['by']): { state: CogState; added: boolean } {
  const entity = fact.entity.trim()
  const attr = fact.attr.trim()
  const value = fact.value.trim()
  const parent = fact.parent?.trim() || null
  let entities = state.entities
  const ensure = (name: string) => {
    if (!Object.hasOwn(entities, name)) entities = { ...entities, [name]: { name, parent: null, parentHistory: [] } }
  }
  ensure(entity)
  if (parent !== null && parent !== entity && entities[entity]!.parent !== parent && !ancestors(state, parent).includes(entity)) {
    ensure(parent)
    const old = entities[entity]!
    entities = { ...entities, [entity]: { ...old, parent, parentHistory: [...old.parentHistory, { parent, day: fact.day, seq }] } }
  }
  const duplicate = state.versions.some(v => v.entity === entity && v.attr === attr && v.value === value && v.day === fact.day)
  const versions = duplicate ? state.versions
    : [...state.versions, { entity, attr, value, source: fact.source, day: fact.day, seq, by }]
  return { state: { ...state, entities, versions }, added: !duplicate }
}

/** Parent chain from the nearest up; stops at a cycle. */
export function ancestors(state: CogState, entity: string): string[] {
  const chain: string[] = []
  let parent = state.entities[entity]?.parent ?? null
  while (parent !== null && parent !== entity && !chain.includes(parent)) {
    chain.push(parent)
    parent = state.entities[parent]?.parent ?? null
  }
  return chain
}

/** Resolve a name as written, or by its last `/` segment when that is unique. */
export function resolveEntity(state: CogState, name: string): string | null {
  const trimmed = name.trim()
  if (Object.hasOwn(state.entities, trimmed)) return trimmed
  const matches = Object.keys(state.entities).filter(key => key.split('/').at(-1) === trimmed)
  return matches.length === 1 ? matches[0]! : null
}

export interface Period {
  /** Estimated days per change; null without a change. */
  period: number | null
  changes: number
  /** Days between the first and last observation. */
  span: number
  rough: boolean
}

/** Change period of a value history: median gap between changes, or change minus first day after one change. */
export function periodOf(history: readonly Version[]): Period {
  const dated = history.filter(v => v.day !== null).sort(later)
  if (dated.length === 0) return { period: null, changes: 0, span: 0, rough: false }
  const changeDays: number[] = []
  for (let i = 1; i < dated.length; i += 1) if (dated[i]!.value !== dated[i - 1]!.value) changeDays.push(dated[i]!.day!)
  const first = dated[0]!.day!
  const span = dated.at(-1)!.day! - first
  if (changeDays.length === 0) return { period: null, changes: 0, span, rough: false }
  if (changeDays.length === 1) return { period: changeDays[0]! - first, changes: 1, span, rough: true }
  const gaps = changeDays.slice(1).map((day, i) => day - changeDays[i]!).sort((x, y) => x - y)
  const mid = gaps.length / 2
  const period = gaps.length % 2 === 1 ? gaps[Math.floor(mid)]! : (gaps[mid - 1]! + gaps[mid]!) / 2
  return { period, changes: changeDays.length, span, rough: false }
}

export interface Layer {
  entity: string
  latest: Version | null
  /** Earlier distinct values, newest first. */
  previous: Version[]
  /** Re-observations of the latest value since it last changed. */
  confirmations: number
  age: number | null
  period: Period
  stale: boolean | null
}

/** Latest value, age, period and stale verdict of one entity.attr; stale is null when it cannot be judged. */
export function layerOf(state: CogState, entity: string, attr: string, today: number | null, staleFactor: number): Layer {
  const history = historyOf(state, entity, attr)
  const latest = history.at(-1) ?? null
  const period = periodOf(history)
  if (latest === null) return { entity, latest, previous: [], confirmations: 0, age: null, period, stale: null }
  let run = history.length - 1
  while (run > 0 && history[run - 1]!.value === latest.value) run -= 1
  const previous: Version[] = []
  for (let i = run - 1; i >= 0; i -= 1) {
    if (history[i]!.value !== (previous.at(-1) ?? latest).value) previous.push(history[i]!)
  }
  const age = today === null || latest.day === null ? null : Math.max(0, today - latest.day)
  const stale = period.period === null || age === null ? null : age > staleFactor * period.period
  return { entity, latest, previous, confirmations: history.length - 1 - run, age, period, stale }
}

export interface Belief { chain: string[]; layers: Layer[]; fallback: Layer | null; verdict: string }

/** M5: the entity and every ancestor on one attribute; fall back to the nearest fresh ancestor when own is stale or missing. */
export function beliefOf(state: CogState, entity: string, attr: string, today: number | null, staleFactor: number): Belief {
  const chain = [entity, ...ancestors(state, entity)]
  const layers = chain.map(name => layerOf(state, name, attr, today, staleFactor))
  const own = layers[0]!
  const needs = own.latest === null || own.stale === true
  const fallback = needs ? layers.slice(1).find(layer => layer.latest !== null && layer.stale !== true) ?? null : null
  const verdict = own.latest === null ? 'missing' : own.stale === true ? 'stale' : own.stale === false ? 'fresh' : 'unknown'
  return { chain, layers, fallback, verdict }
}

const periodText = ({ period, changes, span, rough }: Period) => period === null
  ? `已观察 ${span} 天未变`
  : `${rough ? '粗估' : ''}约每 ${period} 天变一次（${changes} 次变化）`

/** Text of one layer, e.g. `樵夫.守不守信 = 短秤｜第2天 observed｜距今13天｜周期：…→ 可能已过期`. */
export function layerText(layer: Layer, attr: string, show: Show): string {
  const latest = layer.latest
  if (latest === null) return `${layer.entity}.${attr}：无记录`
  const meta: string[] = []
  const when = [show.time && latest.day !== null ? `第${latest.day}天` : '', show.source && latest.source ? latest.source : ''].filter(Boolean).join(' ')
  if (when) meta.push(when)
  if (show.time && layer.age !== null) meta.push(`距今${layer.age}天`)
  if (show.time) meta.push(`周期：${periodText(layer.period)}${layer.stale === true ? ' → 可能已过期' : layer.stale === null ? ' → 无法判断' : ''}`)
  return [`${layer.entity}.${attr} = ${latest.value}`, ...meta].join('｜')
}

/** The belief tool's answer. With time hidden, only values per layer remain. */
export function beliefText(state: CogState, entity: string, attr: string, today: number | null, show: Show): { text: string; belief: Belief } {
  const belief = beliefOf(state, entity, attr, today, show.staleFactor)
  const lines = [belief.chain.join(' ← '), ...belief.layers.map(layer => `- ${layerText(layer, attr, show)}`)]
  const own = belief.layers[0]!
  if (own.latest === null) {
    const known = [...new Set(state.versions.filter(v => v.entity === entity).map(v => v.attr))]
    if (known.length > 0) lines.push(`${entity} 已有的属性：${known.join('、')}`)
  }
  const fb = belief.fallback
  if (show.time && fb !== null) {
    const reason = own.latest === null ? `${entity} 没有这项记录` : `${entity} 的记录可能已过期`
    lines.push(`提示：${reason}；上层 ${fb.entity} 的记录未判为过期（${fb.latest!.value}）。本层若有自己的值，以本层为准。`)
  } else if (!show.time && own.latest === null && fb !== null) {
    lines.push(`提示：${entity} 没有这项记录；上层 ${fb.entity} 有（${fb.latest!.value}）。本层若有自己的值，以本层为准。`)
  }
  return { text: lines.join('\n'), belief }
}

/** Attributes of an entity, newest first. */
export function attrsOf(state: CogState, entity: string): string[] {
  const latest = new Map<string, Version>()
  for (const v of state.versions) {
    if (v.entity !== entity) continue
    const seen = latest.get(v.attr)
    if (seen === undefined || later(v, seen) > 0) latest.set(v.attr, v)
  }
  return [...latest.values()].sort((x, y) => later(y, x)).map(v => v.attr)
}

/** One entity card of the view: `樵夫（属 柳溪）：卖什么=铁（第15天 observed，距今0天）｜…`. */
export function cardText(state: CogState, entity: string, today: number | null, show: Show): string {
  const parent = state.entities[entity]?.parent ?? null
  const head = show.parents && parent !== null ? `${entity}（属 ${parent}）` : entity
  const facts = attrsOf(state, entity).map(attr => {
    const layer = layerOf(state, entity, attr, today, show.staleFactor)
    const v = layer.latest!
    const meta: string[] = []
    const when = [show.time && v.day !== null ? `第${v.day}天` : '', show.source && v.source ? v.source : ''].filter(Boolean).join(' ')
    if (when) meta.push(when)
    if (layer.confirmations > 0) meta.push(`再确认${layer.confirmations}次`)
    if (show.time && layer.age !== null) meta.push(`距今${layer.age}天`)
    if (show.verdicts && show.time && layer.stale === true) meta.push('可能已过期')
    const shown = layer.previous.slice(0, show.historyShown)
      .map(p => show.time && p.day !== null ? `${p.value}（第${p.day}天）` : p.value)
    if (shown.length > 0) meta.push(`此前：${shown.join('、')}`)
    return meta.length > 0 ? `${attr}=${v.value}（${meta.join('，')}）` : `${attr}=${v.value}`
  })
  return facts.length > 0 ? `${head}：${facts.join('｜')}` : head
}

/** Searchable text of an entity: its name, parent, attributes and latest values. */
export function entityDoc(state: CogState, entity: string): string {
  const latest = attrsOf(state, entity).map(attr => `${attr} ${historyOf(state, entity, attr).at(-1)!.value}`)
  return [entity, state.entities[entity]?.parent ?? '', ...latest].join(' ')
}

/** Entities named in a text, by full name or last `/` segment; longer names first. */
export function mentioned(state: CogState, text: string): string[] {
  return Object.keys(state.entities)
    .filter(name => text.includes(name) || (name.includes('/') && text.includes(name.split('/').at(-1)!)))
    .sort((x, y) => y.length - x.length)
}

/** Compact latest table for dumps: `entity.attr=value@day(source,by)`. */
export function tableLines(state: CogState): string[] {
  const seen = new Set<string>()
  const lines: string[] = []
  for (const v of [...state.versions].sort((x, y) => later(y, x))) {
    const key = keyOf(v.entity, v.attr)
    if (seen.has(key)) continue
    seen.add(key)
    lines.push(versionLine(v))
  }
  return lines
}

export const versionLine = (v: Version) => `${v.entity}.${v.attr}=${v.value}@${v.day ?? '?'}(${v.source ?? '-'},${v.by})`

/** Last match of the day pattern in a text. */
export function lastDay(pattern: RegExp, text: string): number | null {
  const global = new RegExp(pattern.source, pattern.flags.includes('g') ? pattern.flags : pattern.flags + 'g')
  let day: number | null = null
  for (const match of text.matchAll(global)) {
    const n = Number(match[1])
    if (Number.isFinite(n)) day = n
  }
  return day
}
