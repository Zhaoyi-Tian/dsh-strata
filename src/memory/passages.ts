/**
 * Helpers shared by rag, genagent and hipporag (mechanisms.md §0): evicted items as one passage per step,
 * game-day parsing, the domain hint and a JSON model call with one retry.
 */
import type { EvictedItem, MemoryIO } from './core.js'
import { messageText } from './core.js'
import { parseJsonBlock } from './llm.js'

/** One step: a tool call and its result (with the assistant text between), rendered as in §0.1. */
export interface Passage {
  seq: number
  day: number | null
  /** `动作：… → 结果：…`, without the `#seq [第d天]` prefix. */
  body: string
}

export const TIME_REGEX = /第\s*(\d+)\s*天/g

/** The last game day named in a text, or undefined. */
export function lastDay(text: string): number | undefined {
  const match = [...text.matchAll(TIME_REGEX)].at(-1)
  return match === undefined ? undefined : Number(match[1])
}

/** Day of the current observation, falling back to the latest day seen. */
export const todayOf = (query: string, fallback: number | null): number | null => lastDay(query) ?? fallback

export const passageText = (p: Pick<Passage, 'seq' | 'day' | 'body'>) =>
  `#${p.seq}${p.day === null ? '' : ` [第${p.day}天]`} ${p.body}`

const oneLine = (text: string) => text.replace(/\s*\n\s*/g, ' ').trim()

/** A tool call line `name({...})` as written by core; its `action` argument when present. */
function callAction(line: string): string | undefined {
  const match = /^([A-Za-z_][\w.-]*)\((\{[\s\S]*\})\)$/.exec(line.trim())
  if (match === null) return undefined
  try {
    const args = JSON.parse(match[2]!) as Record<string, unknown>
    return typeof args.action === 'string' ? args.action : `${match[1]}(${match[2]})`
  } catch { return undefined }
}

/**
 * Group evicted items into passages. A step's day is the day in force when the action was taken; days named
 * in its result (the next morning) count from the next step on. Observation snapshots only advance the day.
 */
export function toPassages(items: readonly EvictedItem[], day: number | null): { passages: Passage[]; day: number | null } {
  const passages: Passage[] = []
  let step: { seq: number; day: number | null; actions: string[]; results: string[] } | undefined
  const flush = () => {
    if (step === undefined) return
    passages.push({ seq: step.seq, day: step.day,
      body: `动作：${step.actions.join('；')} → 结果：${step.results.map(oneLine).join('；')}` })
    step = undefined
  }
  for (const item of items) {
    if (item.role === 'assistant') {
      flush()
      const lines = item.text.split('\n')
      const actions = lines.flatMap(line => { const action = callAction(line); return action === undefined ? [] : [action] })
      if (actions.length > 0) step = { seq: item.seq, day, actions, results: [] }
      else if (item.text.trim() !== '') passages.push({ seq: item.seq, day, body: `助手：${oneLine(item.text)}` })
      day = lastDay(item.text) ?? day
    } else if (item.role === 'tool') {
      if (step === undefined) passages.push({ seq: item.seq, day, body: `结果：${oneLine(item.text)}` })
      else step.results.push(item.text)
      day = lastDay(item.text) ?? day
    } else {
      flush()
      if (item.source === 'user' && item.text.trim() !== '') passages.push({ seq: item.seq, day, body: `用户：${oneLine(item.text)}` })
      day = lastDay(item.text) ?? day
    }
  }
  flush()
  return { passages, day }
}

/** The query tail used for retrieval (§0.2: the last 400 characters of the current observation). */
export const queryTail = (query: string, chars: number) => query.length > chars ? query.slice(-chars) : query

/** DOMAIN_HINT (§0.4): the game rules, i.e. the system head on the surface. */
export function domainHint(io: MemoryIO): string {
  for (const seq of io.session.surface.nodes) {
    const event = io.session.eventAt(seq)
    if (event?.type !== 'system/message') continue
    const message = io.session.deriveEventMessage(event)
    const text = message === null ? '' : messageText(message).trim()
    if (text !== '') return text
  }
  return ''
}

/** EXAMPLE_ITEMS (§0.4), from a real summary run. */
export const EXAMPLE_ITEMS = [
  '#41 [第2天] 动作：去 柳溪 → 结果：你沿着田埂走到柳溪。绣娘的摊上摆着铁，樵夫的摊上摆着铁，渔夫的摊上摆着铁，乞丐的摊上摆着铁。',
  '#43 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，回去过秤，少了两成——他短秤。东家沉下了脸。',
]

export const RETRY_NOTE = '\n\n上次输出不是合法 JSON，只输出 JSON。'

/**
 * One JSON write call (§0.3): parse, retry once with a note, then give up with an error message.
 * Call failures other than an abort are reported the same way so a bad batch never ends the run.
 */
export async function askJson<T>(io: MemoryIO, request: { system?: string; prompt: string; tag: string },
  accept: (value: unknown) => T | undefined): Promise<{ ok: true; value: T } | { ok: false; error: string }> {
  let error = ''
  for (const prompt of [request.prompt, request.prompt + RETRY_NOTE]) {
    try {
      const value = accept(parseJsonBlock(await io.llm({ ...request, prompt })))
      if (value !== undefined) return { ok: true, value }
      error = `${request.tag}: invalid JSON`
    } catch (cause: unknown) {
      if (io.signal.aborted) throw cause
      error = `${request.tag}: ${cause instanceof Error ? cause.message : String(cause)}`
    }
  }
  return { ok: false, error }
}

/** Write-error bookkeeping kept in every B2 state. */
export interface WriteErrors { writeErrors: number; lastWriteError: string | null }
export const noteError = <S extends WriteErrors>(state: S, error: string): S =>
  ({ ...state, writeErrors: state.writeErrors + 1, lastWriteError: error })

/** Drop the lowest-scored entries until the rendered text fits; entries keep their display order. */
export function fitByScore<T>(entries: readonly T[], score: (entry: T) => number, render: (kept: readonly T[]) => string,
  fits: (text: string) => boolean): T[] {
  const kept = [...entries]
  while (kept.length > 0 && !fits(render(kept))) {
    let worst = 0
    for (let i = 1; i < kept.length; i += 1) if (score(kept[i]!) < score(kept[worst]!)) worst = i
    kept.splice(worst, 1)
  }
  return kept
}
