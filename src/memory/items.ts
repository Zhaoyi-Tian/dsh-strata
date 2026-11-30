/**
 * Helpers shared by the memory modes (docs/mechanisms.md §0): evicted items rendered as steps
 * `#<seq> [第<d>天] 动作：… → 结果：…`, game-day parsing, the shared prompt fragments, one tolerant JSON
 * model call, and small validators for model output.
 */
import type { Session } from '@deepseek-ai/dsh-session'
import { messageText, type EvictedItem, type MemoryIO } from './core.js'
import { parseJsonBlock } from './llm.js'

// §0.1 time.

/** timeRegex: the first group is the game day. */
const DAY_PATTERN = /第\s*(\d+)\s*天/

/** Every game day named in a text, in order. */
export function days(text: string, pattern: RegExp = DAY_PATTERN): number[] {
  const global = new RegExp(pattern.source, pattern.flags.includes('g') ? pattern.flags : `${pattern.flags}g`)
  return [...text.matchAll(global)].map(match => Number(match[1])).filter(Number.isFinite)
}

/** The last game day named in a text, or null. */
export const lastDay = (text: string, pattern?: RegExp): number | null => days(text, pattern).at(-1) ?? null

/** today: the day of the current observation, else the latest day seen. */
export const todayOf = (query: string, fallback: number | null, pattern?: RegExp): number | null =>
  lastDay(query, pattern) ?? fallback

// §0.1 items.

/** One rendered step: a tool call with its result, a user message, or plain assistant text. */
export interface Step {
  seq: number
  day: number | null
  /** `动作：… → 结果：…`, `结果：…`, `用户：…` or `助手：…`, without the `#seq [第d天]` prefix. */
  body: string
}

export const stepText = (step: Pick<Step, 'seq' | 'day' | 'body'>) =>
  `#${step.seq}${step.day === null ? '' : ` [第${step.day}天]`} ${step.body}`

export const oneLine = (text: string) => text.replace(/\s*\n\s*/g, ' ').trim()

/** The `action` argument when the call has one (strata_step), else `name(arguments)`. */
export function callAction(name: string, args: string): string {
  try {
    const value = JSON.parse(args) as unknown
    if (isObject(value) && typeof value.action === 'string') return value.action
  } catch { /* keep the raw call */ }
  return `${name}(${args})`
}

const CALL = /^([A-Za-z_][\w.-]*)\((\{.*\})\)$/

/**
 * Group evicted items into steps. An assistant message with tool calls opens a step that collects the following
 * results; its other text is dropped. Each step is dated by the day in force when it was taken: a day named in
 * an item (a result ending with the next morning, a rumour about an earlier day) counts from the next item on.
 * Host observations are not rendered (each tool result already carries the next scene) and only advance the day.
 * Returns the steps and the day to carry into the next batch.
 */
export function toSteps(items: readonly EvictedItem[], carried: number | null, pattern?: RegExp): { steps: Step[]; day: number | null } {
  const steps: Step[] = []
  let day = carried
  let open: { seq: number; day: number | null; actions: string[]; results: string[] } | undefined
  const flush = () => {
    if (open === undefined) return
    const { seq, day, actions, results } = open
    open = undefined
    steps.push({ seq, day, body: `动作：${actions.join('；')}${results.length === 0 ? '' : ` → 结果：${results.join('；')}`}` })
  }
  for (const item of items) {
    if (item.role === 'assistant') {
      flush()
      const actions = item.text.split('\n').flatMap(line => {
        const match = CALL.exec(line.trim())
        return match === null ? [] : [callAction(match[1]!, match[2]!)]
      })
      if (actions.length > 0) open = { seq: item.seq, day, actions, results: [] }
      else if (item.text.trim() !== '') steps.push({ seq: item.seq, day, body: `助手：${oneLine(item.text)}` })
    } else if (item.role === 'tool') {
      if (open !== undefined) open.results.push(oneLine(item.text))
      else steps.push({ seq: item.seq, day, body: `结果：${oneLine(item.text)}` })
    } else {
      flush()
      if ((item.source ?? 'user') === 'user' && item.text.trim() !== '') steps.push({ seq: item.seq, day, body: `用户：${oneLine(item.text)}` })
    }
    day = lastDay(item.text, pattern) ?? day
  }
  flush()
  return { steps, day }
}

/** §0.2 default query: the last `chars` characters of the current observation. */
export const queryTail = (query: string, chars = 400) => query.length > chars ? query.slice(-chars) : query

// §0.4 shared prompt fragments.

/** DOMAIN_HINT: the game rules, i.e. the first non-empty system message on the surface. */
export function domainHint(session: Session): string {
  for (const seq of session.surface.nodes) {
    const event = session.eventAt(seq)
    if (event?.type !== 'system/message') continue
    const message = session.deriveEventMessage(event)
    const text = message === null ? '' : messageText(message).trim()
    if (text !== '') return text
  }
  return '（无）'
}

export const WHAT_TO_REMEMBER = `- 实体之间的归属：人在哪个村、村在哪个地区。
- 实体属性的观察结果：谁卖什么、谁守信或短秤，以及是在第几天观察到的。
- 任务与结果：东家要什么、选了谁、成没成。
- 时间线：第几世、第几天、转世时跳过了多少天。`

/** From a real summary run; one item per line. */
export const EXAMPLE_ITEMS = `#41 [第2天] 动作：去 柳溪 → 结果：你沿着田埂走到柳溪。绣娘的摊上摆着铁，樵夫的摊上摆着铁，渔夫的摊上摆着铁，乞丐的摊上摆着铁。
#43 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，回去过秤，少了两成——他短秤。东家沉下了脸。`

// §0.3 LLM writes.

export const RETRY_SUFFIX = '\n\n上次输出不是合法 JSON，只输出 JSON。'

/**
 * One JSON write call, parsed by `check`; on bad output or a failed call, retry once with RETRY_SUFFIX.
 * Gives an error instead of throwing, except when the turn is aborted, so a bad batch never ends the run.
 */
export async function jsonCall<T>(io: MemoryIO, request: { system?: string; prompt: string; tag: string },
  check: (value: unknown) => T | undefined): Promise<{ ok: true; value: T } | { ok: false; error: string }> {
  let error = ''
  for (const prompt of [request.prompt, request.prompt + RETRY_SUFFIX]) {
    try {
      const value = check(parseJsonBlock(await io.llm({ ...request, prompt })))
      if (value !== undefined) return { ok: true, value }
      error = `${request.tag}: unparseable output`
    } catch (cause: unknown) {
      if (io.signal.aborted) throw cause
      error = `${request.tag}: ${cause instanceof Error ? cause.message : String(cause)}`
    }
  }
  return { ok: false, error }
}

/** Write-error bookkeeping for states that count failures. */
export interface WriteErrors { writeErrors: number; lastWriteError: string | null }
export const noteError = <S extends WriteErrors>(state: S, error: string): S =>
  ({ ...state, writeErrors: state.writeErrors + 1, lastWriteError: error })

// Small validators for model JSON.
export const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
/** The fields of a JSON value; {} for anything that has none. */
export const record = (value: unknown): Record<string, unknown> => typeof value === 'object' && value !== null ? value as Record<string, unknown> : {}
export const strings = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string' && item.trim() !== '').map(item => item.trim()) : []
export const dayValue = (value: unknown): number | null => {
  const number = typeof value === 'number' ? value : typeof value === 'string' && /^\s*\d+\s*$/.test(value) ? Number(value) : NaN
  return Number.isInteger(number) ? number : null
}

// Views.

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
