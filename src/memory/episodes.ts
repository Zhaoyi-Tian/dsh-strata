/**
 * Helpers shared by the LLM-write modes mem0, zep and amem (docs/mechanisms.md §0):
 * the common item rendering `#<seq> [第<d>天] 动作：… → 结果：…`, day tracking, the shared prompt
 * fragments, and one JSON call with a single retry that never throws on bad output.
 */
import type { Session } from '@deepseek-ai/dsh-session'
import { messageText, type EvictedItem, type MemoryIO } from './core.js'
import { parseJsonBlock } from './llm.js'

export const DAY = /第\s*(\d+)\s*天/g

/** One rendered step: a tool call with its result, a user message, or plain assistant text. */
export interface Entry {
  seq: number
  day: number | null
  /** `动作：… → 结果：…`, `用户：…` or `助手：…`, without the `#seq [第d天]` prefix. */
  body: string
}

export const entryText = (entry: Entry) => `#${entry.seq} ${dayTag(entry.day)}${entry.body}`
export const dayTag = (day: number | null) => day === null ? '' : `[第${day}天] `

function days(text: string): number[] {
  return [...text.matchAll(DAY)].map(match => Number(match[1]))
}

/** The `action` argument when the call has one (strata_step), else `name(arguments)`. */
function actionOf(name: string, args: string): string {
  try {
    const value = JSON.parse(args) as unknown
    if (value !== null && typeof value === 'object' && typeof (value as { action?: unknown }).action === 'string') {
      return (value as { action: string }).action
    }
  } catch { /* keep the raw call */ }
  return `${name}(${args})`
}

/**
 * Group evicted messages into entries. The day is the first `第d天` in the entry, else the last one seen
 * before it (observations only advance the day and are not rendered: each tool result already carries
 * the next question). Returns the entries and the day to carry into the next batch.
 */
export function toEntries(items: readonly EvictedItem[], carried: number | null): { entries: Entry[]; day: number | null } {
  const entries: Entry[] = []
  const open: { seq: number; action: string }[] = []
  let day = carried
  const push = (seq: number, body: string) => {
    const found = days(body)
    const entry = { seq, day: found[0] ?? day, body }
    day = found.at(-1) ?? entry.day
    entries.push(entry)
  }
  for (const item of items) {
    if (item.role === 'assistant') {
      const calls = [...item.text.matchAll(/^([\w.-]+)\((\{.*\})\)$/gm)]
      if (calls.length === 0) {
        if (item.text.trim() !== '') push(item.seq, `助手：${item.text.trim()}`)
        continue
      }
      for (const [, name, args] of calls) open.push({ seq: item.seq, action: actionOf(name!, args!) })
    } else if (item.role === 'tool') {
      const call = open.shift()
      push(call?.seq ?? item.seq, `${call === undefined ? '' : `动作：${call.action} → `}结果：${item.text.trim()}`)
    } else if (item.source === 'runtime-context') {
      day = days(item.text).at(-1) ?? day
    } else if (item.text.trim() !== '') {
      push(item.seq, `用户：${item.text.trim()}`)
    }
  }
  // Calls whose results are still on the surface cannot occur (the core never splits a pair); keep them anyway.
  for (const call of open) push(call.seq, `动作：${call.action}`)
  return { entries, day }
}

/** §0.2 default query: the last 400 characters of the current observation. */
export const lastChars = (text: string, n = 400) => text.length <= n ? text : text.slice(-n)

/** §0.4 DOMAIN_HINT: the game instructions, i.e. the session's system prompt (strata registers it as the complete prompt). */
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

/** §0.4 WHAT_TO_REMEMBER. */
export const WHAT_TO_REMEMBER = `- 实体之间的归属：人在哪个村、村在哪个地区。
- 实体属性的观察结果：谁卖什么、谁守信或短秤，以及是在第几天观察到的。
- 任务与结果：东家要什么、选了谁、成没成。
- 时间线：第几世、第几天、转世时跳过了多少天。`

/** §0.4 EXAMPLE_ITEMS. */
export const EXAMPLE_ITEMS = `#41 [第2天] 动作：去 柳溪 → 结果：你沿着田埂走到柳溪。绣娘的摊上摆着铁，樵夫的摊上摆着铁，渔夫的摊上摆着铁，乞丐的摊上摆着铁。
#43 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，回去过秤，少了两成——他短秤。东家沉下了脸。`

export const RETRY_SUFFIX = '\n\n上次输出不是合法 JSON，只输出 JSON。'

/**
 * §0.3: one call, parsed by `check`; on bad output (or a failed call) retry once with RETRY_SUFFIX.
 * Gives `{ error }` instead of throwing, except when the turn is aborted.
 */
export async function jsonCall<T>(io: MemoryIO, options: { system?: string; prompt: string; tag: string },
  check: (value: unknown) => T | undefined): Promise<{ value: T } | { error: string }> {
  let error = ''
  for (const prompt of [options.prompt, options.prompt + RETRY_SUFFIX]) {
    try {
      const value = check(parseJsonBlock(await io.llm({ ...options, prompt })))
      if (value !== undefined) return { value }
      error = `${options.tag}: unparseable output`
    } catch (cause: unknown) {
      if (io.signal.aborted) throw cause
      error = `${options.tag}: ${cause instanceof Error ? cause.message : String(cause)}`
    }
  }
  return { error }
}

// Small validators for model JSON.
export const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === 'object' && !Array.isArray(value)
export const strings = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string' && item.trim() !== '').map(item => item.trim()) : []
export const dayValue = (value: unknown): number | null => {
  const number = typeof value === 'number' ? value : typeof value === 'string' && /^\s*\d+\s*$/.test(value) ? Number(value) : NaN
  return Number.isInteger(number) ? number : null
}
