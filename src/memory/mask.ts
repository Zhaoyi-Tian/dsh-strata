/**
 * Observation masking, after OpenHands' ObservationMaskingCondenser (tag 0.40.0): outside the recent
 * window, actions stay and every observation becomes the placeholder `<MASKED>`.
 *
 * Masked items do not stay at their surface position; core evicts them as usual and the view lists
 * them in order, one line per action with its result replaced. The model sees the same information
 * (actions present, results gone), and the shared eviction keeps the prefix cacheable between
 * evictions instead of rewriting old tool results in place.
 *
 * Budget: the masked list costs tokens too, so unlike the original it is capped, at memory.viewTokens,
 * dropping the oldest actions first. To keep the total equal to the other modes, that cap comes out of
 * the raw window: mask.recentTokens = null is recentTokens + viewTokens + liveTokens - viewTokens
 * (mask has no live text), so recent + masked list = the same total window gets.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type EvictedItem, type MemoryIO, type MemoryMethod } from './core.js'
import { rawWindowConfig, totalTokens } from './window.js'

export const MASKED = '<MASKED>'
const HEADER = '更早的动作（结果已省略）：'
const DAY = /第\s*(\d+)\s*天/g

export interface MaskEntry {
  seq: number
  /** Day of the latest observation before the action; null before any. */
  day: number | null
  /** The assistant's text and tool calls, or a user message as `用户：…`. */
  action: string
  /** Whether results (tool output) were dropped for it. */
  masked: boolean
}
export interface MaskState { day: number | null; entries: MaskEntry[] }

const oneLine = (text: string) => text.replace(/\s+/g, ' ').trim()

function lastDay(text: string, day: number | null): number | null {
  const match = [...text.matchAll(DAY)].at(-1)
  return match === undefined ? day : Number(match[1])
}

/** A call reads as its only string argument when it has one (e.g. strata_step's action), else `name(arguments)`. */
function callText(name: string, args: string): string {
  try {
    const parsed: unknown = JSON.parse(args)
    if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
      const values = Object.values(parsed)
      if (values.length === 1 && typeof values[0] === 'string') return values[0]
    }
  } catch {}
  return `${name}(${args})`
}

/** Text and tool calls of an evicted assistant item, from its session event when available. */
function action(io: MemoryIO, item: EvictedItem): { text: string; calls: number } {
  const event = io.session.eventAt(item.seq)
  const message = event === undefined ? null : io.session.deriveEventMessage(event)
  if (message?.role !== 'assistant') return { text: oneLine(item.text), calls: 0 }
  const parts = message.content.flatMap(block => block.type === 'text' ? [oneLine(block.text)]
    : block.type === 'tool-call' ? [oneLine(callText(block.name, block.arguments))] : [])
  return { text: parts.filter(Boolean).join('；'), calls: message.content.filter(block => block.type === 'tool-call').length }
}

const line = ({ seq, day, action, masked }: MaskEntry) =>
  `#${seq}${day === null ? '' : ` [第${day}天]`} ${action}${masked ? ` → ${MASKED}` : ''}`

export const renderMasked = (entries: readonly MaskEntry[]) =>
  entries.length === 0 ? '' : [HEADER, ...entries.map(line)].join('\n')

export const maskMethod: MemoryMethod<MaskState> = {
  name: 'mask',
  init: () => ({ day: null, entries: [] }),
  async write(io, state, evicted) {
    let day = state.day
    const entries = [...state.entries]
    for (const item of evicted) {
      if (item.role === 'assistant') {
        const { text, calls } = action(io, item)
        if (text !== '') entries.push({ seq: item.seq, day, action: text, masked: calls > 0 })
      } else if (item.role === 'user' && item.source !== 'runtime-context') {
        // A user message is an action in OpenHands terms; host observations are masked like tool results.
        const text = oneLine(item.text)
        if (text !== '') entries.push({ seq: item.seq, day, action: `用户：${text}`, masked: false })
      }
      day = lastDay(item.text, day)
    }
    // Keep only what the view shows, so the dumped state is the masked list the model sees.
    while (entries.length > 0 && io.tokens(renderMasked(entries)) > io.config.memory.viewTokens) entries.shift()
    return { day, entries }
  },
  render: (_io, state) => renderMasked(state.entries),
}

export function registerMaskMode(ctx: Context, config: ResolvedConfig): void {
  const recentTokens = config.mask.recentTokens ?? totalTokens(config) - config.memory.viewTokens
  registerMemoryMode(ctx, rawWindowConfig(config, recentTokens, { viewTokens: config.memory.viewTokens, liveTokens: 0 }), maskMethod)
}
