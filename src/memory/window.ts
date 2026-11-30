/** Sliding window: keep only the recent raw items; evicted items are dropped. */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryMethod } from './core.js'

export const windowMethod: MemoryMethod<null> = {
  name: 'window',
  init: () => null,
  render: () => '',
}

/** What the LLM-writing modes spend in all: recent raw items + view + live. */
export const totalTokens = ({ memory }: ResolvedConfig) => memory.recentTokens + memory.viewTokens + memory.liveTokens

/**
 * Equal budget for modes without LLM writes: the core sees `recentTokens` as its raw window, the
 * eviction target keeps the configured hysteresis ratio, and the view and live budgets become what
 * the mode actually spends there.
 */
export function rawWindowConfig(config: ResolvedConfig, recentTokens: number,
  spent: { viewTokens: number; liveTokens: number }): ResolvedConfig {
  const { memory } = config
  const evictToTokens = Math.floor(recentTokens * memory.evictToTokens / memory.recentTokens)
  return { ...config, memory: { ...memory, ...spent, recentTokens, evictToTokens } }
}

export function registerWindowMode(ctx: Context, config: ResolvedConfig): void {
  const recentTokens = config.window.recentTokens ?? totalTokens(config)
  registerMemoryMode(ctx, rawWindowConfig(config, recentTokens, { viewTokens: 0, liveTokens: 0 }), windowMethod)
}
