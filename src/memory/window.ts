/** Sliding window: keep only the recent raw items; evicted items are dropped. */
import type { Context } from '@deepseek-ai/cordis'
import type { ResolvedConfig } from '../config.js'
import { registerMemoryMode, type MemoryMethod } from './core.js'

export const windowMethod: MemoryMethod<null> = {
  name: 'window',
  init: () => null,
  render: () => '',
}

export function registerWindowMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, windowMethod)
}
