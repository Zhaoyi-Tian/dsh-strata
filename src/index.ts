/** Select one context policy for a run; notes mode retains the original tools and window behavior. */
import type { Context } from '@deepseek-ai/cordis'
import { Config, resolveConfig } from './config.js'
import { REGISTRY } from './memory/registry.js'

export { Config, resolveConfig }
export const name = 'dsh-strata'
export const inject = ['tokenMeter', 'llm', 'sessionProjections', 'tools', 'sessions', 'sessionQuery']

export function apply(ctx: Context, input: ReturnType<typeof Config>): void {
  const config = resolveConfig(input)
  REGISTRY[config.mode](ctx, config)
}
