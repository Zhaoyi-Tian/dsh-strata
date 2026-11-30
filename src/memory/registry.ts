/** Run mode -> register function; full, summary and notes keep their original wiring. */
import type { Context } from '@deepseek-ai/cordis'
import { LlmError } from '@deepseek-ai/dsh-llm'
import type { Mode, ResolvedConfig } from '../config.js'
import { registerCompaction } from '../compaction/index.js'
import { registerWindow } from '../window/index.js'
import { registerNotes } from '../notes/index.js'
import { registerHistory } from '../notes/history.js'
import { requestTokens } from '../tokens.js'
import { registerWindowMode } from './window.js'
import { registerMaskMode } from './mask.js'
import { registerRagMode } from './rag.js'
import { registerMem0Mode } from './mem0.js'
import { registerZepMode } from './zep.js'
import { registerMemgptMode } from './memgpt.js'
import { registerGenagentMode } from './genagent.js'
import { registerAmemMode } from './amem.js'
import { registerHipporagMode } from './hipporag.js'
import { registerCogmemMode } from './cogmem.js'

function registerFull(ctx: Context, config: ResolvedConfig): void {
  const limit = config.full.stopAtTokens
  if (limit !== null) ctx.on('agent/request', async ({ agent }, next) => {
    const route = await next()
    if (requestTokens(ctx, agent.session) >= limit) {
      throw new LlmError(`full: context reached stopAtTokens (${limit}); history preserved`, 'FULL_CONTEXT_LIMIT')
    }
    return route
  }, { prepend: true })
}

function registerNotesMode(ctx: Context, config: ResolvedConfig): void {
  registerNotes(ctx, config.notes.maxFileBytes)
  registerWindow(ctx, config)
  registerHistory(ctx)
}

export const REGISTRY: Record<Mode, (ctx: Context, config: ResolvedConfig) => void> = {
  full: registerFull,
  summary: registerCompaction,
  notes: registerNotesMode,
  window: registerWindowMode,
  mask: registerMaskMode,
  rag: registerRagMode,
  mem0: registerMem0Mode,
  zep: registerZepMode,
  memgpt: registerMemgptMode,
  genagent: registerGenagentMode,
  amem: registerAmemMode,
  hipporag: registerHipporagMode,
  cogmem: registerCogmemMode,
}
