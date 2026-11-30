/** Context policies use absolute consumed-token thresholds; generation belongs to the host. */
import z from '@deepseek-ai/schemastery'
import { GUIDANCE, REMINDER, FALLBACK } from './window/prompts.js'
import { SUMMARY } from './compaction/prompts.js'

const integer = (minimum: number) => z.number().step(1).min(minimum).max(Number.MAX_SAFE_INTEGER)
const limit = () => z.union([integer(1), z.const(null)])

/** Every run mode; all but full, summary and notes share the memory core in src/memory. */
export const MODES = ['notes', 'full', 'summary', 'window', 'mask', 'rag', 'mem0', 'zep', 'memgpt',
  'genagent', 'amem', 'hipporag', 'cogmem'] as const
export type Mode = typeof MODES[number]

/** Plugin configuration validated by Cordis. */
export const Config = z.object({
  mode: z.union(MODES.map(mode => z.const(mode))).default('notes'),
  notes: z.object({
    remindAtTokens: integer(0).default(59392),
    checkpointAtTokens: integer(1).default(65536),
    forceSwitchAtTokens: limit(),
    maxFileBytes: integer(1).default(1_000_000),
  }).default({}),
  summary: z.object({
    compactAtTokens: limit(),
    maxOutputTokens: limit(),
  }).default({}),
  full: z.object({ stopAtTokens: limit() }).default({}),
  // Shared by every memory mode: context = system + <memory> view + recent raw items + this step's input.
  memory: z.object({
    recentTokens: integer(1).default(6144),
    // Evict down to this once recentTokens is exceeded; null is half of recentTokens.
    evictToTokens: z.union([integer(0), z.const(null)]),
    viewTokens: integer(0).default(1536),
    liveTokens: integer(0).default(512),
    topK: integer(1).default(8),
    maxOutputTokens: limit(),
  }).default({}),
  // Per-mode settings; each mode owns its own object.
  window: z.object({}).default({}),
  mask: z.object({}).default({}),
  rag: z.object({}).default({}),
  mem0: z.object({}).default({}),
  zep: z.object({}).default({}),
  memgpt: z.object({}).default({}),
  genagent: z.object({}).default({}),
  amem: z.object({}).default({}),
  hipporag: z.object({}).default({}),
  // CogMem v1 (docs/cogmem.md). Each ablate flag keeps its module when true; false removes it.
  cogmem: z.object({
    ablate: z.object({
      goals: z.boolean().default(true),
      source: z.boolean().default(true),
      time: z.boolean().default(true),
      belief: z.boolean().default(true),
      consolidate: z.boolean().default(true),
      // tool: belief verdicts on demand (and stale marks in the view); text: raw ages only, the model judges.
      beliefMode: z.union([z.const('tool'), z.const('text')]).default('tool'),
    }).default({}),
    // A record is stale once its age exceeds staleFactor x the estimated change period.
    staleFactor: z.number().min(0).default(1),
    historyShown: integer(0).default(2),
    maxEntities: integer(1).default(20),
    existingInPrompt: integer(0).default(30),
    // Game-day pattern in item and observation text; the first group is the day number.
    dayPattern: z.string().default('第\\s*(\\d+)\\s*天'),
  }).default({}),
  prompts: z.object({
    guidance: z.string().default(GUIDANCE),
    reminder: z.string().default(REMINDER),
    fallback: z.union([z.string(), z.const(null)]),
    summary: z.string().default(SUMMARY),
  }).default({}),
}).default({})

export type Config = Schemastery.TypeS<typeof Config>
export type ResolvedConfig = ReturnType<typeof resolveConfig>

/** Apply only the defaults that must preserve null, after Cordis has validated the settings. */
export function resolveConfig({
  notes: { forceSwitchAtTokens = 81920, ...notes },
  summary: { compactAtTokens = 81920, maxOutputTokens = null },
  full: { stopAtTokens = null },
  memory: { maxOutputTokens: memoryOutputTokens = null, evictToTokens = null, ...memory },
  prompts: { fallback = FALLBACK, ...prompts }, ...config
}: ReturnType<typeof Config>) {
  // Destructuring defaults preserve null; Schemastery's default() replaces it.
  if (notes.remindAtTokens > notes.checkpointAtTokens
    || (forceSwitchAtTokens !== null && notes.checkpointAtTokens >= forceSwitchAtTokens)) {
    throw new Error('notes requires remindAtTokens <= checkpointAtTokens < forceSwitchAtTokens')
  }
  const evictTo = evictToTokens ?? Math.floor(memory.recentTokens / 2)
  if (evictTo >= memory.recentTokens) throw new Error('memory requires evictToTokens < recentTokens')
  return { ...config, notes: { ...notes, forceSwitchAtTokens },
    summary: { compactAtTokens, maxOutputTokens }, full: { stopAtTokens },
    memory: { ...memory, evictToTokens: evictTo, maxOutputTokens: memoryOutputTokens }, prompts: { ...prompts, fallback } }
}
