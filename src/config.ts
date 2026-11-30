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
    // Thinking effort of memory-write calls on the same model; 'inherit' uses the agent's route.
    // Applied only when the route sets an effort (models without efforts are called unchanged).
    // Off by default: the reproduced systems write memory with plain chat calls, and long thinking
    // on extraction prompts can exhaust the output budget before any JSON is written.
    reasoningEffort: z.union([z.const('inherit'), z.const('off'), z.const('low'), z.const('high'), z.const('max')]).default('off'),
  }).default({}),
  // Per-mode settings; each mode owns its own object.
  // No view, live or LLM writes: null gives the raw window the same total as the other modes,
  // memory.recentTokens + viewTokens + liveTokens; evictToTokens scales by the same ratio.
  window: z.object({ recentTokens: limit() }).default({}),
  // null is that total minus memory.viewTokens, which caps the masked-action list in the view.
  mask: z.object({ recentTokens: limit() }).default({}),
  rag: z.object({
    chunkMaxChars: integer(1).default(600),
    queryChars: integer(1).default(400),
  }).default({}),
  // Mem0 (docs/mechanisms.md §4): m preceding items as context, s similar memories per fact (paper 10; v1 code 5).
  mem0: z.object({
    contextItems: integer(0).default(10),
    similar: integer(1).default(10),
    maxCandidates: integer(1).default(30),
    topK: integer(1).default(10),
    maxChars: integer(1).default(200),
  }).default({}),
  // Zep / Graphiti (§5). invalidateSameDay: also expire an older edge contradicted on the same game day
  // (graphiti compares timestamps strictly; days are coarser, so ties are common).
  zep: z.object({
    prevEpisodes: integer(0).default(4),
    knownEntities: integer(0).default(30),
    invalidationCandidates: integer(0).default(10),
    topK: integer(1).default(12),
    maxInvalid: integer(0).default(4),
    neighborBoost: z.number().min(0).default(0.5),
    invalidateSameDay: z.boolean().default(false),
  }).default({}),
  // MemGPT / Letta. Eviction goes down to memory.evictToTokens (half by default, the paper's 50%).
  memgpt: z.object({
    // Per core block (self, world); both blocks are shown in the live channel and must fit memory.liveTokens.
    coreCharLimit: integer(1).default(800),
    // Memory-pressure alert once the recent window passes this fraction of memory.recentTokens (paper 0.7).
    warnFrac: z.number().min(0).max(1).default(0.7),
    archivalPageSize: integer(1).default(5),
    recursiveSummary: z.boolean().default(true),
    summaryCharLimit: integer(1).default(200),
  }).default({}),
  genagent: z.object({
    topK: integer(1).default(10),
    // Paper weights; the reference code uses recency 0.5, relevance 3, importance 2.
    weights: z.object({
      recency: z.number().min(0).default(1),
      relevance: z.number().min(0).default(1),
      importance: z.number().min(0).default(1),
    }).default({}),
    // 0.995 per game hour, per day; decayPerStep applies when no day is known.
    decayPerDay: z.number().min(0).max(1).default(0.887),
    decayPerStep: z.number().min(0).max(1).default(0.995),
    importanceThreshold: integer(1).default(150),
    // Statements for questions: the latest n nodes (paper), or 'since' the last reflection (code).
    reflectWindow: z.union([integer(1), z.const('since')]).default(100),
    questions: integer(1).default(3),
    insightsPerQuestion: integer(1).default(5),
    retrievePerQuestion: integer(1).default(30),
    // Thoughts expire after this many days (code: 30); 0 keeps them forever (paper).
    thoughtExpireDays: integer(0).default(0),
    queryChars: integer(1).default(400),
  }).default({}),
  // A-MEM (§8): k neighbours for link + evolution, top-k retrieval plus one-hop link expansion.
  amem: z.object({
    neighborsK: integer(1).default(5),
    topK: integer(1).default(10),
    linkExpand: integer(0).default(5),
    maxTagsPerNote: integer(1).default(6),
  }).default({}),
  hipporag: z.object({
    synonymTau: z.number().min(0).max(1).default(0.8),
    damping: z.number().min(0).max(1).default(0.5),
    linkTopK: integer(1).default(5),
    pprMaxIter: integer(1).default(50),
    pprTol: z.number().min(0).default(1e-6),
    topK: integer(1).default(5),
    // > 0 adds passage nodes and BM25 passage seeds as in HippoRAG 2 (0.05 there).
    passageNodeWeight: z.number().min(0).default(0),
    // Query entities by substring match, or by an LLM NER call made at eviction (v1).
    queryNer: z.union([z.const('match'), z.const('llm')]).default('match'),
    queryChars: integer(1).default(400),
  }).default({}),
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
