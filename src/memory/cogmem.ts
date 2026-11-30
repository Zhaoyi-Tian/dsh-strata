/**
 * CogMem v1 (docs/cogmem.md): one primitive per failure type.
 * M1 goals (live every request) · M2 history tools · M3 versioned semantic table with source and day ·
 * M5 hierarchical belief over model-declared parents · M6 consolidation of evicted items into M3.
 */
import type { Context } from '@deepseek-ai/cordis'
import type { Session } from '@deepseek-ai/dsh-session'
import { defineTool, type ToolDefinition, type ToolRunContext } from '@deepseek-ai/dsh-tools'
import type { ResolvedConfig } from '../config.js'
import { registerHistory } from '../notes/history.js'
import { sessionFor, TEXT_OUTPUT } from '../tools.js'
import { foldWindow, initialWindowState, windowStateSchema } from '../window/windows.js'
import { messageText, registerMemoryMode, type EvictedItem, type MemoryIO, type MemoryMethod, type MemoryStore } from './core.js'
import { domainHint, jsonCall, lastDay, queryTail, stepText, todayOf, toSteps } from './items.js'
import { Bm25Index } from './retrieve.js'
import { consolidatePrompt, guidance, type Modules } from './cogmem/prompts.js'
import {
  ancestors, attrsOf, beliefText, cardText, entityDoc, historyOf, initState, mentioned, resolveEntity,
  SOURCES, tableLines, versionLine, writeFact, type CogState, type FactInput, type Show, type Source,
} from './cogmem/table.js'

export type { CogState } from './cogmem/table.js'

const BELIEFS_KEPT = 5

/** Which modules a configuration keeps, and what model-facing text shows. */
export function modulesOf(config: ResolvedConfig): { modules: Modules; show: Show } {
  const { ablate, historyShown, staleFactor } = config.cogmem
  const modules: Modules = {
    goals: ablate.goals, source: ablate.source, time: ablate.time, consolidate: ablate.consolidate,
    beliefTool: ablate.belief && ablate.beliefMode === 'tool',
    beliefText: ablate.belief && ablate.beliefMode === 'text',
  }
  const show: Show = {
    source: ablate.source, time: ablate.time, historyShown, staleFactor,
    parents: ablate.belief,
    // Computed stale marks belong to the belief tool; text mode leaves the judgment to the model.
    verdicts: modules.beliefTool,
  }
  return { modules, show }
}

const openGoals = (state: CogState) => state.goals.filter(goal => goal.doneDay === null && goal.result === null)

/** Relevant entities in priority order: named in the query, their parents, named in open goals, then BM25. */
export function relevant(state: CogState, query: string, limit: number, options: { parents: boolean; goals: boolean }): string[] {
  const recency = new Map<string, number>()
  for (const v of state.versions) recency.set(v.entity, Math.max(recency.get(v.entity) ?? -1, (v.day ?? 0) * 1e9 + v.seq))
  const named = mentioned(state, query).sort((x, y) => (recency.get(y) ?? -1) - (recency.get(x) ?? -1))
  const tiers = [named]
  if (options.parents) tiers.push(named.flatMap(name => ancestors(state, name)))
  if (options.goals) tiers.push(mentioned(state, openGoals(state).map(goal => goal.text).join('\n')))
  const index = Bm25Index.from(Object.keys(state.entities).map(name => [name, entityDoc(state, name)] as const))
  tiers.push(index.search(queryTail(query), limit).map(hit => hit.id))
  return [...new Set(tiers.flat())].slice(0, limit)
}

/** Memory tools echo stored days; they must not move today. */
const OWN_TOOLS = new Set(['goal_set', 'goal_done', 'fact_write', 'belief', 'history_list_items', 'history_search_contents', 'history_read_item'])

/** Day of the latest observation or tool result on the surface; memory text, memory tools and the model's own words are skipped. */
function surfaceToday(session: Session, pattern: RegExp, fallback: number | null): number | null {
  const messages = session.surface.nodes.flatMap(seq => {
    const event = session.eventAt(seq)
    if (event === undefined || event.type === 'system/message') return []
    if (event.type === 'user/message' && (event.data.source.kind === 'memory-view' || event.data.source.kind === 'memory-live')) return []
    const message = session.deriveEventMessage(event)
    return message === null ? [] : [message]
  })
  const own = new Set(messages.flatMap(message => message.role !== 'assistant' ? []
    : message.content.flatMap(block => block.type === 'tool-call' && OWN_TOOLS.has(block.name) ? [block.id as string] : [])))
  for (const message of messages.toReversed()) {
    if (message.role === 'assistant' || (message.role === 'tool' && own.has(message.toolCallId))) continue
    const day = lastDay(messageText(message), pattern)
    if (day !== null) return day
  }
  return fallback
}

const str = (value: unknown) => typeof value === 'string' ? value.trim() : typeof value === 'number' ? String(value) : ''

/** Validate one consolidated fact; null for anything unusable. */
function factOf(raw: unknown, fallbackDay: number | null): FactInput | null {
  if (raw === null || typeof raw !== 'object') return null
  const fact = raw as Record<string, unknown>
  const entity = str(fact.entity)
  const attr = str(fact.attr)
  const value = str(fact.value)
  if (!entity || !attr || !value) return null
  const source = SOURCES.includes(fact.source as Source) ? fact.source as Source : 'observed'
  const day = typeof fact.day === 'number' && Number.isFinite(fact.day) ? Math.trunc(fact.day) : fallbackDay
  return { entity, attr, value, source, day, parent: str(fact.parent) || null }
}

const factsOf = (parsed: unknown) => {
  const facts = (parsed as { facts?: unknown } | null | undefined)?.facts
  return Array.isArray(facts) ? facts as unknown[] : undefined
}

export function cogmemMethod(ctx: Context, config: ResolvedConfig): MemoryMethod<CogState> {
  const { modules, show } = modulesOf(config)
  const pattern = new RegExp(config.cogmem.dayPattern)

  /** M6: one call turns the evicted batch into facts; bad JSON gets one retry, then a writeError. */
  async function consolidate(io: MemoryIO, state: CogState, evicted: readonly EvictedItem[]): Promise<CogState> {
    const { steps, day } = toSteps(evicted, state.day, pattern)
    const text = steps.map(stepText).join('\n')
    if (!modules.consolidate || text === '') return { ...state, day }
    const seq = evicted.at(-1)!.seq as number
    const existing = relevant(state, text, config.cogmem.existingInPrompt, { parents: true, goals: false }).map(name => {
      const parent = state.entities[name]?.parent
      const facts = attrsOf(state, name).map(attr => {
        const v = historyOf(state, name, attr).at(-1)!
        return `${attr}=${v.value}${v.day === null ? '' : `（第${v.day}天）`}`
      })
      return `${name}${parent ? `(${parent})` : ''} ${facts.join(' ')}`.trim()
    })
    const reply = await jsonCall(io, {
      system: consolidatePrompt(domainHint(io.session), existing.join('\n')), prompt: text, tag: 'consolidate',
    }, factsOf)
    if (!reply.ok) {
      ctx.logger.warn('cogmem: consolidation failed; the batch stays in history only', reply.error)
      return { ...state, day, writeError: `#${evicted[0]!.seq}-#${seq} ${reply.error}` }
    }
    let next: CogState = { ...state, day, writeError: null }
    for (const raw of reply.value) {
      const fact = factOf(raw, day)
      if (fact !== null) next = writeFact(next, fact, seq, 'consolidate').state
    }
    return next
  }

  return {
    name: 'cogmem',
    init: initState,

    async write(io, state, evicted) {
      const next = await consolidate(io, state, evicted)
      return { ...next, mark: [state.mark[1], next.versions.length] }
    },

    render(io, state, query) {
      const today = todayOf(query, state.day, pattern)
      const head = `${guidance(modules)}\n<facts>`
      let used = io.tokens(`${head}\n</facts>`)
      const cards: string[] = []
      for (const name of relevant(state, query, config.cogmem.maxEntities, { parents: show.parents, goals: modules.goals })) {
        const card = cardText(state, name, today, show)
        const cost = io.tokens(`${card}\n`)
        if (used + cost > config.memory.viewTokens) break
        used += cost
        cards.push(card)
      }
      return [head, ...cards, '</facts>'].join('\n')
    },

    live(_io, state) {
      const goals = modules.goals ? openGoals(state) : []
      if (goals.length === 0) return ''
      return ['<goals>', ...goals.map(goal =>
        `- [${goal.id}] ${goal.text}${show.time && goal.setDay !== null ? `（第${goal.setDay}天起）` : ''}`), '</goals>'].join('\n')
    },

    tools: store => tools(store, modules, show, pattern),

    // What was stored (没记住) versus what the view showed (没想起; the core records the view next to this).
    dump: state => ({
      goals: openGoals(state).map(goal => `[${goal.id}] ${goal.text}`),
      doneGoals: state.goals.length - openGoals(state).length,
      table: { entities: Object.keys(state.entities).length, versions: state.versions.length },
      changed: state.versions.slice(state.mark[0], state.mark[1]).map(versionLine),
      sinceEviction: state.versions.slice(state.mark[1]).map(versionLine),
      facts: tableLines(state),
      parents: Object.values(state.entities).flatMap(entity => entity.parent === null ? [] : [`${entity.name}<${entity.parent}`]),
      beliefs: state.beliefs,
      writeError: state.writeError,
    }),
  }
}

type FactArgs = { entity: string; attr: string; value: string; source?: string; day: number; parent?: string }

function tools(store: MemoryStore<CogState>, modules: Modules, show: Show, pattern: RegExp): ToolDefinition[] {
  const today = (session: Session) => surfaceToday(session, pattern, store.get(session).day)
  const result: ToolDefinition[] = []

  if (modules.goals) {
    result.push(defineTool({
      name: 'goal_set',
      description: '记下或更新一个当前要完成的目标。目标每一步都显示在 <goals> 里，不会被压缩掉。适合记东家的需求、自己的计划等需要跨天保持的事。传入已有 id 表示更新这个目标。返回目标 id。',
      parameters: {
        text: { type: 'string', required: true, description: '目标内容。' },
        id: { type: 'string', description: '要更新的已有目标 id；不填则新建。' },
      },
      output: TEXT_OUTPUT,
      async execute({ text, id }, exec) {
        const session = sessionFor(exec)
        const state = store.get(session)
        const existing = id === undefined ? undefined : openGoals(state).find(goal => goal.id === id)
        if (id !== undefined && existing === undefined) return `没有未完成的目标 ${id}；不填 id 可新建。`
        const goalId = existing?.id ?? `g${state.nextGoal}`
        const goals = existing === undefined
          ? [...state.goals, { id: goalId, text, setDay: today(session), doneDay: null, result: null }]
          : state.goals.map(goal => goal.id === goalId ? { ...goal, text } : goal)
        store.set(session, { ...state, goals, nextGoal: state.nextGoal + (existing === undefined ? 1 : 0) })
        return `${existing === undefined ? '已记下' : '已更新'}目标 ${goalId}`
      },
    }))
    result.push(defineTool({
      name: 'goal_done',
      description: '把目标标记为完成或放弃，result 写结果。完成的目标不再显示。',
      parameters: {
        id: { type: 'string', required: true, description: '目标 id。' },
        result: { type: 'string', description: '结果，例如完成、放弃及原因。' },
      },
      output: TEXT_OUTPUT,
      async execute({ id, result: outcome }, exec) {
        const session = sessionFor(exec)
        const state = store.get(session)
        if (!openGoals(state).some(goal => goal.id === id)) return `没有未完成的目标 ${id}。`
        const goals = state.goals.map(goal => goal.id === id ? { ...goal, doneDay: today(session), result: outcome ?? '完成' } : goal)
        store.set(session, { ...state, goals })
        return `目标 ${id} 已结束`
      },
    }))
  }

  const writeFactTool = async (args: FactArgs, exec: ToolRunContext) => {
    const session = sessionFor(exec)
    const state = store.get(session)
    const source = modules.source ? args.source as Source : null
    const fact: FactInput = { entity: args.entity.trim(), attr: args.attr.trim(), value: args.value.trim(), source, day: args.day, parent: args.parent ?? null }
    if (!fact.entity || !fact.attr || !fact.value) return 'entity、attr、value 都不能为空；未记录。'
    const before = historyOf(state, fact.entity, fact.attr).at(-1)
    const { state: next, added } = writeFact(state, fact, Number(session.seq), 'agent')
    if (next !== state) store.set(session, next)
    const describe = (value: string, day: number | null, src: Source | null) => {
      const meta = [show.time && day !== null ? `第${day}天` : '', show.source && src ? src : ''].filter(Boolean).join('，')
      return meta ? `${value}（${meta}）` : value
    }
    const key = `${fact.entity}.${fact.attr}=${describe(fact.value, fact.day, source)}`
    if (!added) return `已有相同记录：${key}`
    return `已记录 ${key}${before === undefined ? '' : `；此前：${describe(before.value, before.day, before.source)}`}`
  }
  const factParams = {
    entity: { type: 'string', required: true, description: '实体名，照原文写；不同上层下的同名实体写成"上层/名字"。' },
    attr: { type: 'string', required: true, description: '属性名，尽量复用 <facts> 里已有的属性名。' },
    value: { type: 'string', required: true, description: '属性值。' },
    day: { type: 'integer', required: true, description: '该值成立或被观察到的游戏日。' },
    parent: { type: 'string', description: '该实体所属的上一层实体，例如人所在的村、村所在的地区。声明一次即可，变化时重新声明。' },
  } as const
  const factTool = {
    name: 'fact_write',
    description: '向语义表写入一条事实。旧值不会被覆盖，而是保留为历史版本。',
    output: TEXT_OUTPUT,
  } as const
  result.push(modules.source
    ? defineTool({
      ...factTool,
      parameters: {
        ...factParams,
        source: { type: 'string', required: true, enum: ['observed', 'told', 'inferred'],
          description: 'observed 表示亲眼看到或亲身验证；told 表示别人告知；inferred 表示由其他记录推断。' },
      },
      execute: writeFactTool,
    })
    : defineTool({ ...factTool, parameters: factParams, execute: writeFactTool }))

  if (modules.beliefTool) {
    result.push(defineTool({
      name: 'belief',
      description: '查询某个实体某个属性的分层信念：返回该实体和各上层实体在这个属性上的最近值、记录日、距今天数和由历史版本估计的变化周期；本层记录可能过期或缺失时，提示参考上层。只读，不改记录。',
      parameters: {
        entity: { type: 'string', required: true, description: '实体名。' },
        attr: { type: 'string', required: true, description: '属性名。' },
      },
      output: TEXT_OUTPUT,
      async execute({ entity, attr }, exec) {
        const session = sessionFor(exec)
        const state = store.get(session)
        const name = resolveEntity(state, entity)
        if (name === null) return `语义表里没有实体 ${entity}。`
        const day = today(session)
        const { text, belief } = beliefText(state, name, attr.trim(), day, show)
        const query = { entity: name, attr: attr.trim(), today: day, verdict: belief.verdict, fallback: belief.fallback?.entity ?? null }
        store.set(session, { ...state, beliefs: [...state.beliefs, query].slice(-BELIEFS_KEPT) })
        return text
      },
    }))
  }
  return result
}

export function registerCogmemMode(ctx: Context, config: ResolvedConfig): void {
  registerMemoryMode(ctx, config, cogmemMethod(ctx, config))
  // M2: the history tools scope by context windows; without the notes window there is only w0.
  ctx.sessionProjections.register({
    key: 'contextWindow', stateSchema: windowStateSchema, stateVersion: 1, init: initialWindowState, apply: foldWindow,
  })
  registerHistory(ctx)
}
