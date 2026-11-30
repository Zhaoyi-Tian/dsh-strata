# 记忆模式开发说明

`full`、`summary`、`notes` 之外的模式都由 [src/memory/core.ts](../src/memory/core.ts) 驱动，各模式只实现一个 `MemoryMethod`。所有方法共用同一个模型路由、同一套预算、同一个检索器和同一套日志，便于做通用的记忆方式比较。

## 上下文形状

```text
系统提示 + <memory> 视图（≤ memory.viewTokens） + 最近原文（≤ memory.recentTokens） + 本步输入 + <memory-live>（≤ memory.liveTokens，可选）
```

视图只在移出时更新，两次移出之间前缀字节不变；需要每步都新鲜的少量内容（如当前目标）放进 `live`。

每一步的流程：

1. **`agent/pre-step`**：把「模型上次发言之后的新条目 + 本步输入」拼成 `query`（strata 里就是上一步的工具结果和当前画面）。会话里还没有视图时，把初始视图插在本步输入之前，即系统提示之后。方法定义了 `live` 时：上一份 live 消息替换成一个空的 system 节点（不产生任何消息），再用当前状态调用 `live(io, state, query)`，截到 `memory.liveTokens`，包成 `<memory-live>…</memory-live>`，排在本步输入（含当前画面）之后。
2. **`agent/request`**（拿到本次路由后，本步输入提交前）：
   - 视图之后的条目超过 `memory.recentTokens` 时，从最旧的开始移出，一直移到不超过 `memory.evictToTokens`（默认为 recentTokens 的一半）。不拆开工具调用和结果，最新一条 assistant 消息及之后的内容不移出；放不下时尽量多移。这样两次移出之间上下文只在末尾增长，前缀可以命中缓存。
   - 移出的条目（从旧到新）交给 `write(io, state, evicted)`，返回的新状态写成 `plugin:dsh-strata/memory-state` 记录。
   - 只有发生移出时才调用 `render(io, state, query)` 重新生成视图，core 从末尾截到 `memory.viewTokens`，再包成 `<memory>…</memory>`，并用一次 surface replace 把「旧视图 + 移出的条目」换成新视图（先写 `compaction/prune` 记价，同 `src/window/reset.ts`）。没有移出时视图节点保持字节不变。视图始终只有一份，位置固定在系统提示之后。
   - 追加 `plugin:dsh-strata/memory-dump`：`{ mode, turn, step, contextTokens, recentTokens, evicted, view, live, state }`，其中 `state` 是 `dump?.(state) ?? state`。每次请求一条（重试会多一条），用于区分「没记住」和「没想起」。
3. 宿主提交本步输入，最后是 live 消息。唯一的例外：本步移出了上一份画面快照且画面没变时，宿主会把重新注入的画面追加在 live 之后。

live 的位置：每次请求的最后一条消息。它会落盘，但 surface 上始终只有一份；旧的一份变成空节点，所以缓存只在上一份 live 的位置之后失效，而那之后本来就是新增内容。宿主不支持只作用于单次请求、不落盘的注入：循环构建的请求是冻结的，`llm/stream` 的 `next()` 也不能换参数。

## 接口

```ts
interface EvictedItem {
  seq: SessionSeq
  role: 'user' | 'assistant' | 'tool'
  text: string      // 不含思考；工具调用写成 name(arguments)
  source?: string   // user 消息来源：'user'，或宿主注入的画面 'runtime-context'
  tool?: string     // 工具结果对应的工具名
}

interface MemoryIO {
  ctx: Context; session: Session; config: ResolvedConfig; signal: AbortSignal
  tokens(text: string): number            // 启发式 token 数
  contextTokens(): number                 // 当前上下文估算
  llm(options: { system?: string; prompt: string; maxTokens?: number; tag: string }): Promise<string>
}

interface MemoryStore<S> { get(session: Session): S; set(session: Session, state: S): void }

interface MemoryMethod<S> {
  name: string
  init(): S
  write?(io: MemoryIO, state: S, evicted: readonly EvictedItem[], query: string): Promise<S>  // query 与随后 render 收到的相同
  render(io: MemoryIO, state: S, query: string): string
  live?(io: MemoryIO, state: S, query: string): string
  tools?(store: MemoryStore<S>): ToolDefinition[]
  dump?(state: S): unknown
}
```

约定：

- **状态是纯 JSON**（不用 Map、Set、undefined 字段），当作不可变值，改动时返回新对象。会话恢复靠重放 `memory-state` 记录，不要把状态放在闭包里。
- **只有 `write` 能调模型**。`io.llm` 走 `callMemoryLlm`：使用 agent 当前路由（模型、思考强度相同），`purpose: 'memory-write'`，请求和返回流分别记为 `plugin:dsh-strata/memory-request` / `memory-response`，`tag` 标明是哪一步（如 `extract`、`update`、`reflect`）。`maxTokens` 默认取 `memory.maxOutputTokens`，再退回路由的输出预算。调用失败会抛错并结束本轮；写入一般用下面的 `jsonCall`，它不抛错。
- **`render` 是同步的纯函数**，按重要程度排列内容：超出 `viewTokens` 时从末尾截断。它只在首步和每次移出时调用，所以 `query` 是那一刻的输入；按查询检索的内容会保留到下一次移出。
- **`live` 也是同步纯函数**，每次请求都调用，要短（默认 ≤ 1024 token），只放必须每步新鲜的内容；它按 pre-step 时的状态渲染，所以工具的改动在下一次请求就可见，而本步 `write` 的结果要到再下一步。
- **工具**通过 `store.get/set` 读写状态，`set` 立即持久化；`live` 在下一次请求就反映，视图要到下一次移出才更新。需要模型马上看到的结果（如检索）应写在工具的返回值里。会话用 `sessionFor(exec)`（`src/tools.ts`）取得。
- **共用辅助**都在 [src/memory/items.ts](../src/memory/items.ts)（规格见 [mechanisms.md](mechanisms.md) §0）：
  - `toSteps(evicted, day)` 把移出条目渲染成步 `#seq [第d天] 动作：… → 结果：…`：一次工具调用和它的结果合成一步，助手的其他文字丢掉；画面不渲染，只用来推进天数；每步标的是动作发生时已生效的天数，条目里出现的天数（结果末尾的次日画面、传闻里的旧日期）从下一步起生效；返回值里的 `day` 要存进状态，带给下一批。
  - `lastDay` / `todayOf` 解析游戏日，`queryTail` 取查询末尾 400 字。
  - `domainHint(session)`、`WHAT_TO_REMEMBER`、`EXAMPLE_ITEMS` 是各写入提示词共用的片段。
  - `jsonCall(io, { system?, prompt, tag }, check)` 调一次模型并用 `parseJsonBlock` 解析，`check` 不通过或调用失败时追加 `RETRY_SUFFIX` 重试 1 次，仍失败返回 `{ ok: false, error }`（只有中止会抛错），方法把它记进 `writeError`。
- 需要检索的方法统一用 `src/memory/retrieve.ts` 的 BM25（中文字二元组 + ASCII 词）：`Bm25Index.from(entries)`、`add`、`remove`、`search(query, memory.topK)`。索引不进状态，每次从状态重建即可。

## 新增一个模式

1. 在 `src/memory/<mode>.ts` 里实现方法，并导出注册函数：

   ```ts
   export function registerFooMode(ctx: Context, config: ResolvedConfig): void {
     registerMemoryMode(ctx, config, fooMethod(config))
   }
   ```

   需要额外能力时可以在这里多注册，例如 memgpt 和 cogmem 复用历史工具。注意 `registerHistory` 依赖 notes 的 `contextWindow` 投影，复用前要先注册它（见 [src/memory/memgpt.ts](../src/memory/memgpt.ts)）。
2. 在 `src/config.ts` 的 `MODES` 里加上模式名，在 [src/memory/registry.ts](../src/memory/registry.ts) 里登记注册函数。本模式的配置字段只加在自己的子对象里（如 `mem0: z.object({ … })`），不要改动 `memory` 共用段和其他模式的子对象。
3. 测试放在 `tests/memory/<mode>.spec.ts`，参照 `tests/memory/core.spec.ts`，辅助函数在 `tests/memory/harness.ts`：`game()` 模拟 strata 的单工具循环和画面注入，`routed()` 把 memory-write 调用和 agent 调用分开应答，`dumps()` 读快照，`views()` 取每次请求里的视图。至少覆盖写入、视图和预算。
4. 在 README 的模式表里加一行。

`window` 是最小参考实现（不写入，视图为空），见 [src/memory/window.ts](../src/memory/window.ts)。
