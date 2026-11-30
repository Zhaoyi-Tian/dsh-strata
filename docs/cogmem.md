# CogMem v1

CogMem 是我们自己的记忆方法，跑在共享记忆底座上（见 [memory-core.md](memory-core.md)），预算、检索器和日志都和其他模式相同。设计原则是一个模块只解决一种失败类型，模块之间可以单独关掉做消融。实现在 [src/memory/cogmem.ts](../src/memory/cogmem.ts) 和 [src/memory/cogmem/](../src/memory/cogmem/)，规格见 [mechanisms.md](mechanisms.md) §10。

## 模块与失败类型

| 模块 | 做什么 | 主要防哪种失败 |
|---|---|---|
| M1 目标栏 | `goal_set` / `goal_done`；未完成的目标放在 `live`，每次请求都在末尾重新出现，不会被移出 | 错过、没想起任务约束 |
| M2 原文检索 | 复用 `history_search_contents` / `history_read_item`（另有 `history_list_items`），能查到已经移出的原文 | 没想起细节 |
| M3 语义表 | `(实体, 属性, 值)` 只追加不删除，每个版本带来源（observed / told / inferred）和游戏日；视图只显示和当前观察相关的实体，最新的排在前面 | 没记住、张冠李戴 |
| M5 分层信念 | 上层由模型写入时声明（`parent`），不按 strata 的层级写死。`belief` 返回本层和各上层的最新值、距今天数和变化周期（变化日间隔的中位数；只变过 1 次时用“变化日 − 首次观察日”粗估），并判断是否过期（距今 > staleFactor × 周期）。本层过期或没有记录时，提示参考最近一个没过期的上层 | 过期/过时、错误泛化 |
| M6 巩固 | 条目移出时调用 1 次 LLM，把这一批转成 `fact_write`（`by: consolidate`）。提示词只允许写原文直接给出的信息，不做推断；JSON 解析失败时重试 1 次，仍失败就记 `writeError` | 没记住 |

M4 留到 v2。

## 上下文里的样子

- **视图 `<memory>`**：开头是记忆说明（宿主的规则段落是 `complete`，会挤掉其他系统段落，所以说明跟着视图走），后面是 `<facts>`。实体按优先级排列：观察里出现的实体、它们的上层、未完成目标里提到的实体，最后用 BM25 补足，最多 `maxEntities` 个，超出 `viewTokens` 就不再往下排。视图只在移出时重新生成。
- **live `<goals>`**：每次请求都会重新渲染，所以工具改了之后下一次请求就能看到。
- **today**：取当前观察里最后一个匹配 `dayPattern` 的天数（默认是 `第N天`）。工具里的 today 从最近的观察或工具结果中取，跳过记忆工具自己的返回。

## 工具

| 工具 | 说明 |
|---|---|
| `goal_set(text, id?)` | 新建或更新目标，返回 id |
| `goal_done(id, result?)` | 结束目标，之后不再显示 |
| `fact_write(entity, attr, value, source, day, parent?)` | 写入一个版本，返回“已记录 X.a=v（第d天，src）；此前：…”。`(实体, 属性, 值, 天)` 完全相同的重复写入不生效；不同天的同值写入算再次确认 |
| `belief(entity, attr)` | 只读，返回分层信念；示例见 [mechanisms.md](mechanisms.md) §10.4 |
| `history_*` | M2，见上 |

## 配置与消融

配置都放在 `cogmem` 下，默认所有模块都打开。`ablate.<模块> = false` 就去掉这个模块：工具不注册，对应字段不出现在视图、live 和工具返回里，也不再调用巩固。

| 设置 | 去掉什么 | 预期影响 |
|---|---|---|
| `ablate.goals: false` | 目标工具、`<goals>` 和相应的说明 | 跨天任务约束更容易被忘，“错过”和“没想起”增加 |
| `ablate.source: false` | `fact_write` 的 source 参数，以及所有显示出来的来源 | 分不清亲眼所见、听说和推断，推断出的值容易被当成事实，“错误泛化”增加 |
| `ablate.time: false` | 视图和工具返回中的天数、距今天数、周期和过期提示（天数照常存储） | 无法判断记录是否过期，“过期/过时”增加 |
| `ablate.belief: false` | `belief` 工具，视图里的上层和过期标记 | 不会主动退回上层，层级信息缺失；“过期”和“错误泛化”都应该增加 |
| `ablate.beliefMode: 'text'` | `belief` 工具和计算出的过期判断；视图仍列出上层和原始的距今天数，由模型自己判断 | 用来检验显式算出的周期和过期判断是否比模型自己读原始数据更好 |
| `ablate.consolidate: false` | 巩固调用；语义表里只有模型自己写的内容 | “没记住”大幅增加，结果更依赖模型自觉记笔记，写入开销为 0 |

其他参数：`staleFactor`（1）、`historyShown`（视图里每个属性最多显示几个旧值，2）、`maxEntities`（20）、`existingInPrompt`（巩固提示词里列出的已有实体数，30）、`dayPattern`。

## 快照（归因用）

每次请求写一条 `memory-dump`，`state` 包括：`goals`、`doneGoals`、`table`（实体数和版本数）、`changed`（截至最近一次移出、这一轮新增的版本，包括巩固写入的）、`sinceEviction`（之后由模型写入的版本）、`facts`（每个属性的最新值）、`parents`、`beliefs`（最近 5 次 belief 查询及结论），以及 `writeError`。

判断方法：

- 真值在 `facts` 里、却不在 `view` 里，算“没想起”。
- `facts` 里没有这条，算“没记住”，可以对照 `changed` 和 `writeError` 看是哪一步漏的。
- `beliefs` 记录了模型什么时候被提示参考上层，可以对照真值里的 `own` 字段，判断“错误泛化”是不是 belief 的提示引起的。

## 与规格的差异

- 每批移出多少由底座的低水位 `evictToTokens` 决定，没有 `writeBatchSteps = 4`。
- 记忆说明放在视图开头，没有追加到系统头（原因见上）。
- `beliefMode: 'text'` 不在视图里内联 belief 摘要，只给原始天数和上层，由模型自己判断，这样能和 `tool` 模式形成对照。
- `DOMAIN_HINT` 直接取 agent 自己的系统提示，也就是 strata 的规则段落。
- 重复写入的去重范围是整张表，不只是同一批：同一天、同一个值只记一次。
- 巩固提示词不随消融变化，所以 `source` 和 `time` 的消融只改变模型能看到的内容。
