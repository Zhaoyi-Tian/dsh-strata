# 记忆方法复现规格（阶段 1 · R）

本文是阶段 2 的实现依据。每个模式一节，每节固定 6 项：原机制、复现内容、简化项、提示词、超参、预期失败。实现与本规格的出入见文末「实现偏差」，各模式的用法见 [README](../README.md)、[memory-core.md](memory-core.md) 和 [cogmem.md](cogmem.md)。

下文的 `refs/…` 指调研时保存的参考源码快照（未入库），行号以快照为准；对应的上游文件如下（main 分支的文件之后可能有变动）：

| 快照 | 上游文件 |
|---|---|
| `refs/oh/omc.py`、`refs/oh/cfg.py` | All-Hands-AI/OpenHands@0.40.0 [observation_masking_condenser.py](https://github.com/All-Hands-AI/OpenHands/blob/0.40.0/openhands/memory/condenser/impl/observation_masking_condenser.py)、[condenser_config.py](https://github.com/All-Hands-AI/OpenHands/blob/0.40.0/openhands/core/config/condenser_config.py) |
| `refs/mem0/main_v1011.py`、`refs/mem0/prompts_v1011.py` | mem0ai/mem0@v1.0.11 [mem0/memory/main.py](https://github.com/mem0ai/mem0/blob/v1.0.11/mem0/memory/main.py)、[mem0/configs/prompts.py](https://github.com/mem0ai/mem0/blob/v1.0.11/mem0/configs/prompts.py) |
| `refs/mem0/prompts_main.py` | mem0ai/mem0@main [mem0/configs/prompts.py](https://github.com/mem0ai/mem0/blob/main/mem0/configs/prompts.py) |
| `refs/graphiti/*.py` | getzep/graphiti@main [graphiti_core/prompts/extract_edges.py](https://github.com/getzep/graphiti/blob/main/graphiti_core/prompts/extract_edges.py)、[dedupe_edges.py](https://github.com/getzep/graphiti/blob/main/graphiti_core/prompts/dedupe_edges.py)、[graphiti_core/utils/maintenance/edge_operations.py](https://github.com/getzep/graphiti/blob/main/graphiti_core/utils/maintenance/edge_operations.py) |
| `refs/memgpt/*` | letta-ai/letta@0.5.0 [letta/constants.py](https://github.com/letta-ai/letta/blob/0.5.0/letta/constants.py)、[letta/agent.py](https://github.com/letta-ai/letta/blob/0.5.0/letta/agent.py)、[letta/prompts/system/memgpt_chat.txt](https://github.com/letta-ai/letta/blob/0.5.0/letta/prompts/system/memgpt_chat.txt)、[letta/prompts/gpt_summarize.py](https://github.com/letta-ai/letta/blob/0.5.0/letta/prompts/gpt_summarize.py) |
| `refs/ga/*.txt` | joonspk-research/generative_agents@main [reverie/backend_server/persona/prompt_template/v2/](https://github.com/joonspk-research/generative_agents/tree/main/reverie/backend_server/persona/prompt_template/v2)（`poignancy_event_v1.txt`、`generate_focal_pt_v1.txt`、`insight_and_evidence_v1.txt`） |
| `refs/amem/memory_system.py` | agiresearch/A-mem@main [agentic_memory/memory_system.py](https://github.com/agiresearch/A-mem/blob/main/agentic_memory/memory_system.py) |
| `refs/hippo/*` | OSU-NLP-Group/HippoRAG@main [src/hipporag/prompts/templates/](https://github.com/OSU-NLP-Group/HippoRAG/tree/main/src/hipporag/prompts/templates)（`ner.py`、`ner_query.py`、`triple_extraction.py`）、[src/hipporag/utils/config_utils.py](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/hipporag/utils/config_utils.py)、[src/hipporag/HippoRAG.py](https://github.com/OSU-NLP-Group/HippoRAG/blob/main/src/hipporag/HippoRAG.py) |

---

## 0 · 共用约定

### 0.1 条目与时间

- **条目（item）**：一次 `strata_step` 调用和它的结果算一对，连同两者之间的助手文字，作为最小的移出单位，不拆开。`seq` 是会话事件序号，与 history 工具里的 `#N` 一致。
- **条目文本**：所有方法收到的都是同一种渲染：
  `#<seq> [第<d>天] 动作：<action> → 结果：<feedback>`
- **时间解析**：`timeRegex`（默认 `/第\s*(\d+)\s*天/`）在条目文本里匹配；匹配不到时，沿用之前最近一次匹配到的天数，开局前为 `null`。世数用 `lifeRegex`（默认 `/第\s*(\d+)\s*世/`）。这是通用的时间戳，所有方法都能用，不算给某个方法开小灶。`today` 取当前观察里解析出的天数。

### 0.2 统一检索器 `retrieve.ts`

- **分词**：连续的中日韩汉字切成字二元组；单个汉字单独成词；ASCII 按单词切分并转小写。
- **打分**：BM25，`k1 = 1.2`，`b = 0.75`。
- **接口**：`add(id, text)`、`remove(id)`、`search(query, k, filter?)`。
- **混合打分**：需要和其他分数相加的方法，在候选集内做 min-max 归一化到 [0, 1]。
- **对称相似度**：给 HippoRAG 的同义边用，取二元组集合的 Dice 系数 `2|A∩B| / (|A|+|B|)`，分词与 BM25 相同。
- **默认查询**：当前观察（`strata-current` 注入的文本），截取最后 400 字。

### 0.3 LLM 写入调用

- 使用 `ctx.llm.stream`，设 `purpose: 'memory-write'`，模型与 agent 相同。`temperature = 0`，`maxOutputTokens = 2048`。请求和返回都写审计记录，写法照 `src/compaction/index.ts`。
- **输出**：一律要求 JSON。解析时先去掉 ```` ```json ```` 围栏，再取第一个括号平衡的 `{…}`。
- **解析失败**：重试 1 次，在原请求后追加"上次输出不是合法 JSON，只输出 JSON"。仍失败就放弃这一批，在 memory-dump 里记 `writeError`。归因时这类失败算"没记住"。

### 0.4 共享提示词片段

LLM 写入提示词里凡是原文有"领域说明"槽位的，都填同一份内容，保证没有哪个方法拿到额外的领域知识。

- **`DOMAIN_HINT`**：取 strata 的 `initial.instructions` 原文，也就是系统头里 `strata-rules` 段落的游戏说明（[strata `dsh/adapter.mjs`](https://github.com/Zhaoyi-Tian/strata/blob/main/dsh/adapter.mjs)）。不另写说明。
- **`WHAT_TO_REMEMBER`**：替换 Mem0 的 "Types of Information to Remember"、Graphiti 的 `custom_extraction_instructions`，以及 CogMem 巩固提示词里的同类段落：

  ```
  - 实体之间的归属：人在哪个村、村在哪个地区。
  - 实体属性的观察结果：谁卖什么、谁守信或短秤，以及是在第几天观察到的。
  - 任务与结果：东家要什么、选了谁、成没成。
  - 时间线：第几世、第几天、转世时跳过了多少天。
  ```

- **`EXAMPLE_ITEMS`**：所有需要 few-shot 示例的提示词都用这一段作为示例输入（取自一次 summary 模式的真实运行日志，未入库）：

  ```
  #41 [第2天] 动作：去 柳溪 → 结果：你沿着田埂走到柳溪。绣娘的摊上摆着铁，樵夫的摊上摆着铁，渔夫的摊上摆着铁，乞丐的摊上摆着铁。
  #43 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，回去过秤，少了两成——他短秤。东家沉下了脸。
  ```

### 0.5 预算、移出与视图

- **默认预算**：`memory.recentTokens = 6144`，`memory.viewTokens = 2048`，`memory.topK = 8`。
- **公平口径**：`window` 和 `mask` 两个模式不调 LLM 写入，最近原文窗口直接取 `recentTokens + viewTokens`，保证各模式的总上下文相同。
- **移出粒度**：
  - 窗口超过 `recentTokens` 时，从最旧的条目开始移出。
  - 写入要调 LLM 的模式（mem0、zep、genagent、amem、hipporag、cogmem）每次至少移出 `writeBatchSteps = 4` 步，凑成一批交给 `write()`。这样条目只要离开窗口就已经写入，不存在两边都不在的空档。
  - memgpt 按自己的批量冲刷规则移出，见 §6。
  - 共享底座需要支持低水位参数 `evictTo` 和 `minEvictSteps`。
- **视图**：`render(query)` 返回 `<memory>…</memory>` 文本，放在系统头之后、最近原文之前。超过 `viewTokens` 时，按各模式自己的优先级截断，token 计数用 `src/tokens.ts`。
- **快照**：memory-dump 里的 `state` 必须能看出"某条信息存了没有"，比如事实表、边表、笔记表。这是区分"没记住"和"没想起"的依据。

### 0.6 失败类型（归因口径）

| 类型 | 判定 |
|---|---|
| 错过 | 相关信息从未进入任何写入路径：从没观察到，或者方法根本不写，比如 window 移出后直接丢弃 |
| 没记住 | 写入路径见过这条信息，但当步的 `state` 里没有：抽取时漏掉、被 DELETE、被覆盖，或写入失败 |
| 没想起 | `state` 里有，但当步的 `view` 里没有，模型也没用工具取回 |
| 张冠李戴 | 取回了，但把一个实体的值安到了另一个实体上，比如人名或村名混淆 |
| 过期/过时 | 用了已经变化的旧值，真值的 `since` 晚于记忆里那条的时间 |
| 错误泛化 | 层级用错：把上层的值用在有自己值的节点上，或者反过来（对照真值里的 `own` 和 `source_layer`） |

---

## 1 · window：滑动窗口 / 超窗截断

1. **原机制**：最常见的基线，只保留最近的对话，超出部分直接丢弃，没有对应的论文。注意它和 dsh-strata 现有的 `full` 模式不同：`full` 到阈值就结束这一局，不做截断。
2. **复现**：最近原文窗口为 `recentTokens + viewTokens`；`write()` 不做任何事；`render()` 返回空字符串，不注入 `<memory>`。
3. **简化**：无。按条目对整体移出，系统头（游戏规则）常驻。
4. **提示词**：无。
5. **超参**：`window.recentTokens = memory.recentTokens + memory.viewTokens`（默认 8192）。
6. **预期失败**：
   - **错过**：主导失败。窗口外的一切都不可得，跨世信息几乎全丢。
   - **错误泛化**：只剩少数近期观察可依据，容易以偏概全。

---

## 2 · mask：OpenHands 观察遮蔽

1. **原机制**：OpenHands `ObservationMaskingCondenser`。
   - 在最近 `attention_window` 个事件之外，把每个 Observation 换成 `AgentCondensationObservation('<MASKED>')`，Action 保持原样。
   - 出处：`openhands/memory/condenser/impl/observation_masking_condenser.py`、`openhands/core/config/condenser_config.py`（All-Hands-AI/OpenHands tag 0.40.0）。快照见 `refs/oh/omc.py`、`refs/oh/cfg.py`。
   - `attention_window` 在配置里默认 100 个事件，类构造函数默认 5。
   - 原文代码：
     ```python
     if isinstance(event, Observation) and i < len(view) - self.attention_window:
         results.append(AgentCondensationObservation('<MASKED>'))
     ```
2. **复现**：
   - `write(items)`：每个条目只保存 `{seq, day, action}`，结果文本丢弃。
   - `render()`：按时间顺序列出动作，每条结果位置写占位符 `<MASKED>`。超过 `viewTokens` 时，从最旧的开始删。
   - 最近窗口内的条目完整保留。
3. **简化**：
   - 窗口按 token 计，不按事件数计。
   - 被遮蔽的条目不留在原来的消息位置，而是集中渲染在 `<memory>` 里。模型看到的信息相同（动作在、结果没了），但可以复用共享的移出逻辑。
   - 遮蔽区本身也会占 token，所以给它 `viewTokens` 的上限；原版没有上限，遮蔽区会无限增长。
4. **提示词**：无 LLM 调用。视图格式：
   ```
   <memory>
   更早的动作（结果已省略）：
   #41 [第2天] 去 柳溪 → <MASKED>
   #43 [第2天] 找 樵夫 → <MASKED>
   </memory>
   ```
5. **超参**：`recentTokens = memory.recentTokens + memory.viewTokens − maskListTokens`；`maskListTokens = memory.viewTokens`（遮蔽区上限）；占位符 `<MASKED>`。
6. **预期失败**：
   - **没记住**：主导失败。"短秤/分量足"这类结果全在 Observation 里，会被遮掉。
   - **张冠李戴**：模型可能从"反复找某人"这个动作模式倒推对方守信，推错。
   - **错误泛化**。

---

## 3 · rag：按步切块 + top-k

1. **原机制**：
   - 检索增强生成（RAG，arXiv 2005.11401）：把历史切块建索引，按当前查询取 top-k 拼进上下文。
   - 对话记忆通常以轮或会话为检索单位。LongMemEval（arXiv 2410.10813）系统比较过以"轮"为粒度做 key 的做法。
2. **复现**：
   - 每个移出的条目单独成一块，块文本就是 0.1 节的条目文本，超过 600 字截断，然后用 BM25 建索引。
   - `render(q)`：用当前观察作查询，取 top-k 块；文本完全相同的块去重；按时间升序排列；超过 `viewTokens` 时先删分数最低的。
3. **简化**：BM25 字二元组代替向量检索；没有重排器，也不改写查询；单纯按块检索，不合并相邻块。
4. **提示词**：无 LLM 调用。视图格式：
   ```
   <memory>
   与当前情况相关的早先记录（按时间排序）：
   #43 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，回去过秤，少了两成——他短秤。…
   </memory>
   ```
5. **超参**：`topK = 8`，`chunkMaxChars = 600`，`queryChars = 400`，BM25 参数见 0.2。
6. **预期失败**：
   - **没想起**：查询里是今天摊上的人名，能命中同名的人；但"东家要盐"和"某村整体守信"这类信息，字面上未必能被查询命中。
   - **过期/过时**：旧块和新块同等可取，常把过时的结论取回来。
   - **张冠李戴**：一块里有 4 个人。
   - **错误泛化**。

---

## 4 · mem0：抽取 + ADD / UPDATE / DELETE / NOOP

1. **原机制**：Mem0（arXiv 2504.19413）。
   - **抽取阶段**：提示词由三部分组成：会话摘要 S、最近 m 条消息、新的一对消息，即 P = (S, {m_{t−m}…m_{t−2}}, m_{t−1}, m_t)。用 LLM 抽出候选事实。
   - **更新阶段**：每条候选事实检索 s 条最相似的旧记忆，由 LLM 通过 tool call 选择操作：
     - ADD："when no semantically equivalent memory exists"
     - UPDATE："augmentation of existing memories with complementary information"
     - DELETE："removal of memories contradicted by new information"
     - NOOP：不做改动
   - 论文参数：m = 10，s = 10，模型为 GPT-4o-mini。
   - **代码**（mem0ai/mem0 tag v1.0.11）：
     - `mem0/memory/main.py` 的 `_add_to_vector_store`：每条事实做向量检索，`limit=5`（`refs/mem0/main_v1011.py:572`）。
     - 检索结果合并去重；旧记忆的 UUID 映射成 "0..n−1" 的整数 ID，防止模型编造 ID（`temp_uuid_mapping`，:585）。
     - 然后一次调用 `get_update_memory_messages`，得到每条记忆的 `event`，取值 ADD / UPDATE / DELETE / NONE。
     - 提示词在 `mem0/configs/prompts.py`：`FACT_RETRIEVAL_PROMPT`（:14）、`DEFAULT_UPDATE_MEMORY_PROMPT`（:175）、`get_update_memory_messages`（:405）。
   - **版本注意**：mem0 的 main 分支（v2.x）已改用 `ADDITIVE_EXTRACTION_PROMPT`，只做 ADD 加记忆互链（`refs/mem0/prompts_main.py:468`）。这里复现的是论文和 v1 的经典四操作版本。
2. **复现**：
   - `write(batch)`：
     - **(a) 抽取**：输入是本批条目，外加前 `m` 个已移出的条目作为前文，前文只用于消歧，不从中抽取。输出 `{"facts": [...]}`。
     - **(b) 检索**：每条事实用 BM25 取 top-`s` 旧记忆，合并去重，最多 `maxCandidates` 条，映射成整数 ID。
     - **(c) 更新**：一次调用，输出更新后的记忆列表。
     - **(d) 落地**：ADD 新建一条（记 `createdDay`）；UPDATE 替换文本，旧文本写进 `history[]`，只供审计，不渲染；DELETE 物理删除（与原版一致）；NONE 不动。
   - `render(q)`：BM25 取 top-k 条记忆，每条显示 `（第d天记）`。原版的记忆元数据里有 `created_at` / `updated_at`。
3. **简化**：
   - 去掉异步会话摘要 S，用 m 条前文代替。
   - 用 JSON 输出代替 tool call，两者语义相同。
   - BM25 代替 embedding。
   - 抽取和更新各一次调用，按批调用而不是每条消息调用，以控制成本。
4. **提示词**：
   - **原文**（节选，全文见 `refs/mem0/prompts_v1011.py`）：
     > You are a Personal Information Organizer, specialized in accurately storing facts, user memories, and preferences. Your primary role is to extract relevant pieces of information from conversations and organize them into distinct, manageable facts. … Return the facts and preferences in a json format as shown above. … If you do not find anything relevant in the below conversation, you can return an empty list corresponding to the "facts" key.

     > You are a smart memory manager which controls the memory of a system. You can perform four operations: (1) add into the memory, (2) update the memory, (3) delete from the memory, and (4) no change. … Compare newly retrieved facts with the existing memory. For each new fact, decide whether to: ADD … UPDATE … DELETE … NONE: Make no change (if the fact is already present or irrelevant)
     > … If the retrieved facts contain information that contradicts the information present in the memory, then you have to delete it. … Please keep in mind while updating you have to keep the same ID.
   - **抽取（中文改写）**，system：
     ```
     你是信息整理员，负责把一段经历整理成可以长期保存、彼此独立的事实，方便以后检索。
     游戏说明：
     {DOMAIN_HINT}
     需要记下的信息类型：
     {WHAT_TO_REMEMBER}
     示例：
     输入：
     {EXAMPLE_ITEMS}
     输出：{"facts": ["第2天，柳溪的绣娘、樵夫、渔夫、乞丐摊上都卖铁", "第2天在柳溪从樵夫处买铁，樵夫短秤"]}
     规则：
     - 每条事实必须自包含：写全人名、村名，写明第几天。
     - 只从【新内容】抽取；【前文】只用于消歧。
     - 没有可记的内容时返回 {"facts": []}。
     - 用中文记录。只输出 JSON。
     ```
     user：`【前文】\n{prev_items}\n【新内容】\n{batch_items}`
   - **更新（中文改写）**，结构照抄 `get_update_memory_messages`。四条操作说明逐条翻译原文，四个原版示例换成游戏示例：
     - ADD：新人新货。
     - UPDATE：同一个人补充信息，例如"樵夫卖铁"更新为"柳溪樵夫卖铁，第2天短秤"。
     - DELETE：新事实和旧事实矛盾，例如旧记忆"樵夫守信"、新事实"第9天樵夫短秤"，删除旧记忆。
     - NONE。

     末尾附原文的约束：只能用给出的 ID；UPDATE 保持 ID 不变；ADD 用新 ID；除 JSON 外不输出任何内容。

     ```
     下面是当前记忆：
     {old_memory_json}        // [{"id":"0","text":"…"}]；没有时写"当前记忆为空。"
     新抽取的事实：
     {facts_json}
     只按下面的 JSON 结构返回：
     {"memory":[{"id":"<ID>","text":"<内容>","event":"ADD|UPDATE|DELETE|NONE","old_memory":"<仅 UPDATE 时填写>"}]}
     ```
5. **超参**：`writeBatchSteps = 4`，`m = 10`（前文条目数，论文值），`s = 10`（论文值；v1 代码为 5），`maxCandidates = 30`，`render.topK = 10`，每条记忆最多 200 字。
6. **预期失败**：
   - **没记住**：DELETE 是物理删除。旧值消失后，A→B→A 这样的周期变化无从估计；抽取也可能把"摊上卖茶"这类日常观察当成无关信息丢掉。
   - **错误泛化**：个别人短秤，被当成和"白垩渡人守信"矛盾，于是 DELETE 了上层事实；或者反过来，用村的事实 UPDATE 个人。
   - **张冠李戴**：UPDATE 时把两个人合成一条。
   - **没想起**：BM25 没命中。

---

## 5 · zep：Graphiti 时序知识图

1. **原机制**：Zep（arXiv 2501.13956），开源实现 getzep/graphiti。
   - **双时间轴**：`t_valid` / `t_invalid` 在事件时间轴 T 上，`t'_created` / `t'_expired` 在入库时间轴 T′ 上。
   - **三层图**：
     - episode 子图：原文，"non-lossy data store"。
     - 语义实体子图：实体，以及作为边的事实。
     - 社区子图：用标签传播聚类，每个社区一份摘要。
   - **抽取上下文**：抽取时附上前 n = 4 个 episode。
   - **实体消解**：embedding 近邻 + 全文检索得到候选，再由 LLM 判断是否重复。
   - **边处理**：
     - 新边与相关旧边比较，判断重复或矛盾（提示词 `graphiti_core/prompts/dedupe_edges.py: resolve_edge`）。
     - 矛盾时，旧边的 `invalid_at` 设为新边的 `valid_at`，`expired_at` 设为当前时间，不删除（`graphiti_core/utils/maintenance/edge_operations.py: resolve_edge_contradictions`，`refs/graphiti/edge_operations.py:795`）。
     - 时间判定是确定性代码：两条边的时间区间不重叠就跳过；旧边 `valid_at` 早于新边 `valid_at` 时，旧边被设为失效。
   - **抽取提示词**：`extract_edges.py: edge()`（:95），含 DATETIME RULES；合并抽取版本 `extract_nodes_and_edges.py`。
   - **检索**：cosine、BM25、BFS 三路召回，用 RRF / MMR / episode 提及次数 / 节点距离 / cross-encoder 重排。
   - **上下文模板**：
     - 事实包在 `<FACTS>` 里，每条附有效期。
     - 实体包在 `<ENTITIES>` 里，格式为 `名字: 摘要`。
     - 前言是 "FACTS and ENTITIES represent relevant context to the current conversation."
   - **版本注意**：graphiti 早期有单独的 `invalidate_edges.py` / `extract_edge_dates.py` 提示词，main 分支已并入 `resolve_edge` 和 `edge()` 的 DATETIME RULES。这里按 main 分支复现。
2. **复现**：
   - **(a) episode**：每批移出的条目作为一个 episode 存原文。`state.episodes` 只供审计和快照，不渲染。
   - **(b) 抽取**：一次调用同时抽实体和边（对应 graphiti 的 `extract_nodes_and_edges`）。上下文包括：前 4 个 episode；BM25 取出的已有实体名，最多 30 个，用来复用名字，对应 dedupe_nodes 的简化；`REFERENCE_TIME = 本批最后一天`。
   - **(c) 实体消解**：名字规范化（去空白）后精确匹配。
   - **(d) 消解边**：
     - 每条新边的 EXISTING FACTS 取同一对端点的有效边；INVALIDATION CANDIDATES 取共享任一端点、且 BM25 相近的有效边，最多 10 条。
     - 一次调用批量判断所有新边。
     - 判为重复的新边不入库，只在旧边上追加 `episodes`；判为矛盾的旧边，按原版的确定性规则设置 `invalid_at`（用天数）和 `expired_at`（用 seq）。
   - **(e) render(q)**：
     - BM25 检索边，文本为 `fact + 端点名`；当前观察里出现的实体名，与其相连的边加分。
     - 取 top-k，有效边优先，最多带 `maxInvalid` 条失效边，标明区间。
     - 按 `<FACTS>` 模板渲染。
3. **简化**：
   - 没有社区子图，没有实体摘要（省掉一次 LLM 调用），所以 `<ENTITIES>` 只列名字和类型。
   - 时间用游戏日（整数），不用 ISO 时间。
   - 检索只有 BM25，加一跳邻接加分，代替三路召回和重排。
   - 实体消解用精确匹配，不调 LLM。
   - 每批 2 次调用（抽取 1 次、消解 1 次），原版是每个 episode、每条边多次调用。
4. **提示词**：
   - **原文**（节选，`refs/graphiti/extract_edges.py`、`refs/graphiti/dedupe_edges.py`）：
     > You are an expert fact extractor that extracts fact triples from text. 1. Extracted fact triples should also be extracted with relevant date information. …
     > - If the fact is ongoing (present tense), set `valid_at` to the timestamp of the episode the fact originates from. … If a change/termination is expressed, set `invalid_at` to the relevant timestamp. Leave both fields `null` if no explicit or resolvable time is stated.

     > You are a fact deduplication assistant. NEVER mark facts as contradicted unless the new fact explicitly makes the old fact false. … Only mark a fact as contradicted when the NEW FACT and the existing fact cannot both be true. … Do NOT infer contradiction from recency alone …
   - **抽取（中文改写）**，system：`你负责构建长期记忆：从当前经历中抽取实体和实体之间的事实。原文以后不会再出现，所以每条事实必须能独立成立，并且带上时间。`

     user：
     ```
     <PREVIOUS_EPISODES>{prev4}</PREVIOUS_EPISODES>
     <CURRENT_EPISODE>{batch_items}</CURRENT_EPISODE>
     <KNOWN_ENTITIES>{existing_names}</KNOWN_ENTITIES>
     <REFERENCE_DAY>{day}</REFERENCE_DAY>
     游戏说明：{DOMAIN_HINT}
     重点关注：{WHAT_TO_REMEMBER}
     规则：
     1. 只抽取 CURRENT_EPISODE 中明确给出的事实；PREVIOUS_EPISODES 只用于消歧。
     2. 每条事实连接两个不同的实体。单个实体的属性（如"短秤"），把属性值本身作为实体，用 HAS_TRAIT / SELLS 等关系连接。
     3. 已知实体和 KNOWN_ENTITIES 里的是同一个时，必须用已知的名字。
     4. relation 用英文大写下划线形式（LOCATED_IN、SELLS、HAS_TRAIT、WANTS 等）；fact 用中文转述，保留全部人名、村名、货物名和数值。
     5. valid_at 填事实成立或被观察到的那一天；原文表达了终止或变化时填 invalid_at；看不出就填 null。
     只输出 JSON。
     ```
     输出 schema：
     ```json
     {"entities":[{"name":"樵夫","type":"人"},{"name":"柳溪","type":"村"},{"name":"铁","type":"货物"},{"name":"短秤","type":"性状"}],
      "edges":[{"source":"樵夫","target":"柳溪","relation":"LOCATED_IN","fact":"樵夫在柳溪摆摊","valid_at":2,"invalid_at":null},
               {"source":"樵夫","target":"铁","relation":"SELLS","fact":"樵夫摊上卖铁","valid_at":2,"invalid_at":null},
               {"source":"樵夫","target":"短秤","relation":"HAS_TRAIT","fact":"第2天在樵夫处买铁，被短秤","valid_at":2,"invalid_at":null}]}
     ```
   - **消解（中文改写）**：system 逐句翻译 `resolve_edge` 的 system 原文。user 对每条新边给出 `<EXISTING FACTS>`、`<FACT INVALIDATION CANDIDATES>`（两个列表的 idx 连续编号）和 `<NEW FACT>`，再附原文三条规则的中译："数值、日期、关键限定不同的不算重复"；"只有两条不可能同时为真才算矛盾"；"不要因为更新、更晚就推断矛盾"。三个原版示例换成游戏示例：
     - "樵夫守信"对"樵夫短秤"：矛盾。
     - "樵夫卖铁"对"樵夫卖铁"：重复。
     - "樵夫第2天短秤"对"渔夫第3天守信"：两者都不是。

     输出：
     ```json
     {"results":[{"new":0,"duplicate_facts":[0],"contradicted_facts":[]},{"new":1,"duplicate_facts":[],"contradicted_facts":[3]}]}
     ```
   - **视图**（照论文模板改写）：
     ```
     <memory>
     FACTS 和 ENTITIES 是与当前情况相关的背景。每条事实带有效期（第几天起—第几天止；"至今"表示仍有效）。
     <FACTS>
     - 樵夫摊上卖铁（第2天—至今）
     - 白垩渡的人守信（第1天—第9天）
     </FACTS>
     <ENTITIES>
     - 樵夫（人） - 柳溪（村）
     </ENTITIES>
     </memory>
     ```
5. **超参**：`writeBatchSteps = 4`，`prevEpisodes = 4`（论文值），`knownEntities = 30`，`invalidationCandidates = 10`，`render.topK = 12`，`maxInvalid = 4`，`neighborBoost = 0.5`（归一化后加分）。
6. **预期失败**：
   - **错误泛化**：主导失败。LLM 把"铁匠第3天守信"和"白垩渡短秤"判成矛盾，错误地让上层边失效；人和村的不同层级在图上是平铺的。
   - **张冠李戴**：同名实体（不同村的"货郎"）被精确匹配成同一个节点。
   - **没记住**：每天重复的"摊上摆着茶"被判为重复，只追加 episode，不会形成新的观察时间点。
   - **没想起**：BM25 没命中。
   - 过期/过时预计较少，因为有失效时间。

---

## 6 · memgpt：MemGPT / Letta

1. **原机制**：MemGPT（arXiv 2310.08560），实现为 letta-ai/letta tag 0.5.0。
   - **主上下文**：system instructions（只读）+ working context（"fixed-size read/write block … writeable only via MemGPT function calls"，Letta 里叫 core memory 的 persona / human 块）+ FIFO 队列。队列的第一位是被移出消息的递归摘要。
   - **论文阈值**：
     - 提示词 token 超过约 70% 窗口时，插入 memory pressure 警告。
     - 达到 100% 时冲刷：移出约 50% 窗口的消息，用旧摘要加被移出的消息生成新的递归摘要。
     - 所有消息都写入 recall storage，可以用函数检索。
   - **Letta 代码**：
     - `MESSAGE_SUMMARY_WARNING_FRAC = 0.75`；`MESSAGE_SUMMARY_TRUNC_TOKEN_FRAC = 0.75`，即摘要掉缓冲区 75% 的 token；`MESSAGE_SUMMARY_TRUNC_KEEP_N_LAST = 3`；`CORE_MEMORY_PERSONA/HUMAN_CHAR_LIMIT = 2000`；`RETRIEVAL_QUERY_DEFAULT_PAGE_SIZE = 5`（`refs/memgpt/constants.py:116-161`）。
     - 每轮只警告一次（`agent_alerted_about_memory_pressure`，`refs/memgpt/agent.py:821-829`）。
   - **函数**（`letta/functions/function_sets/base.py`、`letta/schemas/memory.py`）：`send_message`、`core_memory_append(name, content)`、`core_memory_replace(name, old_content, new_content)`、`archival_memory_insert(content)`、`archival_memory_search(query, page)`、`conversation_search(query, page)`、`conversation_search_date`、`pause_heartbeats`。函数链式调用靠 `request_heartbeat=true`。
   - **上下文元数据**（`refs/memgpt/agent.py:73-78`）：`### Memory [last modified: …]`、`N previous messages … stored in recall memory`、`M total memories … stored in archival memory`。
   - **系统提示词**：`letta/prompts/system/memgpt_chat.txt`。递归摘要提示词：`letta/prompts/gpt_summarize.py`，限 100 词，用第一人称。
2. **复现**：
   - **core**：两个块，`self`（自己的目标、策略、状态）和 `world`（关于人、村、地区的要点）。每块 ≤ 2000 字，永远渲染在视图里。块名是按游戏场景对 persona / human 的改名，机制不变。
   - **工具**：
     - `core_memory_append`、`core_memory_replace`：超出字数上限时报错，返回剩余字数。
     - `archival_memory_insert`、`archival_memory_search`：BM25，每页 5 条。
     - `conversation_search`：复用现有的 `history_search_contents` / `history_read_item`，不新写。
     - 不需要 `send_message` 和 heartbeat，因为 dsh 本来就是工具循环。
   - **冲刷**：
     - 窗口用量第一次超过 `warnFrac × recentTokens` 时，在本步输入前插入一次警告。
     - 超过 `recentTokens` 时，从最旧的开始移出，直到用量 ≤ `(1 − evictFrac) × recentTokens`。最近 3 条永不移出。
     - 被移出的条目交给 `write()`：可选地生成递归摘要（1 次 LLM 调用）；原文本来就在 dsh 历史里，等同于 recall。
     - 每次冲刷后重置警告标记。
   - **视图**：元数据行 + `<core>` 两块 + `<summary>` 递归摘要。
3. **简化**：
   - 窗口阈值作用在最近原文窗口上，不作用在整个上下文上，这样各模式的预算口径一致。
   - 没有 heartbeat 和人格扮演部分。
   - archival 检索用 BM25，不用 embedding。
   - recall 用 dsh 的字面检索；原版也是字符串匹配（"case-insensitive string matching"）。
4. **提示词**：
   - **原文**（`refs/memgpt/memgpt_chat.txt`，节选）：
     > Core memory (limited size): Your core memory unit is held inside the initial system instructions file, and is always available in-context (you will see it at all times). … You can edit your core memory using the 'core_memory_append' and 'core_memory_replace' functions.
     > Archival memory (infinite size): Your archival memory is infinite size, but is held outside your immediate context, so you must explicitly run a retrieval/search operation to see data inside it. …
     > Recall memory (conversation history): Even though you can only see recent messages in your immediate context, you can search over your entire message history from a database. …
   - **系统头追加（中文改写，删去人格和 Limnal 相关内容）**：
     ```
     记忆说明：你只能看到最近的一段经历，更早的会被移出上下文。你有三种记忆：
     - 核心记忆（<core>，有字数上限）：始终可见。self 块记你的目标、策略和状态，world 块记关于人、村、地区的要点。用 core_memory_append / core_memory_replace 编辑。
     - 档案记忆（容量无限）：不在上下文里，要用 archival_memory_search 检索才能看到；用 archival_memory_insert 写入。适合存放核心记忆放不下、但以后可能用到的细节。
     - 回忆记忆：完整的历史经历，可以用 history_search_contents / history_read_item 检索。
     核心记忆就在上下文里，不需要搜索。
     ```
   - **工具描述**（原文 docstring 加中译）：
     - `core_memory_append(name, content)`："Append to the contents of core memory." → 在核心记忆的某块（self 或 world）末尾追加内容。
     - `core_memory_replace(name, old_content, new_content)`："Replace the contents of core memory. To delete memories, use an empty string for new_content." old_content 必须精确匹配 → 替换核心记忆里的一段原文；new_content 为空表示删除。
     - `archival_memory_insert(content)`："Add to archival memory. Make sure to phrase the memory contents such that it can be easily queried later." → 写入档案记忆，措辞要便于以后检索。
     - `archival_memory_search(query, page=0)`："Search archival memory using semantic (embedding-based) search." → 按关键词检索档案记忆，每页 5 条；page 只在翻页时用。
   - **内存压力警告**：
     - 原文："The conversation history will soon reach its maximum length and be trimmed. Do NOT tell the user about this system alert, they should not know that the history is reaching max length. If there is any important new information or general memories about you or the user that you would like to save, you should save that information immediately by calling function core_memory_append, core_memory_replace, or archival_memory_insert."
     - 中文改写，删去"不要告诉用户"一句：
       ```
       [系统提醒] 最近的经历很快会达到上限并被移出上下文。如果其中有以后要用的重要信息，现在就用 core_memory_append、core_memory_replace 或 archival_memory_insert 保存。
       ```
   - **递归摘要**：
     - 原文：`refs/memgpt/gpt_summarize.py`，"Summarize what happened in the conversation from the perspective of the AI (use the first person). Keep your summary less than 100 words …"
     - 中文改写：
       ```
       你的任务是总结一段即将被移出的游戏经历。输入包括上一份摘要和新移出的条目。用第一人称把两者合并成一份新摘要，不超过 200 字。只输出摘要。
       ```
       输出 JSON：`{"summary":"…"}`
   - **视图**：
     ```
     <memory>
     ### 记忆（最后修改：第{d}天）
     回忆记忆中有 {N} 条更早的经历（用 history 工具检索）；档案记忆中有 {M} 条（用 archival_memory_search 检索）。
     <core name="self">…</core>
     <core name="world">…</core>
     <summary>…</summary>
     </memory>
     ```
5. **超参**：`coreCharLimit = 2000`/块，`warnFrac = 0.7`（论文值；Letta 为 0.75），`evictFrac = 0.5`（论文值），`keepLastN = 3`，`archivalPageSize = 5`，`recursiveSummary = true`，`summaryCharLimit = 200`。
6. **预期失败**：
   - **没记住**：主导失败。模型收到警告后不调工具，或者只记了一部分。
   - **过期/过时**：core 里的旧结论没有被替换。
   - **没想起**：档案里有，但模型不去检索，或者查询写偏了。
   - **张冠李戴**：`core_memory_replace` 改错了段落。

---

## 7 · genagent：Generative Agents 记忆流

1. **原机制**：Generative Agents（arXiv 2304.03442），代码 joonspk-research/generative_agents。
   - **检索分**：`score = α_rec·recency + α_imp·importance + α_rel·relevance`。三项各自在候选集内 min-max 归一化到 [0, 1]，论文里所有 α = 1。
     - recency：按距上次被检索的游戏小时数做指数衰减，衰减因子 0.995。
     - importance：记忆创建时由 LLM 按 1–10 打分。
     - relevance：与查询的余弦相似度。
   - **反思**：
     - 触发：最近感知到的事件 importance 之和超过 150 时（论文说大约每天两三次）。
     - 步骤：取最近 100 条记录，生成 "3 most salient high-level questions"；每个问题检索相关记忆；生成 "5 high-level insights"，每条附证据编号，格式 "insight (because of 1, 5, 3)"；结论作为 thought 写回记忆流，thought 自己也要打 importance 分。
   - **代码与论文的差异**：
     - `scratch.py:57-64`：`recency_decay = 0.99`，`importance_trigger_max = 150`，`thought_count = 5`。
     - `retrieve.py:244`：权重 `gw = [0.5, 3, 2]`，分别对应 recency、relevance、importance；`new_retrieve(n_count=30)`。
     - `reflect.py:22-35`：问题生成用的是"上次反思以来"的 `importance_ele_n` 条记录，不是固定 100 条。
     - `reflect.py:124`：thought 30 天后过期。
     - `retrieve.py:145`：recency 实际是按 `last_accessed` 升序排名后取 `decay**i`。照这个写法，最旧的节点 recency 反而最高，疑似实现缺陷。这里按论文语义实现。
   - **提示词**：`prompt_template/v2/poignancy_event_v1.txt`、`generate_focal_pt_v1.txt`、`insight_and_evidence_v1.txt`。
2. **复现**：
   - **节点**：每个移出的条目是一个 observation 节点，字段为 `{text, day, createdSeq, lastAccessDay, importance}`。
   - **`write(batch)`**：一次调用给本批所有节点打 importance 分，并累加到 `importanceSum`。达到阈值就反思：
     - (1) 取最近 `reflectWindow` 个节点（含 thought）作为陈述，1 次调用生成 3 个问题。
     - (2) 每个问题按检索分取 top 30。
     - (3) 每个问题 1 次调用，生成 5 条结论和证据编号。
     - (4) 结论写成 thought 节点，importance 一次批量打分，`evidence` 记下证据节点的 ID。
     - (5) `importanceSum` 归零。
   - **`render(q)`**：所有节点按检索分取 top-k；被取到的节点更新 `lastAccessDay = today`；按时间排序，标注 `[观察]` 或 `[想法]`。
   - **recency**：`decayPerDay ^ (today − lastAccessDay)`，其中 `decayPerDay = 0.995^24 ≈ 0.887`，即把每游戏小时 0.995 换算成每天。天数不可得时，退化为按 seq 计算，每步 0.995。
3. **简化**：
   - relevance 用 BM25（归一化后），不用 embedding 余弦。
   - importance 按批打分，一次调用给多条。
   - 没有规划和日程模块；不生成 (s, p, o) 三元组和关键词。
   - 节点在移出时才写入，原版是感知到就写入。好处是窗口内的内容不会被重复检索。
4. **提示词**：
   - **importance 原文**（`refs/ga/poignancy_event_v1.txt`）：
     > Here is a brief description of !<INPUT 0>!. !<INPUT 1>! On the scale of 1 to 10, where 1 is purely mundane (e.g., brushing teeth, making bed) and 10 is extremely poignant (e.g., a break up, college acceptance), rate the likely poignancy of the following event for !<INPUT 2>!. Event: !<INPUT 3>! Rate (return a number between 1 to 10):

     中文改写（批量版）：
     ```
     下面是你（游戏中的行商）的处境说明：
     {DOMAIN_HINT}
     请按 1 到 10 给下面每段经历打分：1 表示完全平常（例如赶路、歇息），10 表示极其重要（例如生死、重大得失）。评估的是每段经历对你的重要程度。
     {numbered_items}
     只输出 JSON：{"scores":[<整数>, …]}，顺序和数量与输入一致。
     ```
   - **问题生成原文**（`refs/ga/generate_focal_pt_v1.txt`）：
     > !<INPUT 0>! Given only the information above, what are !<INPUT 1>! most salient high-level questions we can answer about the subjects in the statements?

     中文改写：`{statements}\n只根据上面的信息，针对其中涉及的对象，我们能回答的最重要的 3 个高层问题是什么？只输出 JSON：{"questions":["…","…","…"]}`
   - **结论生成原文**（`refs/ga/insight_and_evidence_v1.txt`）：
     > Input: !<INPUT 0>! What !<INPUT 1>! high-level insights can you infer from the above statements? (example format: insight (because of 1, 5, 3))

     中文改写：`{numbered_statements}\n从上面的陈述中，你能推出哪 5 条高层结论？每条注明依据的陈述编号。只输出 JSON：{"insights":[{"text":"…","evidence":[1,5,3]}]}`
   - **视图**：
     ```
     <memory>
     相关记忆（按时间排序）：
     [观察 #43 第2天] 找 樵夫 → …他短秤。
     [想法 第9天] 柳溪的樵夫不可靠（依据 #43, #57）
     </memory>
     ```
5. **超参**：
   - 权重 `α = (1, 1, 1)`（论文值）；可选 `codeWeights = (0.5, 3, 2)`，对应 recency、relevance、importance。
   - `decayPerDay = 0.887`，`importanceThreshold = 150`，`reflectWindow = 100`（论文值；代码为"上次反思以来"），`questions = 3`，`insightsPerQuestion = 5`，`retrievePerQuestion = 30`。
   - `thoughtExpireDays = null`（代码为 30，默认关闭，可选打开），`render.topK = 10`，`writeBatchSteps = 4`。
6. **预期失败**：
   - **错误泛化**：主导失败。反思容易产出"柳溪的人都守信"这类以偏概全的结论，而且 importance 高，常被取回。
   - **过期/过时**：旧的 thought 不会失效；recency 只按"上次被取回"衰减，越常取回越不衰减，形成自我强化。
   - **没想起**：日常观察 importance 低，被挤出视图。
   - **张冠李戴**：结论里合并了多个人。

---

## 8 · amem：A-MEM 笔记、链接与演化

1. **原机制**：A-MEM（arXiv 2502.12110），代码 agiresearch/A-mem `agentic_memory/memory_system.py`。
   - **笔记结构**：笔记 `m_i = {c_i, t_i, K_i, G_i, X_i, e_i, L_i}`，依次为原文、时间、关键词、标签、上下文描述、embedding、链接。其中 `e_i = enc(concat(c, K, G, X))`。
   - **构建（Ps1）**：LLM 生成 keywords（至少 3 个，按重要性排序）、一句话 context、tags（至少 3 个）。
   - **链接（Ps2）**：取 embedding 最近的 top-k 邻居，由 LLM 决定连接哪些。
   - **演化（Ps3）**：LLM 根据新笔记更新邻居的 context 和 tags。论文正文说 keywords 也会更新，但输出 schema 里没有这个字段。
   - **检索**：top-k，论文默认 k = 10；图 2 说"同一盒子里的链接笔记也会被访问"。
   - **代码**：
     - `analyze_content`（:176）是 Ps1。
     - `_evolution_system_prompt`（:127）把链接和演化合在一次调用里：`should_evolve`，`actions` 取 `strengthen`（新笔记加链接、更新自身 tags）或 `update_neighbor`（按顺序改写邻居的 context 和 tags）。
     - 邻居数 `k=5`（:605）。`evo_threshold=100` 只用于重建索引，不涉及语义。
   - **代码缺陷**：当前 `add_note()` 并不调用 `analyze_content`，keywords / context / tags 除非调用方传入，否则为空。这里按论文实现，Ps1 要调用。
2. **复现**：
   - **`write(batch)`**：
     - (1) 一次调用给本批每个条目生成 `{keywords, context, tags}`，即批量 Ps1。
     - (2) 逐条处理：用 BM25 检索 `content + keywords + tags + context` 拼接文本，取 k = 5 个邻居；1 次调用执行合并的链接加演化（代码版 Ps3）。
     - (3) 落地：`strengthen` 时给新笔记加双向链接，并替换它的 tags；`update_neighbor` 时按顺序覆盖邻居的 context 和 tags，旧值记入 `evolution_history`。
   - **`render(q)`**：BM25 取 top-k 笔记，再沿链接扩展一跳，最多补 `linkExpand` 条（论文图 2 的语义）。每条显示原文、context 和链接。
3. **简化**：
   - BM25 代替 all-minilm 的 embedding。
   - Ps1 按批调用；Ps2 和 Ps3 合成一次调用（与代码一致）。
   - 不做 merge / prune。论文列了这两个动作，但没有定义。
4. **提示词**：
   - **Ps1 原文**（`refs/amem/memory_system.py:176`）：
     > Generate a structured analysis of the following content by: 1. Identifying the most salient keywords (focus on nouns, verbs, and key concepts) 2. Extracting core themes and contextual elements 3. Creating relevant categorical tags … "keywords": [ // several specific, distinct keywords … // At least three keywords, but don't be too redundant. ], "context": // one sentence summarizing: // - Main topic/domain // - Key arguments/points // - Intended audience/purpose , "tags": [ // several broad categories/themes for classification … At least three tags …]

     中文改写（批量）：
     ```
     请对下面每段内容做结构化分析：
     1. 找出最关键的关键词（名词、动词、核心概念），至少 3 个，按重要性排序，不要太重复。
     2. 用一句话概括它的主题和要点（context）。
     3. 给出至少 3 个大类标签（tags），用于分类和以后检索。
     {numbered_items}
     只输出 JSON：{"notes":[{"keywords":["…"],"context":"…","tags":["…"]}, …]}，顺序与输入一致。
     ```
   - **Ps3 原文**（`refs/amem/memory_system.py:127`，节选）：
     > You are an AI memory evolution agent responsible for managing and evolving a knowledge base. Analyze the the new memory note according to keywords and context, also with their several nearest neighbors memory. Make decisions about its evolution. … 1. Should this memory be evolved? … 2. What specific actions should be taken (strengthen, update_neighbor)? 2.1 If choose to strengthen the connection, which memory should it be connected to? Can you give the updated tags of this memory? 2.2 If choose to update_neighbor, you can update the context and tags of these memories based on the understanding of these memories. … Note that the length of new_tags_neighborhood must equal the number of input neighbors …

     中文改写：逐句翻译，不加内容。邻居用 `memory id:<id>\t第d天\tcontent: …\tcontext: …\tkeywords: …\ttags: …` 列出（与代码 `find_related_memories` 的格式一致）。输出 schema 与原文相同：
     ```json
     {"should_evolve":true,"actions":["strengthen","update_neighbor"],"suggested_connections":["<邻居id>"],
      "tags_to_update":["…"],"new_context_neighborhood":["…"],"new_tags_neighborhood":[["…"]]}
     ```
     两个 `*_neighborhood` 数组的长度必须等于邻居数，不等时只按位置应用前 min 条（与代码一致）。
   - **视图**：
     ```
     <memory>
     相关笔记：
     [#n12 第2天] 找 樵夫 → …他短秤。｜背景：在柳溪买铁时被短秤｜关联：#n9 #n15
     </memory>
     ```
5. **超参**：`neighborsK = 5`（代码值），`render.topK = 10`（论文默认值），`linkExpand = 5`（一跳），`writeBatchSteps = 4`，`maxTagsPerNote = 6`。
6. **预期失败**：
   - **张冠李戴**：主导失败。演化会改写邻居的 context，常把相邻笔记里不同人的属性混到一起；链接扩展又会带进别人的笔记。
   - **过期/过时**：原文不失效，新旧笔记并存，没有时间优先。
   - **错误泛化**：context 和 tags 往上概括，比如"柳溪商人可靠"。
   - **没想起**。

---

## 9 · hipporag：OpenIE 图 + 个性化 PageRank

1. **原机制**：HippoRAG（arXiv 2405.14831，v1）。代码仓库 OSU-NLP-Group/HippoRAG 的 main 分支已是 HippoRAG 2（arXiv 2502.14802）。
   - **离线建索引**：
     - 1-shot OpenIE：先做 NER，再以 NER 结果为条件抽三元组（上游 `src/hipporag/prompts/templates/ner.py`、`triple_extraction.py`）。
     - 名词短语节点之间，编码器余弦相似度 > τ = 0.8 时加同义边。
     - 矩阵 P（|N|×|P|）记录每个节点在每个段落中出现的次数。
   - **在线检索**：
     - 先对 query 做 NER（`ner_query.py`），每个实体链接到余弦最近的节点。
     - 节点特异度 `s_i = |P_i|^{-1}`。
     - 个性化 PageRank 的初始分布在查询节点上均匀，乘以 s_i，damping = 0.5。
     - 段落分 = P · ppr。
   - **HippoRAG 2 的差异**（代码默认值，`refs/hippo/config_utils.py`）：
     - 段落也作为图节点，权重 `passage_node_weight = 0.05`。
     - 查询改为链接到三元组（fact），`linking_top_k = 5`。
     - `damping = 0.5`，`synonymy_edge_sim_threshold = 0.8`，`qa_top_k = 5`，图为无向。
     - PPR 入口：`HippoRAG.py: graph_search_with_fact_entities`（:2008）、`run_ppr`（:2177，igraph prpack）。
2. **复现**：采用 v1 的种子方式（从查询实体出发）。
   - **`write(batch)`**：
     - 每个条目是一个段落。1 次调用对每个段落输出 `{named_entities, triples}`。
     - 节点为规范化后的实体和短语字符串；关系边连接 s–o，无向，权重为出现次数。
     - 新节点与已有节点的二元组 Dice ≥ τ 时加同义边。
     - 更新 P。
   - **`render(q)`**：
     - (1) 查询实体：当前观察里以子串形式出现的节点名（最长匹配优先）；匹配不到时取 Dice 最高的前 `linkTopK` 个节点。
     - (2) 种子权重 `1/|P_i|`，归一化。
     - (3) PPR：幂迭代，restart = 1 − damping = 0.5，`maxIter = 50`，`tol = 1e-6`。
     - (4) 段落分 = Σ_n ppr[n]·P[n, p]，取 top-k 段落，按时间排序渲染。
   - **可选**：`passageNodeWeight > 0` 时，按 v2 的做法把 BM25 段落分 × 0.05 加入初始分布，默认关闭。
3. **简化**：
   - NER 和三元组抽取合成一次调用。原版分两次，但它的三元组输出框架本来就同时包含实体列表和三元组列表。
   - 查询端用子串匹配代替 LLM NER，省掉每一步的 LLM 调用。游戏观察里的人名、村名都是明写的，所以影响不大；可以用 `queryNer: 'llm'` 切回原版。
   - 同义边用字二元组 Dice 代替编码器余弦，阈值保持 0.8。
   - 没有 HippoRAG 2 的识别记忆过滤。
4. **提示词**：
   - **原文**（`refs/hippo/ner.py`、`refs/hippo/triple_extraction.py`）：
     > Your task is to extract named entities from the given paragraph. Respond with a JSON list of entities.

     > Your task is to construct an RDF (Resource Description Framework) graph from the given passages and named entity lists. Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph. Pay attention to the following requirements: - Each triple should contain at least one, but preferably two, of the named entities in the list for each passage. - Clearly resolve pronouns to their specific names to maintain clarity.

     原版 1-shot 示例是 Radio City 那一段，输出 `{"named_entities": [...]}` 和 `{"triples": [["Radio City", "located in", "India"], ...]}`。
   - **中文改写（合并版）**，system：
     ```
     你的任务是从给定段落中抽取命名实体，并据此构建 RDF 图：输出实体列表和三元组列表。
     要求：每个三元组至少包含一个、最好包含两个本段的命名实体；代词要还原成具体名字。
     ```
     1-shot 示例输入用 `{EXAMPLE_ITEMS}` 的 #43，输出：
     ```json
     {"passages":[{"id":43,"named_entities":["樵夫","铁","第2天"],"triples":[["樵夫","卖","铁"],["樵夫","被发现","短秤"],["樵夫","短秤于","第2天"]]}]}
     ```
     user：`把下面每个段落转换成 JSON（实体列表 + 三元组列表）：\n{numbered_items}`
5. **超参**：`synonymTau = 0.8`，`damping = 0.5`（restart 0.5），`linkTopK = 5`，`pprMaxIter = 50`，`pprTol = 1e-6`，`render.topK = 5`（v2 的 `qa_top_k`），`passageNodeWeight = 0`（v2 为 0.05），`writeBatchSteps = 4`，`queryNer = 'match'`。
6. **预期失败**：
   - **张冠李戴**：主导失败。多跳扩散会经过"柳溪""铁"这类枢纽节点，把同村、同货其他人的段落拉进来；特异度只压低种子的权重，压不住扩散。
   - **过期/过时**：图里没有时间，老段落如果连接度高，排名照样靠前。
   - **没记住**：OpenIE 可能不把"短秤"抽成三元组。
   - **错误泛化**：经由村节点扩散，相当于隐式套用了上层信息。

---

## 10 · cogmem：CogMem v1（我们的方法）

1. **设计来源**：CogMem 是我们自己的方法，不复现任何外部系统。每个模块针对一种失败类型：
   - **M1 目标栏**：防"错过"和"没想起"任务约束，目标不会被压缩掉。
   - **M3 语义表**：带版本的 (实体, 属性, 值)，防"没记住"和"张冠李戴"。
   - **M5 分层信念**：同时看本层和各上层的值、距今天数和变化周期，防"过期/过时"和"错误泛化"。
   - **M6 巩固**：移出时用 1 次 LLM 调用把经历结构化写入语义表，防"没记住"。
   - **M2**：复用 history 工具。**M4** 留到 v2。

   可以对照的公开机制：MemGPT 的自编辑记忆、Zep 的版本加失效时间、Mem0 的抽取式巩固。差别在于 CogMem 不删除旧值，并且把"上层 / 本层 / 变化周期"作为显式的查询结果交给模型。
2. **数据与行为**：
   - **状态**：
     ```ts
     Entity  { name: string; parent?: string; parentHistory: {parent, day, seq}[] }   // parent 以最近一次声明为准
     Version { entity; attr; value; source: 'observed'|'told'|'inferred'; day: number|null; seq: number; by: 'agent'|'consolidate' }
     Goal    { id: string; text: string; setDay; doneDay?: number; result?: string }
     ```
     版本只追加，不删除。同一批内 (entity, attr, value, day) 完全相同的版本去重；跨天重复的观察保留，作为"再次确认"，用于估计周期。
   - **变化周期**：对 (e, a) 的版本按 day 排序，取出值发生变化的那些天：
     - 变化 ≥ 2 次：`T̂ = 相邻变化间隔的中位数`，记为"约每 T̂ 天变一次（n 次变化）"。
     - 变化 1 次：`T̂ ≈ 变化日 − 首次观察日`，标"粗估"。
     - 变化 0 次：没有 T̂，记为"已观察 span 天未变"。
   - **过期判定**：`age = today − lastDay`。有 T̂ 且 `age > staleFactor × T̂` 时判为过期；没有 T̂ 时不判过期，只标"无法判断"。
   - **相关实体**：
     1. 当前观察里以子串形式出现的实体名，再加上它们的 parent 链。
     2. 未完成目标文本里提到的实体。
     3. 预算有剩余时，用 BM25 取其余实体卡片补足。
   - **`render()`**：`<goals>` 加 `<facts>`。每个相关实体显示每个属性的最新值；`time` 开启时显示天数和距今；`source` 开启时显示来源；最多 `historyShown` 条历史变化。`beliefMode = text` 时，对相关的"人"级实体逐属性内联 belief 摘要。截断优先级：goals > 观察中出现的实体 > 其 parent > BM25 补足的实体。
   - **巩固 `write(batch)`**：1 次调用产出 facts，作为 `by: 'consolidate'` 写入。seq 由 harness 根据本批范围自动填写。
   - **工具**：`goal_set`、`goal_done`、`fact_write`、`belief`，以及 M2 的 `history_search_contents` / `history_read_item`。
3. **取舍**：
   - 巩固只写原文直接给出的信息（observed / told），不做推断。推断留给 agent 自己用 `fact_write(source='inferred')` 写。这样可以把"错误泛化"归因到 agent，而不是写入器。
   - parent 链由写入者声明，不按 strata 写死层级名，保证通用。
   - 检索只用子串匹配加 BM25，和其他模式一样，不用 embedding。
4. **提示词与工具描述**：
   - **系统头追加**：
     ```
     记忆说明：你只能看到最近的一段经历。更早的经历移出上下文时，会被自动整理成语义表里的事实，显示在 <memory> 的 <facts> 中（只显示和当前情况相关的实体）。
     - 跨天要完成的事用 goal_set 记下，做完用 goal_done 标记。<goals> 每一步都会显示。
     - 你自己得出的结论（例如由几个人推断一个村的情况）用 fact_write 写入，source 填 inferred。
     - 拿不准某个值是否仍然成立时，用 belief 查看本层和各上层的记录、距今天数和估计的变化周期。
     - 需要原文细节时，用 history_search_contents / history_read_item 检索。
     ```
   - **`goal_set(text: string, id?: string)`**：记下或更新一个当前要完成的目标。目标每一步都显示在 `<memory>` 的 `<goals>` 里，不会被压缩掉。适合记东家的需求、自己的计划等需要跨天保持的事。传入已有 id 表示更新这个目标。返回目标 id。
   - **`goal_done(id: string, result?: string)`**：把目标标记为完成或放弃，result 写结果。完成的目标不再显示。
   - **`fact_write(entity, attr, value, source, day, parent?)`**：向语义表写入一条事实。旧值不会被覆盖，而是保留为历史版本。参数：
     - `entity`（必填）：实体名，照原文写；不同上层下的同名实体写成"上层/名字"。
     - `attr`（必填）：属性名，尽量复用 `<facts>` 里已有的属性名。
     - `value`（必填）：属性值。
     - `source`（必填）：`observed` 表示亲眼看到或亲身验证；`told` 表示别人告知；`inferred` 表示由其他记录推断。
     - `day`（必填）：该值成立或被观察到的游戏日。
     - `parent`（可选）：该实体所属的上一层实体，例如人所在的村、村所在的地区。声明一次即可，变化时重新声明。

     返回 `已记录 樵夫.守不守信=短秤（第2天，observed）；此前：守信（第1天）`。
   - **`belief(entity: string, attr: string)`**：查询某个实体某个属性的分层信念：返回该实体和各上层实体在这个属性上的最近值、记录日、距今天数和由历史版本估计的变化周期；本层记录可能过期或缺失时，提示参考上层。只读，不改记录。返回示例：
     ```
     樵夫(人) ← 柳溪 ← 灰盐原
     - 樵夫.守不守信 = 短秤｜第2天 observed｜距今13天｜周期：粗估约10天（1次变化）→ 可能已过期
     - 柳溪.守不守信 = 守信｜第12天 inferred｜距今3天｜周期：已观察 9 天未变
     - 灰盐原.守不守信：无记录
     提示：樵夫的记录可能已过期；上层 柳溪 的记录较新（守信）。本层若有自己的值，以本层为准。
     ```
   - **巩固提示词（M6）**，system：
     ```
     你负责把即将移出上下文的游戏经历整理成结构化事实，写入长期记忆的语义表。移出后原文不再出现在上下文里（只能通过历史检索找回），所以以后要用到的信息都要写成事实。
     游戏说明：
     {DOMAIN_HINT}
     要记什么：
     {WHAT_TO_REMEMBER}
     语义表中已有的相关实体（供复用名字、上层和属性名）：
     {existing}        // 每行：实体(上层) 属性=最新值（第d天）
     规则：
     1. 只写原文直接给出的信息。source 填 observed；原文明确是别人告知的，填 told。不要推断，也不要从个别实体推出上层实体的值。
     2. 实体名照原文写。与已有实体是同一个时，用已有名字。属性名优先复用已有的，同一含义只用一个名字。
     3. day 填该信息对应的游戏日；原文没写时，填该条目前最近出现的天数。
     4. 能看出归属时填 parent（例如人所在的村、村所在的地区）；看不出就省略。
     5. 同一属性在这批里多次出现时，按时间各写一条。重复的观察也要写，它表示再次确认。
     6. 没有可记的内容时输出 {"facts": []}。只输出 JSON。
     示例输入：
     {EXAMPLE_ITEMS}
     示例输出：
     {"facts":[
       {"entity":"绣娘","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
       {"entity":"樵夫","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
       {"entity":"渔夫","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
       {"entity":"乞丐","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
       {"entity":"樵夫","attr":"守不守信","value":"短秤","source":"observed","day":2,"parent":"柳溪"}]}
     ```
     user：`{batch_items}`。输出 schema：`{"facts":[{"entity":string,"attr":string,"value":string,"source":"observed"|"told"|"inferred","day":number|null,"parent"?:string}]}`
   - **视图**：
     ```
     <memory>
     <goals>
     - [g3] 东家要盐，找守信的人（第15天起）
     </goals>
     <facts>
     柳溪（属 灰盐原）
     樵夫（属 柳溪）：卖什么=铁（第15天 observed，距今0天）｜守不守信=短秤（第2天 observed，距今13天；可能已过期）
     绣娘（属 柳溪）：卖什么=铁（第15天）｜守不守信=守信（第4天，再确认2次，距今11天）
     </facts>
     </memory>
     ```
5. **超参与消融**：
   - **超参**：`writeBatchSteps = 4`，`existingEntitiesInPrompt = 30`，`historyShown = 2`，`staleFactor = 1.0`，`render.maxEntities = 20`。
   - **消融开关 `cogmem.ablate`**：
     - `goals = false`：不提供 goal 工具，也不渲染 `<goals>`。
     - `source = false`：`fact_write` 没有 source 参数，所有地方都不显示来源。
     - `time = false`：天数照常存储，但视图和 belief 里不显示天数、距今、周期和过期提示。
     - `belief = false`：没有 belief 工具，视图只显示本层，不显示上层、周期和过期提示。
     - `consolidate = false`：不做巩固调用，语义表只有 agent 自己写的内容。
     - `beliefMode = 'tool' | 'text'`：信念信息由工具按需返回，或者直接内联在视图里。
6. **预期失败**：
   - **没记住**：巩固漏抽，或者属性名不统一（例如"守信"和"守不守信"），导致同一属性被拆成两条历史。
   - **张冠李戴**：同名实体没有用"上层/名字"区分。
   - **错误泛化**：belief 提示"参考上层"后，模型把上层值用在了有自己值的人身上。这是 M5 特有的风险，看真值里的 `own` 字段归因。
   - **没想起**：相关实体没在观察里出现，且 BM25 没补上。
   - **过期/过时**：变化少于 1 次时没有 T̂，无法判断是否过期。

---

## 11 · 只调研不实现

| 方法 | 怎么压缩 | 何时触发 | 可能丢什么 | 预期弱点 |
|---|---|---|---|---|
| Codex 本地压缩 | 同一模型把历史写成 4 项"交接摘要"（不规定格式），放在末尾；保留最近用户消息（≤20k tokens），重新注入初始上下文；工具输出平时就截断到 10KB | 用量达到 `auto_compact_token_limit`（默认窗口的 90%，配置值更小时取配置值，`codex-rs/protocol/src/openai_models.rs:529`）或手动 `/compact`；摘要请求本身超窗时，从最早的历史逐条删除 | 所有助手回复、工具调用和输出；摘要请求超窗时删掉的早期历史；多次压缩时，早期细节被反复改写 | 摘要不要求保留具体观察和数值，"谁短秤"容易变成笼统结论；没有回查原文的途径 |
| Claude Code 压缩 | 先清理旧工具输出，再用 9 章节摘要（含"所有用户消息"一节）替换整段对话，保留最近几条原文；重新注入 CLAUDE.md、记忆、计划、最近 ≤5 个文件、用过的 skill；摘要末尾附完整会话记录的路径 | 接近上限时自动触发（1M 窗口约 967K，可用 `/autocompact` 调整）；手动 `/compact`；`/rewind` 局部总结 | 完整工具输出、中间推理、hook 注入的上下文、早期的细节指令 | 章节为编码场景设计，不适合游戏观察；摘要和保留的消息可能不同步；原文能读回，但要模型主动去读 |
| DSH 原生压缩 | 先把超过 8,192 字符的工具结果裁成"前 4,096 + 后 1,024"；仍超阈值，再把最早一段换成 8 章节的 `<compacted-summary>`，保留最近 ≥16% 的完整对话 | 用量 > min(窗口×0.8, 窗口−输出预留−65,536) 时在两步之间触发；超长报错后补救一次；手动 `/compact`（保留预算为 0） | 被压缩段的全部原文、超长结果的中间部分、todo 列表；原文在日志里，但模型没有工具取回 | 多次压缩时的"合并"会改写或丢掉旧事实，是否过时完全由摘要模型判断；章节偏向编码任务 |
| ACON（2510.00615） | LLM 压缩器把交互历史和长观察压成简短表示；压缩指南用自然语言写，对比"完整上下文成功、压缩后失败"的轨迹做无梯度迭代优化，再蒸馏到小模型 | 历史或观察超过长度阈值时（阈值是超参，摘要页没写具体值，未核实） | 优化集里没出现过的信息类型；指南认为不重要的细节 | 指南会对任务分布过拟合，多时间尺度变化需要重新优化；可作为 summary 提示词的离线优化，留作后续实验 |
| ACE（2510.04618） | 上下文写成条目化"剧本"（每条 bullet 带 ID 和 helpful/harmful 计数）：Generator 解题，Reflector 提炼教训（≤5 轮），Curator 产出增量 delta；用非 LLM 逻辑合并，embedding 去重 | 在线：每个样本之后更新；离线：多个 epoch（≤5）；refine 在每次 delta 之后，或超窗时惰性执行 | 只记策略和教训，不记具体实体状态；去重时可能把相近但不同的条目合并掉 | 面向策略积累，事实随时间变化时没有版本和失效机制；剧本会膨胀；可作为 summary 提示词的离线优化，留作后续实验 |
| MEM1（2506.15841） | RL 训练模型每轮把旧内部状态和新观察合成一个新的紧凑内部状态，丢弃之前的全部上下文，记忆大小近似恒定 | 每一轮 | 模型判断为无关而丢弃的信息，一旦丢失就无法恢复 | 需要训练，现成的 API 模型用不了；恒定容量装不下长期的多实体事实；只调研不实现 |
| MemAgent（2507.02259） | 分段读取（每段 5,000 tokens），每段之后覆盖改写一份固定 1,024 tokens 的记忆（"update the memory with new information that helps to answer the problem"）；用 RL（Multi-Conv DAPO）端到端训练 | 每读完一段 | 覆盖改写时没写进 1K 记忆的一切，以及与问题无关的早期信息 | 需要训练；记忆围绕读之前给定的单一问题，不适合需求每天都变的游戏；只调研不实现 |
| SHINE（2602.06358） | 超网络：冻结的 LLM 加 Meta LoRA 和可学习的记忆嵌入，把上下文压成多层"记忆状态"，再由 M2P Transformer 一次前向生成 LoRA，把上下文知识写进参数 | 拿到一段上下文时一次性生成（单次前向，不做测试时梯度更新） | 低秩参数装不下的细节，例如精确的名字、数值和时间顺序 | 需要大规模预训练和指令微调；参数化记忆很难按时间更新或撤销旧事实，失败也难归因；只调研不实现 |

---

## 12 · 对共享底座（A）的接口需求

- **`core.ts`**：
  - 支持低水位移出：`minEvictSteps`（LLM 写入模式为 4）和 `evictTo`（memgpt 为 `(1−evictFrac)·recentTokens`）。
  - 支持一次性的 pre-step 注入，用于 memgpt 的压力警告。
  - 每个模式能声明自己的系统头追加段和工具。
- **条目渲染**：统一的条目渲染函数和 `timeRegex` / `lifeRegex` 解析（0.1）。
- **`retrieve.ts`**：BM25 的 add / remove / search，加上 Dice 相似度（0.2）。
- **`llm.ts`**：JSON 解析、1 次重试、`writeError` 记录（0.3）。
- **共享常量**：`DOMAIN_HINT`、`WHAT_TO_REMEMBER`、`EXAMPLE_ITEMS`（0.4）。

## 13 · 未能逐字核实的细节

- **Zep 上下文模板**：只核实了前言句和 `<FACTS>` / `<ENTITIES>` 标签，模板的其余措辞没有逐字核对。这里用的是改写版。
- **Zep 冲刷时的 `t'_expired`**：论文没有明确写失效时设成什么；graphiti 代码设为当前时间（`edge_operations.py:827`）。这里以代码为准。
- **MemGPT 阈值**：论文说 70% 警告、100% 冲刷、移出 50%；Letta 代码是 0.75 / 0.75，两者不一致。这里默认用论文值。论文正文没有给出函数名清单，函数名来自 Letta 0.5.0 代码。
- **Generative Agents 代码与论文不一致**：衰减 0.99 对 0.995；权重 `[0.5,3,2]` 对 1/1/1；反思输入"上次反思以来"对"最近 100 条"；recency 排序疑似反了。这里默认用论文值。
- **A-MEM 论文内部不一致**：Ps2 模板与链接步骤对不上；正文说更新 keywords，schema 里没有；merge / prune 未定义。仓库代码的 `add_note` 不调用 Ps1。这里按"论文结构 + 代码提示词"实现。
- **Mem0 版本**：仓库 main 已改成只做 ADD 的加性抽取，这里复现的是论文和 v1.0.11 的四操作版本。论文 s = 10，代码 limit = 5。
- **OpenHands**：当前主仓库的结构已经变了，condenser 代码取自 tag 0.40.0。
- **ACON 触发阈值**：没有核实具体数值。
- **ACE 和 MEM1**：只读了摘要和 HTML 正文的部分内容，表格各列只到"一行"的精度。

## 实现偏差

实现（`src/memory/`）与上面规格不一致的地方。共用部分在 [memory-core.md](memory-core.md)，CogMem 的细节在 [cogmem.md](cogmem.md)。

**共用约定（§0）**

- **预算**：`memory.recentTokens = 6144`、`viewTokens = 1536`、`liveTokens = 512`，合计 8192，不是 §0.5 的 view 2048。live 是每步刷新、放在请求末尾的小块（目标栏、memgpt 的核心记忆），也从总预算里出。`window` 的原文窗口取整个 8192；`mask` 取 8192 减去遮蔽列表上限 `viewTokens`，即 6656。
- **移出粒度**：没有 `writeBatchSteps = 4` / `minEvictSteps`。底座在原文超过 `recentTokens` 时一次移到 `memory.evictToTokens`（默认 `recentTokens` 的一半），每批本来就有很多步，写入调用的次数也因此变少。memgpt 的 `evictFrac = 0.5` 由这个低水位实现；`keepLastN = 3` 换成“最新一条助手消息及之后的内容不移出”。
- **条目的天数（§0.1）**：每步标的是动作发生时已生效的天数，条目文本里出现的天数从下一步起生效。strata 的工具结果末尾就是第二天的画面（“第 3 天，你在柳溪醒来……”），传闻里也会提到更早的日期，按“在条目文本里匹配”取天数会把每一步都标晚一天。画面消息本身不渲染，只用来推进天数。
- **条目渲染**：一条助手消息里的工具调用合成一步（多个动作用“；”连接），动作显示 `action` 参数，其他工具显示 `name(参数)`；同一消息里的助手文字不进条目。没有工具调用的助手文字渲染为 `助手：…`，用户消息为 `用户：…`。所有模式共用 `src/memory/items.ts` 的这一种渲染，包括 memgpt 的递归摘要输入和 cogmem 的巩固输入。
- **`lifeRegex`** 没有实现；天数正则默认 `/第\s*(\d+)\s*天/`，cogmem 可用 `cogmem.dayPattern` 改。
- **写入调用（§0.3）**：沿用 agent 当前路由的模型和采样设置，不单独设 `temperature = 0`；输出上限取 `memory.maxOutputTokens`，`null` 时继承宿主。调用本身失败（不只是 JSON 解析失败）也重试 1 次，仍失败记 `writeError`，不结束本轮；只有中止会抛出。
- **`DOMAIN_HINT`**：取会话里第一条非空系统消息，也就是 strata 的规则段落，所有模式相同。

**各模式**

- **rag / mem0 / zep / amem / genagent / hipporag**：都没有 `writeBatchSteps` / `minEvictSteps`（见上）。`topK` 按模式各自设置：rag 用 `memory.topK`（8），mem0 10、zep 12、amem 10、genagent 10、hipporag 5。
- **zep**：新增 `zep.invalidateSameDay`（默认关）。graphiti 严格比较时间戳，游戏日粒度粗，同一天的矛盾很常见；打开后同一天被否定的旧边也会失效。
- **memgpt**：
  - `coreCharLimit` 默认 800，不是 2000。两块核心记忆每步都放在 live 里，必须装进 `liveTokens = 512`；注册时会检查，超了直接报错。
  - 没有单独的 `conversation_search`，回忆记忆用 `history_search_contents` / `history_read_item` / `history_list_items`。
  - 记忆说明放在视图开头，不追加到系统提示：宿主的规则段落是 `complete`，会挤掉其他系统段落。视图里是说明和 `<summary>`，元数据和 `<core>` 在 live 里。
- **genagent**：默认用论文值（权重 1/1/1，每游戏小时衰减 0.995 即每天 0.887，反思取最近 100 条，想法不过期）；参考代码的取值可通过配置切换：`weights` 0.5/3/2、`reflectWindow: 'since'`、`thoughtExpireDays: 30`。
- **hipporag**：默认是 v1（从查询实体出发的 PPR，查询实体用子串匹配，`queryNer: 'llm'` 改回 LLM NER）；`passageNodeWeight > 0` 时加入 v2 的段落节点和 BM25 段落种子。
- **cogmem**（详见 [cogmem.md](cogmem.md)「与规格的差异」）：
  - 没有 `writeBatchSteps`，由底座的低水位决定每批大小。
  - 记忆说明放在视图开头，不在系统头；`<goals>` 放在 live 里每步刷新，不在 `<memory>` 视图里。
  - `beliefMode: 'text'` 不在视图里内联 belief 摘要，只给原始天数和上层，由模型自己判断，以便和 `tool` 模式对照。
  - 重复写入的去重范围是整张表（同一实体、属性、值、天只记一次），不只是同一批。
  - 巩固提示词不随消融变化，`source` 和 `time` 的消融只改变模型看到的内容。
