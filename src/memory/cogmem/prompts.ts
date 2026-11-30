/** CogMem prompts (docs/mechanisms.md §10.4); shared fragments follow §0.4. */

/** §0.4 WHAT_TO_REMEMBER, shared with the other extracting methods. */
export const WHAT_TO_REMEMBER = `- 实体之间的归属：人在哪个村、村在哪个地区。
- 实体属性的观察结果：谁卖什么、谁守信或短秤，以及是在第几天观察到的。
- 任务与结果：东家要什么、选了谁、成没成。
- 时间线：第几世、第几天、转世时跳过了多少天。`

/** §0.4 EXAMPLE_ITEMS. */
export const EXAMPLE_ITEMS = `#41 [第2天] 动作：去 柳溪 → 结果：你沿着田埂走到柳溪。绣娘的摊上摆着铁，樵夫的摊上摆着铁，渔夫的摊上摆着铁，乞丐的摊上摆着铁。
#43 [第2天] 动作：找 樵夫 → 结果：你从樵夫手里买下铁，回去过秤，少了两成——他短秤。东家沉下了脸。`

const EXAMPLE_OUTPUT = `{"facts":[
  {"entity":"绣娘","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
  {"entity":"樵夫","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
  {"entity":"渔夫","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
  {"entity":"乞丐","attr":"卖什么","value":"铁","source":"observed","day":2,"parent":"柳溪"},
  {"entity":"樵夫","attr":"守不守信","value":"短秤","source":"observed","day":2,"parent":"柳溪"}]}`

/** M6 system prompt; domain is the agent's own system head, existing is one line per related entity. */
export function consolidatePrompt(domain: string, existing: string): string {
  return `你负责把即将移出上下文的游戏经历整理成结构化事实，写入长期记忆的语义表。移出后原文不再出现在上下文里（只能通过历史检索找回），所以以后要用到的信息都要写成事实。
游戏说明：
${domain || '（无）'}
要记什么：
${WHAT_TO_REMEMBER}
语义表中已有的相关实体（供复用名字、上层和属性名）：
${existing || '（暂无）'}
规则：
1. 只写原文直接给出的信息。source 填 observed；原文明确是别人告知的，填 told。不要推断，也不要从个别实体推出上层实体的值。
2. 实体名照原文写。与已有实体是同一个时，用已有名字。属性名优先复用已有的，同一含义只用一个名字。
3. day 填该信息对应的游戏日；原文没写时，填该条目前最近出现的天数。
4. 能看出归属时填 parent（例如人所在的村、村所在的地区）；看不出就省略。
5. 同一属性在这批里多次出现时，按时间各写一条。重复的观察也要写，它表示再次确认。
6. 没有可记的内容时输出 {"facts": []}。只输出 JSON。
输出格式：{"facts":[{"entity":string,"attr":string,"value":string,"source":"observed"|"told"|"inferred","day":number|null,"parent"?:string}]}
示例输入：
${EXAMPLE_ITEMS}
示例输出：
${EXAMPLE_OUTPUT}`
}

export const RETRY = '\n\n上次输出不是合法 JSON，只输出 JSON。'

export interface Modules { goals: boolean; source: boolean; time: boolean; beliefTool: boolean; beliefText: boolean; consolidate: boolean }

/**
 * Memory instructions at the head of the view. A host whose rules section is `complete` drops other
 * system sections, so they travel with the view, like the notes mode's open message.
 */
export function guidance(m: Modules): string {
  const lines = [m.consolidate
    ? '记忆说明：你只能看到最近的一段经历。更早的经历移出上下文时，会被自动整理成语义表里的事实，显示在 <facts> 中（只显示和当前情况相关的实体）。'
    : '记忆说明：你只能看到最近的一段经历。更早的经历移出上下文后不会自动保存；要长期记住的信息用 fact_write 写入语义表，相关实体显示在 <facts> 中。']
  if (m.goals) lines.push('- 跨天要完成的事用 goal_set 记下，做完用 goal_done 标记。<goals> 每一步都会显示。')
  lines.push(m.source
    ? '- 你自己得出的结论（例如由几个人推断一个村的情况）用 fact_write 写入，source 填 inferred。'
    : '- 你自己得出的结论（例如由几个人推断一个村的情况）用 fact_write 写入。')
  if (m.beliefTool) {
    lines.push(m.time
      ? '- 拿不准某个值是否仍然成立时，用 belief 查看本层和各上层的记录、距今天数和估计的变化周期。'
      : '- 拿不准某个值时，用 belief 查看本层和各上层的记录。')
  }
  if (m.beliefText) {
    lines.push(m.time
      ? '- <facts> 同时列出相关实体的上层和各条记录距今的天数；某个值是否仍然成立，由你自己判断。'
      : '- <facts> 同时列出相关实体的上层；某个值是否仍然成立，由你自己判断。')
  }
  lines.push('- 需要原文细节时，用 history_search_contents / history_read_item 检索。')
  return lines.join('\n')
}
