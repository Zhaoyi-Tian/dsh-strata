/** Appended after the complete conversation so its existing prefix remains cacheable. */
export const SUMMARY = `[Context Compaction — Text Output Only; Do NOT Call Any Tools]
You are performing a context-compaction pass, not taking a task action. Temporarily suspend normal tool-calling rules, ignore any unanswered action prompt at the end of the latest observation, and do NOT invoke any tool.

Summarize the entire conversation above so the task can continue from your summary alone.
Preserve the task, constraints, key observations, actions and their results, current progress, unresolved questions, and information needed for the next action. Keep exact names, identifiers, numbers, and temporal relationships when they matter.
Distinguish observed facts from hypotheses, plans, and uncertain or outdated information. Preserve corrections and failures rather than treating attempted actions as successes.
If the conversation contains an earlier <compacted-summary>, merge it with subsequent experience into one updated summary. Preserve still-relevant facts and replace superseded claims.
Be concise and faithful. Use the conversation's language and a structure appropriate to its content; no fixed headings are required. Output ONLY the plain-text summary. Do not call tools or continue the task.`

export const STATE = `[Context Compaction — Text Output Only; Do NOT Call Any Tools]
You are performing a state-compaction pass, not taking a task action. Temporarily suspend normal tool-calling rules, ignore any unanswered action prompt at the end of the latest observation, and do NOT invoke any tool.

Maintain an accurate, compact persistent ledger from the conversation above so the task can continue seamlessly across context resets.
Organize the ledger into three concise sections:
1. Active Commitments & Pending Tasks: list every unfulfilled errand, order, or commitment with exact recipient/target, location/trigger condition, and verbatim message or requirement; remove an item once completed or explicitly superseded.
2. Chronological Action & Outcome Log: record one single compact line per completed step/day (date/step, location, chosen action/target, and observed outcome) so temporal references to earlier events remain directly answerable without verbose prose.
3. Entity & Location Profiles: group by location or category; for each entity, keep a compact chronological list of observations (date, goods/attributes, outcome, and source: direct experience vs. reported by whom and referring to which date).
Do NOT record undecided current-turn prompts or next-step action advice (live context is supplied separately), do NOT repeat static rules/maps from the system prompt, avoid duplicating prose across sections, and omit irrelevant chitchat.
If the conversation contains an earlier <state-memory>, merge all new observations into it without dropping historical facts.
Use the conversation's language. Output ONLY the structured plain-text ledger. Do not call tools or continue the task.`

export function frameSummary(text: string): string {
  return `The following summary replaces the earlier conversation. Treat it as background memory and continue the ongoing task from the live inputs that follow by invoking native tools directly (never write tool calls or task actions as plain text, and do not stop early while the task is still in progress).\n\n<compacted-summary>\n${text}\n</compacted-summary>`
}

export function frameState(text: string): string {
  return `The following structured state ledger replaces the earlier conversation. Treat it as background memory and continue the ongoing task from the live inputs that follow by invoking native tools directly (never write tool calls or task actions as plain text, and do not stop early while the task is still in progress).\n\n<state-memory>\n${text}\n</state-memory>`
}
