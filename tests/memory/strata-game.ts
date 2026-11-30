/** A strata-shaped loop for the rag, genagent and hipporag specs: one strata_step tool whose feedback names the day. */
import { defineTool } from '@deepseek-ai/dsh-tools'
import { TEXT_OUTPUT } from '../../src/tools.ts'
import { FILLER, harness, settings, textResponse, toolCallResponse } from './harness.ts'

export const PEOPLE = ['樵夫', '绣娘', '渔夫', '乞丐']
export const actionOf = (i: number) => `找 ${PEOPLE[i % PEOPLE.length]}`

/** Step i happens on day i + 1; its feedback ends with the next morning, as strata's does. */
export function feedbackOf(i: number): string {
  const who = PEOPLE[i % PEOPLE.length]!
  const verdict = i === 1 ? '少了两成——他短秤' : '分量足足的'
  return `你从${who}手里买下铁，回去过秤，${verdict}。${FILLER}\n第 ${i + 2} 天，你在柳溪醒来。`
}

export async function strataGame(script: Parameters<typeof harness>[0], config: Parameters<typeof settings>[0] = {}) {
  const setup = await harness(script, config)
  let observation = '第 1 天，你在柳溪醒来。绣娘的摊上摆着铁，樵夫的摊上摆着铁。'
  setup.ctx.systemPrompt.section({ name: 'rules', order: 0, interpolate: false, text: 'GAME RULES' })
  setup.ctx.systemPrompt.context({ name: 'obs', order: 0, required: true, interpolate: false, text: () => observation })
  let i = 0
  setup.ctx.tools.register(defineTool({
    name: 'strata_step', description: 'step', parameters: { action: { type: 'string', required: true } },
    output: TEXT_OUTPUT,
    async execute() {
      const feedback = feedbackOf(i++)
      observation = feedback.split('\n').at(-1)!
      return feedback
    },
  }))
  return setup
}

/** n strata steps, then a final answer. */
export const strataSteps = (n: number) =>
  [...Array.from({ length: n }, (_, i) => toolCallResponse(`s${i}`, 'strata_step', { action: actionOf(i) })), textResponse('done')]

/** Minimal MemoryIO for pure render/retrieval checks; one token per character. */
export const fakeIo = (config: Parameters<typeof settings>[0] = {}) =>
  ({ config: settings(config), tokens: (text: string) => text.length }) as never
