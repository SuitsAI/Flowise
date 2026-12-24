import { AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage, mapStoredMessageToChatMessage } from '@langchain/core/messages'
import { FakeListChatModel } from '@langchain/core/utils/testing'
import {
    COMPACTION_MODEL_TAG,
    CompactableMemory,
    CompactionBlock,
    CompactionCapableModel,
    CompactionTracker,
    compactMemoryIfNeeded,
    findCompactionCut,
    getContextTokens,
    replaceCompactionBlocksWithText
} from '../../../src/compaction'

const block: CompactionBlock = { type: 'compaction', content: 'Earlier: the user picked Recipe and Step.', signature: 'sig' }

function turn(question: string, answer: string): BaseMessage[] {
    return [new HumanMessage(question), new AIMessage(answer)]
}

describe('findCompactionCut', () => {
    it('keeps the last N turns, cutting at the user message that opens them', () => {
        const history = [...turn('q1', 'a1'), ...turn('q2', 'a2'), ...turn('q3', 'a3')]
        expect(findCompactionCut(history, 2)).toBe(2)
        expect(findCompactionCut(history, 0)).toBe(6)
    })

    it('keeps tool calls with their results', () => {
        const history = [
            ...turn('q1', 'a1'),
            new HumanMessage('q2'),
            new AIMessage({ content: '', tool_calls: [{ id: 'call_1', name: 'search', args: {} }] }),
            new ToolMessage({ tool_call_id: 'call_1', content: 'result' }),
            new AIMessage('a2')
        ]
        expect(findCompactionCut(history, 1)).toBe(2)
    })

    it('returns undefined when there are not more turns than kept', () => {
        expect(findCompactionCut([...turn('q1', 'a1'), ...turn('q2', 'a2')], 2)).toBeUndefined()
    })

    it('returns undefined when only a previous summary would be summarized', () => {
        const history = [new AIMessage({ content: [block] }), ...turn('q1', 'a1')]
        expect(findCompactionCut(history, 1)).toBeUndefined()
    })

    it('compacts a previous summary together with newer turns', () => {
        const history = [new AIMessage({ content: [block] }), ...turn('q1', 'a1'), ...turn('q2', 'a2')]
        expect(findCompactionCut(history, 1)).toBe(3)
    })
})

describe('replaceCompactionBlocksWithText', () => {
    it('turns compaction blocks into plain assistant text', () => {
        const [summary, question] = replaceCompactionBlocksWithText([new AIMessage({ content: [block] }), new HumanMessage('q')])
        expect(summary.content).toBe('Summary of the earlier conversation:\nEarlier: the user picked Recipe and Step.')
        expect(question.content).toBe('q')
    })
})

describe('getContextTokens', () => {
    it('adds input (with cache) and output tokens from usage_metadata', () => {
        const message = new AIMessage({ content: 'hi', usage_metadata: { input_tokens: 1000, output_tokens: 50, total_tokens: 1050 } })
        expect(getContextTokens({ generations: [[{ text: 'hi', message } as never]] })).toBe(1050)
    })

    it('adds cache reads and writes that LangChain 0.3 leaves out of input_tokens', () => {
        const message = new AIMessage({
            content: 'hi',
            usage_metadata: {
                input_tokens: 50,
                output_tokens: 10,
                total_tokens: 60,
                input_token_details: { cache_read: 100000, cache_creation: 20 }
            }
        })
        expect(getContextTokens({ generations: [[{ text: 'hi', message } as never]] })).toBe(100080)
    })

    it('adds cache tokens copied onto usage_metadata by Flowise', () => {
        const message = new AIMessage({
            content: 'hi',
            usage_metadata: {
                input_tokens: 10,
                output_tokens: 5,
                total_tokens: 15,
                cache_read_input_tokens: 900,
                cache_creation_input_tokens: 90
            } as never
        })
        expect(getContextTokens({ generations: [[{ text: 'hi', message } as never]] })).toBe(1005)
    })

    it('falls back to the raw Anthropic usage', () => {
        const message = new AIMessage({
            content: 'hi',
            response_metadata: {
                usage: { input_tokens: 10, cache_read_input_tokens: 900, cache_creation_input_tokens: 90, output_tokens: 5 }
            }
        })
        expect(getContextTokens({ generations: [[{ text: 'hi', message } as never]] })).toBe(1005)
    })
})

describe('stored summary', () => {
    it('survives the memory serialization round trip with its signature', () => {
        const stored = JSON.parse(JSON.stringify(new AIMessage({ content: [block] }).toDict()))
        expect(mapStoredMessageToChatMessage(stored).content).toEqual([block])
    })
})

describe('CompactionTracker', () => {
    it('only records the tagged agent model, not other LLM calls', async () => {
        const tracker = new CompactionTracker()
        const agentModel = new FakeListChatModel({ responses: ['agent'] }).withConfig({ tags: [COMPACTION_MODEL_TAG] })
        const toolModel = new FakeListChatModel({ responses: ['tool'] })

        await agentModel.invoke([new SystemMessage('agent system'), new HumanMessage('q')], { callbacks: [tracker] })
        await toolModel.invoke([new SystemMessage('tool system'), new HumanMessage('q')], { callbacks: [tracker] })

        expect(tracker.systemMessages.map((message) => message.content)).toEqual(['agent system'])
    })
})

describe('compactMemoryIfNeeded', () => {
    const settings = { triggerTokens: 1000, keepRecentTurns: 1 }
    const system = new SystemMessage('You are helpful.')
    const history = [...turn('q1', 'a1'), ...turn('q2', 'a2')]

    function setup(compactResult: CompactionBlock | null = block) {
        const model: CompactionCapableModel = {
            compaction: settings,
            acceptsCompactionBlocks: () => true,
            compact: jest
                .fn()
                .mockResolvedValue(compactResult ? { block: compactResult, stopReason: 'compaction' } : { stopReason: 'max_tokens' })
        }
        const memory: CompactableMemory = {
            getChatMessages: jest.fn().mockResolvedValue(history),
            replaceOldestMessages: jest.fn().mockResolvedValue(true)
        }
        return { model, memory }
    }

    it('does nothing below the trigger', async () => {
        const { model, memory } = setup()
        const replaced = await compactMemoryIfNeeded({ model, memory, sessionId: 's', systemMessages: [system], contextTokens: 999 })
        expect(replaced).toBe(false)
        expect(model.compact).not.toHaveBeenCalled()
    })

    it('summarizes the older turns and swaps them for the block', async () => {
        const { model, memory } = setup()
        const tools = [{ name: 'search' }]
        const replaced = await compactMemoryIfNeeded({
            model,
            memory,
            sessionId: 's',
            tools,
            systemMessages: [system],
            contextTokens: 1000
        })

        expect(replaced).toBe(true)
        expect(model.compact).toHaveBeenCalledWith([system, ...history.slice(0, 2)], tools)
        const [count, message, expectedLength, sessionId] = (memory.replaceOldestMessages as jest.Mock).mock.calls[0]
        expect([count, expectedLength, sessionId]).toEqual([2, 4, 's'])
        expect(message.content).toEqual([block])
    })

    it('keeps the history when no summary comes back', async () => {
        const { model, memory } = setup(null)
        const replaced = await compactMemoryIfNeeded({ model, memory, sessionId: 's', systemMessages: [], contextTokens: 5000 })
        expect(replaced).toBe(false)
        expect(memory.replaceOldestMessages).not.toHaveBeenCalled()
    })
})
