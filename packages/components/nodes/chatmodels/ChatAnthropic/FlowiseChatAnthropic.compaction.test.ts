import { ChatAnthropic as LangchainChatAnthropic } from '@langchain/anthropic'
import { AIMessage, HumanMessage, SystemMessage } from '@langchain/core/messages'
import { ChatAnthropic } from './FlowiseChatAnthropic'
import { COMPACTION_BETA } from './anthropicModelCompat'

const returnedBlock = {
    type: 'compaction',
    content: 'Summary: the user is designing a recipe data model.',
    signature: 'EuYBCkQY',
    encrypted_content: null,
    tool_changes: []
}

function anthropicResponse(content: unknown[]) {
    return {
        id: 'msg_1',
        type: 'message',
        role: 'assistant',
        model: 'claude-opus-5-5',
        content,
        stop_reason: content.some((b: any) => b.type === 'compaction') ? 'compaction' : 'end_turn',
        usage: { input_tokens: 10, output_tokens: 5 }
    }
}

function createModel() {
    return new ChatAnthropic(
        'chatAnthropic_0',
        { modelName: 'claude-opus-5-5', anthropicApiKey: 'test', streaming: false, maxTokens: 1024 },
        false,
        true,
        { triggerTokens: 100000, keepRecentTurns: 2, instructions: 'Keep entity names.' }
    )
}

describe('FlowiseChatAnthropic compaction', () => {
    let completion: jest.SpyInstance

    beforeEach(() => {
        completion = jest.spyOn(LangchainChatAnthropic.prototype as any, 'completionWithRetry')
    })

    afterEach(() => {
        completion.mockRestore()
    })

    it('sends an on-demand compaction request and returns the verbatim block', async () => {
        completion.mockResolvedValue(anthropicResponse([returnedBlock]) as never)
        const model = createModel()
        const tool = { name: 'search', description: 'Search', input_schema: { type: 'object', properties: {} } }

        const result = await model.compact([new SystemMessage('Be brief.'), new HumanMessage('q1'), new AIMessage('a1')], [tool])

        expect(result).toEqual({ block: returnedBlock, stopReason: 'compaction' })
        const request = completion.mock.calls[0][0]
        expect(request.compaction).toEqual({ type: 'summarize', instructions: 'Keep entity names.' })
        expect(request.stream).toBe(false)
        expect(request.max_tokens).toBe(8192)
        expect(request.betas).toContain(COMPACTION_BETA)
        expect(request.context_management).toBeUndefined()
        expect(request.system).toBe('Be brief.')
        expect(request.tools?.[0]?.name).toBe('search')
    })

    it('caps max_tokens so the non-streaming request is accepted by the SDK', async () => {
        completion.mockResolvedValue(anthropicResponse([returnedBlock]) as never)
        const model = new ChatAnthropic(
            'chatAnthropic_0',
            {
                modelName: 'claude-sonnet-4-6',
                anthropicApiKey: 'test',
                streaming: true,
                maxTokens: 64000,
                thinking: { type: 'enabled', budget_tokens: 32000 }
            },
            false,
            true,
            { triggerTokens: 100000, keepRecentTurns: 2 }
        )

        await model.compact([new HumanMessage('q1'), new AIMessage('a1')])

        const request = completion.mock.calls[0][0]
        expect(request.max_tokens).toBe(16384)
        expect(request.thinking.budget_tokens).toBe(12288)
        expect(request.stream).toBe(false)
    })

    it('returns undefined when the API produced no summary', async () => {
        completion.mockResolvedValue({ ...anthropicResponse([]), stop_reason: 'max_tokens' } as never)
        expect(await createModel().compact([new HumanMessage('q1'), new AIMessage('a1')])).toEqual({
            stopReason: 'max_tokens',
            contentTypes: []
        })
    })

    it('retries once with no-tools instructions when the model calls a tool instead', async () => {
        completion
            .mockResolvedValueOnce({
                ...anthropicResponse([{ type: 'tool_use', id: 'toolu_1', name: 'search', input: {} }]),
                stop_reason: 'tool_use'
            } as never)
            .mockResolvedValueOnce(anthropicResponse([returnedBlock]) as never)
        const model = new ChatAnthropic(
            'chatAnthropic_0',
            { modelName: 'claude-opus-5-5', anthropicApiKey: 'test', streaming: false },
            false,
            true,
            { triggerTokens: 100000, keepRecentTurns: 2 }
        )

        const result = await model.compact([new HumanMessage('q1'), new AIMessage('a1')])

        expect(result.block).toEqual(returnedBlock)
        expect(completion.mock.calls[0][0].compaction).toEqual({ type: 'summarize' })
        expect(completion.mock.calls[1][0].compaction.instructions).toContain('Do not call tools')
    })

    it('re-sends a stored block with its signature and the beta header', async () => {
        completion.mockResolvedValue(anthropicResponse([{ type: 'text', text: 'ok' }]) as never)
        const model = createModel()

        await model.invoke([new AIMessage({ content: [returnedBlock] }), new HumanMessage('q3')])

        const request = completion.mock.calls[0][0]
        expect(request.messages[0].content[0]).toEqual(returnedBlock)
        expect(request.betas).toContain(COMPACTION_BETA)
        expect(request.compaction).toBeUndefined()
    })

    it('leaves requests without a block untouched', async () => {
        completion.mockResolvedValue(anthropicResponse([{ type: 'text', text: 'ok' }]) as never)
        await createModel().invoke([new HumanMessage('hello')])
        expect(completion.mock.calls[0][0].betas ?? []).not.toContain(COMPACTION_BETA)
    })
})
