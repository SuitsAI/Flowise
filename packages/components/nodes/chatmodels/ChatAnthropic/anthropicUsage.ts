import type { AIMessageChunk } from '@langchain/core/messages'
import type { ChatGenerationChunk } from '@langchain/core/outputs'

/**
 * Anthropic reports usage in `message_start` and again, as cumulative totals, in `message_delta`.
 * LangChain sums both, which double-counts cache tokens and the initial output tokens.
 * Rewrites each chunk's usage in place so it only carries what is new.
 */
export async function* dedupeStreamUsage(stream: AsyncGenerator<ChatGenerationChunk>): AsyncGenerator<ChatGenerationChunk> {
    let output = 0
    let cacheRead = 0
    let cacheCreation = 0
    let started = false

    for await (const chunk of stream) {
        const message = chunk.message as AIMessageChunk
        const usage = message.usage_metadata
        if (usage) {
            const nextOutput = usage.output_tokens ?? output
            const nextCacheRead = usage.input_token_details?.cache_read ?? cacheRead
            const nextCacheCreation = usage.input_token_details?.cache_creation ?? cacheCreation

            if (started) {
                const newCacheRead = nextCacheRead - cacheRead
                const newCacheCreation = nextCacheCreation - cacheCreation
                // LangChain's input_tokens includes cache tokens, so any increase belongs there too
                const newInput = usage.input_tokens + newCacheRead + newCacheCreation
                const newOutput = nextOutput - output
                message.usage_metadata = {
                    ...usage,
                    input_tokens: newInput,
                    output_tokens: newOutput,
                    total_tokens: newInput + newOutput,
                    input_token_details: {
                        ...usage.input_token_details,
                        cache_read: newCacheRead,
                        cache_creation: newCacheCreation
                    }
                }
            }

            started = true
            output = nextOutput
            cacheRead = nextCacheRead
            cacheCreation = nextCacheCreation
        }
        yield chunk
    }
}
