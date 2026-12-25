import type { UsageMetadata } from '@langchain/core/messages'

/** Usage as returned by the Gemini API. The SDK type omits the thinking and tool-use counts. */
export interface GeminiUsage {
    promptTokenCount?: number
    candidatesTokenCount?: number
    totalTokenCount?: number
    cachedContentTokenCount?: number
    thoughtsTokenCount?: number
    toolUsePromptTokenCount?: number
}

/**
 * Converts Gemini usage to LangChain's format, where `input_tokens` includes cached tokens
 * and `output_tokens` includes reasoning tokens (Gemini reports thoughts separately from candidates).
 */
export function toUsageMetadata(usage: GeminiUsage): UsageMetadata {
    const input = (usage.promptTokenCount ?? 0) + (usage.toolUsePromptTokenCount ?? 0)
    const output = (usage.candidatesTokenCount ?? 0) + (usage.thoughtsTokenCount ?? 0)
    return {
        input_tokens: input,
        output_tokens: output,
        total_tokens: usage.totalTokenCount ?? input + output,
        ...(usage.cachedContentTokenCount !== undefined && {
            input_token_details: { cache_read: usage.cachedContentTokenCount }
        }),
        ...(usage.thoughtsTokenCount !== undefined && {
            output_token_details: { reasoning: usage.thoughtsTokenCount }
        })
    }
}

/**
 * Gemini repeats the running total on every streamed chunk, while LangChain sums usage across chunks.
 * Tracks the totals already emitted so each chunk only carries what is new.
 */
export class StreamUsageTracker {
    private latest: GeminiUsage = {}
    private emitted: UsageMetadata = { input_tokens: 0, output_tokens: 0, total_tokens: 0 }
    private pending = false

    update(usage?: GeminiUsage): void {
        if (!usage) return
        // Keep earlier values for any count this chunk leaves out
        const defined = Object.fromEntries(Object.entries(usage).filter(([, value]) => value !== undefined && value !== null))
        this.latest = { ...this.latest, ...defined }
        this.pending = true
    }

    /** Returns usage not emitted yet, or undefined if nothing arrived since the last call. */
    take(): UsageMetadata | undefined {
        if (!this.pending) return undefined
        const current = toUsageMetadata(this.latest)
        const previous = this.emitted
        this.emitted = current
        this.pending = false

        const cacheRead = current.input_token_details?.cache_read
        const reasoning = current.output_token_details?.reasoning
        return {
            input_tokens: current.input_tokens - previous.input_tokens,
            output_tokens: current.output_tokens - previous.output_tokens,
            total_tokens: current.total_tokens - previous.total_tokens,
            ...(cacheRead !== undefined && {
                input_token_details: { cache_read: cacheRead - (previous.input_token_details?.cache_read ?? 0) }
            }),
            ...(reasoning !== undefined && {
                output_token_details: { reasoning: reasoning - (previous.output_token_details?.reasoning ?? 0) }
            })
        }
    }
}
