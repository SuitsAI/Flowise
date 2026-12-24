import { BaseCallbackHandler } from '@langchain/core/callbacks/base'
import { AIMessage, BaseMessage } from '@langchain/core/messages'
import { LLMResult } from '@langchain/core/outputs'

/** Anthropic compaction block, kept verbatim (signature, encrypted_content, tool_changes...). */
export type CompactionBlock = { type: 'compaction'; content: string | null; [key: string]: unknown }

export interface CompactionSettings {
    /** Compact once a turn's context (input + output tokens) reaches this size. */
    triggerTokens: number
    /** Most recent turns kept word for word after the summary. */
    keepRecentTurns: number
    instructions?: string
}

/** `block` is missing when the API produced no summary; `stopReason` says why. */
export interface CompactionResult {
    block?: CompactionBlock
    stopReason?: string
    /** Block types the response held instead, for diagnosing a missing summary. */
    contentTypes?: string[]
}

/** Chat model that can summarize a conversation into a compaction block (FlowiseChatAnthropic). */
export interface CompactionCapableModel {
    compaction?: CompactionSettings
    acceptsCompactionBlocks(): boolean
    compact(messages: BaseMessage[], tools?: unknown[], signal?: AbortSignal): Promise<CompactionResult>
}

/** Memory that can swap its oldest messages for a compaction summary. */
export interface CompactableMemory {
    getChatMessages(overrideSessionId?: string, returnBaseMessages?: boolean): Promise<unknown[]>
    /**
     * Replaces the `count` oldest messages with `message`, unless the history now holds fewer than
     * `expectedLength` messages (cleared or compacted meanwhile). Returns whether it replaced them.
     */
    replaceOldestMessages(count: number, message: BaseMessage, expectedLength: number, overrideSessionId?: string): Promise<boolean>
}

export const COMPACTION_MODEL_TAG = 'flowise_compaction_model'

export function isCompactionBlock(block: unknown): block is CompactionBlock {
    return typeof block === 'object' && block !== null && (block as { type?: unknown }).type === 'compaction'
}

export function getCompactionSummary(message: BaseMessage): string | undefined {
    if (!Array.isArray(message.content)) return undefined
    const block = message.content.find(isCompactionBlock)
    return block && typeof block.content === 'string' ? block.content : undefined
}

export function modelAcceptsCompactionBlocks(model: unknown): boolean {
    const candidate = model as Partial<CompactionCapableModel> | undefined
    return typeof candidate?.acceptsCompactionBlocks === 'function' && candidate.acceptsCompactionBlocks()
}

export function getCompactionModel(model: unknown): CompactionCapableModel | undefined {
    const candidate = model as Partial<CompactionCapableModel> | undefined
    if (!candidate?.compaction || typeof candidate.compact !== 'function') return undefined
    return modelAcceptsCompactionBlocks(candidate) ? (candidate as CompactionCapableModel) : undefined
}

export function isCompactableMemory(memory: unknown): memory is CompactableMemory {
    return typeof (memory as Partial<CompactableMemory> | undefined)?.replaceOldestMessages === 'function'
}

/**
 * Models that can't read compaction blocks (another provider, an older Claude) get the summary
 * as plain assistant text instead.
 */
export function replaceCompactionBlocksWithText(messages: BaseMessage[]): BaseMessage[] {
    return messages.map((message) => {
        const summary = getCompactionSummary(message)
        if (summary === undefined) return message
        return new AIMessage(`Summary of the earlier conversation:\n${summary}`)
    })
}

/**
 * Index where the kept tail starts: the user message that opens the `keepRecentTurns`-th last turn,
 * so no tool call is separated from its result. Returns undefined when there is nothing to summarize.
 */
export function findCompactionCut(messages: BaseMessage[], keepRecentTurns: number): number | undefined {
    const turnStarts: number[] = []
    messages.forEach((message, index) => {
        if (message._getType() === 'human') turnStarts.push(index)
    })
    const keep = Math.max(0, Math.floor(keepRecentTurns))
    if (turnStarts.length <= keep) return undefined
    const cut = keep === 0 ? messages.length : turnStarts[turnStarts.length - keep]
    const older = messages.slice(0, cut)
    const onlyPreviousSummary = older.every((message) => getCompactionSummary(message) !== undefined)
    if (!older.length || onlyPreviousSummary) return undefined
    return cut
}

/**
 * Records the system prompt and context size of the agent's own model calls (tagged with
 * COMPACTION_MODEL_TAG), ignoring LLM calls made inside tools.
 */
export class CompactionTracker extends BaseCallbackHandler {
    name = 'compaction_tracker'
    systemMessages: BaseMessage[] = []
    contextTokens = 0

    async handleChatModelStart(
        _llm: unknown,
        messages: BaseMessage[][],
        _runId: string,
        _parentRunId?: string,
        _extraParams?: Record<string, unknown>,
        tags?: string[]
    ): Promise<void> {
        if (!tags?.includes(COMPACTION_MODEL_TAG)) return
        this.systemMessages = (messages[0] ?? []).filter((message) => message._getType() === 'system')
    }

    async handleLLMEnd(output: LLMResult, _runId: string, _parentRunId?: string, tags?: string[]): Promise<void> {
        if (!tags?.includes(COMPACTION_MODEL_TAG)) return
        const tokens = getContextTokens(output)
        if (tokens > 0) this.contextTokens = tokens
    }
}

type TokenUsage = {
    input_tokens?: number
    output_tokens?: number
    cache_read_input_tokens?: number | null
    cache_creation_input_tokens?: number | null
    input_token_details?: { cache_read?: number; cache_creation?: number }
}

function firstNumber(...values: Array<number | null | undefined>): number | undefined {
    for (const value of values) {
        if (typeof value === 'number' && !Number.isNaN(value)) return value
    }
    return undefined
}

/**
 * Size of the next request: this call's input plus its output.
 * Anthropic reports uncached input separately from cache reads and writes, and LangChain 0.3
 * copies that uncached count into usage_metadata.input_tokens, so cache tokens are added back.
 */
export function getContextTokens(output: LLMResult): number {
    const message = (output.generations?.[0]?.[0] as { message?: BaseMessage } | undefined)?.message as
        | (BaseMessage & { usage_metadata?: TokenUsage })
        | undefined
    const usage = message?.usage_metadata
    const raw = (message?.response_metadata as { usage?: TokenUsage } | undefined)?.usage
    const input = firstNumber(usage?.input_tokens, raw?.input_tokens) ?? 0
    const outputTokens = firstNumber(usage?.output_tokens, raw?.output_tokens) ?? 0
    const cacheRead =
        firstNumber(usage?.input_token_details?.cache_read, usage?.cache_read_input_tokens, raw?.cache_read_input_tokens) ?? 0
    const cacheCreation =
        firstNumber(usage?.input_token_details?.cache_creation, usage?.cache_creation_input_tokens, raw?.cache_creation_input_tokens) ?? 0
    if (!input && !outputTokens && !cacheRead && !cacheCreation) return 0
    return input + cacheRead + cacheCreation + outputTokens
}

const sessionsBeingCompacted = new Set<string>()

interface CompactMemoryParams {
    model: CompactionCapableModel
    memory: CompactableMemory
    sessionId: string
    tools?: unknown[]
    systemMessages: BaseMessage[]
    contextTokens: number
    logger?: { info: (message: string) => void; error: (message: string) => void }
}

/**
 * On-demand compaction that keeps recent turns: once the context passes the trigger, summarize the
 * older turns and store the summary in place of them. The kept turns stay word for word.
 * @see https://platform.claude.com/docs/en/build-with-claude/compaction-keep-recent-turns
 */
export async function compactMemoryIfNeeded(params: CompactMemoryParams): Promise<boolean> {
    const { model, memory, sessionId, tools, systemMessages, contextTokens, logger } = params
    const settings = model.compaction
    if (!settings || !sessionId) return false
    logger?.info(`[compaction] Session ${sessionId}: ${contextTokens} context tokens, trigger ${settings.triggerTokens}`)
    if (contextTokens < settings.triggerTokens) return false
    if (sessionsBeingCompacted.has(sessionId)) return false

    sessionsBeingCompacted.add(sessionId)
    try {
        const history = (await memory.getChatMessages(sessionId, true)) as BaseMessage[]
        const cut = findCompactionCut(history, settings.keepRecentTurns)
        if (cut === undefined) {
            logger?.info(
                `[compaction] Session ${sessionId}: nothing to summarize yet (${history.length} stored messages, keeping ${settings.keepRecentTurns} turns)`
            )
            return false
        }
        logger?.info(`[compaction] Session ${sessionId}: summarizing ${cut} of ${history.length} stored messages`)

        const older = history.slice(0, cut)
        const { block, stopReason, contentTypes } = await model.compact([...systemMessages, ...older], tools)
        if (!block) {
            logger?.info(
                `[compaction] No summary returned for session ${sessionId} (stop_reason: ${stopReason ?? 'unknown'}, content: [${(
                    contentTypes ?? []
                ).join(', ')}]); will retry after the next turn`
            )
            return false
        }

        const replaced = await memory.replaceOldestMessages(older.length, new AIMessage({ content: [block] }), history.length, sessionId)
        if (replaced) {
            logger?.info(
                `[compaction] Session ${sessionId}: summarized ${older.length} messages at ${contextTokens} context tokens, kept ${
                    history.length - cut
                }`
            )
        }
        return replaced
    } finally {
        sessionsBeingCompacted.delete(sessionId)
    }
}
