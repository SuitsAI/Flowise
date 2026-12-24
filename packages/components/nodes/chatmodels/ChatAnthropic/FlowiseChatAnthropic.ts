import { AnthropicInput, ChatAnthropic as LangchainChatAnthropic, convertPromptToAnthropic } from '@langchain/anthropic'
import { type BaseChatModelParams } from '@langchain/core/language_models/chat_models'
import { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager'
import { AIMessage, type BaseMessage, type MessageContentComplex } from '@langchain/core/messages'
import { ChatPromptValue } from '@langchain/core/prompt_values'
import { type ChatResult, type ChatGenerationChunk } from '@langchain/core/outputs'
import { IVisionChatModal, IMultiModalOption } from '../../../src'
import { type CompactionBlock, type CompactionResult, type CompactionSettings, isCompactionBlock } from '../../../src/compaction'
import {
    COMPACTION_BETA,
    rejectsSamplingParams,
    stripSamplingParams,
    supportsCompaction,
    supportsServerSideFallback
} from './anthropicModelCompat'

const DEFAULT_IMAGE_MODEL = 'claude-3-5-haiku-latest'
const DEFAULT_IMAGE_MAX_TOKEN = 2048
const CACHE_CONTROL = { type: 'ephemeral' as const, ttl: '5m' as const }
/** Put this in your system prompt to mark the cache boundary: only the text *before* it is cached. Put dynamic content (e.g. date) *after* it. */
const CACHE_BOUNDARY_MARKER = '\n---\n'
/** Anthropic requires non-empty content for all messages (except optional final assistant). Use a single space to avoid 400. */
const EMPTY_CONTENT_PLACEHOLDER = ' '
/**
 * The summarization call's max_tokens covers any thinking plus the summary.
 * Non-streaming stays under the SDK's 10-minute estimate (~21,333 tokens). xhigh/max effort
 * needs a longer summary, so those calls stream and allow 64,000 tokens.
 */
const COMPACTION_MIN_MAX_TOKENS = 16000
const COMPACTION_NONSTREAMING_MAX_TOKENS = 21333
const COMPACTION_STREAMING_MAX_TOKENS = 64000
const MAX_REMEMBERED_COMPACTION_BLOCKS = 20
/**
 * LangChain 0.3 rejects unknown content types, so compaction blocks are rewritten to this text
 * marker before conversion and restored to the verbatim block on the outbound request.
 */
const COMPACTION_PLACEHOLDER_PREFIX = '\u0000flowise-compaction:'

type CompactionRequestOptions = { compaction?: { type: 'summarize'; instructions?: string } }

const NO_TOOLS_COMPACTION_INSTRUCTIONS = `Summarize the conversation so far so it can continue from this summary alone.
Keep the user's goals, decisions, preferences, names, IDs, file names, links and numbers, the results of tool calls that later turns rely on, and any open request or unfinished task.
Do not call tools. Respond with the summary text only.`

export class ChatAnthropic extends LangchainChatAnthropic implements IVisionChatModal {
    configuredModel: string
    configuredMaxToken: number
    multiModalOption: IMultiModalOption
    id: string
    promptCaching: boolean
    automaticConversationCaching: boolean
    compaction?: CompactionSettings
    /**
     * LangChain re-sends a compaction block with only `type` and `content`, but the API needs it
     * verbatim (signature, encrypted_content, tool_changes). Keyed by summary text.
     */
    private rememberedCompactionBlocks = new Map<string, CompactionBlock>()

    constructor(
        id: string,
        fields?: Partial<AnthropicInput> & BaseChatModelParams,
        promptCaching?: boolean,
        automaticConversationCaching?: boolean,
        compaction?: CompactionSettings
    ) {
        // @ts-ignore
        super(fields ?? {})
        this.id = id
        this.configuredModel = fields?.modelName || ''
        this.configuredMaxToken = fields?.maxTokens ?? 2048
        this.promptCaching = promptCaching ?? false
        this.automaticConversationCaching = automaticConversationCaching ?? true
        this.compaction = compaction
    }

    revertToOriginalModel(): void {
        this.modelName = this.configuredModel
        this.maxTokens = this.configuredMaxToken
    }

    setMultiModalOption(multiModalOption: IMultiModalOption): void {
        this.multiModalOption = multiModalOption
    }

    setVisionModel(): void {
        if (!this.modelName.startsWith('claude-3')) {
            this.modelName = DEFAULT_IMAGE_MODEL
            this.maxTokens = this.configuredMaxToken ? this.configuredMaxToken : DEFAULT_IMAGE_MAX_TOKEN
        }
    }

    /** Whether this model can read a compaction block in its history. */
    acceptsCompactionBlocks(): boolean {
        return supportsCompaction(this.modelName || this.configuredModel)
    }

    /**
     * Sends an on-demand compaction request for `messages`. `block` is missing when the API produced
     * no summary; `stopReason` says why (max_tokens, tool_use, refusal...).
     * Pass the same system message and tools as the conversation's normal requests.
     * @see https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand
     */
    async compact(messages: BaseMessage[], tools?: unknown[], signal?: AbortSignal): Promise<CompactionResult> {
        const result = await this._requestCompaction(messages, tools, this.compaction?.instructions, signal)
        // The model called a tool instead of summarizing: retry once with a prompt that forbids it
        if (!result.block && result.stopReason === 'tool_use' && !this.compaction?.instructions) {
            return this._requestCompaction(messages, tools, NO_TOOLS_COMPACTION_INSTRUCTIONS, signal)
        }
        return result
    }

    private async _requestCompaction(
        messages: BaseMessage[],
        tools: unknown[] | undefined,
        instructions: string | undefined,
        signal?: AbortSignal
    ): Promise<CompactionResult> {
        const callOptions: CompactionRequestOptions & { tools?: unknown[]; signal?: AbortSignal } = {
            compaction: { type: 'summarize', ...(instructions ? { instructions } : {}) },
            ...(tools?.length ? { tools } : {}),
            signal
        }
        // Straight to _generate: invoke() switches to streaming when a streaming callback is attached
        const result = await this._generate(messages, callOptions as this['ParsedCallOptions'])
        const message = result.generations?.[0]?.message
        const metadata = { ...message?.additional_kwargs, ...message?.response_metadata } as { stop_reason?: string }
        const stopReason = metadata.stop_reason ?? undefined
        const content = message?.content
        if (!Array.isArray(content)) return { stopReason, contentTypes: [typeof content] }
        const block = content.find(isCompactionBlock)
        if (!block || typeof block.content !== 'string' || !block.content.trim()) {
            return { stopReason, contentTypes: content.map((part) => String((part as { type?: unknown })?.type)) }
        }
        const { index: _index, ...rest } = block as CompactionBlock & { index?: number }
        return { block: rest, stopReason }
    }

    /**
     * Override invocationParams to sanitize Langchain's sentinel defaults before sending to the API.
     *
     * Langchain's ChatAnthropic defaults topP and topK to -1 as "unset" sentinels, but the
     * Anthropic API rejects -1 on newer models (e.g. claude-sonnet-4-6). Additionally, some
     * models reject requests where both temperature and top_p are present simultaneously.
     * Claude Sonnet 5 and Opus 4.7+ reject any non-default sampling parameters entirely.
     *
     * Rules applied here:
     *  - Strip top_p / top_k when they are -1 (Langchain's unset sentinel).
     *  - If a valid top_p (0–1) is being sent, also strip temperature (mutually exclusive on newer models).
     *  - Omit all sampling params for Sonnet 5 / Opus 4.7+.
     */
    // @ts-ignore – return type intentionally widened; base class uses a complex intersection type that varies across langchain versions
    invocationParams(options?: this['ParsedCallOptions']): Record<string, unknown> {
        const params = super.invocationParams(options) as Record<string, unknown>
        const modelName = this.modelName || this.configuredModel

        if (rejectsSamplingParams(modelName)) {
            stripSamplingParams(params)
        } else {
            const topP = params['top_p']
            const topK = params['top_k']

            // Remove sentinel -1 values that Langchain uses to mean "not set"
            if (topP === -1 || topP === undefined) delete params['top_p']
            if (topK === -1 || topK === undefined) delete params['top_k']

            // If a valid top_p is being sent, temperature must be omitted (mutually exclusive on newer models)
            if (typeof params['top_p'] === 'number') delete params['temperature']
        }

        const thinking = params['thinking'] as { type?: string; display?: string } | undefined
        if (thinking?.type === 'adaptive' && thinking.display !== 'summarized') {
            thinking.display = 'summarized'
        }

        // `fallbacks` is only valid on models with the refusal classifier.
        if (!supportsServerSideFallback(modelName)) {
            delete params['fallbacks']
        }

        if (this.promptCaching) {
            // Explicit breakpoint on the tool definitions: tools sit at the front of the prefix
            // (tools -> system -> messages), so a breakpoint on the last tool caches the (usually
            // large, static) tool schemas as their own stable cache entry.
            this._addCacheControlToTools(params)

            // Automatic caching for the growing conversation (Anthropic's recommended approach):
            // a single top-level cache_control lets the API place the conversation breakpoint on the
            // last cacheable block and advance it as the conversation grows, using the 20-block
            // lookback to hit the previous turn's cache. Combined with the explicit tools + system
            // breakpoints, this is the documented "explicit static prefix + automatic conversation" pattern.
            // Passed straight through to messages.create() as a top-level body field.
            // Gated by the node's "Cache Conversation History" toggle; when off, only the static
            // prefix (tools + system) is cached and conversation tokens are billed at full input price.
            if (this.automaticConversationCaching && params['cache_control'] === undefined) {
                params['cache_control'] = CACHE_CONTROL
            }
        }

        const compaction = (options as CompactionRequestOptions | undefined)?.compaction
        if (compaction) this._applyCompactionRequestParams(params, compaction)

        return params
    }

    /**
     * Turns the request into an on-demand compaction request. The API rejects stop sequences,
     * forced tool_choice, structured-output format and context_management alongside `compaction`.
     * Default calls stay non-streaming. xhigh/max effort streams, because those summaries need
     * more than the SDK allows on a non-streaming request, and LangChain 0.3 drops compaction
     * blocks from its own stream parser.
     */
    private _applyCompactionRequestParams(
        params: Record<string, unknown>,
        compaction: NonNullable<CompactionRequestOptions['compaction']>
    ): void {
        params['compaction'] = compaction
        delete params['context_management']
        delete params['stop_sequences']
        const toolChoice = params['tool_choice'] as { type?: string } | undefined
        if (toolChoice?.type === 'any' || toolChoice?.type === 'tool') delete params['tool_choice']
        const outputConfig = params['output_config'] as Record<string, unknown> | undefined
        if (outputConfig?.format) {
            const { format: _format, ...rest } = outputConfig
            if (Object.keys(rest).length) params['output_config'] = rest
            else delete params['output_config']
        }
        const effort = (params['output_config'] as { effort?: string } | undefined)?.effort
        const streamSummary = effort === 'xhigh' || effort === 'max'
        params['stream'] = streamSummary
        const maxTokens = typeof params['max_tokens'] === 'number' ? (params['max_tokens'] as number) : COMPACTION_MIN_MAX_TOKENS
        params['max_tokens'] = streamSummary
            ? Math.max(maxTokens, COMPACTION_STREAMING_MAX_TOKENS)
            : Math.min(Math.max(maxTokens, COMPACTION_MIN_MAX_TOKENS), COMPACTION_NONSTREAMING_MAX_TOKENS)
        const thinking = params['thinking'] as { type?: string; budget_tokens?: number } | undefined
        if (thinking?.type === 'enabled' && typeof thinking.budget_tokens === 'number') {
            // budget_tokens must stay below max_tokens, with room left for the summary
            const budget = Math.max(1024, Math.min(thinking.budget_tokens, (params['max_tokens'] as number) - 4096))
            params['thinking'] = { ...thinking, budget_tokens: budget }
        }
    }

    /**
     * LangChain 0.3 ignores compaction content_block_start events, so the streamed summary is
     * assembled here from the raw Anthropic events.
     */
    private async _generateCompactionStream(
        messages: BaseMessage[],
        params: Record<string, unknown>,
        options: this['ParsedCallOptions']
    ): Promise<ChatResult> {
        const payload = {
            ...params,
            ...convertPromptToAnthropic(new ChatPromptValue(messages)),
            stream: true
        }
        const stream = await this.createStreamWithRetry(payload, {
            headers: options.headers,
            signal: options.signal
        })
        const content: unknown[] = []
        let stopReason: string | undefined
        let responseId: string | undefined
        for await (const event of stream as AsyncIterable<{
            type?: string
            content_block?: unknown
            delta?: { stop_reason?: string }
            message?: { id?: string }
        }>) {
            if (options.signal?.aborted) {
                ;(stream as { controller?: { abort: () => void } }).controller?.abort()
                throw new Error('AbortError: User aborted the request.')
            }
            if (event.type === 'message_start') responseId = event.message?.id
            if (event.type === 'content_block_start' && event.content_block) content.push(event.content_block)
            if (event.type === 'message_delta' && event.delta?.stop_reason) stopReason = event.delta.stop_reason
        }
        const message = new AIMessage({
            content: content as MessageContentComplex[],
            additional_kwargs: { stop_reason: stopReason },
            response_metadata: { stop_reason: stopReason },
            id: responseId
        })
        return {
            generations: [
                {
                    text: '',
                    message
                }
            ]
        }
    }

    private _rememberCompactionBlocks(messages: BaseMessage[]): void {
        for (const message of messages) {
            if (!Array.isArray(message.content)) continue
            for (const block of message.content) {
                if (!isCompactionBlock(block) || typeof block.content !== 'string') continue
                const {
                    index: _index,
                    cache_control: _cacheControl,
                    ...rest
                } = block as CompactionBlock & {
                    index?: number
                    cache_control?: unknown
                }
                this.rememberedCompactionBlocks.delete(block.content)
                this.rememberedCompactionBlocks.set(block.content, rest)
            }
        }
        while (this.rememberedCompactionBlocks.size > MAX_REMEMBERED_COMPACTION_BLOCKS) {
            const oldest = this.rememberedCompactionBlocks.keys().next().value
            if (oldest === undefined) break
            this.rememberedCompactionBlocks.delete(oldest)
        }
    }

    /**
     * LangChain 0.3 throws on unknown content types. Rewrite compaction blocks to a text marker
     * that conversion will pass through, then restore the verbatim block on the request.
     */
    private _rewriteCompactionBlocksForLangchain(messages: BaseMessage[]): BaseMessage[] {
        let changed = false
        const rewritten = messages.map((msg) => {
            if (!Array.isArray(msg.content) || !msg.content.some(isCompactionBlock)) return msg
            changed = true
            const content = msg.content.map((block) => {
                if (!isCompactionBlock(block) || typeof block.content !== 'string') return block
                const cacheControl = (block as { cache_control?: unknown }).cache_control
                return {
                    type: 'text',
                    text: `${COMPACTION_PLACEHOLDER_PREFIX}${block.content}`,
                    ...(cacheControl ? { cache_control: cacheControl } : {})
                } as MessageContentComplex
            })
            const clone = msg.constructor
                ? // @ts-ignore - BaseMessage subclasses accept fields in constructor
                  new (msg.constructor as any)({ ...msg, content })
                : msg
            return clone as BaseMessage
        })
        return changed ? rewritten : messages
    }

    private _isCompactionPlaceholder(block: unknown): block is { type: 'text'; text: string; cache_control?: unknown } {
        return (
            typeof block === 'object' &&
            block !== null &&
            (block as { type?: unknown }).type === 'text' &&
            typeof (block as { text?: unknown }).text === 'string' &&
            ((block as { text: string }).text.startsWith(COMPACTION_PLACEHOLDER_PREFIX) ||
                (block as { text: string }).text.startsWith(COMPACTION_PLACEHOLDER_PREFIX.slice(1)))
        )
    }

    private _summaryFromPlaceholder(text: string): string {
        if (text.startsWith(COMPACTION_PLACEHOLDER_PREFIX)) return text.slice(COMPACTION_PLACEHOLDER_PREFIX.length)
        return text.slice(COMPACTION_PLACEHOLDER_PREFIX.length - 1)
    }

    /** Puts the verbatim compaction blocks back into the formatted request. */
    private _restoreCompactionBlocks<T extends object>(request: T): T {
        const messages = (request as { messages?: { content?: unknown }[] }).messages
        if (!Array.isArray(messages)) return request
        let carriesBlock = false
        const restored = messages.map((message) => {
            if (!Array.isArray(message.content)) return message
            let changed = false
            const content = message.content.map((block: unknown) => {
                const placeholder = this._isCompactionPlaceholder(block)
                if (!isCompactionBlock(block) && !placeholder) return block
                carriesBlock = true
                const summary = placeholder ? this._summaryFromPlaceholder(block.text) : typeof block.content === 'string' ? block.content : undefined
                const original = summary ? this.rememberedCompactionBlocks.get(summary) : undefined
                if (!original) {
                    if (!placeholder) return block
                    changed = true
                    return { type: 'compaction', content: summary }
                }
                changed = true
                const cacheControl = (block as { cache_control?: unknown }).cache_control
                return { ...original, ...(cacheControl ? { cache_control: cacheControl } : {}) }
            })
            return changed ? { ...message, content } : message
        })
        if (!carriesBlock) return request
        const { betas: _betas, ...rest } = request as T & { betas?: unknown }
        return { ...rest, messages: restored } as T
    }

    private _requestCarriesCompaction(request: { compaction?: unknown; messages?: { content?: unknown }[] }): boolean {
        if (request?.compaction) return true
        const messages = request?.messages
        if (!Array.isArray(messages)) return false
        return messages.some(
            (message) =>
                Array.isArray(message.content) &&
                message.content.some((block) => isCompactionBlock(block) || this._isCompactionPlaceholder(block))
        )
    }

    private _optionsWithCompactionBeta<T extends { headers?: Record<string, unknown> } | undefined>(request: object, options: T): T {
        if (!this._requestCarriesCompaction(request as { compaction?: unknown; messages?: { content?: unknown }[] })) return options
        const optionHeaders = (options?.headers ?? {}) as Record<string, unknown>
        const defaultHeaders = ((this as unknown as { clientOptions?: { defaultHeaders?: Record<string, unknown> } }).clientOptions
            ?.defaultHeaders ?? {}) as Record<string, unknown>
        const existing = String(optionHeaders['anthropic-beta'] ?? defaultHeaders['anthropic-beta'] ?? '')
        const values = existing
            .split(',')
            .map((value) => value.trim())
            .filter(Boolean)
        if (!values.includes(COMPACTION_BETA)) values.push(COMPACTION_BETA)
        return {
            ...(options ?? {}),
            headers: {
                ...optionHeaders,
                'anthropic-beta': values.join(',')
            }
        } as unknown as T
    }

    // Parent methods are protected; wrap them so stored compaction blocks go out verbatim with the beta header.
    async completionWithRetry(request: any, options: any): Promise<any> {
        const restored = this._restoreCompactionBlocks(request)
        return super.completionWithRetry(restored, this._optionsWithCompactionBeta(restored, options))
    }

    async createStreamWithRetry(request: any, options: any): Promise<any> {
        const restored = this._restoreCompactionBlocks(request)
        return super.createStreamWithRetry(restored, this._optionsWithCompactionBeta(restored, options))
    }

    /**
     * Adds a cache_control breakpoint to the last tool definition so the whole tools block is cached.
     * Anthropic evaluates the prefix in the order tools -> system -> messages, so this caches tools
     * independently of the system prompt (tools stay cached even if the system prompt changes).
     */
    private _addCacheControlToTools(params: Record<string, unknown>): void {
        const tools = params['tools']
        if (!Array.isArray(tools) || tools.length === 0) return
        const lastTool = tools[tools.length - 1]
        if (lastTool && typeof lastTool === 'object') {
            ;(lastTool as Record<string, unknown>).cache_control = CACHE_CONTROL
        }
    }

    async _generate(
        messages: BaseMessage[],
        options: this['ParsedCallOptions'],
        runManager?: CallbackManagerForLLMRun
    ): Promise<ChatResult> {
        this._rememberCompactionBlocks(messages)
        const messagesToSend = this._rewriteCompactionBlocksForLangchain(
            this.promptCaching ? this._injectCacheControl(messages) : messages
        )
        const compaction = (options as CompactionRequestOptions | undefined)?.compaction
        if (compaction) {
            const params = this.invocationParams(options)
            if (params['stream']) {
                return this._generateCompactionStream(messagesToSend, params, options)
            }
        }
        const result = await super._generate(messagesToSend, options, runManager)
        this._stripFallbackBlocks(result)
        if (this.promptCaching) {
            this._logCacheDebug(messagesToSend, result)
            this._enrichUsageWithCacheBreakdown(result)
        }
        return result
    }

    /**
     * Streaming path: when the client requests streaming, the chain calls _streamResponseChunks
     * instead of _generate. We must inject cache_control here too so prompt caching works when streaming.
     */
    async *_streamResponseChunks(
        messages: BaseMessage[],
        options: this['ParsedCallOptions'],
        runManager?: CallbackManagerForLLMRun
    ): AsyncGenerator<ChatGenerationChunk> {
        this._rememberCompactionBlocks(messages)
        if (!this.promptCaching) {
            yield* super._streamResponseChunks(this._rewriteCompactionBlocksForLangchain(messages), options, runManager)
            return
        }
        const modifiedMessages = this._rewriteCompactionBlocksForLangchain(this._injectCacheControl(messages))
        yield* super._streamResponseChunks(modifiedMessages, options, runManager)
    }

    /**
     * A server-side fallback inserts a `fallback` content block before the answer.
     * LangChain leaves that block in the message and, when it is not the only block,
     * sets the generation text to "". Drop the marker so the agent sees the text
     * (and any tool calls) from the model that actually answered.
     */
    private _stripFallbackBlocks(result: ChatResult): void {
        for (const generation of result.generations ?? []) {
            const message = generation.message as { content?: unknown } | undefined
            if (!message || !Array.isArray(message.content)) continue
            const content = message.content.filter((block) => {
                if (typeof block !== 'object' || block === null) return true
                return (block as { type?: string }).type !== 'fallback'
            })
            if (content.length === message.content.length) continue
            const onlyText =
                content.length > 0 &&
                content.every(
                    (block) => typeof block === 'object' && block !== null && (block as { type?: string }).type === 'text'
                )
            if (onlyText) {
                const text = content.map((block) => (block as { text?: string }).text ?? '').join('')
                message.content = text
                generation.text = text
            } else {
                message.content = content
            }
        }
    }

    /** Logs cache-related state when prompt caching is enabled (visible in Flowise server logs). */
    private _logCacheDebug(modifiedMessages: BaseMessage[], result: ChatResult): void {
        const systemMsg = modifiedMessages.find((m) => (m as any)._getType?.() === 'system' || (m as any).constructor?.name === 'SystemMessage')
        const systemContent = systemMsg?.content
        const hasCacheControlOnSystem =
            Array.isArray(systemContent) &&
            (systemContent as any[]).some((b: any) => b?.cache_control?.type === 'ephemeral')
        const gen = result.generations?.[0]?.message as any
        const usage = gen?.response_metadata?.usage ?? gen?.usage_metadata
        const cacheRead = usage?.cache_read_input_tokens ?? usage?.input_token_details?.cache_read ?? 0
        const cacheCreation = usage?.cache_creation_input_tokens ?? usage?.input_token_details?.cache_creation ?? 0
        const payload = {
            cache_control_on_system: hasCacheControlOnSystem,
            automatic_conversation_caching: this.automaticConversationCaching,
            response_has_usage: !!usage,
            response_has_response_metadata_usage: !!(gen?.response_metadata?.usage),
            cache_read_input_tokens: cacheRead,
            cache_creation_input_tokens: cacheCreation,
            input_tokens: usage?.input_tokens
        }
        // Log to stdout so it appears in Flowise server output (no env var needed)
        // eslint-disable-next-line no-console
        console.log('[Flowise Anthropic cache]', JSON.stringify(payload))
    }

    /**
     * Merges Anthropic's cache token counts from response_metadata.usage into
     * message.usage_metadata so LangSmith (and other tracers) can show cache reads/creation
     * and apply correct pricing.
     */
    private _enrichUsageWithCacheBreakdown(result: ChatResult): void {
        for (const gen of result.generations) {
            const msg = gen.message
            const raw = (msg as any).response_metadata?.usage as
                | {
                      input_tokens?: number
                      output_tokens?: number
                      cache_read_input_tokens?: number | null
                      cache_creation_input_tokens?: number | null
                  }
                | undefined
            if (!raw) continue

            const existing = (msg as any).usage_metadata ?? {}
            const cacheRead = raw.cache_read_input_tokens ?? 0
            const cacheCreation = raw.cache_creation_input_tokens ?? 0

            ;(msg as any).usage_metadata = {
                ...existing,
                input_tokens: existing.input_tokens ?? raw.input_tokens,
                output_tokens: existing.output_tokens ?? raw.output_tokens,
                total_tokens:
                    existing.total_tokens ??
                    (existing.input_tokens ?? raw.input_tokens) + (existing.output_tokens ?? raw.output_tokens),
                cache_read_input_tokens: cacheRead,
                cache_creation_input_tokens: cacheCreation,
                input_token_details: {
                    ...(existing.input_token_details ?? {}),
                    cache_read: cacheRead,
                    cache_creation: cacheCreation
                }
            }
        }
    }

    /**
     * Injects cache_control breakpoints into messages for Anthropic prompt caching.
     * - Normalizes empty message content so Anthropic never receives empty content (avoids 400).
     * - System message: cache_control on the *first* content block only (explicit static-prefix breakpoint).
     * The growing conversation is cached via automatic caching (top-level cache_control in invocationParams),
     * not by marking the last message here. Tool definitions get their own explicit breakpoint in invocationParams.
     */
    private _injectCacheControl(messages: BaseMessage[]): BaseMessage[] {
        if (messages.length === 0) return messages

        // Clone messages to avoid mutating originals
        const cloned = messages.map((msg) => {
            const clone = msg.constructor
                // @ts-ignore - BaseMessage subclasses accept fields in constructor
                ? new (msg.constructor as any)({ ...msg, content: this._cloneContent(msg.content) })
                : msg
            return clone as BaseMessage
        })

        // Anthropic: "all messages must have non-empty content except for the optional final assistant message"
        this._normalizeEmptyContent(cloned)

        // System message: explicit breakpoint on the first block only, so dynamic content (e.g. Date.now())
        // in later blocks doesn't invalidate the cache. Keeping an explicit breakpoint on the system prompt
        // (per Anthropic's guidance) ensures the stable prefix is re-cached on the next request if it gets
        // evicted after the TTL lapses. The growing conversation itself is handled by automatic caching
        // (top-level cache_control set in invocationParams), so we do NOT mark the last message here.
        for (let i = cloned.length - 1; i >= 0; i--) {
            if (cloned[i]._getType() === 'system') {
                this._addCacheControlToSystemMessage(cloned[i])
                break
            }
        }

        return cloned
    }

    /**
     * Returns true if content is empty or only whitespace (string or block array).
     * Anthropic returns 400 when a message has empty content (except optional final assistant).
     */
    private _isContentEmpty(content: BaseMessage['content']): boolean {
        if (content === undefined || content === null) return true
        if (typeof content === 'string') return content.trim().length === 0
        if (!Array.isArray(content) || content.length === 0) return true
        return content.every((block: any) => {
            if (block?.type === 'text' && typeof block.text === 'string') return block.text.trim().length === 0
            return false
        })
    }

    /**
     * Ensures text is non-empty for API payload. Anthropic rejects empty content blocks.
     */
    private _nonEmptyText(text: string): string {
        return (text ?? '').trim().length > 0 ? text : EMPTY_CONTENT_PLACEHOLDER
    }

    /**
     * Normalizes empty message content in place so every message has non-empty content.
     * Prevents Anthropic 400 "all messages must have non-empty content".
     */
    private _normalizeEmptyContent(messages: BaseMessage[]): void {
        for (const msg of messages) {
            if (!this._isContentEmpty(msg.content)) continue
            const role = (msg as any)._getType?.() ?? (msg as any).constructor?.name ?? ''
            if (role === 'assistant' && msg === messages[messages.length - 1]) continue // optional final assistant may be empty
            ;(msg as any).content = typeof msg.content === 'string' ? EMPTY_CONTENT_PLACEHOLDER : [{ type: 'text', text: EMPTY_CONTENT_PLACEHOLDER }]
        }
    }

    /**
     * Adds cache_control to the stable part of the system message only.
     * - If content is a string containing CACHE_BOUNDARY_MARKER (newline + "---" + newline), we split: only the text *before* the marker gets cache_control; the rest (e.g. dynamic date) is a separate block and does not break the cache.
     * - If content is already multiple blocks, only the first block gets cache_control.
     */
    private _addCacheControlToSystemMessage(message: BaseMessage): void {
        if (typeof message.content === 'string') {
            const idx = message.content.indexOf(CACHE_BOUNDARY_MARKER)
            if (idx !== -1) {
                const stable = message.content.slice(0, idx).trimEnd()
                const dynamic = message.content.slice(idx + CACHE_BOUNDARY_MARKER.length).trim()
                message.content = [
                    { type: 'text', text: this._nonEmptyText(stable), cache_control: CACHE_CONTROL } as MessageContentComplex,
                    ...(dynamic ? [{ type: 'text', text: dynamic } as MessageContentComplex] : [])
                ]
            } else {
                message.content = [
                    { type: 'text', text: this._nonEmptyText(message.content), cache_control: CACHE_CONTROL } as MessageContentComplex
                ]
            }
        } else if (Array.isArray(message.content) && message.content.length > 0) {
            const first = message.content[0] as any
            if (first?.type === 'text' && typeof first.text === 'string') first.text = this._nonEmptyText(first.text)
            ;(message.content[0] as any).cache_control = CACHE_CONTROL
        }
    }

    /**
     * Deep clones message content to avoid mutating the original messages.
     */
    private _cloneContent(content: BaseMessage['content']): BaseMessage['content'] {
        if (typeof content === 'string') return content
        return content.map((block) => ({ ...block }))
    }
}
