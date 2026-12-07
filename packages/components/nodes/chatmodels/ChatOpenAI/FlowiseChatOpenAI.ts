import { ChatOpenAI as LangchainChatOpenAI, ChatOpenAIFields } from '@langchain/openai'
import type { CallbackManagerForLLMRun } from '@langchain/core/callbacks/manager'
import type { BaseMessage } from '@langchain/core/messages'
import type { ChatGenerationChunk, ChatResult } from '@langchain/core/outputs'
import { IMultiModalOption, IVisionChatModal } from '../../../src'
import { flowiseMergeOpenAIReasoningParams, patchInnerOpenAIReasoningDelegates } from './flowiseOpenAIReasoning'
import {
    DEFAULT_IMAGE_MODEL,
    imageGenerationChunk,
    isOpenAIImageModelName,
    latestUserText,
    userAskedForImage,
    type OpenAIImageFlowContext,
    type OpenAIImageGenerationConfig
} from './openaiImageGeneration'

export class ChatOpenAI extends LangchainChatOpenAI implements IVisionChatModal {
    configuredModel: string
    configuredMaxToken?: number
    multiModalOption: IMultiModalOption
    builtInTools: Record<string, any>[] = []
    id: string
    imageConfig?: OpenAIImageGenerationConfig
    flowContext?: OpenAIImageFlowContext

    constructor(id: string, fields?: ChatOpenAIFields) {
        super(fields)
        patchInnerOpenAIReasoningDelegates(this)
        this.id = id
        this.configuredModel = fields?.modelName ?? ''
        this.configuredMaxToken = fields?.maxTokens
    }

    revertToOriginalModel(): void {
        this.model = this.configuredModel
        this.maxTokens = this.configuredMaxToken
    }

    setMultiModalOption(multiModalOption: IMultiModalOption): void {
        this.multiModalOption = multiModalOption
    }

    setVisionModel(): void {
        // pass
    }

    addBuiltInTools(builtInTool: Record<string, any>): void {
        this.builtInTools.push(builtInTool)
    }

    setImageGeneration(config: OpenAIImageGenerationConfig, context?: OpenAIImageFlowContext): void {
        this.imageConfig = {
            ...config,
            model: config.model || DEFAULT_IMAGE_MODEL
        }
        this.flowContext = context
    }

    /**
     * Image models such as gpt-image-2.6-flare are not chat models. A request to create
     * an image has to call the Image API with the selected image model.
     */
    private shouldGenerateImage(messages: BaseMessage[]): boolean {
        const prompt = latestUserText(messages)
        if (!prompt) return false
        if (isOpenAIImageModelName(this.model) || isOpenAIImageModelName(this.configuredModel)) return true
        return !!this.imageConfig && userAskedForImage(prompt)
    }

    private imageModelConfig(): OpenAIImageGenerationConfig {
        if (isOpenAIImageModelName(this.model) || isOpenAIImageModelName(this.configuredModel)) {
            return {
                ...this.imageConfig,
                model: this.imageConfig?.model || this.model || this.configuredModel
            }
        }
        return this.imageConfig ?? { model: DEFAULT_IMAGE_MODEL }
    }

    private async generateImageChunk(
        messages: BaseMessage[],
        options?: { signal?: AbortSignal }
    ): Promise<ChatGenerationChunk> {
        return imageGenerationChunk(this.client, this.imageModelConfig(), messages, this.flowContext, options?.signal)
    }

    /**
     * Same merge as patched inner delegates (LangSmith reads outer `invocationParams`, which still
     * delegates here only indirectly — inner patch fixes the real API payload).
     */
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    _getReasoningParams(options?: any) {
        return flowiseMergeOpenAIReasoningParams(this, options)
    }

    /**
     * LangChain's ChatOpenAI delegates to the Responses API when reasoning summaries are enabled.
     * That path yields chunks but does not call runManager.handleLLMNewToken (unlike the Completions
     * stream). Flowise relies on those callbacks for SSE; without them, streaming appears "dead".
     */
    override async _generate(
        messages: BaseMessage[],
        options: Parameters<LangchainChatOpenAI['_generate']>[1],
        runManager?: CallbackManagerForLLMRun
    ): Promise<ChatResult> {
        if (this.shouldGenerateImage(messages)) {
            const chunk = await this.generateImageChunk(messages, options)
            await runManager?.handleLLMNewToken(chunk.text ?? '')
            return { generations: [chunk] }
        }
        return super._generate(messages, options, runManager)
    }

    async *_streamResponseChunks(
        messages: BaseMessage[],
        options: Parameters<LangchainChatOpenAI['_streamResponseChunks']>[1],
        runManager?: CallbackManagerForLLMRun
    ): AsyncGenerator<ChatGenerationChunk> {
        if (this.shouldGenerateImage(messages)) {
            const chunk = await this.generateImageChunk(messages, options)
            yield chunk
            await runManager?.handleLLMNewToken(chunk.text ?? '', { prompt: 0, completion: 0 }, undefined, undefined, undefined, {
                chunk
            })
            return
        }
        const combinedOptions = (this as unknown as { _combineCallOptions: (o: typeof options) => typeof options })._combineCallOptions(
            options
        )
        const self = this as unknown as {
            _useResponsesApi: (opts: typeof combinedOptions) => boolean
            responses: { _streamResponseChunks: typeof LangchainChatOpenAI.prototype._streamResponseChunks }
        }
        if (self._useResponsesApi(combinedOptions)) {
            for await (const chunk of self.responses._streamResponseChunks(messages, combinedOptions)) {
                const newTokenIndices = {
                    prompt: (options as { promptIndex?: number })?.promptIndex ?? 0,
                    completion: (chunk.generationInfo as { completion?: number } | undefined)?.completion ?? 0
                }
                yield chunk
                await runManager?.handleLLMNewToken(chunk.text ?? '', newTokenIndices, undefined, undefined, undefined, { chunk })
            }
            return
        }
        yield* super._streamResponseChunks(messages, options, runManager)
    }
}
