import type { BaseMessage } from '@langchain/core/messages'
import { AIMessageChunk } from '@langchain/core/messages'
import { ChatGenerationChunk } from '@langchain/core/outputs'
import { toFile } from 'openai'
import type OpenAI from 'openai'
import { addSingleFileToStorage } from '../../../src/storageUtils'

export const DEFAULT_IMAGE_MODEL = 'gpt-image-2.6-flare'

export interface OpenAIImageGenerationConfig {
    model?: string
    size?: string
    quality?: string
    outputFormat?: string
    background?: string
    outputCompression?: number
    /** 2–16. Only sent when output format is gif. Defaults to 9. */
    frameCount?: number
    /** 20–2000, rounded to 10ms. Only sent when output format is gif. Defaults to 200. */
    frameDurationMs?: number
}

export interface OpenAIImageFlowContext {
    chatflowid?: string
    orgId?: string
    chatId?: string
}

type ImageArtifact = { type: string; data: string; mimeType?: string }

const IMAGE_REQUEST =
    /\b(create|draw|generate|make|design|paint|render|illustrate|sketch|produce)\b[\s\S]{0,80}\b(image|picture|photo|illustration|drawing|logo|icon|gif|artwork|poster|graphic)\b|\b(edit|change|modify|update)\b[\s\S]{0,40}\b(image|picture|photo|illustration|drawing|logo)\b|\b(image|picture|photo|logo|icon) of\b/i

export function isOpenAIImageModelName(model: string | undefined): boolean {
    if (!model) return false
    return /^gpt-image/i.test(model) || /^dall-e/i.test(model)
}

export function userAskedForImage(text: string): boolean {
    return IMAGE_REQUEST.test(text.trim())
}

function messageText(message: BaseMessage | undefined): string {
    if (!message) return ''
    const { content } = message
    if (typeof content === 'string') return content
    if (!Array.isArray(content)) return ''
    return content
        .map((part) => {
            if (typeof part === 'string') return part
            if (part && typeof part === 'object' && 'text' in part && typeof part.text === 'string') return part.text
            return ''
        })
        .filter(Boolean)
        .join('\n')
}

function isUserMessage(message: BaseMessage): boolean {
    const type = typeof message._getType === 'function' ? message._getType() : (message as { type?: string }).type
    const role = (message as { role?: string }).role
    return type === 'human' || role === 'user'
}

export function latestUserText(messages: BaseMessage[]): string {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
        if (isUserMessage(messages[i])) return messageText(messages[i]).trim()
    }
    return messageText(messages[messages.length - 1]).trim()
}

function imageFromContent(content: BaseMessage['content']): { mime: string; base64: string } | undefined {
    if (!Array.isArray(content)) return undefined
    for (const part of content) {
        if (!part || typeof part !== 'object' || !('type' in part) || part.type !== 'image_url') continue
        const imageUrl = 'image_url' in part ? part.image_url : undefined
        const url = typeof imageUrl === 'string' ? imageUrl : imageUrl && typeof imageUrl === 'object' ? imageUrl.url : undefined
        if (typeof url !== 'string' || !url.startsWith('data:')) continue
        const match = /^data:([^;]+);base64,([\s\S]+)$/.exec(url)
        if (!match) continue
        return { mime: match[1], base64: match[2] }
    }
    return undefined
}

function latestUserImage(messages: BaseMessage[]): { mime: string; base64: string } | undefined {
    for (let i = messages.length - 1; i >= 0; i -= 1) {
        if (!isUserMessage(messages[i])) continue
        return imageFromContent(messages[i].content)
    }
    return undefined
}

function clampFrameCount(value: number | undefined): number {
    if (value === undefined || Number.isNaN(value)) return 9
    return Math.min(16, Math.max(2, Math.round(value)))
}

function clampFrameDuration(value: number | undefined): number {
    if (value === undefined || Number.isNaN(value)) return 200
    const rounded = Math.round(value / 10) * 10
    return Math.min(2000, Math.max(20, rounded))
}

function artifactTypeForFormat(format: string): { extension: string; mimeType: string; artifactType: string } {
    const normalized = format.toLowerCase()
    if (normalized === 'jpeg' || normalized === 'jpg') {
        return { extension: 'jpg', mimeType: 'image/jpeg', artifactType: 'jpeg' }
    }
    if (normalized === 'webp') {
        return { extension: 'webp', mimeType: 'image/webp', artifactType: 'file' }
    }
    if (normalized === 'gif') {
        return { extension: 'gif', mimeType: 'image/gif', artifactType: 'gif' }
    }
    if (normalized === 'svg') {
        return { extension: 'svg', mimeType: 'image/svg+xml', artifactType: 'file' }
    }
    return { extension: 'png', mimeType: 'image/png', artifactType: 'png' }
}

function imageRequestBody(config: OpenAIImageGenerationConfig, prompt: string): Record<string, unknown> {
    const format = config.outputFormat || 'png'
    const body: Record<string, unknown> = {
        model: config.model || DEFAULT_IMAGE_MODEL,
        prompt
    }
    if (config.size) body.size = config.size
    if (config.quality) body.quality = config.quality
    if (config.outputFormat) body.output_format = config.outputFormat
    if (config.background && format !== 'gif') body.background = config.background
    if (
        config.outputCompression !== undefined &&
        !Number.isNaN(config.outputCompression) &&
        (format === 'jpeg' || format === 'webp')
    ) {
        body.output_compression = config.outputCompression
    }
    if (format === 'gif') {
        body.frame_count = clampFrameCount(config.frameCount)
        body.frame_duration_ms = clampFrameDuration(config.frameDurationMs)
    }
    return body
}

/**
 * gpt-image-2.6-flare is an Image API model. Chat Completions and the Responses API
 * do not accept it, so image requests have to call /v1/images/generations or /v1/images/edits.
 */
export async function callOpenAIImageModel(
    client: OpenAI,
    config: OpenAIImageGenerationConfig,
    messages: BaseMessage[],
    signal?: AbortSignal
): Promise<{ b64: string; format: string; model: string }> {
    const prompt = latestUserText(messages)
    if (!prompt) {
        throw new Error('Image generation needs a text prompt.')
    }
    const model = config.model || DEFAULT_IMAGE_MODEL
    const body = imageRequestBody({ ...config, model }, prompt)
    const sourceImage = latestUserImage(messages)
    const requestOptions = signal ? { signal } : undefined

    console.log(`[ChatOpenAI] Calling image model ${model} via /v1/images/${sourceImage ? 'edits' : 'generations'}`)

    const result = sourceImage
        ? await client.images.edit(
              {
                  ...(body as unknown as OpenAI.Images.ImageEditParams),
                  image: await toFile(Buffer.from(sourceImage.base64, 'base64'), `input.${sourceImage.mime.split('/')[1] || 'png'}`, {
                      type: sourceImage.mime
                  })
              },
              requestOptions
          )
        : await client.images.generate(body as unknown as OpenAI.Images.ImageGenerateParams, requestOptions)

    const b64 = result.data?.[0]?.b64_json
    if (!b64) {
        throw new Error(`Image model ${model} returned no image.`)
    }
    return { b64, format: config.outputFormat || 'png', model }
}

export async function imageGenerationChunk(
    client: OpenAI,
    config: OpenAIImageGenerationConfig,
    messages: BaseMessage[],
    context: OpenAIImageFlowContext | undefined,
    signal?: AbortSignal
): Promise<ChatGenerationChunk> {
    const { b64, format, model } = await callOpenAIImageModel(client, config, messages, signal)
    const { extension, mimeType, artifactType } = artifactTypeForFormat(format)
    const imageData = Buffer.from(b64, 'base64')
    const filename = `generated_image_${Date.now()}.${extension}`

    let artifact: ImageArtifact
    let storedResult = b64
    if (context?.chatflowid && context.orgId && context.chatId) {
        const { path } = await addSingleFileToStorage(mimeType, imageData, filename, context.orgId, context.chatflowid, context.chatId)
        artifact = { type: artifactType, data: path }
        storedResult = path
    } else {
        artifact = {
            type: artifactType,
            data: `data:${mimeType};base64,${b64}`,
            mimeType
        }
    }

    const text = ''
    return new ChatGenerationChunk({
        text,
        message: new AIMessageChunk({
            content: [{ type: 'artifact', artifact }],
            response_metadata: {
                output: [
                    {
                        type: 'image_generation_call',
                        id: `ig_${Date.now()}`,
                        status: 'completed',
                        result: storedResult,
                        output_format: format === 'jpg' ? 'jpeg' : format
                    }
                ],
                tools: [{ type: 'image_generation', model }]
            }
        })
    })
}
