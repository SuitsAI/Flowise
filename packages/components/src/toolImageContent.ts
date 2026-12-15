import { AgentStep } from '@langchain/core/agents'
import { BaseMessage, HumanMessage, ToolMessage, isToolMessage } from '@langchain/core/messages'
import { formatToOpenAIToolMessages } from 'langchain/agents/format_scratchpad/openai_tools'
import { type ToolsAgentStep } from 'langchain/agents/openai/output_parser'
import { MessageContentImageUrl } from './Interface'

export const TOOL_IMAGE_PREFIX = '\n\n----FLOWISE_TOOL_IMAGE----\n\n'

const DATA_IMAGE_HEADER = /^data:(image\/[a-z0-9.+-]+);base64,/i

type ParsedToolImage = {
    mime: string
    url: string
    name?: string
}

export type ToolImageContentPart = { type: 'text'; text: string } | MessageContentImageUrl

/**
 * A custom tool image uses the same shape as a chat upload of type "file":
 * `{ type: 'file', mime: 'image/png', data, name? }`, a data URL string, or an array of those.
 */
export function toolResultToObservation(result: unknown): string | undefined {
    const images = parseToolImages(result)
    if (!images.length) return undefined

    return (
        describeToolImages(images) +
        TOOL_IMAGE_PREFIX +
        JSON.stringify({
            images: images.map(({ mime, url }) => ({ mime, url }))
        })
    )
}

export function prepareToolResult(output: unknown): { content: string | ToolImageContentPart[]; toolOutput: string } {
    if (typeof output !== 'string') {
        const toolOutput = output == null ? '' : typeof output === 'object' ? JSON.stringify(output) : String(output)
        return { content: toolOutput, toolOutput }
    }

    const { text, images } = splitToolImageObservation(output)
    if (!images.length) return { content: output, toolOutput: output }

    return {
        content: [{ type: 'text', text }, ...images],
        toolOutput: text
    }
}

export function toolResultText(observation: unknown): string {
    if (typeof observation !== 'string') {
        if (observation == null) return ''
        return typeof observation === 'object' ? JSON.stringify(observation) : String(observation)
    }
    if (!observation.includes(TOOL_IMAGE_PREFIX)) return observation
    return splitToolImageObservation(observation).text
}

/**
 * OpenAI only accepts image URLs on messages with role `user`. Tool results keep their text,
 * and the images are appended as a following user message.
 */
export function moveToolImagesToUserMessage(messages: BaseMessage[]): BaseMessage[] {
    const images: MessageContentImageUrl[] = []
    const rewritten = messages.map((message) => {
        if (!isToolMessage(message) || !Array.isArray(message.content)) return message

        const textParts: string[] = []
        let foundImage = false
        for (const part of message.content) {
            if (part?.type === 'image_url') {
                images.push(part as MessageContentImageUrl)
                foundImage = true
            } else if (part?.type === 'text' && typeof part.text === 'string') {
                textParts.push(part.text)
            }
        }
        if (!foundImage) return message

        return new ToolMessage({
            content: textParts.join('\n') || 'Returned an image.',
            tool_call_id: message.tool_call_id,
            name: message.name,
            additional_kwargs: message.additional_kwargs,
            id: message.id
        })
    })

    if (!images.length) return messages
    rewritten.push(
        new HumanMessage({
            content: images
        })
    )
    return rewritten
}

export function formatToToolMessagesWithImages(steps: AgentStep[]): BaseMessage[] {
    const preparedSteps = steps.map((step) => {
        const prepared = prepareToolResult(step.observation)
        return {
            ...step,
            observation: prepared.content
        }
    })
    return formatToOpenAIToolMessages(preparedSteps as ToolsAgentStep[])
}

function splitToolImageObservation(output: string): { text: string; images: MessageContentImageUrl[] } {
    const separator = output.indexOf(TOOL_IMAGE_PREFIX)
    if (separator === -1) return { text: output, images: [] }

    const text = output.slice(0, separator).trim() || 'Returned an image.'
    const raw = output.slice(separator + TOOL_IMAGE_PREFIX.length)
    try {
        const parsed = JSON.parse(raw)
        const images = Array.isArray(parsed?.images) ? parsed.images : []
        const content: MessageContentImageUrl[] = []
        for (const image of images) {
            if (!image || typeof image.url !== 'string' || typeof image.mime !== 'string') continue
            if (!image.mime.toLowerCase().startsWith('image/')) continue
            content.push({
                type: 'image_url',
                image_url: {
                    url: image.url
                }
            })
        }
        if (!content.length) return { text: output, images: [] }
        return { text, images: content }
    } catch {
        return { text: output, images: [] }
    }
}

function describeToolImages(images: ParsedToolImage[]): string {
    if (images.length === 1) {
        return images[0].name ? `Returned an image (${images[0].name}).` : 'Returned an image.'
    }
    return `Returned ${images.length} images.`
}

function parseToolImages(value: unknown, depth = 0): ParsedToolImage[] {
    if (depth > 2 || value == null) return []

    if (typeof value === 'string') {
        const dataUrl = parseDataImageUrl(value)
        if (dataUrl) return [dataUrl]

        const trimmed = value.trim()
        if ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']'))) {
            try {
                return parseToolImages(JSON.parse(trimmed), depth + 1)
            } catch {
                return []
            }
        }
        return []
    }

    if (Array.isArray(value)) {
        if (!value.length) return []
        const images = value.map((item) => parseToolImages(item, depth + 1))
        if (images.some((item) => item.length === 0)) return []
        return images.flat()
    }

    const fileImage = parseFileImage(value)
    return fileImage ? [fileImage] : []
}

function parseFileImage(value: unknown): ParsedToolImage | undefined {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return undefined

    const record = value as Record<string, unknown>
    if (record.type !== 'file') return undefined
    if (typeof record.mime !== 'string' || !record.mime.toLowerCase().startsWith('image/')) return undefined
    if (typeof record.data !== 'string') return undefined

    const name = typeof record.name === 'string' ? record.name : undefined
    const dataUrl = parseDataImageUrl(record.data)
    if (dataUrl) return { ...dataUrl, name }

    const compact = record.data.trim().replace(/\s/g, '')
    if (/^https?:\/\//i.test(compact)) {
        return { mime: record.mime.toLowerCase(), url: record.data.trim(), name }
    }
    if (compact.length >= 32 && /^[A-Za-z0-9+/=]+$/.test(compact)) {
        const mime = record.mime.toLowerCase()
        return { mime, url: `data:${mime};base64,${compact}`, name }
    }
    return undefined
}

function parseDataImageUrl(value: string): ParsedToolImage | undefined {
    const trimmed = value.trim()
    const header = trimmed.match(DATA_IMAGE_HEADER)
    if (!header) return undefined

    const payload = trimmed.slice(header[0].length).replace(/\s/g, '')
    if (!payload || !/^[A-Za-z0-9+/=]+$/.test(payload)) return undefined

    const mime = header[1].toLowerCase()
    return { mime, url: `data:${mime};base64,${payload}` }
}
