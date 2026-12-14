import { AsyncLocalStorage } from 'async_hooks'
import { randomUUID } from 'crypto'

/** How long a chat will wait for the user to submit, decline, or cancel a form. */
export const MCP_ELICITATION_WAIT_MS = 5 * 60 * 1000
/** Extra time so the tool call outlives the form wait and the parent can answer the runner. */
export const MCP_ELICITATION_GRACE_MS = 15_000

export type McpElicitationAction = 'accept' | 'decline' | 'cancel'

export type McpElicitationValue = string | number | boolean | string[]

export type McpElicitationResult = {
    action: McpElicitationAction
    content?: Record<string, McpElicitationValue>
}

export type McpFormFieldSchema = {
    type?: string
    title?: string
    description?: string
    enum?: string[]
    enumNames?: string[]
    oneOf?: { const: string; title?: string }[]
    default?: unknown
    minLength?: number
    maxLength?: number
    minimum?: number
    maximum?: number
    minItems?: number
    maxItems?: number
    format?: string
    items?: {
        type?: string
        enum?: string[]
        anyOf?: { const: string; title?: string }[]
    }
}

export type McpFormElicitationParams = {
    message: string
    requestedSchema: {
        type?: 'object'
        properties?: Record<string, McpFormFieldSchema>
        required?: string[]
    }
}

export type McpElicitationHandler = {
    requestForm: (params: McpFormElicitationParams, signal: AbortSignal) => Promise<McpElicitationResult>
}

export const mcpElicitationContext = new AsyncLocalStorage<McpElicitationHandler>()

type ElicitationWaiter = (result: McpElicitationResult) => void

const elicitationWaiters = new Map<string, ElicitationWaiter>()

export function elicitationToolTimeout(configured: unknown): number {
    const timeout = Number(configured)
    const base = Number.isFinite(timeout) && timeout > 0 ? timeout : 60_000
    return Math.max(base, MCP_ELICITATION_WAIT_MS + MCP_ELICITATION_GRACE_MS)
}

/**
 * Ask the Flowise process that owns the chat to collect form input.
 * Runs inside the MCP runner. Resolves with cancel when nobody is waiting on the chat.
 */
export function requestElicitationFromParent(
    callId: number,
    params: McpFormElicitationParams,
    signal?: AbortSignal
): Promise<McpElicitationResult> {
    if (signal?.aborted || typeof process.send !== 'function') {
        return Promise.resolve({ action: 'cancel' })
    }

    const elicitId = randomUUID()
    return new Promise((resolve) => {
        let settled = false
        const finish = (result: McpElicitationResult) => {
            if (settled) return
            settled = true
            clearTimeout(timer)
            signal?.removeEventListener('abort', onAbort)
            elicitationWaiters.delete(elicitId)
            resolve(result.action === 'accept' ? result : { action: result.action })
        }
        const onAbort = () => finish({ action: 'cancel' })
        const timer = setTimeout(() => finish({ action: 'cancel' }), MCP_ELICITATION_WAIT_MS + MCP_ELICITATION_GRACE_MS)
        elicitationWaiters.set(elicitId, finish)
        signal?.addEventListener('abort', onAbort, { once: true })
        process.send?.({ type: 'elicit', elicitId, callId, params }, (error: Error | null) => {
            if (error) finish({ action: 'cancel' })
        })
    })
}

export function settleRunnerElicitation(elicitId: string, result: McpElicitationResult): void {
    const finish = elicitationWaiters.get(elicitId)
    if (!finish) return
    finish(result)
}

export function coerceElicitationContent(
    schema: McpFormElicitationParams['requestedSchema'] | undefined,
    content: unknown
): { ok: true; content: Record<string, McpElicitationValue> } | { ok: false; error: string } {
    if (content == null) content = {}
    if (typeof content !== 'object' || Array.isArray(content)) {
        return { ok: false, error: 'Form content must be an object' }
    }

    const properties = schema?.properties ?? {}
    const required = new Set(schema?.required ?? [])
    const source = content as Record<string, unknown>
    const result: Record<string, McpElicitationValue> = {}

    for (const [key, field] of Object.entries(properties)) {
        const label = field.title || key
        const raw = source[key]
        const missing = raw === undefined || raw === null || raw === '' || (Array.isArray(raw) && raw.length === 0)
        if (missing) {
            if (field.type === 'boolean') {
                result[key] = false
                continue
            }
            if (required.has(key)) return { ok: false, error: `${label} is required` }
            continue
        }

        const coerced = coerceField(field, raw, label)
        if (!coerced.ok) return coerced
        result[key] = coerced.value
    }

    return { ok: true, content: result }
}

function coerceField(
    field: McpFormFieldSchema,
    raw: unknown,
    label: string
): { ok: true; value: McpElicitationValue } | { ok: false; error: string } {
    if (field.type === 'boolean') {
        if (typeof raw !== 'boolean') return { ok: false, error: `${label} must be true or false` }
        return { ok: true, value: raw }
    }

    if (field.type === 'number' || field.type === 'integer') {
        const value = typeof raw === 'number' ? raw : Number(raw)
        if (!Number.isFinite(value)) return { ok: false, error: `${label} must be a number` }
        if (field.type === 'integer' && !Number.isInteger(value)) return { ok: false, error: `${label} must be a whole number` }
        if (field.minimum !== undefined && value < field.minimum) return { ok: false, error: `${label} must be at least ${field.minimum}` }
        if (field.maximum !== undefined && value > field.maximum) return { ok: false, error: `${label} must be at most ${field.maximum}` }
        return { ok: true, value: value }
    }

    if (field.type === 'array') {
        if (!Array.isArray(raw) || raw.some((item) => typeof item !== 'string')) {
            return { ok: false, error: `${label} must be a list of choices` }
        }
        const allowed = arrayChoices(field)
        if (allowed && raw.some((item) => !allowed.includes(item))) {
            return { ok: false, error: `${label} contains an invalid choice` }
        }
        if (field.minItems !== undefined && raw.length < field.minItems) {
            return { ok: false, error: `${label} needs at least ${field.minItems} choice${field.minItems === 1 ? '' : 's'}` }
        }
        if (field.maxItems !== undefined && raw.length > field.maxItems) {
            return { ok: false, error: `${label} allows at most ${field.maxItems} choice${field.maxItems === 1 ? '' : 's'}` }
        }
        if ((field.minItems ?? 0) > 0 && raw.length === 0) {
            return { ok: false, error: `${label} is required` }
        }
        return { ok: true, value: raw }
    }

    if (typeof raw !== 'string') return { ok: false, error: `${label} must be text` }
    const choices = stringChoices(field)
    if (choices && !choices.includes(raw)) return { ok: false, error: `${label} must be one of the listed choices` }
    if (field.minLength !== undefined && raw.length < field.minLength) {
        return { ok: false, error: `${label} must be at least ${field.minLength} characters` }
    }
    if (field.maxLength !== undefined && raw.length > field.maxLength) {
        return { ok: false, error: `${label} must be at most ${field.maxLength} characters` }
    }
    if (field.format === 'email' && !raw.includes('@')) return { ok: false, error: `${label} must be an email address` }
    if (field.format === 'uri' && !isAbsoluteUrl(raw)) return { ok: false, error: `${label} must be a URL` }
    if (field.format === 'date' && !/^\d{4}-\d{2}-\d{2}$/.test(raw)) {
        return { ok: false, error: `${label} must be a date` }
    }
    return { ok: true, value: raw }
}

function isAbsoluteUrl(value: string): boolean {
    try {
        const url = new URL(value)
        return url.protocol === 'http:' || url.protocol === 'https:'
    } catch {
        return false
    }
}

function stringChoices(field: McpFormFieldSchema): string[] | undefined {
    if (Array.isArray(field.enum)) return field.enum
    if (Array.isArray(field.oneOf)) return field.oneOf.map((option) => option.const)
    return undefined
}

function arrayChoices(field: McpFormFieldSchema): string[] | undefined {
    if (Array.isArray(field.items?.enum)) return field.items.enum
    if (Array.isArray(field.items?.anyOf)) return field.items.anyOf.map((option) => option.const)
    return undefined
}
