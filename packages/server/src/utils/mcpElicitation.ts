import { randomUUID } from 'crypto'
import { NextFunction, Request, Response } from 'express'
import { StatusCodes } from 'http-status-codes'
import { createClient } from 'redis'
import {
    IServerSideEventStreamer,
    MCP_ELICITATION_WAIT_MS,
    McpElicitationResult,
    McpFormElicitationParams,
    coerceElicitationContent,
    mcpElicitationContext
} from 'flowise-components'
import { createRedisClient, isRedisConfigured } from '../AbortRedisBus'
import { InternalFlowiseError } from '../errors/internalFlowiseError'
import logger from './logger'

const ELICITATION_CHANNEL = 'flowise:mcp-elicitation'
const ELICITATION_RELAY_TIMEOUT_MS = 5_000

type SubmitResult = { ok: true } | { ok: false; status: number; error: string }
type BusMessage =
    | { kind: 'submit'; replyId: string; elicitId: string; chatId: string; action: unknown; content: unknown }
    | ({ kind: 'result'; replyId: string } & SubmitResult)

let busReady = false
let busConnecting: Promise<boolean> | null = null
let busPublisher: ReturnType<typeof createClient> | null = null
let busSubscriber: ReturnType<typeof createClient> | null = null
const busReplies = new Map<string, (result: SubmitResult) => void>()

type PendingForm = {
    chatId: string
    schema: McpFormElicitationParams['requestedSchema']
    finish: (result: McpElicitationResult) => void
}

const pendingForms = new Map<string, PendingForm>()

export function runWithMcpFormElicitation<T>(
    chatId: string,
    sseStreamer: IServerSideEventStreamer | undefined,
    enabled: boolean,
    chatSignal: AbortSignal | undefined,
    fn: () => Promise<T>
): Promise<T> {
    if (!enabled || !sseStreamer) return fn()
    return mcpElicitationContext.run(
        {
            requestForm: (params, signal) => requestMcpFormElicitation(chatId, sseStreamer, params, linkAbortSignals(signal, chatSignal))
        },
        fn
    )
}

function linkAbortSignals(callSignal: AbortSignal, chatSignal?: AbortSignal): AbortSignal {
    if (!chatSignal) return callSignal
    if (callSignal.aborted || chatSignal.aborted) {
        const aborted = new AbortController()
        aborted.abort()
        return aborted.signal
    }
    const linked = new AbortController()
    const onAbort = () => linked.abort()
    callSignal.addEventListener('abort', onAbort, { once: true })
    chatSignal.addEventListener('abort', onAbort, { once: true })
    return linked.signal
}

async function requestMcpFormElicitation(
    chatId: string,
    sseStreamer: IServerSideEventStreamer,
    params: McpFormElicitationParams,
    signal: AbortSignal
): Promise<McpElicitationResult> {
    if (signal.aborted) return { action: 'cancel' }
    await ensureElicitationBus()
    if (signal.aborted) return { action: 'cancel' }

    const elicitId = randomUUID()
    logger.info(`[mcp] Form elicitation waiting chatId=${chatId} elicitId=${elicitId}`)

    return new Promise((resolve) => {
        let settled = false
        const finish = (result: McpElicitationResult, dismiss: boolean) => {
            if (settled) return
            settled = true
            clearTimeout(timer)
            signal.removeEventListener('abort', onAbort)
            pendingForms.delete(elicitId)
            if (dismiss) {
                sseStreamer.streamCustomEvent(chatId, 'mcpElicitation', { elicitId, dismissed: true })
            }
            resolve(result.action === 'accept' ? result : { action: result.action })
        }
        const onAbort = () => finish({ action: 'cancel' }, true)
        const timer = setTimeout(() => finish({ action: 'cancel' }, true), MCP_ELICITATION_WAIT_MS)

        pendingForms.set(elicitId, {
            chatId,
            schema: params.requestedSchema,
            finish: (result) => finish(result, false)
        })
        signal.addEventListener('abort', onAbort, { once: true })
        sseStreamer.streamCustomEvent(chatId, 'mcpElicitation', {
            elicitId,
            message: params.message,
            requestedSchema: params.requestedSchema
        })
    })
}

function applyLocalSubmission(elicitId: string, chatId: string, action: unknown, content: unknown): { found: false } | ({ found: true } & SubmitResult) {
    const pending = pendingForms.get(elicitId)
    if (!pending) return { found: false }
    if (pending.chatId !== chatId) {
        return { found: true, ok: false, status: StatusCodes.NOT_FOUND, error: 'This form is no longer waiting for input' }
    }
    if (action !== 'accept' && action !== 'decline' && action !== 'cancel') {
        return { found: true, ok: false, status: StatusCodes.BAD_REQUEST, error: 'Action must be accept, decline, or cancel' }
    }
    if (action !== 'accept') {
        pending.finish({ action })
        return { found: true, ok: true }
    }
    const coerced = coerceElicitationContent(pending.schema, content)
    if (!coerced.ok) return { found: true, ok: false, status: StatusCodes.BAD_REQUEST, error: coerced.error }
    pending.finish({ action: 'accept', content: coerced.content })
    return { found: true, ok: true }
}

function ensureElicitationBus(): Promise<boolean> {
    if (busReady) return Promise.resolve(true)
    if (!isRedisConfigured()) return Promise.resolve(false)
    if (!busConnecting) busConnecting = connectElicitationBus()
    return busConnecting
}

async function connectElicitationBus(): Promise<boolean> {
    try {
        busPublisher = createRedisClient()
        busSubscriber = createRedisClient()
        busPublisher.on('error', (error) => logger.error('[mcp] elicitation publisher error:', error))
        busSubscriber.on('error', (error) => logger.error('[mcp] elicitation subscriber error:', error))
        await busPublisher.connect()
        await busSubscriber.connect()
        await busSubscriber.subscribe(ELICITATION_CHANNEL, (message) => {
            void handleElicitationBusMessage(message)
        })
        busReady = true
        logger.info(`[mcp] Form elicitation bus subscribed to ${ELICITATION_CHANNEL}`)
        return true
    } catch (error) {
        busReady = false
        busConnecting = null
        logger.error('[mcp] Form elicitation bus failed to connect:', error)
        return false
    }
}

async function handleElicitationBusMessage(message: string) {
    let parsed: BusMessage
    try {
        parsed = JSON.parse(message) as BusMessage
    } catch {
        return
    }
    if (parsed.kind === 'result') {
        const waiter = busReplies.get(parsed.replyId)
        if (!waiter) return
        busReplies.delete(parsed.replyId)
        waiter(
            parsed.ok
                ? { ok: true }
                : {
                      ok: false,
                      status: parsed.status || StatusCodes.BAD_REQUEST,
                      error: parsed.error || 'Could not submit the form'
                  }
        )
        return
    }
    if (parsed.kind !== 'submit') return
    const applied = applyLocalSubmission(parsed.elicitId, parsed.chatId, parsed.action, parsed.content)
    if (!applied.found || !busPublisher) return
    const result: BusMessage = applied.ok
        ? { kind: 'result', replyId: parsed.replyId, ok: true }
        : { kind: 'result', replyId: parsed.replyId, ok: false, status: applied.status, error: applied.error }
    try {
        await busPublisher.publish(ELICITATION_CHANNEL, JSON.stringify(result))
    } catch (error) {
        logger.error('[mcp] Failed to publish elicitation result:', error)
    }
}

async function relaySubmission(elicitId: string, chatId: string, action: unknown, content: unknown): Promise<SubmitResult> {
    if (!busPublisher) {
        return { ok: false, status: StatusCodes.NOT_FOUND, error: 'This form is no longer waiting for input' }
    }
    const replyId = randomUUID()
    const reply = new Promise<SubmitResult>((resolve) => {
        const timer = setTimeout(() => {
            busReplies.delete(replyId)
            resolve({ ok: false, status: StatusCodes.NOT_FOUND, error: 'This form is no longer waiting for input' })
        }, ELICITATION_RELAY_TIMEOUT_MS)
        busReplies.set(replyId, (result) => {
            clearTimeout(timer)
            resolve(result)
        })
    })
    const request: BusMessage = { kind: 'submit', replyId, elicitId, chatId, action, content }
    await busPublisher.publish(ELICITATION_CHANNEL, JSON.stringify(request))
    return reply
}

export async function submitMcpFormElicitation(
    elicitId: string,
    chatId: string,
    action: unknown,
    content: unknown
): Promise<SubmitResult> {
    const local = applyLocalSubmission(elicitId, chatId, action, content)
    if (local.found) return local.ok ? { ok: true } : { ok: false, status: local.status, error: local.error }
    if (!(await ensureElicitationBus())) {
        return { ok: false, status: StatusCodes.NOT_FOUND, error: 'This form is no longer waiting for input' }
    }
    return relaySubmission(elicitId, chatId, action, content)
}

export async function submitMcpElicitationHttp(req: Request, res: Response, next: NextFunction) {
    try {
        const elicitId = req.body?.elicitId
        const chatId = req.body?.chatId
        if (typeof elicitId !== 'string' || typeof chatId !== 'string' || !elicitId || !chatId) {
            throw new InternalFlowiseError(StatusCodes.BAD_REQUEST, 'elicitId and chatId are required')
        }
        const result = await submitMcpFormElicitation(elicitId, chatId, req.body?.action, req.body?.content)
        if (!result.ok) {
            throw new InternalFlowiseError(result.status, result.error)
        }
        return res.json({ ok: true })
    } catch (error) {
        next(error)
    }
}
