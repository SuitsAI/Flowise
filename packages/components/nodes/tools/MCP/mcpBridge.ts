import { ChildProcess, fork } from 'child_process'
import fs from 'fs'
import path from 'path'
import { McpElicitationResult, McpFormElicitationParams, mcpElicitationContext } from './elicitation'

type Pending = {
    resolve: (value: any) => void
    reject: (error: Error) => void
}

type RunnerInbound = {
    type?: string
    id?: number
    elicitId?: string
    callId?: number
    params?: McpFormElicitationParams
    result?: any
    error?: string
}

let child: ChildProcess | null = null
let nextId = 0
let exitHooked = false
const pending = new Map<number, Pending>()
const callContexts = new Map<number, NonNullable<ReturnType<typeof mcpElicitationContext.getStore>>>()
const callAbortControllers = new Map<number, Set<AbortController>>()

function runnerLaunch(): { runner: string; execArgv: string[] } {
    const jsPath = path.join(__dirname, 'mcpRunner.js')
    if (fs.existsSync(jsPath)) {
        return { runner: jsPath, execArgv: [] }
    }
    let register = 'ts-node/register/transpile-only'
    try {
        register = require.resolve('ts-node/register/transpile-only')
    } catch {
        // Fall back to the bare specifier so Node can resolve it from the repo.
    }
    return { runner: path.join(__dirname, 'mcpRunner.ts'), execArgv: ['-r', register] }
}

function finishCall(id: number) {
    const controllers = callAbortControllers.get(id)
    if (controllers) {
        for (const controller of controllers) controller.abort()
        callAbortControllers.delete(id)
    }
    callContexts.delete(id)
}

function failPending(error: Error) {
    for (const [id, waiter] of pending) {
        finishCall(id)
        waiter.reject(error)
    }
    pending.clear()
}

function settleCall(id: number, error: string | undefined, result: any) {
    const waiter = pending.get(id)
    if (!waiter) return
    pending.delete(id)
    finishCall(id)
    if (error) waiter.reject(new Error(error))
    else waiter.resolve(result)
}

function sendElicitResult(elicitId: string, result: McpElicitationResult) {
    if (!child?.connected) return
    child.send({ type: 'elicit-result', elicitId, action: result.action, content: result.content }, () => undefined)
}

function handleElicit(message: RunnerInbound) {
    const callId = message.callId
    const elicitId = message.elicitId
    if (callId == null || !elicitId) return
    const context = callContexts.get(callId)
    if (!context || !message.params) {
        sendElicitResult(elicitId, { action: 'cancel' })
        return
    }
    const controller = new AbortController()
    let controllers = callAbortControllers.get(callId)
    if (!controllers) {
        controllers = new Set()
        callAbortControllers.set(callId, controllers)
    }
    controllers.add(controller)
    void context
        .requestForm(message.params, controller.signal)
        .then((result) => {
            controllers?.delete(controller)
            sendElicitResult(elicitId, result)
        })
        .catch(() => {
            controllers?.delete(controller)
            sendElicitResult(elicitId, { action: 'cancel' })
        })
}

function ensureChild(): ChildProcess {
    if (child && child.connected) return child
    const { runner, execArgv } = runnerLaunch()
    child = fork(runner, [], {
        execArgv,
        // ignore keeps a chatty runner from filling this process's stderr pipe and stalling every request
        stdio: ['ignore', 'ignore', 'ignore', 'ipc'],
        env: { ...process.env, FLOWISE_MCP_RUNNER: '1' }
    })
    child.on('message', (message: RunnerInbound) => {
        if (message?.type === 'elicit') {
            handleElicit(message)
            return
        }
        if (message?.id == null) return
        settleCall(message.id, message.error, message.result)
    })
    child.on('exit', (code, signal) => {
        child = null
        failPending(new Error(`MCP runner exited (${signal || code || 'unknown'})`))
    })
    child.on('error', (error) => {
        child = null
        failPending(error instanceof Error ? error : new Error(String(error)))
    })
    // The IPC channel must not keep the server running after it has stopped.
    child.unref()
    child.channel?.unref()
    if (!exitHooked) {
        exitHooked = true
        process.once('exit', () => {
            if (child?.connected) child.kill()
        })
    }
    return child
}

export function callMcpRunner(request: Record<string, unknown>): Promise<any> {
    const proc = ensureChild()
    const id = ++nextId
    const store = request.type === 'call' ? mcpElicitationContext.getStore() : undefined
    if (store) callContexts.set(id, store)
    return new Promise((resolve, reject) => {
        pending.set(id, { resolve, reject })
        proc.send({ id, ...request, ...(store ? { elicitation: true } : {}) }, (error) => {
            if (!error) return
            pending.delete(id)
            finishCall(id)
            reject(error instanceof Error ? error : new Error(String(error)))
        })
    })
}
