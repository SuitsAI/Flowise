import os from 'os'
import { MCPToolkit } from './core'
import { McpElicitationAction, McpElicitationValue, settleRunnerElicitation } from './elicitation'

// Separate process so a multi-minute MCP tool cannot block Flowise's event loop.
// Lower priority than the server: on a busy CPU the API keeps getting time.
try {
    os.setPriority(process.pid, 10)
} catch {
    // Not supported in this environment.
}

type RunnerMessage = {
    id?: number
    type: 'list' | 'call' | 'elicit-result'
    serverParams?: any
    transportType?: 'stdio' | 'sse'
    name?: string
    args?: Record<string, unknown>
    elicitation?: boolean
    elicitId?: string
    action?: McpElicitationAction
    content?: Record<string, McpElicitationValue>
}

const toolkits = new Map<string, MCPToolkit>()
const inflight = new Map<string, Promise<MCPToolkit>>()

function cacheKey(serverParams: any, transportType: string): string {
    return JSON.stringify({ transportType, serverParams })
}

async function getToolkit(serverParams: any, transportType: 'stdio' | 'sse'): Promise<MCPToolkit> {
    const key = cacheKey(serverParams, transportType)
    const cached = toolkits.get(key)
    if (cached) return cached
    const pending = inflight.get(key)
    if (pending) return pending
    const loading = (async () => {
        const toolkit = new MCPToolkit(serverParams, transportType)
        await toolkit.initialize()
        toolkits.set(key, toolkit)
        return toolkit
    })()
    inflight.set(key, loading)
    try {
        return await loading
    } finally {
        inflight.delete(key)
    }
}

process.on('message', (message: RunnerMessage) => {
    if (message?.type === 'elicit-result' && message.elicitId && message.action) {
        settleRunnerElicitation(message.elicitId, { action: message.action, content: message.content })
        return
    }
    if (message?.id == null || (message.type !== 'list' && message.type !== 'call') || message.serverParams == null) return
    const callId = message.id
    void (async () => {
        try {
            const toolkit = await getToolkit(message.serverParams, message.transportType || 'stdio')
            if (message.type === 'list') {
                process.send?.({ id: callId, result: JSON.parse(JSON.stringify(toolkit._tools)) })
                return
            }
            const result = await toolkit.callTool(message.name || '', message.args || {}, {
                callId,
                elicitation: message.elicitation
            })
            process.send?.({ id: callId, result })
        } catch (error) {
            process.send?.({
                id: callId,
                error: error instanceof Error ? error.message : String(error)
            })
        }
    })()
})

process.on('disconnect', () => {
    process.exit(0)
})
