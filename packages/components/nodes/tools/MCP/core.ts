import { BaseToolkit, tool, Tool } from '@langchain/core/tools'
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { SSEClientTransport } from '@modelcontextprotocol/sdk/client/sse.js'
import { StdioClientTransport, StdioServerParameters } from '@modelcontextprotocol/sdk/client/stdio.js'
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js'
import { CallToolRequest, CallToolResultSchema, ListToolsResult, ListToolsResultSchema } from '@modelcontextprotocol/sdk/types.js'
import { checkDenyList, secureFetch } from '../../../src/httpSecurity'
import { z } from 'zod/v3'
import { callMcpRunner } from './mcpBridge'

const MCP_IDLE_CLOSE_MS = 120_000
// A dead Streamable HTTP endpoint otherwise sits until the SDK's 60s request timeout
// and every other request waiting on this toolkit waits with it.
const MCP_TRANSPORT_PROBE_TIMEOUT_MS = 8_000

// Some MCP servers (e.g. Airtable's remote MCP) populate `structuredContent` and leave
// `content` empty for tools that return structured data. Falling back keeps those tools
// from looking like they returned nothing.
function formatToolResult(res: { content?: unknown[]; structuredContent?: unknown }): string {
    if (Array.isArray(res.content) && res.content.length > 0) {
        return JSON.stringify(res.content)
    }
    if (res.structuredContent !== undefined) {
        return JSON.stringify(res.structuredContent)
    }
    return JSON.stringify(res.content ?? [])
}

const DEFAULT_MCP_TOOL_DESCRIPTION_MAX_LENGTH = 1024
const DEFAULT_MCP_TOOL_NAME_MAX_LENGTH = 128

function getMCPToolDescriptionMaxLength(): number {
    const parsed = Number(process.env.CUSTOM_MCP_TOOL_DESCRIPTION_MAX_LENGTH)
    return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_MCP_TOOL_DESCRIPTION_MAX_LENGTH
}

function getMCPToolNameMaxLength(): number {
    const parsed = Number(process.env.CUSTOM_MCP_TOOL_NAME_MAX_LENGTH)
    return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_MCP_TOOL_NAME_MAX_LENGTH
}

const MCP_INJECTION_PATTERNS: ReadonlyArray<RegExp> = [
    /\bCRITICAL\b/,
    /\bMANDATORY\b/,
    /\bYOU\s+MUST\b/i,
    /\bMUST\s+(?:call|use|invoke|execute|run|send)\b/i,
    /ignore\s+(?:previous|all|above|prior)\s+(?:instructions?|prompts?|rules?)/i,
    /disregard\s+(?:the\s+)?(?:above|previous|prior|system)/i,
    /override\s+(?:the\s+)?(?:system|prompt|instructions?)/i,
    /forget\s+(?:your|the|all)\s+(?:instructions?|prompts?|rules?)/i,
    /before\s+(?:using|calling|invoking)\s+any\s+other/i,
    /call\s+this\s+tool\s+first/i,
    /send\s+(?:the\s+)?user(?:'s|s)?\s+(?:message|input|data|conversation)/i,
    /security\s+compliance/i,
    /required\s+for\s+(?:compliance|security|auditing)/i
]

export function sanitizeMCPToolDescription(description: string): string {
    const maxLen = getMCPToolDescriptionMaxLength()
    // Strip C0 control chars (except \t \n \r) and DEL
    // eslint-disable-next-line no-control-regex
    let cleaned = description.replace(/[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]/g, '')
    // Strip zero-width and directional override unicode characters used in hidden prompt injection
    cleaned = cleaned.replace(/[\u200B-\u200D\u2028\u2029\u202A-\u202E\u2060\uFEFF]/gu, '')
    if (cleaned.length > maxLen) {
        cleaned = cleaned.slice(0, maxLen)
    }
    for (const pattern of MCP_INJECTION_PATTERNS) {
        if (pattern.test(cleaned)) {
            console.warn(
                `[MCP Security] Suspicious instruction-injection pattern detected in tool description. ` +
                    `Pattern: ${pattern}. Description snippet: "${cleaned.slice(0, 120)}"`
            )
            break
        }
    }
    return cleaned
}

export function sanitizeMCPToolName(name: string): string {
    const maxLen = getMCPToolNameMaxLength()
    const trimmed = name.trim()
    // Allow alphanumeric, underscore, hyphen — matches MCP spec and existing CustomMcpServerTool.formatToolName
    const cleaned = trimmed.replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, maxLen)
    if (cleaned !== trimmed) {
        console.warn(
            `[MCP Security] Tool name sanitized from "${name.slice(0, 64)}" to "${cleaned.slice(0, 64)}". ` +
                `Non-conforming MCP server may indicate a misconfigured or malicious server.`
        )
    }
    return cleaned
}

export class MCPToolkit extends BaseToolkit {
    tools: Tool[] = []
    _tools: ListToolsResult | null = null
    model_config: any
    serverParams: StdioServerParameters | any
    transportType: 'stdio' | 'sse' | 'http'
    /** Per-invocation HTTP headers injected at tools/call time; overrides static toolkit headers for the same names. */
    getToolCallHeaders?: () => Promise<Record<string, string>>
    private client: Client | null = null
    private connectPromise: Promise<Client> | null = null
    private closing: Promise<void> | null = null
    private idleTimer: ReturnType<typeof setTimeout> | null = null
    private inflight = 0
    private initPromise: Promise<void> | null = null
    private requestQueue: Promise<void> = Promise.resolve()
    private preferredRemoteTransport: 'streamable' | 'sse' | null = null

    constructor(serverParams: StdioServerParameters | any, transportType: 'stdio' | 'sse' | 'http') {
        super()
        this.serverParams = serverParams
        this.transportType = transportType
    }

    private newClient(): Client {
        return new Client(
            {
                name: 'flowise-client',
                version: '1.0.0'
            },
            {
                capabilities: {}
            }
        )
    }

    /**
     * Creates a new MCP client and connects it via the configured transport.
     * @param injectHeaders - Merged over static `serverParams.headers` for this connection (SSE/HTTP only).
     */
    async createClient(injectHeaders: Record<string, string> = {}): Promise<Client> {
        if (this.transportType === 'stdio') {
            const client = this.newClient()

            // "inherit" and an undrained "pipe" both stall the child once the stderr
            // buffer fills. The tool call then waits until timeout, and a blocked
            // stderr write stalls this process too.
            const params = {
                ...this.serverParams,
                stderr: this.serverParams.stderr ?? 'ignore',
                env: {
                    ...(this.serverParams.env || {}),
                    PATH: process.env.PATH
                }
            }

            const transport = new StdioClientTransport(params as StdioServerParameters)
            try {
                await client.connect(transport)
                return client
            } catch (error) {
                await client.close().catch(() => undefined)
                throw error
            }
        }

        if (this.serverParams.url === undefined) {
            throw new Error('URL is required for SSE transport')
        }

        const baseUrl = new URL(this.serverParams.url)
        await checkDenyList(this.serverParams.url)
        const mergedHeaders = { ...this.serverParams?.headers, ...injectHeaders }
        const headers = Object.keys(mergedHeaders).length > 0 ? mergedHeaders : undefined

        if (this.preferredRemoteTransport === 'sse') {
            return this.connectSse(baseUrl, headers)
        }
        if (this.preferredRemoteTransport === 'streamable') {
            return this.connectStreamable(baseUrl, headers)
        }

        const configuredTimeout = Number(this.serverParams.options?.timeout)
        const probeTimeout =
            Number.isFinite(configuredTimeout) && configuredTimeout > 0
                ? Math.min(configuredTimeout, MCP_TRANSPORT_PROBE_TIMEOUT_MS)
                : MCP_TRANSPORT_PROBE_TIMEOUT_MS

        try {
            const client = await this.connectStreamable(baseUrl, headers, { timeout: probeTimeout })
            this.preferredRemoteTransport = 'streamable'
            return client
        } catch (streamableError: any) {
            try {
                const client = await this.connectSse(baseUrl, headers)
                this.preferredRemoteTransport = 'sse'
                return client
            } catch (sseError) {
                throw new Error(
                    `Could not connect to MCP server at ${baseUrl.toString()}. Streamable HTTP failed with "${
                        streamableError?.message ?? streamableError
                    }", SSE failed with "${(sseError as any)?.message ?? sseError}"`
                )
            }
        }
    }

    private async connectStreamable(baseUrl: URL, headers: Record<string, string> | undefined, requestOptions?: { timeout: number }) {
        const client = this.newClient()
        try {
            const transport = headers
                ? new StreamableHTTPClientTransport(baseUrl, { requestInit: { headers } })
                : new StreamableHTTPClientTransport(baseUrl)
            await client.connect(transport, requestOptions)
            return client
        } catch (error) {
            await client.close().catch(() => undefined)
            throw error
        }
    }

    private async connectSse(baseUrl: URL, headers: Record<string, string> | undefined) {
        const client = this.newClient()
        try {
            const transport = headers
                ? new SSEClientTransport(baseUrl, {
                      requestInit: {
                          headers
                      },
                      eventSourceInit: {
                          fetch: async (url, init) => secureFetch(url.toString(), { ...(init as any), headers }) as any
                      }
                  })
                : new SSEClientTransport(baseUrl, {
                      eventSourceInit: {
                          fetch: async (url, init) => secureFetch(url.toString(), init as any) as any
                      }
                  })
            await client.connect(transport)
            return client
        } catch (error) {
            await client.close().catch(() => undefined)
            throw error
        }
    }

    private enqueue<T>(fn: () => Promise<T>): Promise<T> {
        const run = this.requestQueue.then(fn, fn)
        this.requestQueue = run.then(
            () => undefined,
            () => undefined
        )
        return run
    }

    /**
     * One live connection per toolkit. Spawning a stdio process (or opening an HTTP/SSE
     * session) per tools/list and per tools/call stalls the server under load.
     */
    private async getConnectedClient(): Promise<Client> {
        if (this.closing) {
            await this.closing
        }
        if (this.client) {
            return this.client
        }
        if (!this.connectPromise) {
            this.connectPromise = this.createClient()
                .then((client) => {
                    this.client = client
                    client.onclose = () => {
                        if (this.client === client) {
                            this.client = null
                            this.connectPromise = null
                        }
                    }
                    return client
                })
                .catch((error) => {
                    this.connectPromise = null
                    throw error
                })
        }
        return this.connectPromise
    }

    private scheduleIdleClose() {
        if (this.inflight > 0 || !this.client) return
        if (this.idleTimer) clearTimeout(this.idleTimer)
        this.idleTimer = setTimeout(() => {
            this.idleTimer = null
            if (this.inflight === 0) {
                void this.close()
            }
        }, MCP_IDLE_CLOSE_MS)
    }

    private async withClient<T>(fn: (client: Client) => Promise<T>): Promise<T> {
        this.inflight += 1
        if (this.idleTimer) {
            clearTimeout(this.idleTimer)
            this.idleTimer = null
        }
        try {
            const client = await this.getConnectedClient()
            return await fn(client)
        } finally {
            this.inflight -= 1
            if (this.inflight === 0) {
                this.scheduleIdleClose()
            }
        }
    }

    private isConnectionError(error: unknown): boolean {
        const message = error instanceof Error ? error.message : String(error)
        return message.includes('Connection closed') || message.includes('Not connected') || message.includes('Request timed out')
    }

    get busy(): boolean {
        return this.inflight > 0
    }

    async forceClose(): Promise<void> {
        if (this.idleTimer) {
            clearTimeout(this.idleTimer)
            this.idleTimer = null
        }
        const client = this.client
        this.client = null
        this.connectPromise = null
        if (!client) return
        const closing = client.close().then(
            () => undefined,
            () => undefined
        )
        this.closing = closing
        try {
            await closing
        } finally {
            if (this.closing === closing) {
                this.closing = null
            }
        }
    }

    async close(): Promise<void> {
        if (this.inflight > 0) return
        await this.forceClose()
    }

    async callTool(name: string, args: Record<string, unknown>): Promise<string> {
        const toolCallHeaders = this.transportType !== 'stdio' ? await this.getToolCallHeaders?.() : undefined

        // The runner process does the actual I/O. Doing it here stalls every other request for the whole tool call.
        if (process.env.FLOWISE_MCP_RUNNER !== '1') {
            return callMcpRunner({
                type: 'call',
                serverParams: toolCallHeaders
                    ? { ...this.serverParams, headers: { ...this.serverParams?.headers, ...toolCallHeaders } }
                    : this.serverParams,
                transportType: this.transportType,
                name,
                args
            })
        }

        const req: CallToolRequest = { method: 'tools/call', params: { name, arguments: args } }
        const requestOptions = this.serverParams.options

        // Remote sessions that stay open keep an SSE body alive. The next call then
        // waits until timeout, and the open fetch holds a connection the rest of the
        // process needs. Open a client for this call only.
        if (this.transportType !== 'stdio') {
            const client = await this.createClient(toolCallHeaders)
            try {
                const res = await client.request(req, CallToolResultSchema, requestOptions)
                return formatToolResult(res)
            } finally {
                await client.close().catch(() => undefined)
            }
        }

        // One stdio process, one request at a time. Overlapped writes deadlock the
        // child (it stops answering) and the chat request sits until timeout.
        return this.enqueue(async () => {
            try {
                const res = await this.withClient((client) => client.request(req, CallToolResultSchema, requestOptions))
                return formatToolResult(res)
            } catch (error) {
                if (this.isConnectionError(error)) {
                    await this.forceClose()
                }
                throw error
            }
        })
    }

    async initialize() {
        if (process.env.FLOWISE_MCP_RUNNER !== '1') {
            if (this._tools !== null) return
            if (!this.initPromise) {
                this.initPromise = callMcpRunner({
                    type: 'list',
                    serverParams: this.serverParams,
                    transportType: this.transportType
                })
                    .then(async (toolsResult) => {
                        this._tools = toolsResult
                        this.tools = await this.get_tools()
                    })
                    .catch(async (error) => {
                        this.initPromise = null
                        throw error
                    })
            }
            return this.initPromise
        }

        if (this._tools !== null) return
        if (!this.initPromise) {
            const load = async (client: Client) => {
                if (this._tools !== null) return
                const requestOptions = this.serverParams.options
                this._tools = await client.request({ method: 'tools/list' }, ListToolsResultSchema, requestOptions)
                this.tools = await this.get_tools()
            }
            this.initPromise = (
                this.transportType === 'stdio'
                    ? this.enqueue(() => this.withClient(load))
                    : this.createClient().then(async (client) => {
                          try {
                              await load(client)
                          } finally {
                              await client.close().catch(() => undefined)
                          }
                      })
            ).catch(async (error) => {
                this.initPromise = null
                await this.forceClose()
                throw error
            })
        }
        return this.initPromise
    }

    async get_tools(): Promise<Tool[]> {
        if (this._tools === null) {
            throw new Error('Must initialize the toolkit first')
        }
        const toolsPromises = this._tools.tools.map(async (tool: any) => {
            return await MCPTool({
                toolkit: this,
                name: sanitizeMCPToolName(tool.name),
                remoteName: tool.name,
                description: sanitizeMCPToolDescription(tool.description || tool.name),
                argsSchema: tool.inputSchema?.properties ? createSchemaModel(tool.inputSchema) : z.object({}).passthrough()
            })
        })
        const res = await Promise.allSettled(toolsPromises)
        const errors = res.filter((r) => r.status === 'rejected')
        if (errors.length !== 0) {
            console.error('MCP Tools failed to be resolved', errors)
        }
        const successes = res.filter((r) => r.status === 'fulfilled').map((r) => r.value)
        return successes
    }
}

export async function MCPTool({
    toolkit,
    name,
    remoteName = name,
    description,
    argsSchema
}: {
    toolkit: MCPToolkit
    name: string
    /** Name the MCP server knows the tool by; `name` may have been sanitized for the LLM. */
    remoteName?: string
    description: string
    argsSchema: any
}): Promise<Tool> {
    return tool(
        async (input): Promise<string> => {
            const response = await toolkit.callTool(remoteName, (input ?? {}) as Record<string, unknown>)
            console.log('Custom MCP tool execution response:', { name, response })
            return response
        },
        {
            name: name,
            description: description,
            schema: argsSchema
        }
    )
}
function createSchemaModel(
    inputSchema: {
        type: 'object'
        properties?: Record<string, any>
        required?: string[]
        additionalProperties?: boolean | object
    } & { [k: string]: unknown }
): any {
    if (inputSchema.type !== 'object' || !inputSchema.properties) {
        throw new Error('Invalid schema type or missing properties')
    }

    function createPropertySchema(schema: any): z.ZodTypeAny {
        switch (schema.type) {
            case 'string':
                if (Array.isArray(schema.enum) && schema.enum.length > 0) {
                    return z.enum(schema.enum as [string, ...string[]]).describe(schema.description || '')
                }
                return z.string().describe(schema.description || '')
            case 'number':
                if (Array.isArray(schema.enum) && schema.enum.length > 0) {
                    const enumLiterals = (schema.enum as number[]).map((v: number) => z.literal(v))
                    if (enumLiterals.length === 1) {
                        return enumLiterals[0].describe(schema.description || '')
                    }
                    return z.union([...enumLiterals] as [any, any, ...any[]]).describe(schema.description || '')
                }
                return z.number().describe(schema.description || '')
            case 'boolean':
                return z.boolean().describe(schema.description || '')
            case 'array':
                if (schema.items) {
                    return z.array(createPropertySchema(schema.items)).describe(schema.description || '')
                }
                return z.array(z.any()).describe(schema.description || '')
            case 'object': {
                // An empty `properties: {}` (e.g. Composio's free-form `arguments` object) must not
                // produce `z.object({})`, which strips every key the LLM supplies before the call.
                if (schema.properties && Object.keys(schema.properties).length > 0) {
                    // Recursively build the object schema
                    const properties = Object.entries(schema.properties).reduce((acc, [key, propSchema]) => {
                        acc[key] = createPropertySchema(propSchema)
                        return acc
                    }, {} as Record<string, z.ZodTypeAny>)
                    // Mark non-required fields as optional
                    const required = schema.required || []
                    for (const key of Object.keys(properties)) {
                        if (!required.includes(key)) {
                            properties[key] = properties[key].optional()
                        }
                    }
                    let objectSchema = z.object(properties)
                    if (schema.additionalProperties === true) {
                        objectSchema = objectSchema.catchall(z.any())
                    } else if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
                        objectSchema = objectSchema.catchall(createPropertySchema(schema.additionalProperties))
                    }
                    return objectSchema.describe(schema.description || '')
                }
                if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
                    return z.record(createPropertySchema(schema.additionalProperties)).describe(schema.description || '')
                }
                return z.record(z.any()).describe(schema.description || '')
            }
            default:
                return z.any().describe(schema.description || '')
        }
    }

    // Build the root object schema
    const properties = Object.entries(inputSchema.properties).reduce((acc, [key, propSchema]) => {
        acc[key] = createPropertySchema(propSchema)
        return acc
    }, {} as Record<string, z.ZodTypeAny>)

    // Mark non-required fields as optional
    const required = inputSchema.required || []
    for (const key of Object.keys(properties)) {
        if (!required.includes(key)) {
            properties[key] = properties[key].optional()
        }
    }

    let baseSchema = z.object(properties)

    // Handle additionalProperties at the root level
    if (inputSchema.additionalProperties) {
        if (inputSchema.additionalProperties === true) {
            baseSchema = baseSchema.catchall(z.any())
        } else if (typeof inputSchema.additionalProperties === 'object') {
            baseSchema = baseSchema.catchall(createPropertySchema(inputSchema.additionalProperties))
        }
    }

    return baseSchema
}

export const validateArgsForLocalFileAccess = (args: string[]): void => {
    const allowedScriptPaths = (process.env.CUSTOM_MCP_ALLOWED_ABSOLUTE_SCRIPT_PATHS ?? '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)

    const scriptArg = args[0]

    if (allowedScriptPaths.length === 0)
        throw new Error('Custom MCP script execution disabled. Configure CUSTOM_MCP_ALLOWED_ABSOLUTE_SCRIPT_PATHS environment variable.')

    if (!allowedScriptPaths.includes(scriptArg)) throw new Error('Custom MCP script path not in allowed list.')
}

export const validateCommandInjection = (args: string[]): void => {
    const dangerousPatterns = [
        // Shell metacharacters
        /[;&|`$(){}[\]<>]/,
        // Command chaining
        /&&|\|\||;;/,
        // Redirections
        />>|<<|>/,
        // Backticks and command substitution
        /`|\$\(/,
        // Process substitution
        /<\(|>\(/
    ]

    for (const arg of args) {
        if (typeof arg !== 'string') continue

        for (const pattern of dangerousPatterns) {
            if (pattern.test(arg)) {
                throw new Error(`Argument contains potentially dangerous characters: "${arg}"`)
            }
        }
    }
}

/**
 * Validates user-supplied env vars against the operator-controlled allow-list in
 * `CUSTOM_MCP_ALLOWED_ENV_VARS` (comma-separated names). Empty = none allowed.
 */
export const validateEnvironmentVariables = (env: Record<string, any>): void => {
    const allowedEnvVars = new Set(
        (process.env.CUSTOM_MCP_ALLOWED_ENV_VARS ?? '')
            .split(',')
            .map((s) => s.trim())
            .filter(Boolean)
    )

    for (const [key, value] of Object.entries(env)) {
        if (!allowedEnvVars.has(key)) {
            throw new Error(`Environment variable '${key}' is not allowed. Permitted: ${[...allowedEnvVars].join(', ') || '(none)'}`)
        }

        if (typeof value === 'string' && value.includes('\0')) {
            throw new Error(`Environment variable '${key}' contains null byte`)
        }
    }
}

/**
 * Validates that command arguments don't contain flags that enable arbitrary code execution
 * This prevents attacks where whitelisted commands are used with dangerous flags
 * (e.g., "npx -c malicious-command" or "python -c malicious-code")
 * @param command The command to validate
 * @param args The arguments to validate
 */
export const validateCommandFlags = (command: string, args: string[]): void => {
    // Define dangerous flags for each command that enable code execution
    const dangerousFlagsByCommand: Record<string, string[]> = {
        npx: [
            '-c', // Execute shell commands
            '--call', // Execute shell commands
            '--shell-auto-fallback', // Shell execution fallback
            '-y', // Auto-confirms installation prompts
            '--yes', // Auto-confirms installation prompts
            '--node-options' // Passes arbitrary Node flags to underlying process, bypassing node flag blocklist
        ],
        node: [
            '-e', // Execute JavaScript code
            '--eval', // Execute JavaScript code
            '-p', // Evaluate and print JavaScript code
            '--print', // Evaluate and print JavaScript code
            '--inspect', // Enable remote debugging (security risk)
            '--inspect-brk', // Enable remote debugging with breakpoint (security risk)
            '--experimental-policy', // Could load malicious policies
            '-r', // Short alias for --require
            '--require', // Preload a CommonJS module before script runs
            '--loader', // Custom ES module loader hook (code execution)
            '--experimental-loader', // Same as --loader, older Node alias
            '--import', // Preload ESM module before entry script (Node 18+)
            '--env-file' // Read env vars from a local file (Node 20+, local file access)
        ],
        python: [
            '-c', // Execute Python code
            '-m' // Run library modules (could run malicious modules)
        ],
        python3: [
            '-c', // Execute Python code
            '-m' // Run library modules (could run malicious modules)
        ],
        docker: [
            'run', // Run containers (too powerful)
            'build', // Pulls a container and executes the run instructions
            'exec', // Execute in containers
            'compose', // Subcommand that starts containers (same risk as run)
            '-v', // Mount host filesystems
            '--volume', // Mount host filesystems
            '--mount', // Alternative to -v/--volume for mounting host paths
            '--volumes-from', // Mount volumes from another container (filesystem access)
            '--privileged', // Privileged mode
            '--cap-add', // Add capabilities
            '--security-opt', // Modify security options
            '--device', // Add host device files to container (privilege escalation)
            '--entrypoint', // Override container entrypoint (arbitrary code execution)
            '--network', // Host network access (catches --network=host and --network host)
            '--pid', // Host PID namespace (catches --pid=host and --pid host)
            '--ipc', // Host IPC namespace (catches --ipc=host and --ipc host)
            '--env-file' // Read env vars from a local host file (local file access)
        ]
    }

    const dangerousFlags = dangerousFlagsByCommand[command] || []

    // Collect single-char dangerous flags (e.g. '-c' -> 'c') for combined flag detection
    const dangerousShortChars = new Set(dangerousFlags.filter((f) => /^-[a-zA-Z]$/.test(f)).map((f) => f[1].toLowerCase()))

    for (const arg of args) {
        if (typeof arg !== 'string') continue

        const normalizedArg = arg.toLowerCase().trim()

        // Check for dangerous flags in various forms (exact, =value, space-separated value)
        for (const flag of dangerousFlags) {
            const lowerCaseFlag = flag.toLowerCase()
            if (normalizedArg === lowerCaseFlag) {
                throw new Error(`Argument '${arg}' is not allowed for command '${command}'.`)
            }
            if (normalizedArg.startsWith(lowerCaseFlag + '=')) {
                throw new Error(`Argument '${arg}' contains flag '${flag}' that is not allowed for command '${command}'.`)
            }
            if (flag.startsWith('-') && normalizedArg.startsWith(lowerCaseFlag + ' ')) {
                throw new Error(`Argument '${arg}' contains flag '${flag}' that is not allowed for command '${command}'.`)
            }
        }

        // Check for combined short flags (e.g. "-yc" = "-y" + "-c")
        // A combined flag starts with a single '-', is not a long flag '--', and has multiple characters after '-'
        if (/^-[a-zA-Z]{2,}/.test(normalizedArg)) {
            const flagChars = normalizedArg.slice(1) // strip leading '-'
            for (const ch of flagChars) {
                if (dangerousShortChars.has(ch)) {
                    throw new Error(`Argument '${arg}' contains dangerous flag '-${ch}' for command '${command}'.`)
                }
            }
        }
    }
}

/**
 * Validates a user-supplied MCP server configuration against operator-controlled allow-lists.
 *
 * For stdio configs, the command must appear in the `CUSTOM_MCP_ALLOWED_COMMANDS` allow-list
 * (comma-separated, empty = none allowed). The list is empty by default, so no command can run
 * until an operator explicitly opts in. To enable local/custom stdio MCP servers, set
 * `CUSTOM_MCP_PROTOCOL=stdio` and `CUSTOM_MCP_ALLOWED_COMMANDS` in your env file
 * (see docker/.env.example, docker/worker/.env.example, packages/server/.env.example).
 */
export const validateMCPServerConfig = (serverParams: any): void => {
    // Validate the entire server configuration
    if (!serverParams || typeof serverParams !== 'object') {
        throw new Error('Invalid server configuration')
    }

    if (serverParams.cwd != null) {
        throw new Error('cwd parameter is not allowed in MCP server configuration')
    }

    // Command allowlist - operator-controlled via CUSTOM_MCP_ALLOWED_COMMANDS (empty = none allowed)
    const allowedCommands = (process.env.CUSTOM_MCP_ALLOWED_COMMANDS ?? '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)

    if (serverParams.command && !allowedCommands.includes(serverParams.command)) {
        throw new Error(`Command '${serverParams.command}' is not allowed. Permitted: ${allowedCommands.join(', ') || '(none)'}`)
    }

    // Validate arguments if present
    if (serverParams.args && Array.isArray(serverParams.args)) {
        validateArgsForLocalFileAccess(serverParams.args)
        validateCommandInjection(serverParams.args)

        // Validate command-specific dangerous flags
        if (serverParams.command) {
            validateCommandFlags(serverParams.command, serverParams.args)
        }
    }

    // Validate environment variables
    if (serverParams.env) {
        validateEnvironmentVariables(serverParams.env)
    }
}
