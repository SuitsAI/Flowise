import { ICommonObject, INode, INodeData, INodeParams } from '../../../src/Interface'
import {
    getBaseClasses,
    getCredentialData,
    getCredentialParam,
    getSandboxTimeoutMs,
    getVars,
    parseWithTypeConversion,
    prepareSandboxVars
} from '../../../src/utils'
import * as fs from 'fs'
import { StructuredTool, ToolInputParsingException, ToolParams } from '@langchain/core/tools'
import { Sandbox } from '@e2b/code-interpreter'
import { z } from 'zod/v3'
import { getGcsClient } from '../../../src/storageUtils'
import { CallbackManager, CallbackManagerForToolRun, Callbacks, parseCallbackConfigArg } from '@langchain/core/callbacks/manager'
import { RunnableConfig } from '@langchain/core/runnables'
import { ARTIFACTS_PREFIX } from '../../../src/agents'

const DESC = `Evaluates python code in a sandbox environment. \
The environment is long running and exists across multiple executions. \
You must send the whole script every time and print your outputs. \
Script should be pure python code that can be evaluated. \
It should be in python format NOT markdown. \
The code should NOT be wrapped in backticks. \
All python packages including requests, matplotlib, scipy, numpy, pandas, \
etc are available. Create and display chart using "plt.show()". \
Save generated files (plots, CSVs, and other outputs) to /conversation/generated. \
Those files are returned as links. Read and write other conversation files under /conversation.`
const NAME = 'code_interpreter'

const CONVERSATION_MOUNT_PATH = '/conversation'
const CONVERSATION_GENERATED_DIR = '/conversation/generated'
const CONVERSATION_MOUNT_MARKER = '/tmp/conversation-mount-name'
const SAFE_BUCKET_FOLDER = /^[A-Za-z0-9][A-Za-z0-9._-]*$/

const EXT_TO_MIME: Record<string, string> = {
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
    '.svg': 'image/svg+xml',
    '.csv': 'text/csv',
    '.json': 'application/json',
    '.html': 'text/html',
    '.htm': 'text/html',
    '.txt': 'text/plain',
    '.pdf': 'application/pdf',
    '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    '.xls': 'application/vnd.ms-excel'
}

function getMimeFromPath(filePath: string): string {
    const ext = filePath.slice(filePath.lastIndexOf('.')).toLowerCase()
    return EXT_TO_MIME[ext] ?? 'application/octet-stream'
}

function artifactTypeFromPath(filePath: string): string {
    const mime = getMimeFromPath(filePath)
    if (mime === 'image/png') return 'png'
    if (mime === 'image/jpeg') return 'jpeg'
    return 'file'
}

function conversationGeneratedFileUrl(baseURL: string | undefined, conversationId: string, relativePath: string): string {
    const params = new URLSearchParams({
        conversationId,
        fileName: relativePath
    })
    const path = `/api/v1/get-conversation-file?${params.toString()}`
    if (!baseURL) return path
    return `${baseURL.replace(/\/$/, '')}${path}`
}

function normalizeConversationFolder(value: unknown): string | undefined {
    if (typeof value === 'number' && Number.isFinite(value)) value = String(value)
    if (typeof value !== 'string') return undefined
    // '', ' ', and other whitespace-only values mean "do not mount"
    if (value === ' ' || value.trim() === '') return undefined
    return value.trim()
}

function parseVars(vars: unknown): ICommonObject | undefined {
    if (typeof vars === 'string') {
        try {
            vars = JSON.parse(vars)
        } catch {
            return undefined
        }
    }
    if (!vars || typeof vars !== 'object' || Array.isArray(vars)) return undefined
    return vars as ICommonObject
}

/**
 * Folder name is `$vars.conversationId`.
 * An explicit empty override does not fall back to the stored variable.
 */
async function resolveConversationFolder(nodeData: INodeData, options: ICommonObject): Promise<string | undefined> {
    const overrideVars = parseVars(options?.vars)
    if (overrideVars && Object.prototype.hasOwnProperty.call(overrideVars, 'conversationId')) {
        return normalizeConversationFolder(overrideVars.conversationId)
    }

    if (typeof options?.conversationId === 'string') {
        return normalizeConversationFolder(options.conversationId)
    }

    if (!options?.appDataSource || !options?.databaseEntities || !options?.workspaceId) return undefined

    const variables = await getVars(options.appDataSource, options.databaseEntities, nodeData, options)
    const vars = prepareSandboxVars(variables) as ICommonObject
    return normalizeConversationFolder(vars?.conversationId)
}

function assertSafeBucketToken(value: string, label: string): void {
    if (!SAFE_BUCKET_FOLDER.test(value) || value.includes('..')) {
        throw new Error(`${label} "${value}" cannot be used as a storage path`)
    }
}

function shellQuote(value: string): string {
    return `'${value.replace(/'/g, `'\\''`)}'`
}

function commandErrorMessage(error: unknown): string {
    if (error && typeof error === 'object' && 'stderr' in error && (error as { stderr?: string }).stderr) {
        return String((error as { stderr?: string }).stderr).trim()
    }
    return error instanceof Error ? error.message : String(error)
}

async function ensureGcsFolder(folderName: string): Promise<void> {
    const { bucket } = getGcsClient()
    const prefix = `${folderName}/`
    const marker = bucket.file(prefix)
    const [markerExists] = await marker.exists()
    if (markerExists) return

    const [files] = await bucket.getFiles({ prefix, maxResults: 1, autoPaginate: false })
    if (files.length > 0) return

    await marker.save('', {
        resumable: false,
        contentType: 'application/x-directory'
    })
}

async function isPathMounted(sandbox: Sandbox, mountPath: string, timeoutMs: number): Promise<boolean> {
    const result = await sandbox.commands.run('cat /proc/mounts', { timeoutMs, requestTimeoutMs: timeoutMs })
    return result.stdout.split('\n').some((line) => line.split(' ')[1] === mountPath)
}

async function mountConversationBucket(sandbox: Sandbox, folderName: string, timeoutMs: number): Promise<void> {
    assertSafeBucketToken(folderName, 'Conversation folder')

    const bucketName = process.env.GOOGLE_CLOUD_STORAGE_BUCKET_NAME?.trim()
    if (!bucketName) {
        throw new Error('GOOGLE_CLOUD_STORAGE_BUCKET_NAME env variable is required to mount the conversation folder')
    }
    assertSafeBucketToken(bucketName, 'GCS bucket')

    const credentialPath = process.env.GOOGLE_CLOUD_STORAGE_CREDENTIAL?.trim()
    if (!credentialPath) {
        throw new Error('GOOGLE_CLOUD_STORAGE_CREDENTIAL env variable is required to mount the conversation folder')
    }
    const keyJson = await fs.promises.readFile(credentialPath, 'utf8')

    try {
        await ensureGcsFolder(folderName)
    } catch (error) {
        throw new Error(`Failed to create gs://${bucketName}/${folderName}/: ${commandErrorMessage(error)}`)
    }

    const mounted = await isPathMounted(sandbox, CONVERSATION_MOUNT_PATH, timeoutMs)
    if (mounted) {
        let currentFolder = ''
        try {
            currentFolder = (await sandbox.files.read(CONVERSATION_MOUNT_MARKER)).trim()
        } catch {
            currentFolder = ''
        }
        if (currentFolder === folderName) return

        try {
            await sandbox.commands.run(`sudo -- fusermount -u ${CONVERSATION_MOUNT_PATH} || sudo -- umount ${CONVERSATION_MOUNT_PATH}`, {
                timeoutMs,
                requestTimeoutMs: timeoutMs
            })
        } catch (error) {
            throw new Error(`Failed to unmount previous conversation folder: ${commandErrorMessage(error)}`)
        }
    }

    await sandbox.files.makeDir(CONVERSATION_MOUNT_PATH)

    const keyPath = '/tmp/gcs-conversation-key.json'
    await sandbox.files.write(keyPath, keyJson)
    try {
        await sandbox.commands.run(`sudo -- chown root:root ${keyPath} && sudo -- chmod 600 ${keyPath}`, {
            timeoutMs,
            requestTimeoutMs: timeoutMs
        })
    } catch (error) {
        throw new Error(`Failed to secure GCS credentials in the sandbox: ${commandErrorMessage(error)}`)
    }

    const idResult = await sandbox.commands.run('id -u && id -g', { timeoutMs, requestTimeoutMs: timeoutMs })
    const [uid, gid] = idResult.stdout.trim().split('\n')
    if (!uid || !gid || !/^\d+$/.test(uid) || !/^\d+$/.test(gid)) {
        throw new Error('Could not resolve the sandbox user id for the conversation folder mount')
    }

    const mountCmd = [
        'sudo -- gcsfuse',
        '--implicit-dirs',
        `--only-dir=${shellQuote(folderName)}`,
        `--key-file=${keyPath}`,
        '-o',
        'allow_other',
        `--uid=${uid}`,
        `--gid=${gid}`,
        '--file-mode=777',
        '--dir-mode=777',
        shellQuote(bucketName),
        CONVERSATION_MOUNT_PATH
    ].join(' ')

    try {
        await sandbox.commands.run(mountCmd, { timeoutMs, requestTimeoutMs: timeoutMs })
    } catch (error) {
        throw new Error(
            `Failed to mount gs://${bucketName}/${folderName} at ${CONVERSATION_MOUNT_PATH}. The sandbox template must include gcsfuse. ${commandErrorMessage(
                error
            )}`
        )
    }

    await sandbox.files.write(CONVERSATION_MOUNT_MARKER, folderName)
}

class Code_Interpreter_Tools implements INode {
    label: string
    name: string
    version: number
    description: string
    type: string
    icon: string
    category: string
    baseClasses: string[]
    inputs: INodeParams[]
    badge: string
    credential: INodeParams

    constructor() {
        this.label = 'Code Interpreter by E2B'
        this.name = 'codeInterpreterE2B'
        this.version = 1.0
        this.type = 'CodeInterpreter'
        this.icon = 'e2b.png'
        this.category = 'Tools'
        this.description = 'Execute code in a sandbox environment'
        this.baseClasses = [this.type, 'Tool', ...getBaseClasses(E2BTool)]
        this.credential = {
            label: 'Connect Credential',
            name: 'credential',
            type: 'credential',
            credentialNames: ['E2BApi'],
            optional: true
        }
        this.inputs = [
            {
                label: 'Tool Name',
                name: 'toolName',
                type: 'string',
                description: 'Specify the name of the tool',
                default: 'code_interpreter'
            },
            {
                label: 'Tool Description',
                name: 'toolDesc',
                type: 'string',
                rows: 4,
                description: 'Specify the description of the tool',
                default: DESC
            },
            {
                label: 'Save to Memory',
                name: 'saveToMemory',
                description:
                    "When enabled, this tool's input and output are stored in chat memory (only for tools with this option enabled)",
                type: 'boolean',
                default: false,
                optional: true
            },
            {
                label: 'Sandbox ID',
                name: 'sandboxId',
                type: 'string',
                description:
                    'Connect to an existing sandbox environment using its ID. This allows reusing the same environment for a specific user or chatflow, maintaining session state and installed packages.',
                default: '',
                optional: true,
                additionalParams: true
            }
        ]
    }

    async init(nodeData: INodeData, _: string, options: ICommonObject): Promise<any> {
        const toolDesc = nodeData.inputs?.toolDesc as string
        const toolName = nodeData.inputs?.toolName as string
        const sandboxId = nodeData.inputs?.sandboxId as string
        const saveToMemory = nodeData.inputs?.saveToMemory as boolean
        const conversationFolder = await resolveConversationFolder(nodeData, options)

        const credentialData = await getCredentialData(nodeData.credential ?? '', options)
        const e2bApiKey = getCredentialParam('e2bApiKey', credentialData, nodeData)

        const tool = await E2BTool.initialize({
            description: toolDesc ?? DESC,
            name: toolName ?? NAME,
            apiKey: e2bApiKey,
            schema: z.object({
                code: z
                    .string()
                    .min(1, 'Code must not be empty')
                    .describe(
                        [
                            'Complete, self-contained Python code to execute in the persistent sandbox.',
                            'Rules:',
                            '- Always send the FULL script, not diffs or fragments (sandbox is stateful across calls)',
                            '- Use print() for all outputs you want to see',
                            '- Save generated files (plots, CSVs, and other outputs) to /conversation/generated',
                            '- Read and write other conversation files under /conversation',
                            '- Use plt.show() to render charts',
                            '- Do NOT wrap code in markdown backticks or add any prose',
                            '- Never leave this field empty — if there is nothing to run, do not call this tool'
                        ].join('\n')
                    ),

                command: z
                    .string()
                    .min(1)
                    .regex(/^[a-zA-Z0-9 _.=<>!@#$%^&*()\-\[\]\/\\|;:'"`,~+]+$/, 'Must be a valid shell command')
                    .optional()
                    .describe(
                        [
                            'Optional shell command to run BEFORE the Python code (e.g. to install packages).',
                            "Examples: 'pip install pyarrow', 'apt-get install -y libgdal-dev'",
                            'Only provide when a package or system dependency is needed that is not pre-installed.',
                            'Do NOT use for Python logic — that belongs in `code`.'
                        ].join('\n')
                    )
            }),
            chatflowid: options.chatflowid,
            sandboxId: sandboxId,
            orgId: options.orgId,
            conversationFolder,
            baseURL: typeof options.baseURL === 'string' ? options.baseURL : undefined
        })
        if (conversationFolder) {
            tool.description = `${tool.description}\nConversation files are mounted at /conversation. Save generated files to /conversation/generated.`
        }
        ;(tool as any).flowiseSaveToMemory = saveToMemory === true
        return tool
    }
}

type E2BToolParams = ToolParams
type E2BToolInput = {
    name: string
    description: string
    apiKey: string
    schema: any
    chatflowid: string
    orgId: string
    templateCodeInterpreterE2B?: string
    domainCodeInterpreterE2B?: string
    sandboxId?: string
    conversationFolder?: string
    baseURL?: string
}

export class E2BTool extends StructuredTool {
    static lc_name() {
        return 'E2BTool'
    }

    name = NAME

    description = DESC

    apiKey: string

    schema

    chatflowid: string

    orgId: string

    flowObj: ICommonObject

    templateCodeInterpreterE2B?: string
    domainCodeInterpreterE2B?: string
    sandboxId?: string

    conversationFolder?: string

    baseURL?: string

    constructor(options: E2BToolParams & E2BToolInput) {
        super(options)
        this.description = options.description
        this.name = options.name
        this.apiKey = options.apiKey
        this.schema = options.schema
        this.chatflowid = options.chatflowid
        this.orgId = options.orgId
        this.templateCodeInterpreterE2B = options.templateCodeInterpreterE2B
        this.domainCodeInterpreterE2B = options.domainCodeInterpreterE2B
        this.sandboxId = options.sandboxId
        this.conversationFolder = options.conversationFolder
        this.baseURL = options.baseURL
    }

    static async initialize(options: Partial<E2BToolParams> & E2BToolInput) {
        return new this({
            name: options.name,
            description: options.description,
            apiKey: options.apiKey,
            schema: options.schema,
            chatflowid: options.chatflowid,
            orgId: options.orgId,
            templateCodeInterpreterE2B: options.templateCodeInterpreterE2B,
            domainCodeInterpreterE2B: options.domainCodeInterpreterE2B,
            sandboxId: options.sandboxId,
            conversationFolder: options.conversationFolder,
            baseURL: options.baseURL
        })
    }

    async call(
        arg: z.infer<typeof this.schema>,
        configArg?: RunnableConfig | Callbacks,
        tags?: string[],
        flowConfig?: { sessionId?: string; chatId?: string; input?: string; state?: ICommonObject }
    ): Promise<string> {
        const config = parseCallbackConfigArg(configArg)
        if (config.runName === undefined) {
            config.runName = this.name
        }
        let parsed
        try {
            parsed = await parseWithTypeConversion(this.schema, arg)
        } catch (e) {
            throw new ToolInputParsingException(`Received tool input did not match expected schema`, JSON.stringify(arg))
        }
        const callbackManager_ = await CallbackManager.configure(
            config.callbacks,
            this.callbacks,
            config.tags || tags,
            this.tags,
            config.metadata,
            this.metadata,
            { verbose: this.verbose }
        )
        const runManager = await callbackManager_?.handleToolStart(
            { ...this.toJSON(), name: this.name },
            typeof parsed === 'string' ? parsed : JSON.stringify(parsed),
            undefined,
            undefined,
            undefined,
            undefined,
            config.runName
        )
        let result
        try {
            result = await this._call(parsed, runManager, flowConfig)
        } catch (e) {
            await runManager?.handleToolError(e)
            throw e
        }
        if (result && typeof result !== 'string') {
            result = JSON.stringify(result)
        }
        await runManager?.handleToolEnd(result)
        return result
    }

    // @ts-ignore
    protected async _call(
        arg: z.infer<typeof this.schema>,
        _?: CallbackManagerForToolRun,
        flowConfig?: { sessionId?: string; chatId?: string; input?: string; vars?: ICommonObject }
    ): Promise<string> {
        flowConfig = { ...this.flowObj, ...flowConfig }
        if (!('code' in arg)) {
            return 'No input provided'
        }

        // Use a local variable (not a class field) so concurrent invocations of the same
        // tool instance don't clobber each other's sandbox reference.
        // A sandbox created for this call is killed in `finally`. A sandbox opened with
        // `sandboxId` is left running so later calls can reconnect to it.
        let sandbox: Sandbox | undefined
        const createdSandbox = !(this.sandboxId && this.sandboxId !== ' ')

        try {
            const sandboxTimeoutMs = getSandboxTimeoutMs()
            const e2bTemplate = process.env.E2B_TEMPLATE?.trim()
            if (this.sandboxId && this.sandboxId !== ' ') {
                sandbox = await Sandbox.connect(this.sandboxId, {
                    apiKey: this.apiKey,
                    requestTimeoutMs: sandboxTimeoutMs
                })
            } else if (e2bTemplate && e2bTemplate !== ' ') {
                sandbox = await Sandbox.create(e2bTemplate, {
                    apiKey: this.apiKey,
                    timeoutMs: sandboxTimeoutMs,
                    requestTimeoutMs: sandboxTimeoutMs
                })
            } else {
                sandbox = await Sandbox.create({
                    apiKey: this.apiKey,
                    timeoutMs: sandboxTimeoutMs,
                    requestTimeoutMs: sandboxTimeoutMs
                })
            }

            const flowVars = flowConfig?.vars
            const conversationFolder =
                flowVars && Object.prototype.hasOwnProperty.call(flowVars, 'conversationId')
                    ? normalizeConversationFolder(flowVars.conversationId)
                    : this.conversationFolder
            if (conversationFolder) {
                try {
                    await mountConversationBucket(sandbox, conversationFolder, sandboxTimeoutMs)
                    await sandbox.files.makeDir(CONVERSATION_GENERATED_DIR)
                } catch (mountError) {
                    return commandErrorMessage(mountError)
                }
            }

            if (arg?.command) {
                await sandbox.commands.run(arg?.command)
            }

            const execution = await sandbox.runCode(arg?.code, {
                language: 'python',
                timeoutMs: sandboxTimeoutMs,
                requestTimeoutMs: sandboxTimeoutMs
            })

            const artifacts: Array<{ type: string; data: any }> = []
            // for (const result of execution.results) {
            //     for (const key in result) {
            //         if (!(result as any)[key]) continue

            //         if (key === 'png') {
            //             //@ts-ignore
            //             const pngData = Buffer.from(result.png, 'base64')

            //             const filename = `artifact_${Date.now()}.png`

            //             // Don't check storage usage because this is incoming file, and if we throw error, agent will keep on retrying
            //             const { path } = await addSingleFileToStorage(
            //                 'image/png',
            //                 pngData,
            //                 filename,
            //                 this.orgId,
            //                 this.chatflowid,
            //                 flowConfig!.chatId as string
            //             )

            //             artifacts.push({ type: 'png', data: path })
            //         } else if (key === 'jpeg') {
            //             //@ts-ignore
            //             const jpegData = Buffer.from(result.jpeg, 'base64')

            //             const filename = `artifact_${Date.now()}.jpg`

            //             const { path } = await addSingleFileToStorage(
            //                 'image/jpg',
            //                 jpegData,
            //                 filename,
            //                 this.orgId,
            //                 this.chatflowid,
            //                 flowConfig!.chatId as string
            //             )

            //             artifacts.push({ type: 'jpeg', data: path })
            //         } else if (key === 'html' || key === 'markdown' || key === 'latex' || key === 'json' || key === 'javascript') {
            //             artifacts.push({ type: key, data: (result as any)[key] })
            //         } //TODO: support for pdf
            //     }
            // }

            if (conversationFolder) {
                try {
                    const entries = await sandbox.files.list(CONVERSATION_GENERATED_DIR, { depth: 100 })
                    const fileEntries = entries.filter((entry) => {
                        if (entry.type !== 'file') return false
                        const name = entry.name
                        const lastDot = name.lastIndexOf('.')
                        return lastDot > 0 && lastDot < name.length - 1
                    })
                    for (const entry of fileEntries) {
                        const relativePath = entry.path.startsWith(`${CONVERSATION_GENERATED_DIR}/`)
                            ? entry.path.slice(CONVERSATION_GENERATED_DIR.length + 1)
                            : entry.name
                        const link = conversationGeneratedFileUrl(this.baseURL, conversationFolder, relativePath)
                        artifacts.push({ type: artifactTypeFromPath(entry.path), data: link })
                    }
                } catch {
                    // /conversation/generated may not exist yet
                }
            }

            let output = ''

            if (execution.text) output = execution.text
            if (!execution.text && execution.logs.stdout.length) output = execution.logs.stdout.join('\n')

            if (artifacts.length > 0) {
                const links = artifacts.map((artifact) => artifact.data).join('\n')
                output = output ? `${output}\n${links}` : links
            }

            if (execution.error) {
                const errorText = `${execution.error.name}: ${execution.error.value}`
                const errorOutput = output ? `${errorText}\n${output}` : errorText
                return artifacts.length > 0 ? errorOutput + ARTIFACTS_PREFIX + JSON.stringify(artifacts) : errorOutput
            }

            return artifacts.length > 0 ? output + ARTIFACTS_PREFIX + JSON.stringify(artifacts) : output
        } catch (e) {
            return typeof e === 'string' ? e : JSON.stringify(e, null, 2)
        } finally {
            if (createdSandbox && sandbox) {
                await sandbox.kill().catch(() => {})
            }
            sandbox = undefined
        }
    }

    setFlowObject(flowObj: ICommonObject) {
        this.flowObj = flowObj
    }
}

module.exports = { nodeClass: Code_Interpreter_Tools }
