import { ICommonObject, INode, INodeData, INodeOptionsValue, INodeParams } from '../../../src/Interface'
import {
    getBaseClasses,
    getCredentialData,
    getCredentialParam,
    getSandboxTimeoutMs,
    parseWithTypeConversion
} from '../../../src/utils'
import { StructuredTool, ToolInputParsingException, ToolParams } from '@langchain/core/tools'
import { ApiClient, ConnectionConfig, Sandbox, Template, TemplateInfo } from '@e2b/code-interpreter'
import { z } from 'zod'
import { addSingleFileToStorage } from '../../../src/storageUtils'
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
Save generated files (e.g. plots, CSVs) to the /generated directory so they can be returned as artifacts.`
const NAME = 'code_interpreter'

const GENERATED_DIR = '/generated'

/** Default template shipped with the Code Interpreter SDK. */
const DEFAULT_TEMPLATE = 'code-interpreter-v1'

type ListedTemplate = Pick<TemplateInfo, 'templateId' | 'names' | 'description'>

async function listTeamE2BTemplates(apiKey: string): Promise<ListedTemplate[]> {
    const templates: TemplateInfo[] = []
    const paginator = Template.list({ apiKey, limit: 100 })
    while (paginator.hasNext) {
        templates.push(...(await paginator.nextItems()))
    }
    return templates
}

/** Platform default templates, including public ones owned by other teams. */
async function listDefaultE2BTemplates(apiKey: string): Promise<ListedTemplate[]> {
    const client = new ApiClient(new ConnectionConfig({ apiKey }))
    const res = await client.api.GET('/default-templates')
    if (!res.data) return []
    return res.data.map((template) => ({
        templateId: template.templateID,
        names: template.names ?? [],
        ...(template.description ? { description: template.description } : {})
    }))
}

async function listE2BTemplates(apiKey: string): Promise<ListedTemplate[]> {
    const [teamTemplates, defaultTemplates] = await Promise.all([
        listTeamE2BTemplates(apiKey).catch(() => [] as ListedTemplate[]),
        listDefaultE2BTemplates(apiKey).catch(() => [] as ListedTemplate[])
    ])
    return [...teamTemplates, ...defaultTemplates]
}

function toTemplateOptions(templates: ListedTemplate[]): INodeOptionsValue[] {
    const options: INodeOptionsValue[] = []
    const seen = new Set<string>()

    for (const template of templates) {
        const id = template.templateId
        const labels = (template.names ?? []).filter((name) => !!name)
        const values = labels.length > 0 ? labels : [id]
        for (const value of values) {
            if (seen.has(value)) continue
            seen.add(value)
            options.push({
                label: value,
                name: value,
                description: id !== value ? id : template.description
            })
        }
    }

    if (!seen.has(DEFAULT_TEMPLATE)) {
        options.push({
            label: DEFAULT_TEMPLATE,
            name: DEFAULT_TEMPLATE,
            description: 'Default code interpreter template'
        })
    }

    return options.sort((a, b) => a.label.localeCompare(b.label))
}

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
    loadMethods: INode['loadMethods']

    constructor() {
        this.label = 'Code Interpreter by E2B'
        this.name = 'codeInterpreterE2B'
        this.version = 1.1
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
                description: "When enabled, this tool's input and output are stored in chat memory (only for tools with this option enabled)",
                type: 'boolean',
                default: false,
                optional: true
            },
            {
                label: 'Template',
                name: 'template',
                type: 'asyncOptions',
                loadMethod: 'listTemplates',
                freeSolo: true,
                refresh: true,
                default: DEFAULT_TEMPLATE,
                optional: true,
                description:
                    'E2B template name or ID. The dropdown loads every template on the connected E2B team and the platform default templates. You can type a name or ID that is not listed. Code execution needs a template that includes the code interpreter (code-interpreter-v1, or one built from it). Ignored when Sandbox ID is set.'
            },
            {
                label: 'Sandbox ID',
                name: 'sandboxId',
                type: 'string',
                description: 'Connect to an existing sandbox environment using its ID. This allows reusing the same environment for a specific user or chatflow, maintaining session state and installed packages.',
                default: '',
                optional: true,
                additionalParams: true
            }
        ]
        this.loadMethods = {
            async listTemplates(nodeData: INodeData, options?: ICommonObject): Promise<INodeOptionsValue[]> {
                try {
                    const credentialData = await getCredentialData(nodeData.credential ?? '', options ?? {})
                    const e2bApiKey = getCredentialParam('e2bApiKey', credentialData, nodeData)
                    if (!e2bApiKey) return toTemplateOptions([])
                    return toTemplateOptions(await listE2BTemplates(e2bApiKey))
                } catch {
                    return toTemplateOptions([])
                }
            }
        }
    }

    async init(nodeData: INodeData, _: string, options: ICommonObject): Promise<any> {
        const toolDesc = nodeData.inputs?.toolDesc as string
        const toolName = nodeData.inputs?.toolName as string
        const sandboxId = nodeData.inputs?.sandboxId as string
        const template = ((nodeData.inputs?.template as string) || DEFAULT_TEMPLATE).trim()
        const saveToMemory = nodeData.inputs?.saveToMemory as boolean

        const credentialData = await getCredentialData(nodeData.credential ?? '', options)
        const e2bApiKey = getCredentialParam('e2bApiKey', credentialData, nodeData)

        const tool = await E2BTool.initialize({
            description: toolDesc ?? DESC,
            name: toolName ?? NAME,
            apiKey: e2bApiKey,
            schema: z.object({
                code: z
                  .string()
                  .min(1, "Code must not be empty")
                  .describe(
                    [
                      "Complete, self-contained Python code to execute in the persistent sandbox.",
                      "Rules:",
                      "- Always send the FULL script, not diffs or fragments (sandbox is stateful across calls)",
                      "- Use print() for all outputs you want to see",
                      "- Save any files (plots, CSVs, etc.) to /generated/ directory",
                      "- Use plt.show() to render charts",
                      "- Do NOT wrap code in markdown backticks or add any prose",
                      "- Never leave this field empty — if there is nothing to run, do not call this tool"
                    ].join("\n")
                  ),
              
                command: z
                  .string()
                  .min(1)
                  .regex(/^[a-zA-Z0-9 _.=<>!@#$%^&*()\-\[\]\/\\|;:'"`,~+]+$/, "Must be a valid shell command")
                  .optional()
                  .describe(
                    [
                      "Optional shell command to run BEFORE the Python code (e.g. to install packages).",
                      "Examples: 'pip install pyarrow', 'apt-get install -y libgdal-dev'",
                      "Only provide when a package or system dependency is needed that is not pre-installed.",
                      "Do NOT use for Python logic — that belongs in `code`."
                    ].join("\n")
                  ),
              }),
            chatflowid: options.chatflowid,
            sandboxId: sandboxId,
            template,
            orgId: options.orgId
        })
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
    template?: string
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
    template?: string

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
        this.template = options.template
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
            template: options.template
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
            {...this.toJSON(), name: this.name},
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
        flowConfig?: { sessionId?: string; chatId?: string; input?: string }
    ): Promise<string> {
        flowConfig = { ...this.flowObj, ...flowConfig }
        if (!('code' in arg)) {
            return 'No input provided'
        }

        // Use a local variable (not a class field) so concurrent invocations of the same
        // tool instance don't clobber each other's sandbox reference, and so the Sandbox
        // JS wrapper becomes eligible for GC as soon as this call returns.
        // The remote sandbox itself is intentionally left alive so the agent can reconnect
        // to it via `sandboxId` in subsequent calls.
        let sandbox: Sandbox | undefined

        try {
            const sandboxTimeoutMs = getSandboxTimeoutMs()
            if (this.sandboxId && this.sandboxId !== ' ') {
                sandbox = await Sandbox.connect(this.sandboxId, {
                    apiKey: this.apiKey,
                    requestTimeoutMs: sandboxTimeoutMs
                })
            } else {
                const template = (this.template || DEFAULT_TEMPLATE).trim()
                sandbox = await Sandbox.create(template, {
                    apiKey: this.apiKey,
                    timeoutMs: sandboxTimeoutMs,
                    requestTimeoutMs: sandboxTimeoutMs
                })
            }

            // Ensure /generated exists so code can save files there
            await sandbox.files.makeDir(GENERATED_DIR).catch(() => {})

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

            // Download all files from /generated folder and add as artifacts (ignore files without extension)
            try {
                const entries = await sandbox.files.list(GENERATED_DIR, { depth: 100 })
                const fileEntries = entries.filter((e) => {
                    if (e.type !== 'file') return false
                    const name = e.name
                    const lastDot = name.lastIndexOf('.')
                    return lastDot > 0 && lastDot < name.length - 1
                })
                for (const entry of fileEntries) {
                    try {
                        const content = await sandbox.files.read(entry.path, { format: 'bytes' })
                        const buffer = Buffer.from(content as Uint8Array)
                        const fileName = entry.name
                        const mime = getMimeFromPath(entry.path)
                        const { path: storagePath } = await addSingleFileToStorage(
                            mime,
                            buffer,
                            fileName,
                            this.orgId,
                            this.chatflowid,
                            flowConfig!.chatId as string
                        )
                        artifacts.push({ type: 'file', data: storagePath })
                    } catch (readErr) {
                        // Skip single file read errors (e.g. permission, deleted)
                    }
                }
            } catch {
                // /generated may not exist or list may fail; skip filesystem artifacts
            }

            let output = `sandbox=${sandbox.sandboxId} template=${(this.template || DEFAULT_TEMPLATE).trim()}`

            if (execution.text) output += `\n${execution.text}`
            else if (execution.logs.stdout.length) output += `\n${execution.logs.stdout.join('\n')}`

            if (execution.error) {
                return `${output}\n${execution.error.name}: ${execution.error.value}`
            }

            return artifacts.length > 0 ? output + ARTIFACTS_PREFIX + JSON.stringify(artifacts) : output
        } catch (e) {
            return typeof e === 'string' ? e : JSON.stringify(e, null, 2)
        } finally {
            // Drop the local reference so the Sandbox JS wrapper (and any HTTP keepalive
            // sockets it owns) becomes eligible for GC immediately. The remote sandbox is
            // left running so it can be reconnected to via `sandboxId` on subsequent calls.
            sandbox = undefined
        }
    }

    setFlowObject(flowObj: ICommonObject) {
        this.flowObj = flowObj
    }
}

module.exports = { nodeClass: Code_Interpreter_Tools }
