import { flatten } from 'lodash'
import { Tool } from '@langchain/core/tools'
import { BaseMessage } from '@langchain/core/messages'
import { ChainValues } from '@langchain/core/utils/types'
import { RunnableSequence } from '@langchain/core/runnables'
import { BaseChatModel } from '@langchain/core/language_models/chat_models'
import { ChatPromptTemplate, MessagesPlaceholder, HumanMessagePromptTemplate, PromptTemplate } from '@langchain/core/prompts'
import { formatToOpenAIToolMessages } from '@langchain/classic/agents/format_scratchpad/openai_tools'
import { type ToolsAgentStep } from '@langchain/classic/agents/openai/output_parser'
import {
    extractOutputFromArray,
    getBaseClasses,
    handleEscapeCharacters,
    removeInvalidImageMarkdown,
    transformBracesWithColon
} from '../../../src/utils'
import { FlowiseMemory, ICommonObject, INode, INodeData, INodeParams, IServerSideEventStreamer, IUsedTool } from '../../../src/Interface'
import { ConsoleCallbackHandler, CustomChainHandler, CustomStreamingHandler, additionalCallbacks } from '../../../src/handler'
import { AgentExecutor, ToolCallingAgentOutputParser } from '../../../src/agents'
import { isAbortError } from '../../../src/error'
import { Moderation, checkInputs, streamResponse } from '../../moderation/Moderation'
import { formatResponse } from '../../outputparsers/OutputParserHelpers'
import { addImagesToMessages, llmSupportsVision } from '../../../src/multiModalUtils'
import {
    COMPACTION_MODEL_TAG,
    CompactionTracker,
    compactMemoryIfNeeded,
    getCompactionModel,
    isCompactableMemory,
    modelAcceptsCompactionBlocks,
    replaceCompactionBlocksWithText
} from '../../../src/compaction'

class ToolAgent_Agents implements INode {
    label: string
    name: string
    version: number
    description: string
    type: string
    icon: string
    category: string
    baseClasses: string[]
    inputs: INodeParams[]
    sessionId?: string

    constructor(fields?: { sessionId?: string }) {
        this.label = 'Tool Agent'
        this.name = 'toolAgent'
        this.version = 2.2
        this.type = 'AgentExecutor'
        this.category = 'Agents'
        this.icon = 'toolAgent.png'
        this.description = `Agent that uses Function Calling to pick the tools and args to call`
        this.baseClasses = [this.type, ...getBaseClasses(AgentExecutor)]
        this.inputs = [
            {
                label: 'Tools',
                name: 'tools',
                type: 'Tool',
                list: true,
                description: 'Tools the agent can call. Use Disabled Tools to turn connected tools off for a request.'
            },
            {
                label: 'Memory',
                name: 'memory',
                type: 'BaseChatMemory'
            },
            {
                label: 'Tool Calling Chat Models',
                name: 'model',
                type: 'BaseChatModel',
                list: true,
                description:
                    'Only compatible with models that are capable of function calling: ChatOpenAI, ChatMistral, ChatAnthropic, ChatGoogleGenerativeAI, ChatVertexAI, GroqChat. Connect more than one and set Default Chat Model to the node id that should run. Enable that field in Override Config to choose a connected model per request.'
            },
            {
                label: 'Chat Prompt Template',
                name: 'chatPromptTemplate',
                type: 'ChatPromptTemplate',
                description: 'Override existing prompt with Chat Prompt Template. Human Message must includes {input} variable',
                optional: true
            },
            {
                label: 'Default Chat Model',
                name: 'defaultModel',
                type: 'string',
                placeholder: 'chatOpenAI_0',
                description:
                    'Node id of the chat model to use when several are connected, for example chatOpenAI_0. Leave empty to use the first connected model. Enable this field in Override Config to choose the model per request.',
                optional: true,
                additionalParams: true
            },
            {
                label: 'Disabled Tools',
                name: 'disabledTools',
                type: 'string',
                placeholder: 'calculator_0, requestsGet_0',
                description:
                    'Node ids of connected tools to turn off, separated by commas. Leave empty to use every connected tool. Enable this field in Override Config to turn tools off per request.',
                optional: true,
                additionalParams: true
            },
            {
                label: 'System Message',
                name: 'systemMessage',
                type: 'string',
                default: `You are a helpful AI assistant.`,
                description: 'If Chat Prompt Template is provided, this will be ignored',
                rows: 4,
                optional: true,
                additionalParams: true
            },
            {
                label: 'Input Moderation',
                description: 'Detect text that could generate harmful output and prevent it from being sent to the language model',
                name: 'inputModeration',
                type: 'Moderation',
                optional: true,
                list: true
            },
            {
                label: 'Max Iterations',
                name: 'maxIterations',
                type: 'number',
                optional: true,
                additionalParams: true
            },
            {
                label: 'Enable Detailed Streaming',
                name: 'enableDetailedStreaming',
                type: 'boolean',
                default: false,
                description: 'Stream detailed intermediate steps during agent execution',
                optional: true,
                additionalParams: true
            },
            {
                label: 'Base URL',
                name: 'baseURL',
                type: 'string',
                default: 'http://localhost:3000',
                description: 'Base URL of the server',
                optional: true,
                additionalParams: true
            }
        ]
        this.sessionId = fields?.sessionId
    }

    async init(nodeData: INodeData, input: string, options: ICommonObject): Promise<any> {
        return prepareAgent(nodeData, options, { sessionId: this.sessionId, chatId: options.chatId, input })
    }

    async run(nodeData: INodeData, input: string, options: ICommonObject): Promise<string | ICommonObject> {
        const memory = nodeData.inputs?.memory as FlowiseMemory
        const moderations = nodeData.inputs?.inputModeration as Moderation[]
        const enableDetailedStreaming = nodeData.inputs?.enableDetailedStreaming as boolean

        const shouldStreamResponse = options.shouldStreamResponse
        const sseStreamer: IServerSideEventStreamer = options.sseStreamer as IServerSideEventStreamer
        const chatId = options.chatId
        const orgId = options.userOrgId
        const userId = options.userId
        const conversationId = options.conversationId || this.sessionId || options.chatId
        const sessionId = this.sessionId || options.chatId

        if (moderations && moderations.length > 0) {
            try {
                // Use the output of the moderation chain as input for the OpenAI Function Agent
                input = await checkInputs(moderations, input)
            } catch (e) {
                await new Promise((resolve) => setTimeout(resolve, 500))
                if (shouldStreamResponse) {
                    streamResponse(sseStreamer, chatId, e.message)
                }
                return formatResponse(e.message)
            }
        }

        const executor = await prepareAgent(nodeData, options, { sessionId: this.sessionId, chatId: options.chatId, input })

        const loggerHandler = new ConsoleCallbackHandler(options.logger, options?.orgId)
        const callbacks = await additionalCallbacks(nodeData, options)

        const compactionModel = getCompactionModel(resolveChatModel(nodeData.inputs?.model))
        const compactionTracker = compactionModel && isCompactableMemory(memory) ? new CompactionTracker() : undefined
        if (compactionTracker) callbacks.push(compactionTracker)
        else if (compactionModel) options.logger?.warn('[compaction] Enabled on the model, but the connected memory does not support it')

        // Add custom streaming handler if detailed streaming is enabled
        let customStreamingHandler = null

        if (enableDetailedStreaming && shouldStreamResponse) {
            customStreamingHandler = new CustomStreamingHandler(sseStreamer, chatId)
        }

        let res: ChainValues = {}
        let sourceDocuments: ICommonObject[] = []
        let usedTools: IUsedTool[] = []
        let artifacts = []
        let wasAborted = false
        let streamHandler: CustomChainHandler | undefined

        try {
            if (shouldStreamResponse) {
                streamHandler = new CustomChainHandler(sseStreamer, chatId)
                const allCallbacks = [loggerHandler, streamHandler, ...callbacks]

                // Add detailed streaming handler if enabled
                if (enableDetailedStreaming && customStreamingHandler) {
                    allCallbacks.push(customStreamingHandler)
                }

                const invokeConfig: ICommonObject = {
                    callbacks: allCallbacks,
                    signal: (options.signal as AbortController | undefined)?.signal,
                    metadata: {
                        conversationId,
                        userId,
                        orgId,
                        sessionId
                    }
                }
                res = await executor.invoke({ input }, invokeConfig)
                if (res.sourceDocuments) {
                    if (sseStreamer) {
                        sseStreamer.streamSourceDocumentsEvent(chatId, flatten(res.sourceDocuments))
                    }
                    sourceDocuments = res.sourceDocuments
                }
                if (res.usedTools) {
                    if (sseStreamer) {
                        sseStreamer.streamUsedToolsEvent(chatId, flatten(res.usedTools))
                    }
                    usedTools = res.usedTools
                }
                if (res.artifacts) {
                    if (sseStreamer) {
                        sseStreamer.streamArtifactsEvent(chatId, flatten(res.artifacts))
                    }
                    artifacts = res.artifacts
                }
                // If the tool is set to returnDirect, stream the output to the client
                if (res.usedTools && res.usedTools.length) {
                    let inputTools = nodeData.inputs?.tools
                    inputTools = flatten(inputTools)
                    for (const tool of res.usedTools) {
                        const inputTool = inputTools.find((inputTool: Tool) => inputTool.name === tool.tool)
                        if (inputTool && inputTool.returnDirect && shouldStreamResponse) {
                            sseStreamer.streamTokenEvent(chatId, tool.toolOutput)
                        }
                    }
                }
            } else {
                const allCallbacks = [loggerHandler, ...callbacks]

                // Add detailed streaming handler if enabled
                if (enableDetailedStreaming && customStreamingHandler) {
                    allCallbacks.push(customStreamingHandler)
                }

                const invokeConfig: ICommonObject = {
                    callbacks: allCallbacks,
                    signal: (options.signal as AbortController | undefined)?.signal,
                    metadata: {
                        conversationId,
                        userId,
                        orgId,
                        sessionId
                    }
                }
                res = await executor.invoke({ input }, invokeConfig)
                if (res.sourceDocuments) {
                    sourceDocuments = res.sourceDocuments
                }
                if (res.usedTools) {
                    usedTools = res.usedTools
                }
                if (res.artifacts) {
                    artifacts = res.artifacts
                }
            }
        } catch (e) {
            // Keep partial streamed output and continue so memory / chat history can be persisted
            const abortSignal = (options.signal as AbortController | undefined)?.signal
            if (isAbortError(e, abortSignal)) {
                wasAborted = true
                const partialText =
                    (typeof options.streamState?.text === 'string' && options.streamState.text) || streamHandler?.streamedText || ''
                res = { output: partialText }
            } else {
                throw e
            }
        }

        let output = res?.output
        output = extractOutputFromArray(res?.output)
        output = removeInvalidImageMarkdown(output)

        let outputForHistory = output
        if (res.artifacts && res.artifacts.length > 0) {
            outputForHistory +=
                '\n\n' +
                res.artifacts
                    .filter((z: any) => z.data)
                    .map(
                        (artifact: any) =>
                            `${nodeData.inputs?.baseURL}/api/v1/get-upload-file?chatflowId=${options.chatflowid}&chatId=${
                                options.chatId
                            }&fileName=${artifact.data.replace('FILE-STORAGE::', '')}`
                    )
                    .join('\n')

            //${this.baseURL}/api/v1/get-upload-file?chatflowId=${this.chatflowid}&chatId=" + resp.chatId + "&fileName=" + artifact.data.replace('FILE-STORAGE::', '')
        }

        // Claude 3 Opus tends to spit out <thinking>..</thinking> as well, discard that in final output
        // https://docs.anthropic.com/en/docs/build-with-claude/tool-use#chain-of-thought
        const regexPattern: RegExp = /<thinking>[\s\S]*?<\/thinking>/
        const matches: RegExpMatchArray | null = typeof output === 'string' ? output.match(regexPattern) : null
        if (matches) {
            for (const match of matches) {
                output = output.replace(match, '')
            }
        }

        const usedToolsToSave = (usedTools || []).filter((t: IUsedTool) => t.saveToMemory === true)
        // Prefer runtime session (chatId) so Upstash Redis uses the same key as getChatMessages
        const memorySessionId = this.sessionId || options.chatId
        await memory.addChatMessages(
            [
                {
                    text: input,
                    type: 'userMessage'
                },
                {
                    text: outputForHistory || '[NO DATA]',
                    type: 'apiMessage',
                    ...(usedToolsToSave.length > 0 && { usedTools: usedToolsToSave })
                }
            ],
            memorySessionId
        )

        if (compactionModel && compactionTracker && isCompactableMemory(memory) && memorySessionId) {
            // In the background so the reply isn't held up while the summary is written
            compactMemoryIfNeeded({
                model: compactionModel,
                memory,
                sessionId: memorySessionId,
                tools: flatten(nodeData.inputs?.tools),
                systemMessages: compactionTracker.systemMessages,
                contextTokens: compactionTracker.contextTokens,
                logger: options.logger
            }).catch((error) => options.logger?.error(`[compaction] Session ${memorySessionId}: ${error?.message ?? error}`))
        }

        let finalRes: string | ICommonObject = output

        if (sourceDocuments.length || usedTools.length || artifacts.length) {
            const richRes: ICommonObject = { text: output }
            if (sourceDocuments.length) {
                richRes.sourceDocuments = flatten(sourceDocuments)
            }
            if (usedTools.length) {
                richRes.usedTools = usedTools
            }
            if (artifacts.length) {
                richRes.artifacts = artifacts
            }
            finalRes = richRes
        }

        if (wasAborted) {
            return typeof finalRes === 'object' ? { ...finalRes, aborted: true } : { text: finalRes, aborted: true }
        }

        return finalRes
    }
}

const describeToolForDebug = (entry: unknown) => {
    if (entry == null) return { kind: 'empty' }
    if (typeof entry === 'string') return { kind: 'string', value: entry.slice(0, 160) }
    if (Array.isArray(entry)) return { kind: 'array', length: entry.length }
    if (typeof entry !== 'object') return { kind: typeof entry }

    const tool = entry as {
        name?: unknown
        schema?: { shape?: Record<string, unknown> }
        lc_namespace?: unknown
    }
    const schemaKeys = tool.schema && typeof tool.schema === 'object' && tool.schema.shape ? Object.keys(tool.schema.shape) : undefined
    return {
        kind: entry.constructor?.name ?? 'object',
        name: typeof tool.name === 'string' ? tool.name : undefined,
        nameLength: typeof tool.name === 'string' ? tool.name.length : undefined,
        schemaKeys,
        isLangChainTool: Array.isArray(tool.lc_namespace)
    }
}

const describeBoundToolsForDebug = (bound: unknown): unknown => {
    if (!Array.isArray(bound)) return { kind: bound == null ? 'empty' : typeof bound }
    return bound.map((tool) => {
        if (!tool || typeof tool !== 'object') return { kind: typeof tool }
        const raw = tool as {
            type?: unknown
            name?: unknown
            function?: { name?: unknown; parameters?: { properties?: Record<string, unknown> } }
            functionDeclarations?: { name?: unknown; parameters?: { properties?: Record<string, unknown> } }[]
            input_schema?: { properties?: Record<string, unknown> }
            parameters?: { properties?: Record<string, unknown> }
        }
        if (Array.isArray(raw.functionDeclarations)) {
            return {
                kind: 'functionDeclarations',
                names: raw.functionDeclarations.map((declaration) => ({
                    name: declaration?.name,
                    parameterKeys: declaration?.parameters?.properties ? Object.keys(declaration.parameters.properties) : []
                }))
            }
        }
        const fn = raw.function && typeof raw.function === 'object' ? raw.function : raw
        const properties = fn.parameters?.properties ?? raw.input_schema?.properties ?? raw.parameters?.properties
        return {
            type: raw.type,
            name: fn.name,
            parameterKeys: properties ? Object.keys(properties) : []
        }
    })
}

const resolveChatModel = (value: unknown): BaseChatModel => {
    const models = (Array.isArray(value) ? value : [value]).filter((item) => item && typeof item === 'object') as BaseChatModel[]
    if (!models.length) {
        throw new Error('Tool Agent requires a connected Tool Calling Chat Model.')
    }
    return models[0]
}

const prepareAgent = async (
    nodeData: INodeData,
    options: ICommonObject,
    flowObj: { sessionId?: string; chatId?: string; input?: string }
) => {
    const model = resolveChatModel(nodeData.inputs?.model)
    const maxIterations = nodeData.inputs?.maxIterations as string
    const memory = nodeData.inputs?.memory as FlowiseMemory

    let systemMessage = nodeData.inputs?.systemMessage as string
    let tools = nodeData.inputs?.tools
    const toolsBeforeFlatten = tools
    tools = flatten(tools)
    // Temporary: compare the resolved input with the list passed to bindTools.
    console.log(
        '[tool-agent-debug] prepare',
        JSON.stringify({
            agentId: nodeData.id,
            inputType: Array.isArray(toolsBeforeFlatten) ? 'array' : toolsBeforeFlatten == null ? 'empty' : typeof toolsBeforeFlatten,
            inputCount: Array.isArray(toolsBeforeFlatten) ? toolsBeforeFlatten.length : toolsBeforeFlatten ? 1 : 0,
            flattenedCount: Array.isArray(tools) ? tools.length : 0,
            tools: (Array.isArray(tools) ? tools : []).map(describeToolForDebug)
        })
    )
    const memoryKey = memory.memoryKey ? memory.memoryKey : 'chat_history'
    const inputKey = memory.inputKey ? memory.inputKey : 'input'
    const prependMessages = options?.prependMessages

    systemMessage = transformBracesWithColon(systemMessage)

    let prompt = ChatPromptTemplate.fromMessages([
        ['system', systemMessage],
        new MessagesPlaceholder(memoryKey),
        ['human', `{${inputKey}}`],
        new MessagesPlaceholder('agent_scratchpad')
    ])

    let promptVariables = {}
    const chatPromptTemplate = nodeData.inputs?.chatPromptTemplate as ChatPromptTemplate
    if (chatPromptTemplate && chatPromptTemplate.promptMessages.length) {
        const humanPrompt = chatPromptTemplate.promptMessages[chatPromptTemplate.promptMessages.length - 1]
        const messages = [
            ...chatPromptTemplate.promptMessages.slice(0, -1),
            new MessagesPlaceholder(memoryKey),
            humanPrompt,
            new MessagesPlaceholder('agent_scratchpad')
        ]
        prompt = ChatPromptTemplate.fromMessages(messages)
        if ((chatPromptTemplate as any).promptValues) {
            const promptValuesRaw = (chatPromptTemplate as any).promptValues
            const promptValues = handleEscapeCharacters(promptValuesRaw, true)
            for (const val in promptValues) {
                promptVariables = {
                    ...promptVariables,
                    [val]: () => {
                        return promptValues[val]
                    }
                }
            }
        }
    }

    if (llmSupportsVision(model)) {
        const messageContent = await addImagesToMessages(nodeData, options, model.multiModalOption)

        if (messageContent?.length) {
            // Pop the `agent_scratchpad` MessagePlaceHolder
            let messagePlaceholder = prompt.promptMessages.pop() as MessagesPlaceholder
            if (prompt.promptMessages.at(-1) instanceof HumanMessagePromptTemplate) {
                const lastMessage = prompt.promptMessages.pop() as HumanMessagePromptTemplate
                const template = (lastMessage.prompt as PromptTemplate).template as string
                const msg = HumanMessagePromptTemplate.fromTemplate([
                    ...messageContent,
                    {
                        text: template
                    }
                ])
                msg.inputVariables = lastMessage.inputVariables
                prompt.promptMessages.push(msg)
            }

            // Add the `agent_scratchpad` MessagePlaceHolder back
            prompt.promptMessages.push(messagePlaceholder)
        }
    }

    if (model.bindTools === undefined) {
        throw new Error(`This agent requires that the "bindTools()" method be implemented on the input model.`)
    }

    const modelWithTools = model.bindTools(tools)
    const boundModel = modelWithTools as {
        defaultOptions?: { tools?: unknown }
        config?: { tools?: unknown }
        kwargs?: { tools?: unknown }
        bound?: { defaultOptions?: { tools?: unknown }; kwargs?: { tools?: unknown } }
    }
    const boundTools =
        boundModel?.defaultOptions?.tools ??
        boundModel?.config?.tools ??
        boundModel?.kwargs?.tools ??
        boundModel?.bound?.defaultOptions?.tools ??
        boundModel?.bound?.kwargs?.tools
    console.log(
        '[tool-agent-debug] bound',
        JSON.stringify({
            agentId: nodeData.id,
            model: model.constructor?.name,
            boundModel: modelWithTools?.constructor?.name,
            bound: describeBoundToolsForDebug(boundTools)
        })
    )

    const runnableAgent = RunnableSequence.from([
        {
            [inputKey]: (i: { input: string; steps: ToolsAgentStep[] }) => i.input,
            agent_scratchpad: (i: { input: string; steps: ToolsAgentStep[] }) => formatToOpenAIToolMessages(i.steps),
            [memoryKey]: async (_: { input: string; steps: ToolsAgentStep[] }) => {
                const memorySessionId = flowObj?.sessionId || flowObj?.chatId
                const messages = ((await memory.getChatMessages(memorySessionId, true, prependMessages)) as BaseMessage[]) ?? []
                return modelAcceptsCompactionBlocks(model) ? messages : replaceCompactionBlocksWithText(messages)
            },
            ...promptVariables
        },
        prompt,
        modelWithTools.withConfig({ tags: [COMPACTION_MODEL_TAG] }),
        new ToolCallingAgentOutputParser()
    ])

    const executor = AgentExecutor.fromAgentAndTools({
        agent: runnableAgent,
        tools,
        sessionId: flowObj?.sessionId || flowObj?.chatId,
        chatId: flowObj?.chatId,
        input: flowObj?.input,
        verbose: process.env.DEBUG === 'true' ? true : false,
        maxIterations: maxIterations ? parseFloat(maxIterations) : undefined,
        handleParsingErrors: (e) => `Invalid tool input: ${e.message}. Please fix the arguments and try again.`
    })

    return executor
}

module.exports = { nodeClass: ToolAgent_Agents }
