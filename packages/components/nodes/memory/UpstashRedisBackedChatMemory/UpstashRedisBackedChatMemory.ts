import { Redis } from '@upstash/redis'
import { BufferMemory, BufferMemoryInput } from '@langchain/classic/memory'
import { UpstashRedisChatMessageHistory } from '@langchain/community/stores/message/upstash_redis'
import { mapStoredMessageToChatMessage, HumanMessage, StoredMessage, BaseMessage } from '@langchain/core/messages'
import { FlowiseMemory, IMessage, INode, INodeData, INodeParams, MemoryMethods } from '../../../src/Interface'
import {
    convertBaseMessagetoIMessage,
    getBaseClasses,
    getCredentialData,
    getCredentialParam,
    mapChatMessageToBaseMessage,
    buildToolCallMessagesForMemory
} from '../../../src/utils'
import { ICommonObject } from '../../../src/Interface'
import { CompactableMemory } from '../../../src/compaction'

class UpstashRedisBackedChatMemory_Memory implements INode {
    label: string
    name: string
    version: number
    description: string
    type: string
    icon: string
    category: string
    baseClasses: string[]
    credential: INodeParams
    inputs: INodeParams[]

    constructor() {
        this.label = 'Upstash Redis-Backed Chat Memory'
        this.name = 'upstashRedisBackedChatMemory'
        this.version = 2.0
        this.type = 'UpstashRedisBackedChatMemory'
        this.icon = 'upstash.svg'
        this.category = 'Memory'
        this.description = 'Summarizes the conversation and stores the memory in Upstash Redis server'
        this.baseClasses = [this.type, ...getBaseClasses(BufferMemory)]
        this.credential = {
            label: 'Connect Credential',
            name: 'credential',
            type: 'credential',
            description: 'Configure password authentication on your upstash redis instance',
            credentialNames: ['upstashRedisMemoryApi']
        }
        this.inputs = [
            {
                label: 'Upstash Redis REST URL',
                name: 'baseURL',
                type: 'string',
                placeholder: 'https://<your-url>.upstash.io'
            },
            {
                label: 'Session Id',
                name: 'sessionId',
                type: 'string',
                description:
                    'If not specified, a random id will be used. Learn <a target="_blank" href="https://docs.flowiseai.com/memory/long-term-memory#ui-and-embedded-chat">more</a>',
                default: '',
                additionalParams: true,
                optional: true
            },
            {
                label: 'Session Timeouts',
                name: 'sessionTTL',
                type: 'number',
                description: 'Seconds till a session expires. If not specified, the session will never expire.',
                additionalParams: true,
                optional: true
            },
            {
                label: 'Memory Key',
                name: 'memoryKey',
                type: 'string',
                default: 'chat_history',
                additionalParams: true
            }
        ]
    }

    async init(nodeData: INodeData, _: string, options: ICommonObject): Promise<any> {
        return initalizeUpstashRedis(nodeData, options)
    }
}

const initalizeUpstashRedis = async (nodeData: INodeData, options: ICommonObject): Promise<BufferMemory> => {
    const baseURL = nodeData.inputs?.baseURL as string
    const sessionId = nodeData.inputs?.sessionId as string
    const memoryKey = nodeData.inputs?.memoryKey as string
    const _sessionTTL = nodeData.inputs?.sessionTTL as string
    const sessionTTL = _sessionTTL ? parseInt(_sessionTTL, 10) : undefined

    const credentialData = await getCredentialData(nodeData.credential ?? '', options)
    const upstashRestToken = getCredentialParam('upstashRestToken', credentialData, nodeData)

    const client = new Redis({
        url: baseURL,
        token: upstashRestToken
    })

    const redisChatMessageHistory = new UpstashRedisChatMessageHistory({
        sessionId,
        sessionTTL,
        client
    })
    const orgId = options.orgId as string
    const memory = new BufferMemoryExtended({
        memoryKey: memoryKey ?? 'chat_history',
        chatHistory: redisChatMessageHistory,
        sessionId,
        sessionTTL,
        redisClient: client,
        orgId
    })

    return memory
}

/**
 * KEYS[1] = session list, ARGV = count, expected length, serialized message.
 * Atomic so messages pushed while the summary was written stay after it.
 */
const REPLACE_OLDEST_SCRIPT = `
local len = redis.call('LLEN', KEYS[1])
local count = tonumber(ARGV[1])
if len < tonumber(ARGV[2]) or len < count then return 0 end
local keep = len - count
if keep == 0 then
    redis.call('DEL', KEYS[1])
else
    redis.call('LTRIM', KEYS[1], 0, keep - 1)
end
redis.call('RPUSH', KEYS[1], ARGV[3])
return 1
`

interface BufferMemoryExtendedInput {
    redisClient: Redis
    sessionId: string
    orgId: string
    sessionTTL?: number
}

class BufferMemoryExtended extends FlowiseMemory implements MemoryMethods, CompactableMemory {
    sessionId = ''
    orgId = ''
    redisClient: Redis
    sessionTTL?: number

    constructor(fields: BufferMemoryInput & BufferMemoryExtendedInput) {
        super(fields)
        this.sessionId = fields.sessionId
        this.redisClient = fields.redisClient
        this.sessionTTL = fields.sessionTTL
        this.orgId = fields.orgId
    }

    async getChatMessages(
        overrideSessionId = '',
        returnBaseMessages = false,
        prependMessages?: IMessage[]
    ): Promise<IMessage[] | BaseMessage[]> {
        if (!this.redisClient) return []

        const id = overrideSessionId ? overrideSessionId : this.sessionId
        const rawStoredMessages: StoredMessage[] = await this.redisClient.lrange<StoredMessage>(id, 0, -1)
        const orderedMessages = rawStoredMessages.reverse()
        const previousMessages = orderedMessages.filter((x): x is StoredMessage => x.type !== undefined && x.data.content !== undefined)
        const baseMessages: BaseMessage[] = previousMessages.map(mapStoredMessageToChatMessage)
        if (prependMessages?.length) {
            baseMessages.unshift(...(await mapChatMessageToBaseMessage(prependMessages, this.orgId)))
        }
        return returnBaseMessages ? baseMessages : convertBaseMessagetoIMessage(baseMessages)
    }

    async addChatMessages(msgArray: import('../../../src/Interface').ChatMessageInput[], overrideSessionId = ''): Promise<void> {
        if (!this.redisClient) return

        const id = overrideSessionId ? overrideSessionId : this.sessionId
        const input = msgArray.find((msg) => msg.type === 'userMessage')
        const output = msgArray.find((msg) => msg.type === 'apiMessage')

        if (input) {
            const newInputMessage = new HumanMessage(input.text)
            const messageToAdd = [newInputMessage].map((msg) => msg.toDict())
            await this.redisClient.lpush(id, JSON.stringify(messageToAdd[0]))
            if (this.sessionTTL) await this.redisClient.expire(id, this.sessionTTL)
        }

        if (output) {
            const usedTools = output.usedTools && output.usedTools.length > 0 ? output.usedTools : []
            const messagesToStore = buildToolCallMessagesForMemory(output.text, usedTools)
            // Push in chronological order (tool_calls, then tool responses, then final content) so that
            // after lpush the list is [content, ...toolMsgs, aiToolCalls, ...] and reverse() gives correct order
            for (let i = 0; i < messagesToStore.length; i++) {
                await this.redisClient.lpush(id, JSON.stringify(messagesToStore[i].toDict()))
            }
            if (this.sessionTTL) await this.redisClient.expire(id, this.sessionTTL)
        }
    }

    async replaceOldestMessages(count: number, message: BaseMessage, expectedLength: number, overrideSessionId = ''): Promise<boolean> {
        if (!this.redisClient || count <= 0) return false

        const id = overrideSessionId ? overrideSessionId : this.sessionId
        // The list is newest-first (lpush), so the oldest messages sit at the tail
        const replaced = await this.redisClient.eval<[number, number, string], number>(
            REPLACE_OLDEST_SCRIPT,
            [id],
            [count, expectedLength, JSON.stringify(message.toDict())]
        )
        if (replaced === 1 && this.sessionTTL) await this.redisClient.expire(id, this.sessionTTL)
        return replaced === 1
    }

    async clearChatMessages(overrideSessionId = ''): Promise<void> {
        if (!this.redisClient) return

        const id = overrideSessionId ? overrideSessionId : this.sessionId
        await this.redisClient.del(id)
        await this.clear()
    }
}

module.exports = { nodeClass: UpstashRedisBackedChatMemory_Memory }
