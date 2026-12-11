import { StatusCodes } from 'http-status-codes'
import { InternalFlowiseError } from '../errors/internalFlowiseError'

type NodeOverrides = {
    [key: string]: {
        name: string
        enabled?: boolean
        [key: string]: any
    }[]
}

const TOOL_AGENT_NAME = 'toolAgent'
const MODEL_INPUT = 'model'
const TOOLS_INPUT = 'tools'

type FlowNode = {
    id: string
    data: {
        name?: string
        label?: string
        inputs?: Record<string, unknown>
        [key: string]: any
    }
    [key: string]: any
}

type FlowEdge = {
    id?: string
    source: string
    target: string
    sourceHandle?: string
    targetHandle?: string
    [key: string]: any
}

const isToolAgentInputEdge = (edge: FlowEdge, agentId: string, inputName: string): boolean => {
    return edge.target === agentId && typeof edge.targetHandle === 'string' && edge.targetHandle.includes(`-input-${inputName}-`)
}

const instanceReference = (nodeId: string) => `{{${nodeId}.data.instance}}`

const readRequestedModel = (
    node: FlowNode,
    overrideConfig: Record<string, any> | undefined,
    apiOverrideStatus: boolean,
    nodeOverrides: NodeOverrides
): string | undefined => {
    if (!apiOverrideStatus || !overrideConfig) return undefined

    const enabled = nodeOverrides[node.data?.label ?? '']?.some((param) => param.name === 'defaultModel' && param.enabled)
    if (!enabled) return undefined

    const value = overrideConfig.defaultModel
    if (typeof value === 'string') {
        const trimmed = value.trim()
        return trimmed || undefined
    }
    if (value && typeof value === 'object' && !Array.isArray(value)) {
        const nodeValue = value[node.id]
        if (typeof nodeValue === 'string') {
            const trimmed = nodeValue.trim()
            return trimmed || undefined
        }
    }
    return undefined
}

const parseToolIds = (value: unknown): string[] => {
    const ids: string[] = []
    const push = (entry: unknown) => {
        if (typeof entry !== 'string') return
        for (const part of entry.split(/[\s,]+/)) {
            if (part) ids.push(part)
        }
    }
    if (Array.isArray(value)) {
        value.forEach(push)
    } else {
        push(value)
    }
    return [...new Set(ids)]
}

const readDisabledTools = (
    node: FlowNode,
    overrideConfig: Record<string, any> | undefined,
    apiOverrideStatus: boolean,
    nodeOverrides: NodeOverrides
): string[] | undefined => {
    if (!apiOverrideStatus || !overrideConfig) return undefined

    const enabled = nodeOverrides[node.data?.label ?? '']?.some((param) => param.name === 'disabledTools' && param.enabled)
    if (!enabled) return undefined

    const value = overrideConfig.disabledTools
    if (value == null) return undefined
    if (typeof value === 'string' || Array.isArray(value)) return parseToolIds(value)
    if (typeof value === 'object') {
        if (!Object.prototype.hasOwnProperty.call(value, node.id)) return undefined
        return parseToolIds(value[node.id])
    }
    return undefined
}

const connectedSourceIds = (edges: FlowEdge[]): string[] => {
    const ids: string[] = []
    for (const edge of edges) {
        if (!ids.includes(edge.source)) ids.push(edge.source)
    }
    return ids
}

const toolReferenceId = (value: string): string | undefined => {
    const match = value.match(/^\{\{(.+)\.data\.instance\}\}$/)
    return match?.[1]
}

/**
 * The canvas can keep a tool edge after the matching `{{nodeId.data.instance}}`
 * entry is missing from inputs.tools. Bind every remaining edge, and drop
 * references whose edge was removed.
 */
const toolRefsForEdges = (existing: unknown, connectedToolIds: string[]): string[] => {
    const connected = new Set(connectedToolIds)
    const current = Array.isArray(existing) ? existing : existing ? [existing] : []
    const next = current.filter((item) => {
        if (typeof item !== 'string') return true
        const toolId = toolReferenceId(item)
        return !toolId || connected.has(toolId)
    }) as string[]
    for (const toolId of connectedToolIds) {
        const reference = instanceReference(toolId)
        if (!next.includes(reference)) next.push(reference)
    }
    return next
}

const sameToolRefs = (existing: unknown, next: string[]): boolean => {
    const current = Array.isArray(existing) ? existing : existing ? [existing] : []
    return current.length === next.length && current.every((item, index) => item === next[index])
}

/**
 * Prepare each Tool Agent before the flow graph is built.
 * One chat model is kept, and tools listed in Disabled Tools are removed.
 * Every remaining tool edge is written back into inputs.tools.
 * Unused model and tool nodes, and nodes that only feed them, are not initialized.
 */
export const selectToolAgentChatModel = <TNode extends FlowNode, TEdge extends FlowEdge>({
    nodes,
    edges,
    overrideConfig,
    apiOverrideStatus = false,
    nodeOverrides = {}
}: {
    nodes: TNode[]
    edges: TEdge[]
    overrideConfig?: Record<string, any>
    apiOverrideStatus?: boolean
    nodeOverrides?: NodeOverrides
}): { nodes: TNode[]; edges: TEdge[] } => {
    const agents = nodes.filter((node) => node.data?.name === TOOL_AGENT_NAME)
    if (!agents.length) return { nodes, edges }

    const selectedByAgent = new Map<string, string>()
    const disabledByAgent = new Map<string, string[]>()
    const toolsByAgent = new Map<string, string[]>()
    const dropEdges = new Set<TEdge>()

    for (const agent of agents) {
        const modelEdges = edges.filter((edge) => isToolAgentInputEdge(edge, agent.id, MODEL_INPUT))
        if (modelEdges.length) {
            const connectedIds = connectedSourceIds(modelEdges)

            const requested = readRequestedModel(agent, overrideConfig, apiOverrideStatus, nodeOverrides)
            const savedDefault = typeof agent.data.inputs?.defaultModel === 'string' ? agent.data.inputs.defaultModel.trim() : ''

            let selected = ''
            if (requested) {
                if (!connectedIds.includes(requested)) {
                    throw new InternalFlowiseError(
                        StatusCodes.BAD_REQUEST,
                        `Tool Agent (${agent.id}) chat model "${requested}" is not connected. Connected models: ${connectedIds.join(', ')}`
                    )
                }
                selected = requested
            } else if (savedDefault && connectedIds.includes(savedDefault)) {
                selected = savedDefault
            } else if (savedDefault && connectedIds.length > 1) {
                throw new InternalFlowiseError(
                    StatusCodes.BAD_REQUEST,
                    `Tool Agent (${agent.id}) default chat model "${savedDefault}" is not connected. Connected models: ${connectedIds.join(', ')}`
                )
            } else {
                selected = connectedIds[0]
            }

            selectedByAgent.set(agent.id, selected)
            if (connectedIds.length > 1) {
                for (const edge of modelEdges) {
                    if (edge.source !== selected) dropEdges.add(edge)
                }
            }
        }

        const toolEdges = edges.filter((edge) => isToolAgentInputEdge(edge, agent.id, TOOLS_INPUT))
        const connectedToolIds = connectedSourceIds(toolEdges)
        const requestedTools = readDisabledTools(agent, overrideConfig, apiOverrideStatus, nodeOverrides)
        const savedTools = requestedTools === undefined ? parseToolIds(agent.data.inputs?.disabledTools) : requestedTools
        const activeToolIds = connectedToolIds.filter((toolId) => !savedTools.includes(toolId))
        const nextToolRefs = toolRefsForEdges(agent.data.inputs?.tools, activeToolIds)
        if (!sameToolRefs(agent.data.inputs?.tools, nextToolRefs)) {
            toolsByAgent.set(agent.id, nextToolRefs)
        }
        if (!savedTools.length) continue

        const unknown = savedTools.filter((toolId) => !connectedToolIds.includes(toolId))
        if (unknown.length) {
            throw new InternalFlowiseError(
                StatusCodes.BAD_REQUEST,
                `Tool Agent (${agent.id}) tool "${unknown.join(', ')}" is not connected. Connected tools: ${connectedToolIds.join(', ') || 'none'}`
            )
        }

        disabledByAgent.set(agent.id, savedTools)
        for (const edge of toolEdges) {
            if (savedTools.includes(edge.source)) dropEdges.add(edge)
        }
    }

    if (!selectedByAgent.size && !disabledByAgent.size && !toolsByAgent.size) return { nodes, edges }

    const nextNodes = nodes.map((node) => {
        const selected = selectedByAgent.get(node.id)
        const nextTools = toolsByAgent.get(node.id)
        if (!selected && !nextTools) return node

        const nextInputs = { ...node.data.inputs }
        let changed = false
        if (selected) {
            const reference = instanceReference(selected)
            if (node.data.inputs?.model !== reference) {
                nextInputs.model = reference
                changed = true
            }
        }
        if (nextTools) {
            nextInputs.tools = nextTools
            changed = true
        }
        if (!changed) return node
        return {
            ...node,
            data: {
                ...node.data,
                inputs: nextInputs
            }
        }
    })

    if (!dropEdges.size) {
        const changed = nextNodes.some((node, index) => node !== nodes[index])
        return changed ? { nodes: nextNodes, edges } : { nodes, edges }
    }

    const dropNodeIds = new Set<string>()
    for (const sourceId of new Set([...dropEdges].map((edge) => edge.source))) {
        const keptOutgoing = edges.some((edge) => edge.source === sourceId && !dropEdges.has(edge))
        if (!keptOutgoing) dropNodeIds.add(sourceId)
    }

    let grew = true
    while (grew) {
        grew = false
        for (const node of nodes) {
            if (dropNodeIds.has(node.id)) continue
            const outgoing = edges.filter((edge) => edge.source === node.id)
            if (!outgoing.length) continue
            if (outgoing.every((edge) => dropNodeIds.has(edge.target))) {
                dropNodeIds.add(node.id)
                grew = true
            }
        }
    }

    return {
        nodes: nextNodes.filter((node) => !dropNodeIds.has(node.id)),
        edges: edges.filter((edge) => !dropEdges.has(edge) && !dropNodeIds.has(edge.source) && !dropNodeIds.has(edge.target))
    }
}
