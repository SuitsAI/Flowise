import { selectToolAgentChatModel } from '../../src/utils/selectToolAgentChatModel'

const node = (id: string, name: string, inputs: Record<string, unknown> = {}) => ({
    id,
    data: {
        id,
        name,
        label: name === 'toolAgent' ? 'Tool Agent' : name,
        category: name === 'toolAgent' ? 'Agents' : name === 'cache' ? 'Cache' : 'Chat Models',
        inputs
    }
})

const modelEdge = (source: string, target: string) => ({
    id: `${source}->${target}:model`,
    source,
    target,
    sourceHandle: `${source}-output-${source}-BaseChatModel`,
    targetHandle: `${target}-input-model-BaseChatModel`
})

const cacheEdge = (source: string, target: string) => ({
    id: `${source}->${target}:cache`,
    source,
    target,
    sourceHandle: `${source}-output-${source}-BaseCache`,
    targetHandle: `${target}-input-cache-BaseCache`
})

const toolEdge = (source: string, target: string) => ({
    id: `${source}->${target}:tool`,
    source,
    target,
    sourceHandle: `${source}-output-${source}-Tool`,
    targetHandle: `${target}-input-tools-Tool`
})

const enabledOverride = {
    'Tool Agent': [{ name: 'defaultModel', enabled: true }]
}

const enabledToolOverride = {
    'Tool Agent': [{ name: 'disabledTools', enabled: true }]
}

const flow = () => ({
    nodes: [
        node('chatOpenAI_0', 'chatOpenAI', { modelName: 'gpt-4o-mini' }),
        node('chatAnthropic_0', 'chatAnthropic', { modelName: 'claude-3-5-sonnet' }),
        node('cacheOpenAI_0', 'cache'),
        node('cacheAnthropic_0', 'cache'),
        node('toolAgent_0', 'toolAgent', {
            model: ['{{chatOpenAI_0.data.instance}}', '{{chatAnthropic_0.data.instance}}'],
            defaultModel: 'chatOpenAI_0'
        })
    ],
    edges: [
        cacheEdge('cacheOpenAI_0', 'chatOpenAI_0'),
        cacheEdge('cacheAnthropic_0', 'chatAnthropic_0'),
        modelEdge('chatOpenAI_0', 'toolAgent_0'),
        modelEdge('chatAnthropic_0', 'toolAgent_0')
    ]
})

describe('selectToolAgentChatModel', () => {
    it('uses the override and removes the unused model and its cache', () => {
        const { nodes, edges } = flow()
        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { defaultModel: { toolAgent_0: 'chatAnthropic_0' } },
            apiOverrideStatus: true,
            nodeOverrides: enabledOverride
        })

        expect(selected.nodes.map((item) => item.id)).toEqual(['chatAnthropic_0', 'cacheAnthropic_0', 'toolAgent_0'])
        expect(selected.edges.map((item) => item.id)).toEqual(['cacheAnthropic_0->chatAnthropic_0:cache', 'chatAnthropic_0->toolAgent_0:model'])
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.model).toBe('{{chatAnthropic_0.data.instance}}')
        expect(nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.model).toEqual([
            '{{chatOpenAI_0.data.instance}}',
            '{{chatAnthropic_0.data.instance}}'
        ])
    })

    it('uses the saved default when override config is absent', () => {
        const { nodes, edges } = flow()
        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.map((item) => item.id)).toEqual(['chatOpenAI_0', 'cacheOpenAI_0', 'toolAgent_0'])
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.model).toBe('{{chatOpenAI_0.data.instance}}')
    })

    it('uses the first connected model when no default is saved', () => {
        const { nodes, edges } = flow()
        const agent = nodes.find((item) => item.id === 'toolAgent_0')
        if (agent) agent.data.inputs.defaultModel = ''

        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.map((item) => item.id)).toContain('chatOpenAI_0')
        expect(selected.nodes.map((item) => item.id)).not.toContain('chatAnthropic_0')
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.model).toBe('{{chatOpenAI_0.data.instance}}')
    })

    it('rejects an override for a model that is not connected', () => {
        const { nodes, edges } = flow()

        expect(() =>
            selectToolAgentChatModel({
                nodes,
                edges,
                overrideConfig: { defaultModel: { toolAgent_0: 'chatMistral_0' } },
                apiOverrideStatus: true,
                nodeOverrides: enabledOverride
            })
        ).toThrow('chatMistral_0')
    })

    it('rejects a saved default that is not connected when several models are', () => {
        const { nodes, edges } = flow()
        const agent = nodes.find((item) => item.id === 'toolAgent_0')
        if (agent) agent.data.inputs.defaultModel = 'chatMistral_0'

        expect(() => selectToolAgentChatModel({ nodes, edges })).toThrow('chatMistral_0')
    })

    it('keeps a single connected model when the saved default is stale', () => {
        const nodes = [
            node('chatOpenAI_0', 'chatOpenAI'),
            node('toolAgent_0', 'toolAgent', {
                model: '{{chatOpenAI_0.data.instance}}',
                defaultModel: 'chatAnthropic_0'
            })
        ]
        const edges = [modelEdge('chatOpenAI_0', 'toolAgent_0')]

        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.map((item) => item.id)).toEqual(['chatOpenAI_0', 'toolAgent_0'])
        expect(selected.edges).toHaveLength(1)
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.model).toBe('{{chatOpenAI_0.data.instance}}')
    })

    it('leaves an older single-model flow unchanged', () => {
        const nodes = [
            node('chatOpenAI_0', 'chatOpenAI'),
            node('toolAgent_0', 'toolAgent', { model: '{{chatOpenAI_0.data.instance}}' })
        ]
        const edges = [modelEdge('chatOpenAI_0', 'toolAgent_0')]

        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes).toBe(nodes)
        expect(selected.edges).toBe(edges)
    })

    it('ignores an override when the field is not enabled', () => {
        const { nodes, edges } = flow()
        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { defaultModel: { toolAgent_0: 'chatAnthropic_0' } },
            apiOverrideStatus: true,
            nodeOverrides: { 'Tool Agent': [{ name: 'defaultModel', enabled: false }] }
        })

        expect(selected.nodes.map((item) => item.id)).toContain('chatOpenAI_0')
        expect(selected.nodes.map((item) => item.id)).not.toContain('chatAnthropic_0')
    })

    it('keeps a model that is still connected outside the unused agent input', () => {
        const { nodes, edges } = flow()
        nodes.push(node('moderation_0', 'simplePromptModeration'))
        edges.push({
            id: 'chatOpenAI_0->moderation_0',
            source: 'chatOpenAI_0',
            target: 'moderation_0',
            sourceHandle: 'chatOpenAI_0-output-chatOpenAI_0-BaseChatModel',
            targetHandle: 'moderation_0-input-model-BaseChatModel'
        })

        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { defaultModel: 'chatAnthropic_0' },
            apiOverrideStatus: true,
            nodeOverrides: enabledOverride
        })

        expect(selected.nodes.map((item) => item.id)).toEqual(
            expect.arrayContaining(['chatOpenAI_0', 'cacheOpenAI_0', 'chatAnthropic_0', 'moderation_0', 'toolAgent_0'])
        )
        expect(selected.edges.map((item) => item.id)).not.toContain('chatOpenAI_0->toolAgent_0:model')
        expect(selected.edges.map((item) => item.id)).toContain('chatOpenAI_0->moderation_0')
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.model).toBe('{{chatAnthropic_0.data.instance}}')
    })
})

const toolFlow = () => ({
    nodes: [
        node('chatOpenAI_0', 'chatOpenAI'),
        node('calculator_0', 'calculator'),
        node('requestsGet_0', 'requestsGet'),
        node('calculatorInput_0', 'customFunction'),
        node('toolAgent_0', 'toolAgent', {
            model: '{{chatOpenAI_0.data.instance}}',
            tools: ['{{calculator_0.data.instance}}', '{{requestsGet_0.data.instance}}'],
            disabledTools: 'calculator_0'
        })
    ],
    edges: [
        modelEdge('chatOpenAI_0', 'toolAgent_0'),
        toolEdge('calculator_0', 'toolAgent_0'),
        toolEdge('requestsGet_0', 'toolAgent_0'),
        {
            id: 'calculatorInput_0->calculator_0',
            source: 'calculatorInput_0',
            target: 'calculator_0',
            sourceHandle: 'calculatorInput_0-output-calculatorInput_0-string',
            targetHandle: 'calculator_0-input-input-string'
        }
    ]
})

describe('selectToolAgentChatModel disabled tools', () => {
    it('turns off the saved tools and nodes that only feed them', () => {
        const { nodes, edges } = toolFlow()
        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.map((item) => item.id)).toEqual(['chatOpenAI_0', 'requestsGet_0', 'toolAgent_0'])
        expect(selected.edges.map((item) => item.id)).not.toContain('calculator_0->toolAgent_0:tool')
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual(['{{requestsGet_0.data.instance}}'])
        expect(nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual([
            '{{calculator_0.data.instance}}',
            '{{requestsGet_0.data.instance}}'
        ])
    })

    it('replaces the saved list with the override', () => {
        const { nodes, edges } = toolFlow()
        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { disabledTools: { toolAgent_0: 'requestsGet_0' } },
            apiOverrideStatus: true,
            nodeOverrides: enabledToolOverride
        })

        expect(selected.nodes.map((item) => item.id)).toContain('calculator_0')
        expect(selected.nodes.map((item) => item.id)).not.toContain('requestsGet_0')
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual(['{{calculator_0.data.instance}}'])
    })

    it('accepts a comma-separated string or an array', () => {
        const { nodes, edges } = toolFlow()
        const fromString = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { disabledTools: 'calculator_0, requestsGet_0' },
            apiOverrideStatus: true,
            nodeOverrides: enabledToolOverride
        })
        const fromArray = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { disabledTools: ['calculator_0', 'requestsGet_0'] },
            apiOverrideStatus: true,
            nodeOverrides: enabledToolOverride
        })

        expect(fromString.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual([])
        expect(fromArray.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual([])
        expect(fromString.nodes.map((item) => item.id)).not.toContain('calculator_0')
        expect(fromArray.nodes.map((item) => item.id)).not.toContain('requestsGet_0')
    })

    it('clears the saved list when the override is empty', () => {
        const { nodes, edges } = toolFlow()
        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { disabledTools: '' },
            apiOverrideStatus: true,
            nodeOverrides: enabledToolOverride
        })

        expect(selected.nodes.map((item) => item.id)).toEqual(nodes.map((item) => item.id))
        expect(selected.edges).toHaveLength(edges.length)
    })

    it('rejects a tool id that is not connected', () => {
        const { nodes, edges } = toolFlow()

        expect(() =>
            selectToolAgentChatModel({
                nodes,
                edges,
                overrideConfig: { disabledTools: { toolAgent_0: 'serpApi_0' } },
                apiOverrideStatus: true,
                nodeOverrides: enabledToolOverride
            })
        ).toThrow('serpApi_0')
    })

    it('ignores the override when Disabled Tools is not enabled', () => {
        const { nodes, edges } = toolFlow()
        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: { disabledTools: 'requestsGet_0' },
            apiOverrideStatus: true,
            nodeOverrides: { 'Tool Agent': [{ name: 'disabledTools', enabled: false }] }
        })

        expect(selected.nodes.map((item) => item.id)).toContain('requestsGet_0')
        expect(selected.nodes.map((item) => item.id)).not.toContain('calculator_0')
    })

    it('adds a connected tool that is missing from the tools input', () => {
        const { nodes, edges } = toolFlow()
        const agent = nodes.find((item) => item.id === 'toolAgent_0')
        if (agent) {
            agent.data.inputs.disabledTools = ''
            agent.data.inputs.tools = ['{{requestsGet_0.data.instance}}']
        }

        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual([
            '{{requestsGet_0.data.instance}}',
            '{{calculator_0.data.instance}}'
        ])
        expect(selected.nodes.map((item) => item.id)).toContain('calculator_0')
    })

    it('does not add back a tool that Disabled Tools turned off', () => {
        const { nodes, edges } = toolFlow()
        const agent = nodes.find((item) => item.id === 'toolAgent_0')
        if (agent) agent.data.inputs.tools = ['{{requestsGet_0.data.instance}}']

        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual(['{{requestsGet_0.data.instance}}'])
        expect(selected.nodes.map((item) => item.id)).not.toContain('calculator_0')
    })

    it('keeps a disabled tool that is still connected somewhere else', () => {
        const { nodes, edges } = toolFlow()
        nodes.push(node('otherAgent_0', 'toolAgent', { tools: ['{{calculator_0.data.instance}}'] }))
        edges.push(toolEdge('calculator_0', 'otherAgent_0'))

        const selected = selectToolAgentChatModel({ nodes, edges })

        expect(selected.nodes.map((item) => item.id)).toContain('calculator_0')
        expect(selected.edges.map((item) => item.id)).not.toContain('calculator_0->toolAgent_0:tool')
        expect(selected.edges.map((item) => item.id)).toContain('calculator_0->otherAgent_0:tool')
        expect(selected.nodes.find((item) => item.id === 'toolAgent_0')?.data.inputs.tools).toEqual(['{{requestsGet_0.data.instance}}'])
    })

    it('selects the chat model and turns off tools in the same request', () => {
        const { nodes, edges } = flow()
        nodes.push(node('calculator_0', 'calculator'), node('requestsGet_0', 'requestsGet'))
        const agent = nodes.find((item) => item.id === 'toolAgent_0')
        if (agent) {
            agent.data.inputs.tools = ['{{calculator_0.data.instance}}', '{{requestsGet_0.data.instance}}']
        }
        edges.push(toolEdge('calculator_0', 'toolAgent_0'), toolEdge('requestsGet_0', 'toolAgent_0'))

        const selected = selectToolAgentChatModel({
            nodes,
            edges,
            overrideConfig: {
                defaultModel: { toolAgent_0: 'chatAnthropic_0' },
                disabledTools: { toolAgent_0: 'calculator_0' }
            },
            apiOverrideStatus: true,
            nodeOverrides: {
                'Tool Agent': [
                    { name: 'defaultModel', enabled: true },
                    { name: 'disabledTools', enabled: true }
                ]
            }
        })

        expect(selected.nodes.map((item) => item.id)).toContain('chatAnthropic_0')
        expect(selected.nodes.map((item) => item.id)).not.toContain('chatOpenAI_0')
        expect(selected.nodes.map((item) => item.id)).not.toContain('calculator_0')
        expect(selected.nodes.map((item) => item.id)).toContain('requestsGet_0')
        const updatedAgent = selected.nodes.find((item) => item.id === 'toolAgent_0')
        expect(updatedAgent?.data.inputs.model).toBe('{{chatAnthropic_0.data.instance}}')
        expect(updatedAgent?.data.inputs.tools).toEqual(['{{requestsGet_0.data.instance}}'])
    })
})
