import {
    buildThinkingConfig,
    rejectsSamplingParams,
    requiresAdaptiveThinkingApi,
    requiresAlwaysOnThinking,
    requiresBetweenToolsThinking,
    stripSamplingParams,
    supportsCompaction,
    supportsEffort,
    supportsServerSideFallback
} from './anthropicModelCompat'

describe('anthropicModelCompat', () => {
    describe('rejectsSamplingParams', () => {
        it.each([
            'claude-fable-5-2',
            'claude-sonnet-5-6',
            'claude-sonnet-5-5',
            'claude-sonnet-5',
            'claude-opus-5-6',
            'claude-opus-5-5',
            'claude-opus-5',
            'claude-haiku-5-5',
            'claude-opus-4-8',
            'claude-opus-4-7',
            'claude-opus-4-7-20251101'
        ])('returns true for %s', (model) => {
            expect(rejectsSamplingParams(model)).toBe(true)
        })

        it.each([
            'claude-sonnet-4-6',
            'claude-sonnet-4-5',
            'claude-opus-4-6',
            'claude-haiku-4-5',
            'claude-3-haiku',
            'claude-3-5-sonnet-latest'
        ])('returns false for %s', (model) => {
            expect(rejectsSamplingParams(model)).toBe(false)
        })
    })

    describe('supportsServerSideFallback', () => {
        it.each([
            'claude-fable-5',
            'claude-fable-5-1',
            'claude-fable-5-2',
            'claude-opus-5',
            'claude-opus-5-5',
            'claude-opus-5-5-20250929',
            'claude-opus-5-6',
            'claude-sonnet-5-5',
            'claude-sonnet-5-6'
        ])('returns true for %s', (model) => {
            expect(supportsServerSideFallback(model)).toBe(true)
        })

        it.each(['claude-sonnet-5', 'claude-haiku-5-5', 'claude-opus-4-8', 'claude-sonnet-4-6', 'claude-3-haiku'])(
            'returns false for %s',
            (model) => {
                expect(supportsServerSideFallback(model)).toBe(false)
            }
        )
    })

    describe('supportsCompaction', () => {
        it.each([
            'claude-fable-5-2',
            'claude-mythos-5',
            'claude-opus-5-6',
            'claude-opus-5-5',
            'claude-opus-4-6',
            'claude-opus-4-8-20260101',
            'claude-sonnet-5-6',
            'claude-sonnet-5-5',
            'claude-sonnet-4-6',
            'claude-haiku-5-5'
        ])('returns true for %s', (model) => {
            expect(supportsCompaction(model)).toBe(true)
        })

        it.each(['claude-opus-4-5', 'claude-sonnet-4-5', 'claude-haiku-4-5', 'claude-3-haiku'])('returns false for %s', (model) => {
            expect(supportsCompaction(model)).toBe(false)
        })
    })

    describe('buildThinkingConfig', () => {
        it('uses adaptive/disabled for Sonnet 5', () => {
            expect(buildThinkingConfig('claude-sonnet-5', true, '1024')).toEqual({
                type: 'adaptive',
                display: 'summarized'
            })
            expect(buildThinkingConfig('claude-sonnet-5', false, '1024')).toEqual({ type: 'disabled' })
        })

        it('uses adaptive/between_tools for Sonnet 5.5', () => {
            expect(buildThinkingConfig('claude-sonnet-5-5', true, '1024')).toEqual({
                type: 'adaptive',
                display: 'summarized'
            })
            expect(buildThinkingConfig('claude-sonnet-5-5', false, '1024')).toEqual({ type: 'between_tools' })
        })

        it('omits between_tools on Sonnet 5.5 at xhigh/max effort', () => {
            expect(buildThinkingConfig('claude-sonnet-5-5', false, '1024', 'xhigh')).toBeUndefined()
            expect(buildThinkingConfig('claude-sonnet-5-5', false, '1024', 'max')).toBeUndefined()
            expect(buildThinkingConfig('claude-sonnet-5-5', false, '1024', 'high')).toEqual({ type: 'between_tools' })
        })

        it('uses adaptive/disabled for Opus 5', () => {
            expect(buildThinkingConfig('claude-opus-5', true, '1024')).toEqual({
                type: 'adaptive',
                display: 'summarized'
            })
            expect(buildThinkingConfig('claude-opus-5', false, '1024')).toEqual({ type: 'disabled' })
        })

        it('omits disabled thinking on Opus 5 at xhigh/max effort', () => {
            expect(buildThinkingConfig('claude-opus-5', false, '1024', 'xhigh')).toBeUndefined()
            expect(buildThinkingConfig('claude-opus-5', false, '1024', 'max')).toBeUndefined()
            expect(buildThinkingConfig('claude-opus-5', false, '1024', 'high')).toEqual({ type: 'disabled' })
        })

        it('never disables thinking on Opus 5.5', () => {
            expect(buildThinkingConfig('claude-opus-5-5', true, '1024')).toEqual({
                type: 'adaptive',
                display: 'summarized'
            })
            expect(buildThinkingConfig('claude-opus-5-5', false, '1024')).toBeUndefined()
        })

        it('never disables thinking on Opus 5.6, Sonnet 5.6, or Fable 5.2', () => {
            for (const model of ['claude-opus-5-6', 'claude-sonnet-5-6', 'claude-fable-5-2']) {
                expect(buildThinkingConfig(model, true, '1024')).toEqual({
                    type: 'adaptive',
                    display: 'summarized'
                })
                expect(buildThinkingConfig(model, false, '1024')).toBeUndefined()
            }
        })

        it('uses adaptive/disabled for Haiku 5.5', () => {
            expect(buildThinkingConfig('claude-haiku-5-5', true, '1024')).toEqual({
                type: 'adaptive',
                display: 'summarized'
            })
            expect(buildThinkingConfig('claude-haiku-5-5', false, '1024')).toEqual({ type: 'disabled' })
        })

        it('omits disabled thinking on Haiku 5.5 at xhigh/max effort', () => {
            expect(buildThinkingConfig('claude-haiku-5-5', false, '1024', 'xhigh')).toBeUndefined()
            expect(buildThinkingConfig('claude-haiku-5-5', false, '1024', 'max')).toBeUndefined()
            expect(buildThinkingConfig('claude-haiku-5-5', false, '1024', 'high')).toEqual({ type: 'disabled' })
        })

        it('uses manual extended thinking for older Sonnet models when enabled', () => {
            expect(buildThinkingConfig('claude-sonnet-4-6', true, '2048')).toEqual({
                type: 'enabled',
                budget_tokens: 2048
            })
            expect(buildThinkingConfig('claude-sonnet-4-6', false, '2048')).toBeUndefined()
        })
    })

    describe('stripSamplingParams', () => {
        it('removes temperature, top_p, and top_k', () => {
            const params = { temperature: 0.9, top_p: 0.5, top_k: 40, max_tokens: 1024 }
            stripSamplingParams(params)
            expect(params).toEqual({ max_tokens: 1024 })
        })
    })

    it('requiresAdaptiveThinkingApi matches rejectsSamplingParams', () => {
        expect(requiresAdaptiveThinkingApi('claude-fable-5-2')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-sonnet-5-6')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-sonnet-5-5')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-sonnet-5')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-opus-5-6')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-opus-5-5')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-opus-5')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-haiku-5-5')).toBe(true)
        expect(requiresAdaptiveThinkingApi('claude-sonnet-4-6')).toBe(false)
        expect(requiresAdaptiveThinkingApi('claude-haiku-4-5')).toBe(false)
    })

    it('requiresAlwaysOnThinking is true for Fable 5.2, Opus 5.5, Opus 5.6, and Sonnet 5.6', () => {
        expect(requiresAlwaysOnThinking('claude-fable-5-2')).toBe(true)
        expect(requiresAlwaysOnThinking('claude-opus-5-6')).toBe(true)
        expect(requiresAlwaysOnThinking('claude-opus-5-5')).toBe(true)
        expect(requiresAlwaysOnThinking('claude-sonnet-5-6')).toBe(true)
        expect(requiresAlwaysOnThinking('claude-opus-5')).toBe(false)
        expect(requiresAlwaysOnThinking('claude-sonnet-5-5')).toBe(false)
        expect(requiresAlwaysOnThinking('claude-sonnet-5')).toBe(false)
        expect(requiresAlwaysOnThinking('claude-haiku-5-5')).toBe(false)
    })

    it('requiresBetweenToolsThinking is true only for Sonnet 5.5', () => {
        expect(requiresBetweenToolsThinking('claude-sonnet-5-5')).toBe(true)
        expect(requiresBetweenToolsThinking('claude-sonnet-5-6')).toBe(false)
        expect(requiresBetweenToolsThinking('claude-sonnet-5')).toBe(false)
        expect(requiresBetweenToolsThinking('claude-opus-5-5')).toBe(false)
        expect(requiresBetweenToolsThinking('claude-opus-5-6')).toBe(false)
    })

    describe('supportsEffort', () => {
        it.each([
            'claude-fable-5-2',
            'claude-sonnet-5-6',
            'claude-sonnet-5-5',
            'claude-sonnet-5',
            'claude-sonnet-4-6',
            'claude-opus-5-6',
            'claude-opus-5-5',
            'claude-opus-5',
            'claude-haiku-5-5',
            'claude-opus-4-8',
            'claude-opus-4-7',
            'claude-opus-4-6',
            'claude-opus-4-5',
            'claude-opus-4-7-20251101'
        ])('returns true for %s', (model) => {
            expect(supportsEffort(model)).toBe(true)
        })

        it.each(['claude-sonnet-4-5', 'claude-opus-4-1', 'claude-haiku-4-5', 'claude-3-haiku', 'claude-3-5-sonnet-latest'])(
            'returns false for %s',
            (model) => {
                expect(supportsEffort(model)).toBe(false)
            }
        )
    })
})
