/**
 * Anthropic API compatibility helpers for models with breaking behavior changes
 * (Claude Fable 5.2, Opus 5.6, Sonnet 5.6, Haiku 5.5, Sonnet 5.5, Sonnet 5, Opus 5.5, Opus 5, Opus 4.7+, etc.).
 * @see https://platform.claude.com/docs/en/models/overview
 */

/** Models that reject non-default temperature, top_p, and top_k. */
export function rejectsSamplingParams(modelName: string): boolean {
    const normalized = modelName.trim().toLowerCase()
    if (normalized === 'claude-sonnet-5' || normalized.startsWith('claude-sonnet-5')) return true
    if (isClaudeOpus5Line(normalized)) return true
    if (isClaudeFableLine(normalized)) return true
    if (isClaudeHaiku55(normalized)) return true
    if (normalized === 'claude-opus-4-8' || normalized.startsWith('claude-opus-4-8')) return true
    if (normalized === 'claude-opus-4-7' || normalized.startsWith('claude-opus-4-7')) return true
    return false
}

/** Models that removed manual extended thinking (`budget_tokens`); use adaptive/disabled instead. */
export function requiresAdaptiveThinkingApi(modelName: string): boolean {
    return rejectsSamplingParams(modelName)
}

/** Models where thinking is always on; `thinking.type: "disabled"` returns 400. */
export function requiresAlwaysOnThinking(modelName: string): boolean {
    const normalized = modelName.trim().toLowerCase()
    if (isClaudeFableLine(normalized)) return true
    if (normalized === 'claude-opus-5-5' || normalized.startsWith('claude-opus-5-5')) return true
    if (normalized === 'claude-opus-5-6' || normalized.startsWith('claude-opus-5-6')) return true
    if (normalized === 'claude-sonnet-5-6' || normalized.startsWith('claude-sonnet-5-6')) return true
    return false
}

/**
 * Models that reject `thinking.type: "disabled"` and use `between_tools` to turn off up-front thinking.
 * @see https://platform.claude.com/docs/en/models/sonnet-5-5/whats-new-sonnet-5-5
 */
export function requiresBetweenToolsThinking(modelName: string): boolean {
    const normalized = modelName.trim().toLowerCase()
    return normalized === 'claude-sonnet-5-5' || normalized.startsWith('claude-sonnet-5-5')
}

/**
 * Models whose safety classifiers return `stop_reason: "refusal"` and accept
 * server-side fallback (`fallbacks: [{ model }]` + beta `server-side-fallback-2026-07-01`).
 * Claude Fable 5 / 5.1 / 5.2, Opus 5 / 5.5 / 5.6, and Sonnet 5.5 / 5.6.
 * Claude Haiku 5.5 runs classifiers but does not support server-side fallback.
 * @see https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback#server-side-fallback
 */
export const SERVER_SIDE_FALLBACK_BETA = 'server-side-fallback-2026-07-01'

/** Default model named in the server-side `fallbacks` list. */
export const DEFAULT_REFUSAL_FALLBACK_MODEL = 'claude-opus-4-8'

export function supportsServerSideFallback(modelName: string): boolean {
    const normalized = modelName.trim().toLowerCase()
    if (isClaudeFableLine(normalized)) return true
    if (isClaudeOpus5Line(normalized)) return true
    if (normalized === 'claude-sonnet-5-5' || normalized.startsWith('claude-sonnet-5-5-') || normalized.startsWith('claude-sonnet-5-5@')) {
        return true
    }
    if (normalized === 'claude-sonnet-5-6' || normalized.startsWith('claude-sonnet-5-6-') || normalized.startsWith('claude-sonnet-5-6@')) {
        return true
    }
    return false
}

/**
 * On-demand compaction (`compaction: { type: "summarize" }`), and every later request that
 * carries the returned block, needs this beta header.
 * @see https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand
 */
export const COMPACTION_BETA = 'compact-2026-09-04'

const COMPACTION_MODEL_PREFIXES = [
    'claude-fable-5',
    'claude-mythos-5',
    'claude-opus-5',
    'claude-opus-4-8',
    'claude-opus-4-7',
    'claude-opus-4-6',
    'claude-sonnet-5',
    'claude-sonnet-4-6',
    'claude-haiku-5-5'
]

/** Models that accept on-demand compaction: Fable 5+, Mythos 5+, Opus 4.6+, Sonnet 4.6+, Haiku 5.5. */
export function supportsCompaction(modelName: string): boolean {
    const normalized = modelName.trim().toLowerCase()
    return COMPACTION_MODEL_PREFIXES.some(
        (prefix) => normalized === prefix || normalized.startsWith(`${prefix}-`) || normalized.startsWith(`${prefix}@`)
    )
}

/** Claude Opus 5, Opus 5.5, and Opus 5.6 (dateless IDs plus dated/region suffixes). */
function isClaudeOpus5Line(normalized: string): boolean {
    return normalized === 'claude-opus-5' || normalized.startsWith('claude-opus-5-') || normalized.startsWith('claude-opus-5@')
}

/** Claude Fable 5, Fable 5.1, and Fable 5.2 (dateless IDs plus dated/region suffixes). */
function isClaudeFableLine(normalized: string): boolean {
    return normalized === 'claude-fable-5' || normalized.startsWith('claude-fable-5-') || normalized.startsWith('claude-fable-5@')
}

/** Claude Haiku 5.5 (dateless IDs plus dated/region suffixes). */
function isClaudeHaiku55(normalized: string): boolean {
    return normalized === 'claude-haiku-5-5' || normalized.startsWith('claude-haiku-5-5-') || normalized.startsWith('claude-haiku-5-5@')
}

export function stripSamplingParams(params: Record<string, unknown>): void {
    delete params['temperature']
    delete params['top_p']
    delete params['top_k']
}

/** Valid values for the `effort` parameter, ordered from least to most token/latency spend. */
export const EFFORT_VALUES = ['low', 'medium', 'high', 'xhigh', 'max'] as const
export type AnthropicEffort = (typeof EFFORT_VALUES)[number]

/**
 * Models that support the `effort` parameter (tunes intelligence vs. token spend), sent as
 * `output_config: { effort }` in the Anthropic API request body.
 * @see https://platform.claude.com/docs/en/build-with-claude/effort
 */
export function supportsEffort(modelName: string): boolean {
    const normalized = modelName.trim().toLowerCase()
    if (normalized === 'claude-sonnet-5' || normalized.startsWith('claude-sonnet-5')) return true
    if (normalized === 'claude-sonnet-4-6' || normalized.startsWith('claude-sonnet-4-6')) return true
    if (isClaudeOpus5Line(normalized)) return true
    if (isClaudeFableLine(normalized)) return true
    if (isClaudeHaiku55(normalized)) return true
    if (normalized === 'claude-opus-4-8' || normalized.startsWith('claude-opus-4-8')) return true
    if (normalized === 'claude-opus-4-7' || normalized.startsWith('claude-opus-4-7')) return true
    if (normalized === 'claude-opus-4-6' || normalized.startsWith('claude-opus-4-6')) return true
    if (normalized === 'claude-opus-4-5' || normalized.startsWith('claude-opus-4-5')) return true
    return false
}

export type AnthropicThinkingConfig =
    | { type: 'enabled'; budget_tokens: number }
    | { type: 'adaptive'; display: 'summarized' }
    | { type: 'disabled' }
    | { type: 'between_tools' }

/** Build the `thinking` payload for a model + Extended Thinking toggle. */
export function buildThinkingConfig(
    modelName: string,
    extendedThinking: boolean,
    budgetTokens: string,
    effort?: string
): AnthropicThinkingConfig | undefined {
    if (requiresAlwaysOnThinking(modelName)) {
        if (extendedThinking) {
            // Always-on models reject thinking.type disabled/enabled. Stream summarized text when the toggle is on.
            return { type: 'adaptive', display: 'summarized' }
        }
        // Omit the field: the model thinks anyway, and default display is "omitted".
        return undefined
    }
    if (requiresBetweenToolsThinking(modelName)) {
        if (extendedThinking) {
            return { type: 'adaptive', display: 'summarized' }
        }
        // between_tools is rejected at xhigh/max; omit thinking so the API uses adaptive.
        if (effort === 'xhigh' || effort === 'max') {
            return undefined
        }
        return { type: 'between_tools' }
    }
    if (requiresAdaptiveThinkingApi(modelName)) {
        if (extendedThinking) {
            // Adaptive models default to display:"omitted" (no readable thinking in stream).
            // Flowise Extended Thinking toggle expects llmReasoning SSE — opt in to summarized text.
            return { type: 'adaptive', display: 'summarized' }
        }
        // Haiku 5.5 and Opus 5 reject thinking.type disabled at xhigh/max.
        // Opus 5.5/5.6 never reach this branch (always-on thinking).
        if (effort === 'xhigh' || effort === 'max') {
            const normalized = modelName.trim().toLowerCase()
            if (isClaudeHaiku55(normalized) || isClaudeOpus5Line(normalized)) {
                return undefined
            }
        }
        return { type: 'disabled' }
    }
    if (!extendedThinking) return undefined
    return {
        type: 'enabled',
        budget_tokens: parseInt(budgetTokens, 10) || 1024
    }
}
