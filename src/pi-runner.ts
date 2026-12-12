import {
  type BeforeProviderRequestEvent,
  createAgentSession,
  createExtensionRuntime,
  createSyntheticSourceInfo,
  type Extension,
  ModelRuntime,
  type ResourceLoader,
  SessionManager,
  SettingsManager,
} from "@earendil-works/pi-coding-agent";

export const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
export type ThinkingLevel = (typeof THINKING_LEVELS)[number];

/** Pi's default budget-based thinking token limits (matching pi-ai's DEFAULT_THINKING_BUDGETS). */
export const FIXED_THINKING_BUDGETS: Record<Exclude<ThinkingLevel, "off">, number> = {
  minimal: 1024,
  low: 2048,
  medium: 8192,
  high: 16384,
  xhigh: 16384,
  max: 16384,
};

const BEDROCK_ADAPTIVE_PATTERNS = ["opus-4-6", "opus-4-7", "opus-4-8", "opus-5", "sonnet-4-6", "sonnet-5", "haiku-5", "fable-5"];

/** Newer Bedrock base model ids not yet cataloged in Pi 1.6.0, cloned from a compatible cataloged model. */
const BEDROCK_MODEL_ALIASES: Record<string, { templateId: string; name: string }> = {
  "openai.gpt-6.3-astra": { templateId: "openai.gpt-6.2-astra", name: "GPT-6.3 Astra" },
};

/**
 * Resolves a Bedrock model id when Pi's catalog does not include it directly, supporting
 * cross-region inference profile prefixes (e.g. `global.openai.gpt-5.4`) and newer model aliases.
 */
export function resolveBedrockFallbackModel<T extends { id: string; name: string; cost: { input: number; output: number; cacheRead: number; cacheWrite: number } }>(
  modelId: string,
  lookup: (id: string) => T | undefined,
): T | undefined {
  const match = modelId.match(/^(global|us|eu|ap|au|jp|in)\.(.+)$/);
  const prefix = match?.[1];
  const baseId = match ? match[2] : modelId;
  const alias = BEDROCK_MODEL_ALIASES[baseId];
  const templateBaseId = alias?.templateId ?? baseId;
  if (prefix && alias) {
    const prefixedTemplate = lookup(`${prefix}.${templateBaseId}`);
    if (prefixedTemplate) {
      const label = prefix === "global" ? "Global" : prefix.toUpperCase();
      return { ...prefixedTemplate, id: modelId, name: `${alias.name} (${label})` };
    }
  }
  const base = lookup(templateBaseId);
  if (!base) return undefined;
  if (!prefix) {
    return alias ? { ...base, id: modelId, name: alias.name } : undefined;
  }
  const scale = prefix === "global" ? 1 / 1.1 : 1;
  return {
    ...base,
    id: modelId,
    name: `${alias?.name ?? base.name} (${prefix === "global" ? "Global" : prefix.toUpperCase()})`,
    cost: {
      ...base.cost,
      input: base.cost.input * scale,
      output: base.cost.output * scale,
      cacheRead: base.cost.cacheRead * scale,
      cacheWrite: base.cost.cacheWrite * scale,
    },
  };
}

/** Mirrors pi-ai's bedrock-converse-stream adaptive-thinking model detection. */
export function isBedrockAdaptiveClaudeModel(model: { provider: string; id: string; name?: string }): boolean {
  if (model.provider !== "amazon-bedrock") return false;
  const raw = [model.id, model.name ?? ""].map((s) => s.toLowerCase());
  const isClaude = raw.some((s) => s.includes("anthropic.claude") || s.includes("anthropic/claude") || s.includes("claude"));
  if (!isClaude) return false;
  const candidates = raw.flatMap((s) => [s, s.replace(/[\s_.:]+/g, "-")]);
  return candidates.some((s) => BEDROCK_ADAPTIVE_PATTERNS.some((p) => s.includes(p)));
}

/**
 * Rewrites a Bedrock ConverseStreamCommandInput payload from adaptive thinking to fixed-budget thinking
 * (`thinking: { type: "enabled", budget_tokens }`), stripping `output_config` and adaptive beta headers.
 */
export function rewriteBedrockFixedThinkingPayload(payload: unknown, thinkingLevel: Exclude<ThinkingLevel, "off">): unknown {
  if (!payload || typeof payload !== "object") return payload;
  const input = payload as Record<string, unknown>;
  const existingFields = (input.additionalModelRequestFields ?? {}) as Record<string, unknown>;
  const existingThinking = (existingFields.thinking ?? {}) as Record<string, unknown>;
  const display = typeof existingThinking.display === "string" ? existingThinking.display : undefined;
  const budget = FIXED_THINKING_BUDGETS[thinkingLevel];
  const { output_config: _outputConfig, anthropic_beta: _anthropicBeta, ...restFields } = existingFields;
  const existingInference = (input.inferenceConfig ?? {}) as Record<string, unknown>;
  const maxTokens = typeof existingInference.maxTokens === "number" ? existingInference.maxTokens : undefined;
  const clampedBudget = maxTokens !== undefined ? Math.min(budget, Math.max(1024, maxTokens - 1024)) : budget;
  return {
    ...input,
    additionalModelRequestFields: {
      ...restFields,
      thinking: {
        type: "enabled",
        budget_tokens: clampedBudget,
        ...(display !== undefined ? { display } : {}),
      },
    },
  };
}

export interface CallUsage {
  input: number;
  /** All output tokens, reasoning included. */
  output: number;
  cacheRead: number;
  cacheWrite: number;
  costUsd: number;
  /** Reasoning tokens (a subset of `output`). Present only when the provider reports the split. */
  reasoning?: number;
}

export interface Predictor {
  provider: string;
  modelId: string;
  thinkingLevel: ThinkingLevel;
  /**
   * One fresh, tool-free session per call. Returns the final assistant text, provider-reported usage and
   * the reasoning text the provider returned (null if none; some providers return a summary, not the raw trace).
   */
  predict(prompt: string): Promise<{ text: string; usage: CallUsage | null; reasoning: string | null }>;
}

/**
 * OpenAI-compatible providers Pi has no built-in entry for. The model is looked up in the provider's
 * own /models list at run time, so its reasoning efforts and context size come from the provider.
 */
const CUSTOM_PROVIDERS: Record<string, { name: string; baseUrl: string }> = {
  sarvam: { name: "Sarvam", baseUrl: "https://api.sarvam.ai/v2" },
};

/** Empty store so Pi never silently reads ~/.pi/agent/auth.json; only env/runtime credentials are used. */
const EMPTY_CREDENTIALS = {
  read: async () => undefined,
  list: async () => [],
  modify: async () => undefined,
  delete: async () => {},
};

async function registerCustomProvider(modelRuntime: ModelRuntime, provider: string, modelId: string, apiKey: string): Promise<void> {
  const { name, baseUrl } = CUSTOM_PROVIDERS[provider]!;
  const response = await fetch(`${baseUrl}/models`, { headers: { Authorization: `Bearer ${apiKey}` } });
  if (!response.ok) throw new Error(`${name} model list request failed: ${response.status} ${await response.text()}`);
  const listed = ((await response.json()) as { data?: { id: string; context_length?: number; reasoning?: { efforts?: string[] } | null }[] }).data ?? [];
  const info = listed.find((m) => m.id === modelId);
  if (!info) throw new Error(`${name} has no model "${modelId}". Available: ${listed.map((m) => m.id).join(", ")}`);
  const efforts = info.reasoning?.efforts ?? [];
  modelRuntime.registerProvider(provider, {
    name, baseUrl, api: "openai-completions", apiKey, authHeader: true,
    models: [{
      compat: { supportsStore: false, supportsDeveloperRole: false, supportsReasoningEffort: efforts.length > 0, thinkingFormat: "openai", maxTokensField: "max_tokens" },
      id: modelId, name: modelId, reasoning: Boolean(info.reasoning), input: ["text"],
      // A level the provider does not list is unsupported; "off" is never requested by this benchmark.
      thinkingLevelMap: Object.fromEntries(THINKING_LEVELS.map((l) => [l, efforts.includes(l) ? l : null])),
      // The provider's API publishes no prices, so cost is recorded as 0.
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: info.context_length ?? 128_000, maxTokens: 65_536,
    }],
  });
}

/** Loads nothing from disk: no extensions, skills, prompts, themes or project instruction files. */
function resourceLoader(systemPrompt: string, onPayload?: (payload: unknown) => unknown): ResourceLoader {
  const extensions: Extension[] = onPayload ? [{
    path: "<inline:fixed-thinking>",
    resolvedPath: "<inline:fixed-thinking>",
    sourceInfo: createSyntheticSourceInfo("<inline:fixed-thinking>", { source: "inline" }),
    handlers: new Map([["before_provider_request", [async (event: unknown) => onPayload((event as BeforeProviderRequestEvent).payload)]]]),
    tools: new Map(),
    messageRenderers: new Map(),
    commands: new Map(),
    flags: new Map(),
    shortcuts: new Map(),
  }] : [];
  return {
    getExtensions: () => ({ extensions, errors: [], runtime: createExtensionRuntime() }),
    getSkills: () => ({ skills: [], diagnostics: [] }),
    getPrompts: () => ({ prompts: [], diagnostics: [] }),
    getThemes: () => ({ themes: [], diagnostics: [] }),
    getAgentsFiles: () => ({ agentsFiles: [] }),
    getSystemPrompt: () => systemPrompt,
    getSystemPromptSource: () => undefined,
    getAppendSystemPrompt: () => [],
    getAppendSystemPromptSources: () => [],
    extendResources: () => {},
    reload: async () => {},
  };
}

export async function createPredictor(options: {
  provider: string;
  modelId: string;
  /** Runtime-only key; never written to Pi credential storage. Omitted for ambient providers (amazon-bedrock). */
  apiKey?: string;
  thinkingLevel: ThinkingLevel;
  /**
   * Send thinking as always-on with the level's fixed token budget instead of adaptive thinking,
   * where the model may skip reasoning. Only for Anthropic/Bedrock Claude models Pi defaults to adaptive.
   */
  fixedThinking?: boolean;
  /** OpenRouter only: serve every call from this one upstream host (its OpenRouter slug), with fallbacks off. */
  openrouterOnly?: string;
  systemPrompt: string;
  cwd: string;
}): Promise<Predictor> {
  const modelRuntime = await ModelRuntime.create({ credentials: EMPTY_CREDENTIALS, modelsPath: null });
  if (options.provider === "amazon-bedrock") {
    const auth = await modelRuntime.getAuth(options.provider);
    if (!auth) throw new Error("Amazon Bedrock credentials not found; set AWS_PROFILE, AWS_BEARER_TOKEN_BEDROCK, or AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY");
  } else {
    if (!options.apiKey?.trim()) throw new Error("API key is empty");
    if (CUSTOM_PROVIDERS[options.provider]) await registerCustomProvider(modelRuntime, options.provider, options.modelId, options.apiKey);
    await modelRuntime.setRuntimeApiKey(options.provider, options.apiKey);
    const auth = await modelRuntime.getAuth(options.provider);
    if (auth?.auth.apiKey !== options.apiKey) throw new Error("Provider did not resolve the supplied runtime API key");
  }
  let registered = modelRuntime.getModel(options.provider, options.modelId);
  if (!registered && options.provider === "amazon-bedrock") {
    registered = resolveBedrockFallbackModel(options.modelId, (id) => modelRuntime.getModel(options.provider, id));
  }
  if (!registered) throw new Error(`Pi model not found: ${options.provider}/${options.modelId}`);
  const anthropicAdaptive = (registered.compat as { forceAdaptiveThinking?: boolean } | undefined)?.forceAdaptiveThinking === true;
  const bedrockAdaptive = isBedrockAdaptiveClaudeModel(registered);
  if (options.fixedThinking && options.thinkingLevel === "off") {
    throw new Error("--fixed-thinking cannot be combined with --thinking off");
  }
  if (options.fixedThinking && !anthropicAdaptive && !bedrockAdaptive) {
    throw new Error("--fixed-thinking only applies to models Pi runs with adaptive thinking");
  }
  if (options.openrouterOnly && options.provider !== "openrouter") throw new Error("--openrouter-only needs an openrouter/ model");
  const compat = {
    ...registered.compat,
    ...(options.fixedThinking && anthropicAdaptive ? { forceAdaptiveThinking: false } : {}),
    ...(options.openrouterOnly ? { openRouterRouting: { only: [options.openrouterOnly], allow_fallbacks: false } } : {}),
  };
  const model = (options.fixedThinking && anthropicAdaptive) || options.openrouterOnly ? { ...registered, compat } as typeof registered : registered;

  const fixedLevel = options.fixedThinking && bedrockAdaptive && options.thinkingLevel !== "off" ? options.thinkingLevel : undefined;
  const loader = resourceLoader(options.systemPrompt, fixedLevel ? (payload) => rewriteBedrockFixedThinkingPayload(payload, fixedLevel) : undefined);
  const settingsManager = SettingsManager.inMemory({
    compaction: { enabled: false },
    retry: { enabled: true, maxRetries: 2 },
  });

  return {
    provider: model.provider,
    modelId: model.id,
    thinkingLevel: options.thinkingLevel,
    async predict(prompt: string) {
      const { session } = await createAgentSession({
        cwd: options.cwd,
        model,
        modelRuntime,
        thinkingLevel: options.thinkingLevel,
        resourceLoader: loader,
        settingsManager,
        sessionManager: SessionManager.inMemory(options.cwd),
        noTools: "all",
      });
      const unsubscribe = session.subscribe((event) => {
        if (event.type === "auto_retry_start") console.error(`[API retry ${event.attempt}/${event.maxAttempts}] ${event.errorMessage}`);
      });
      try {
        await session.prompt(prompt);
        const last = session.messages.at(-1);
        if (last?.role === "assistant" && last.stopReason === "error") throw new Error(last.errorMessage ?? "Model API request failed");
        const u = last?.role === "assistant" ? last.usage : undefined;
        const usage: CallUsage | null = u ? { input: u.input, output: u.output, cacheRead: u.cacheRead, cacheWrite: u.cacheWrite,
          costUsd: u.cost?.total ?? 0, ...(typeof u.reasoning === "number" ? { reasoning: u.reasoning } : {}) } : null;
        const blocks = last?.role === "assistant" && Array.isArray(last.content) ? last.content : [];
        const reasoning = blocks.flatMap((b) => b.type === "thinking" && !b.redacted && b.thinking ? [b.thinking] : []).join("\n\n");
        return { text: session.getLastAssistantText() ?? "", usage, reasoning: reasoning || null };
      } finally {
        unsubscribe();
        session.dispose();
      }
    },
  };
}
