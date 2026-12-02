import type { JsonValue, PluginContext } from "cursor-byok:plugin";
import type { ModelDefinition, ModelSnapshot, ModelSupport } from "cursor-byok:model";
import { accountData, isTokenExpired, refreshAccount } from "./resources.ts";

export const ANTIGRAVITY_PROD_ENDPOINT = "https://cloudcode-pa.googleapis.com";
export const ANTIGRAVITY_DAILY_ENDPOINT = "https://daily-cloudcode-pa.googleapis.com";
export const ANTIGRAVITY_SANDBOX_ENDPOINT = "https://daily-cloudcode-pa.sandbox.googleapis.com";

export const ANTIGRAVITY_ENDPOINTS = [
  ANTIGRAVITY_DAILY_ENDPOINT,
  ANTIGRAVITY_PROD_ENDPOINT,
  ANTIGRAVITY_SANDBOX_ENDPOINT,
];

const FETCH_AVAILABLE_MODELS_PATH = "/v1internal:fetchAvailableModels";
export const ANTIGRAVITY_USER_AGENT =
  "antigravity/hub/3.0.0 (aidev_client; os_type=darwin; arch=arm64)";

export const ANTIGRAVITY_CLIENT_HEADERS: Record<string, string> = {};

const ANTIGRAVITY_DENYLIST = new Set(["chat_20706", "chat_23310"]);

const EFFORT_ORDER = ["low", "medium", "high", "xhigh", "max"] as const;
type EffortLevel = (typeof EFFORT_ORDER)[number];

const EFFORT_SUFFIX_RE = /^(.+)-(low|medium|high|xhigh|max)$/i;
const DISPLAY_EFFORT_SUFFIX_RE = /\s*\((low|medium|high|xhigh|extra\s+high|max)\)\s*$/i;

export const STATIC_ANTIGRAVITY_MODELS: ModelDefinition[] = [
  // Gemini 4 Series
  {
    id: "gemini-4-neon",
    displayName: "Gemini 4 Neon",
    capabilities: { images: true },
    maxOutputTokens: 262144,
    privateData: {
      reasoningEfforts: ["low", "medium", "high", "xhigh"],
      effortModels: {
        low: "gemini-4-neon-low",
        medium: "gemini-4-neon-medium",
        high: "gemini-4-neon-high",
        xhigh: "gemini-4-neon-xhigh",
      },
    },
  },
  {
    id: "gemini-4-carbon",
    displayName: "Gemini 4 Carbon",
    capabilities: { images: true },
    maxOutputTokens: 262144,
    privateData: {
      reasoningEfforts: ["low", "medium", "high"],
      effortModels: {
        low: "gemini-4-carbon-low",
        medium: "gemini-4-carbon-medium",
        high: "gemini-4-carbon-high",
      },
    },
  },
  {
    id: "gemini-4-hydrogen",
    displayName: "Gemini 4 Hydrogen",
    capabilities: { images: true },
    maxOutputTokens: 262144,
    privateData: {
      reasoningEfforts: ["low", "medium", "high", "xhigh"],
      effortModels: {
        low: "gemini-4-hydrogen-low",
        medium: "gemini-4-hydrogen-medium",
        high: "gemini-4-hydrogen-high",
        xhigh: "gemini-4-hydrogen-xhigh",
      },
    },
  },
  {
    id: "gemini-4-argon",
    displayName: "Gemini 4 Argon",
    capabilities: { images: true },
    maxOutputTokens: 65536,
    privateData: {
      reasoningEfforts: ["low", "medium", "high"],
      effortModels: {
        low: "gemini-4-argon-low",
        medium: "gemini-4-argon-medium",
        high: "gemini-4-argon-high",
      },
    },
  },

  // Gemini 3.8 Series
  {
    id: "gemini-3.8-flash",
    displayName: "Gemini 3.8 Flash",
    capabilities: { images: true },
    maxOutputTokens: 65536,
    privateData: {
      reasoningEfforts: ["low", "medium", "high"],
      effortModels: {
        low: "gemini-3.8-flash-low",
        medium: "gemini-3.8-flash-medium",
        high: "gemini-3.8-flash-high",
      },
    },
  },

  // Gemini 2.5 Series
  {
    id: "gemini-2.5-pro",
    displayName: "Gemini 2.5 Pro",
    capabilities: { images: true },
    maxOutputTokens: 65536,
    privateData: { reasoningEfforts: ["low", "medium", "high"] },
  },
  {
    id: "gemini-2.5-flash",
    displayName: "Gemini 2.5 Flash",
    capabilities: { images: true },
    maxOutputTokens: 65536,
    privateData: { reasoningEfforts: ["low", "medium", "high"] },
  },

  // Claude Series (via Antigravity)
  {
    id: "claude-opus-5-5",
    displayName: "Claude Opus 5.5",
    capabilities: { images: true },
    maxOutputTokens: 64000,
    privateData: {
      reasoningEfforts: ["low", "medium", "high"],
      effortModels: {
        low: "claude-opus-5-5-low",
        medium: "claude-opus-5-5-medium",
        high: "claude-opus-5-5-high",
      },
    },
  },
  {
    id: "claude-sonnet-5-5",
    displayName: "Claude Sonnet 5.5",
    capabilities: { images: true },
    maxOutputTokens: 64000,
    privateData: {
      reasoningEfforts: ["low", "medium", "high"],
      effortModels: {
        low: "claude-sonnet-5-5-low",
        medium: "claude-sonnet-5-5-medium",
        high: "claude-sonnet-5-5-high",
      },
    },
  },
];

function object(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null;
}

function text(value: unknown): string | null {
  return typeof value === "string" && value.trim() ? value.trim() : null;
}

function splitEffortSuffix(id: string): { baseId: string; effort: EffortLevel } | null {
  const match = id.match(EFFORT_SUFFIX_RE);
  if (!match) return null;
  const baseId = match[1].trim();
  const effort = match[2].toLowerCase() as EffortLevel;
  if (!baseId) return null;
  return { baseId, effort };
}

function stripEffortDisplayName(displayName: string, baseId: string): string {
  const cleaned = displayName.replace(DISPLAY_EFFORT_SUFFIX_RE, "").trim();
  if (!cleaned) return baseId;
  if (baseId.toLowerCase().endsWith("-tiered") && !cleaned.toLowerCase().includes("tiered")) {
    return `${cleaned} (Tiered)`;
  }
  return cleaned;
}

function parseDynamicModels(payload: unknown): ModelDefinition[] {
  const root = object(payload);
  const rawModels = object(root?.models);
  if (!rawModels) return [];

  const models: ModelDefinition[] = [];
  const seen = new Set<string>();

  for (const [modelId, raw] of Object.entries(rawModels)) {
    if (ANTIGRAVITY_DENYLIST.has(modelId)) continue;
    const model = object(raw);
    if (!model) continue;

    const id = modelId.trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);

    const displayName = text(model.displayName) ?? id;
    const supportsThinking = model.supportsThinking === true;
    const reasoningEfforts = supportsThinking ? ["low", "medium", "high"] : [];
    const maxOutputTokens = typeof model.maxOutputTokens === "number" && model.maxOutputTokens > 0
      ? model.maxOutputTokens
      : 65_536;

    models.push({
      id,
      displayName,
      capabilities: {
        images: model.supportsImages === true || id.includes("gemini") || id.includes("claude"),
      },
      maxOutputTokens,
      privateData: { reasoningEfforts },
    });
  }

  return models;
}

/**
 * Collapses upstream effort-suffixed models (e.g. `gemini-4-neon-low/medium/high/xhigh`)
 * into a single logical model (`gemini-4-neon`) with `privateData.effortModels` mapping
 * so Cursor's native Effort picker controls the actual upstream tier.
 */
export function collapseEffortModels(rawModels: ModelDefinition[]): ModelDefinition[] {
  const groups = new Map<
    string,
    {
      base?: ModelDefinition;
      variants: Array<{ effort: EffortLevel; model: ModelDefinition }>;
      firstIndex: number;
    }
  >();

  for (let i = 0; i < rawModels.length; i++) {
    const model = rawModels[i];
    const split = splitEffortSuffix(model.id);
    if (split) {
      let entry = groups.get(split.baseId);
      if (!entry) {
        entry = { variants: [], firstIndex: i };
        groups.set(split.baseId, entry);
      }
      if (!entry.variants.some((v) => v.effort === split.effort)) {
        entry.variants.push({ effort: split.effort, model });
      }
    } else {
      let entry = groups.get(model.id);
      if (!entry) {
        entry = { base: model, variants: [], firstIndex: i };
        groups.set(model.id, entry);
      } else if (!entry.base) {
        entry.base = model;
      }
    }
  }

  const collapsed: Array<{ index: number; model: ModelDefinition }> = [];

  for (const [baseId, entry] of groups.entries()) {
    const totalCount = (entry.base ? 1 : 0) + entry.variants.length;

    // Keep singletons (e.g. `gpt-oss-120b-medium`) untouched to avoid stripping part of a model name.
    if (entry.variants.length === 0) {
      if (entry.base) collapsed.push({ index: entry.firstIndex, model: entry.base });
      continue;
    }
    if (totalCount === 1) {
      collapsed.push({ index: entry.firstIndex, model: entry.variants[0].model });
      continue;
    }

    const effortModels: Record<string, string> = {};
    const orderedEfforts: EffortLevel[] = [];
    for (const effort of EFFORT_ORDER) {
      const found = entry.variants.find((v) => v.effort === effort);
      if (found) {
        effortModels[effort] = found.model.id;
        orderedEfforts.push(effort);
      }
    }

    const sample = entry.base ??
      entry.variants.find((v) => v.effort === "high")?.model ??
      entry.variants.find((v) => v.effort === "medium")?.model ??
      entry.variants[0].model;

    const displayName = entry.base
      ? entry.base.displayName
      : stripEffortDisplayName(sample.displayName, baseId);

    const maxOutputTokens = Math.max(
      entry.base?.maxOutputTokens ?? 0,
      ...entry.variants.map((v) => v.model.maxOutputTokens ?? 0),
    ) || 65_536;

    const supportsImages = Boolean(entry.base?.capabilities?.images) ||
      entry.variants.some((v) => Boolean(v.model.capabilities?.images));

    collapsed.push({
      index: entry.firstIndex,
      model: {
        id: baseId,
        displayName,
        capabilities: { images: supportsImages },
        maxOutputTokens,
        privateData: {
          reasoningEfforts: orderedEfforts,
          effortModels,
        },
      },
    });
  }

  collapsed.sort((a, b) => a.index - b.index);
  return collapsed.map((item) => item.model);
}

export function mergeAntigravityModels(groups: ModelDefinition[][]): ModelDefinition[] {
  const models: ModelDefinition[] = [];
  const seen = new Set<string>();

  for (const group of groups) {
    for (const model of group) {
      if (!seen.has(model.id)) {
        seen.add(model.id);
        models.push(model);
      }
    }
  }

  return collapseEffortModels(models);
}

export function parseAntigravityModels(payload: unknown): ModelDefinition[] {
  const dynamicModels = parseDynamicModels(payload);
  if (dynamicModels.length === 0) return [];
  return collapseEffortModels(dynamicModels);
}

export function reasoningEfforts(model: ModelSnapshot): string[] {
  const data = object(model.privateData);
  const efforts = data?.reasoningEfforts;
  return Array.isArray(efforts) ? efforts.filter((item) => typeof item === "string") : [];
}

export function effortModelMap(model: ModelSnapshot): Record<string, string> {
  const data = object(model.privateData);
  const raw = object(data?.effortModels);
  if (!raw) return {};
  const map: Record<string, string> = {};
  for (const [key, value] of Object.entries(raw)) {
    if (typeof value === "string" && value.trim()) {
      map[key.toLowerCase()] = value.trim();
    }
  }
  return map;
}

async function fetchEndpointModels(
  endpoint: string,
  accessToken: string,
  payloads: string[],
  fetchFn: PluginContext["network"]["fetch"],
): Promise<ModelDefinition[]> {
  for (const bodyPayload of payloads) {
    try {
      const response = await fetchFn(
        `${endpoint}${FETCH_AVAILABLE_MODELS_PATH}`,
        {
          method: "POST",
          headers: {
            authorization: `Bearer ${accessToken}`,
            "content-type": "application/json",
            "user-agent": ANTIGRAVITY_USER_AGENT,
            ...ANTIGRAVITY_CLIENT_HEADERS,
          },
          body: bodyPayload,
        },
      );
      if (response.status >= 200 && response.status < 300) {
        const body = JSON.parse(response.body);
        const models = parseDynamicModels(body);
        if (models.length > 0) return models;
      }
    } catch {
      // Continue next payload
    }
  }
  return [];
}

export const antigravityModels: ModelSupport = {
  list: async ({ resource }, context): Promise<ModelDefinition[]> => {
    if (!resource) return STATIC_ANTIGRAVITY_MODELS;
    let data;
    try {
      data = accountData(resource);
    } catch {
      return STATIC_ANTIGRAVITY_MODELS;
    }

    if (data.refreshToken && isTokenExpired(data)) {
      try {
        const refreshed = await refreshAccount(resource, context);
        if (refreshed.privateData) {
          data = refreshed.privateData as typeof data;
        }
      } catch {
        // Continue with existing token
      }
    }

    const payloads = [
      JSON.stringify({ project: data.projectId || "bamboo-precept-lgxtn" }),
      JSON.stringify({}),
    ];

    // Query both daily and prod endpoints and merge: daily exposes newer Gemini 4
    // variants (neon/carbon/hydrogen), while prod exposes argon and stable models.
    const primaryGroups = await Promise.all([
      fetchEndpointModels(
        ANTIGRAVITY_DAILY_ENDPOINT,
        data.accessToken,
        payloads,
        context.network.fetch,
      ),
      fetchEndpointModels(
        ANTIGRAVITY_PROD_ENDPOINT,
        data.accessToken,
        payloads,
        context.network.fetch,
      ),
    ]);
    if (primaryGroups.some((group) => group.length > 0)) {
      return mergeAntigravityModels(primaryGroups);
    }

    const sandboxModels = await fetchEndpointModels(
      ANTIGRAVITY_SANDBOX_ENDPOINT,
      data.accessToken,
      payloads,
      context.network.fetch,
    );
    if (sandboxModels.length > 0) {
      return mergeAntigravityModels([sandboxModels]);
    }

    return STATIC_ANTIGRAVITY_MODELS;
  },
};
