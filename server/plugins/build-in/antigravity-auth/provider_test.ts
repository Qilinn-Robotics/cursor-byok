import type {
  JsonValue,
  NetworkEventStream,
  NetworkResponse,
  PluginContext,
} from "cursor-byok:plugin";
import type { LlmRequest, ModelEvent } from "cursor-byok:provider";
import type { ResourceSnapshot } from "cursor-byok:resource";
import {
  ANTIGRAVITY_DAILY_ENDPOINT,
  ANTIGRAVITY_PROD_ENDPOINT,
  ANTIGRAVITY_USER_AGENT,
  antigravityModels,
  effortModelMap,
} from "./models.ts";
import {
  antigravityProvider,
  isQuotaError,
  resolveAntigravityModel,
  sanitizeSchema,
} from "./provider.ts";
import { RESOURCE_TYPE } from "./resources.ts";

function assert(condition: unknown, message = "assertion failed"): asserts condition {
  if (!condition) throw new Error(message);
}

function assertEquals(actual: unknown, expected: unknown): void {
  const left = JSON.stringify(actual);
  const right = JSON.stringify(expected);
  if (left !== right) throw new Error(`expected ${right}, received ${left}`);
}

type RequestInit = { body?: string; headers?: Record<string, string> };
type FetchHandler = (url: string, init?: RequestInit) => NetworkResponse;
type StreamHandler = (url: string, init?: RequestInit) => NetworkEventStream;

function context(handlers: { fetch?: FetchHandler; stream?: StreamHandler }): PluginContext {
  return {
    network: {
      fetch: (url, init) => {
        if (!handlers.fetch) throw new Error("fetch was not expected");
        return Promise.resolve(handlers.fetch(url, init));
      },
      stream: (url, init) => {
        if (!handlers.stream) throw new Error("stream was not expected");
        return Promise.resolve(handlers.stream(url, init));
      },
    },
    signal: new AbortController().signal,
  };
}

function snapshot(privateData: JsonValue): ResourceSnapshot {
  return {
    id: "resource-1",
    type: RESOURCE_TYPE,
    key: "antigravity:user-1",
    privateData,
    state: { status: "ready" },
  };
}

async function* sse(lines: string[]): AsyncGenerator<string> {
  for (const line of lines) yield line;
}

function request(): LlmRequest {
  return {
    instructions: "You are an AI coding assistant.",
    messages: [{ role: "user", content: [{ type: "text", text: "Hello" }] }],
    tools: [],
    reasoning: { enabled: true, effort: "medium" },
    latency: "standard",
    maxOutputTokens: 65536,
    cacheKey: "conv-1",
  };
}

Deno.test("provider parses usage metadata including cachedContentTokenCount as cacheReadTokens", async () => {
  let requestBody = "";
  let requestHeaders: Record<string, string> = {};
  const events: ModelEvent[] = [];

  const result = await antigravityProvider.invoke(
    {
      model: {
        id: "gemini-3.7-flash-medium",
        displayName: "Gemini 3.7 Flash Medium",
        privateData: {},
      },
      resource: snapshot({
        accessToken: "mock-access-token",
        refreshToken: "mock-refresh-token",
        expiresAt: Date.now() + 3600_000,
        projectId: "test-project-123",
      }),
      request: request(),
    },
    { emit: (event) => events.push(event) },
    context({
      stream: (url, init) => {
        assert(url.includes("/v1internal:streamGenerateContent?alt=sse"));
        requestBody = init?.body ?? "";
        requestHeaders = init?.headers ?? {};
        return {
          status: 200,
          headers: {},
          lines: sse([
            'data: {"response":{"candidates":[{"content":{"parts":[{"thought":true,"text":"Thinking..."}]}}]}}',
            'data: {"response":{"candidates":[{"content":{"parts":[{"text":"Hello world"}]}}]}}',
            'data: {"response":{"candidates":[{"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":120,"candidatesTokenCount":15,"totalTokenCount":135,"cachedContentTokenCount":80}}}',
          ]),
        };
      },
    }),
  );

  assertEquals(result, { status: "completed" });
  assertEquals(requestHeaders["authorization"], "Bearer mock-access-token");
  assertEquals(requestHeaders.accept, "text/event-stream");
  assert(!("session-id" in requestHeaders), "Codex-only session-id header was sent");
  assert(!("thread-id" in requestHeaders), "Codex-only thread-id header was sent");
  assert(!("x-client-request-id" in requestHeaders), "request-id header was reused as cache key");
  const body = JSON.parse(requestBody) as Record<string, unknown>;
  assertEquals(body.project, "test-project-123");
  assertEquals(body.model, "gemini-3.7-flash-medium");
  assert(!("sessionId" in body), "unsupported sessionId field was sent");
  assert(!("conversationId" in body), "unsupported conversationId field was sent");

  assertEquals(events, [
    { type: "thinking-start" },
    { type: "thinking-delta", text: "Thinking..." },
    { type: "thinking-end" },
    { type: "text-start" },
    { type: "text-delta", text: "Hello world" },
    { type: "text-end" },
    {
      type: "usage",
      usage: {
        inputTokens: 120,
        outputTokens: 15,
        totalTokens: 135,
        cacheReadTokens: 80,
        cacheWriteTokens: null,
        reasoningTokens: null,
      },
    },
    { type: "done", reason: "stop" },
  ]);
});

Deno.test("isQuotaError identifies rate limits and quota exhaustion", () => {
  assert(isQuotaError("RESOURCE_EXHAUSTED: quota exceeded"));
  assert(isQuotaError("Rate limit exceeded for model"));
  assert(isQuotaError("HTTP 429 Too Many Requests"));
  assert(!isQuotaError("Invalid authorization header"));
});

Deno.test("sanitizeSchema unwraps jsonSchema wrapper and preserves property names", () => {
  const cleaned = sanitizeSchema({
    jsonSchema: {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      type: "object",
      additionalProperties: false,
      properties: {
        title: { type: "string", description: "Note title" },
        format: { type: ["string", "null"], enum: ["md", "txt"] },
        tags: { type: "array", uniqueItems: true },
      },
      required: ["title", "nonexistent"],
    },
  });

  assertEquals(cleaned, {
    type: "OBJECT",
    properties: {
      title: { type: "STRING", description: "Note title" },
      format: { type: "STRING", nullable: true, enum: ["md", "txt"] },
      tags: { type: "ARRAY", items: { type: "STRING" } },
    },
    required: ["title"],
  });
});

Deno.test("models.list merges and collapses effort-suffixed models from daily and prod", async () => {
  const seenUrls: string[] = [];
  const seenUAs: string[] = [];

  const models = await antigravityModels.list(
    {
      resource: snapshot({
        accessToken: "valid-token",
        refreshToken: "refresh-token",
        expiresAtMs: Date.now() + 3600_000,
        projectId: "proj-1",
      }),
    },
    context({
      fetch: (url, init) => {
        seenUrls.push(url);
        seenUAs.push(init?.headers?.["user-agent"] ?? "");
        if (url.startsWith(ANTIGRAVITY_DAILY_ENDPOINT)) {
          return {
            status: 200,
            headers: {},
            body: JSON.stringify({
              models: {
                "gemini-4-neon-low": {
                  displayName: "Gemini 4 Neon (Low)",
                  supportsThinking: true,
                  supportsImages: true,
                  maxOutputTokens: 262144,
                },
                "gemini-4-neon-medium": {
                  displayName: "Gemini 4 Neon (Medium)",
                  supportsThinking: true,
                  supportsImages: true,
                  maxOutputTokens: 262144,
                },
                "gemini-4-neon-high": {
                  displayName: "Gemini 4 Neon (High)",
                  supportsThinking: true,
                  supportsImages: true,
                  maxOutputTokens: 262144,
                },
                "gemini-4-neon-xhigh": {
                  displayName: "Gemini 4 Neon (XHigh)",
                  supportsThinking: true,
                  supportsImages: true,
                  maxOutputTokens: 262144,
                },
                "gemini-4-hydrogen-tiered-high": {
                  displayName: "Gemini 4 Hydrogen (High)",
                  supportsThinking: true,
                  maxOutputTokens: 262144,
                },
                "gemini-4-hydrogen-tiered-xhigh": {
                  displayName: "Gemini 4 Hydrogen (XHigh)",
                  supportsThinking: true,
                  maxOutputTokens: 262144,
                },
              },
            }),
          };
        }
        if (url.startsWith(ANTIGRAVITY_PROD_ENDPOINT)) {
          return {
            status: 200,
            headers: {},
            body: JSON.stringify({
              models: {
                "gemini-4-argon-low": {
                  displayName: "Gemini 4 Argon (Low)",
                  supportsThinking: true,
                  supportsImages: true,
                  maxOutputTokens: 65536,
                },
                "gemini-4-argon-high": {
                  displayName: "Gemini 4 Argon (High)",
                  supportsThinking: true,
                  supportsImages: true,
                  maxOutputTokens: 65536,
                },
                "gpt-oss-120b-medium": {
                  displayName: "GPT-OSS 120B (Medium)",
                  supportsThinking: false,
                  maxOutputTokens: 32768,
                },
              },
            }),
          };
        }
        return { status: 404, headers: {}, body: "{}" };
      },
    }),
  );

  assert(seenUrls.some((url) => url.startsWith(ANTIGRAVITY_DAILY_ENDPOINT)));
  assert(seenUrls.some((url) => url.startsWith(ANTIGRAVITY_PROD_ENDPOINT)));
  assert(seenUAs.every((ua) => ua === ANTIGRAVITY_USER_AGENT && ua.includes("antigravity/hub/3.")));

  const byId = new Map(models.map((m) => [m.id, m]));
  assert(!byId.has("gemini-4-neon-medium"), "suffixed neon model should be collapsed");
  assert(!byId.has("gemini-4-argon-high"), "suffixed argon model should be collapsed");

  const neon = byId.get("gemini-4-neon");
  assert(neon, "missing collapsed gemini-4-neon");
  assertEquals(neon.displayName, "Gemini 4 Neon");
  assertEquals(effortModelMap({ ...neon, privateData: neon.privateData ?? null }), {
    low: "gemini-4-neon-low",
    medium: "gemini-4-neon-medium",
    high: "gemini-4-neon-high",
    xhigh: "gemini-4-neon-xhigh",
  });

  const tiered = byId.get("gemini-4-hydrogen-tiered");
  assert(tiered, "missing collapsed gemini-4-hydrogen-tiered");
  assertEquals(tiered.displayName, "Gemini 4 Hydrogen (Tiered)");

  const argon = byId.get("gemini-4-argon");
  assert(argon, "missing collapsed gemini-4-argon");
  assertEquals(argon.displayName, "Gemini 4 Argon");

  // Singleton suffixed model should stay intact
  assert(byId.has("gpt-oss-120b-medium"), "singleton model should not be collapsed");
});

Deno.test("resolveAntigravityModel routes collapsed models by Cursor reasoning effort", () => {
  const neon = {
    id: "gemini-4-neon",
    displayName: "Gemini 4 Neon",
    privateData: {
      reasoningEfforts: ["low", "medium", "high", "xhigh"],
      effortModels: {
        low: "gemini-4-neon-low",
        medium: "gemini-4-neon-medium",
        high: "gemini-4-neon-high",
        xhigh: "gemini-4-neon-xhigh",
      },
    },
  };
  assertEquals(resolveAntigravityModel(neon, { enabled: true, effort: "low" }), "gemini-4-neon-low");
  assertEquals(resolveAntigravityModel(neon, { enabled: true, effort: "medium" }), "gemini-4-neon-medium");
  assertEquals(resolveAntigravityModel(neon, { enabled: true, effort: "high" }), "gemini-4-neon-high");
  assertEquals(resolveAntigravityModel(neon, { enabled: true, effort: "xhigh" }), "gemini-4-neon-xhigh");
  // max degrades to highest available tier (xhigh)
  assertEquals(resolveAntigravityModel(neon, { enabled: true, effort: "max" }), "gemini-4-neon-xhigh");
  // null effort defaults to high
  assertEquals(resolveAntigravityModel(neon, { enabled: true, effort: null }), "gemini-4-neon-high");
});

Deno.test("provider invoke sends effort-resolved upstream model ID", async () => {
  let sentModel = "";
  const events: ModelEvent[] = [];

  const result = await antigravityProvider.invoke(
    {
      model: {
        id: "gemini-4-neon",
        displayName: "Gemini 4 Neon",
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
      resource: snapshot({
        accessToken: "mock-access-token",
        refreshToken: "mock-refresh-token",
        expiresAtMs: Date.now() + 3600_000,
        projectId: "test-project-123",
      }),
      request: {
        ...request(),
        reasoning: { enabled: true, effort: "xhigh" },
      },
    },
    { emit: (event) => events.push(event) },
    context({
      stream: (_url, init) => {
        const body = JSON.parse(init?.body ?? "{}") as Record<string, unknown>;
        sentModel = String(body.model ?? "");
        return {
          status: 200,
          headers: {},
          lines: sse([
            'data: {"response":{"candidates":[{"content":{"parts":[{"text":"OK"}]},"finishReason":"STOP"}]}}',
          ]),
        };
      },
    }),
  );

  assertEquals(result, { status: "completed" });
  assertEquals(sentModel, "gemini-4-neon-xhigh");
});

Deno.test("models.list refreshes expired token before fetching available models", async () => {
  let refreshed = false;
  let usedAuth = "";

  const models = await antigravityModels.list(
    {
      resource: snapshot({
        accessToken: "expired-token",
        refreshToken: "refresh-token",
        expiresAtMs: Date.now() - 10_000,
        projectId: "proj-1",
      }),
    },
    context({
      fetch: (url, init) => {
        if (url === "https://oauth2.googleapis.com/token") {
          refreshed = true;
          return {
            status: 200,
            headers: {},
            body: JSON.stringify({ access_token: "fresh-token", expires_in: 3600 }),
          };
        }
        if (url.includes("/v1internal:loadCodeAssist")) {
          return {
            status: 200,
            headers: {},
            body: JSON.stringify({ cloudaicompanionProject: "proj-1" }),
          };
        }
        if (url.includes("/v1internal:fetchAvailableModels")) {
          usedAuth = init?.headers?.authorization ?? "";
          return {
            status: 200,
            headers: {},
            body: JSON.stringify({
              models: {
                "gemini-4-carbon-low": {
                  displayName: "Gemini 4 Carbon (Low)",
                  supportsThinking: true,
                },
                "gemini-4-carbon-high": {
                  displayName: "Gemini 4 Carbon (High)",
                  supportsThinking: true,
                },
              },
            }),
          };
        }
        return { status: 404, headers: {}, body: "{}" };
      },
    }),
  );

  assert(refreshed, "expected expired token to be refreshed");
  assertEquals(usedAuth, "Bearer fresh-token");
  assert(models.some((m) => m.id === "gemini-4-carbon"));
});
