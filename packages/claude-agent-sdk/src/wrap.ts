import type {
  CanUseTool,
  createSdkMcpServer,
  Options,
  prewarm,
  query,
  SDKMessage,
  SDKUserMessage,
  startup,
} from "@anthropic-ai/claude-agent-sdk";
import { diag } from "@telemetry-dev/otel";
import { activeContext, withContext } from "@telemetry-dev/sdk";

import {
  type ClientOverrides,
  ensureInit,
  type TelemetryDevClaudeAgentSDKOptions,
} from "./config.ts";
import { QueryTracer, sdkToolDefinitions, toolSpan } from "./stream.ts";

type Query = typeof query;
type Startup = typeof startup;
type Prewarm = typeof prewarm;
type CreateSdkMcpServer = typeof createSdkMcpServer;
type Env = NonNullable<Options["env"]>;

const API_KEY_VARIABLE = "TELEMETRY_DEV_API_KEY";

// The `_meta` key with which Claude Code names the tool call of an SDK MCP tool call.
const TOOL_USE_ID_META = "claudecode/toolUseId";

// How long a tool() handler waits for the application to read the message that asks for the
// tool, so that the handler's spans nest under the tool's span. Past it the handler runs anyway.
const TOOL_SPAN_WAIT_MS = 250;

/** Claude Code's name for an MCP server or tool: characters outside `[A-Za-z0-9_-]` become `_`. */
const mcpName = (name: string) => name.replace(/[^a-zA-Z0-9_-]/g, "_");

/** Whether an OTLP endpoint is telemetry.dev's, or the base URL the SDK exports to. */
function isTelemetryDevEndpoint(endpoint: string, baseUrl: string | undefined): boolean {
  let url: URL;

  try {
    url = new URL(endpoint);
  } catch {
    return false;
  }

  if (url.hostname === "telemetry.dev" || url.hostname.endsWith(".telemetry.dev")) return true;

  try {
    return baseUrl !== undefined && url.origin === new URL(baseUrl).origin;
  } catch {
    return false;
  }
}

let warnedDuplicate = false;

const truthy = (value: string | undefined) =>
  value !== undefined && value !== "" && value !== "0" && value.toLowerCase() !== "false";

/**
 * The trace exporters of the Claude Code process without `otlp`, when Claude Code would also send
 * its own traces of the same runs to telemetry.dev. Ingest keeps the tokens of both client spans
 * of one model call, so each call would count twice. Its metrics and log events still export.
 */
function tracesExportersWithoutDuplicate(
  env: Env,
  baseUrl: string | undefined,
): string | undefined {
  if (!truthy(env.CLAUDE_CODE_ENABLE_TELEMETRY)) return undefined;
  const exporters = (env.OTEL_TRACES_EXPORTER ?? "").split(",").map((name) => name.trim());

  if (!exporters.includes("otlp")) return undefined;
  // OpenTelemetry reads a blank variable as unset.
  const traces = env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT;
  const endpoint = traces?.trim() ? traces : (env.OTEL_EXPORTER_OTLP_ENDPOINT ?? "");

  if (!isTelemetryDevEndpoint(endpoint, baseUrl)) return undefined;

  if (!warnedDuplicate) {
    warnedDuplicate = true;
    diag.warn(
      "claude-agent-sdk: removed otlp from Claude Code's OTEL_TRACES_EXPORTER for wrapped " +
        "queries, because its OTLP traces endpoint (OTEL_EXPORTER_OTLP_TRACES_ENDPOINT or " +
        "OTEL_EXPORTER_OTLP_ENDPOINT) is telemetry.dev and each model call would count twice. " +
        "Claude Code's metrics and log events still export.",
    );
  }

  return exporters.filter((name) => name !== "otlp").join(",") || "none";
}

/**
 * The environment of the Claude Code process: without the telemetry.dev API key, so that a
 * command of the agent cannot read it, and without a second trace export to telemetry.dev.
 * `options.env` replaces the inherited environment, so a copy of `process.env` does too.
 */
function childEnv(
  env: Env | undefined,
  baseUrl: string | undefined,
  traced = true,
): Env | undefined {
  const base = env ?? (process.env as Env);
  const exporters = traced ? tracesExportersWithoutDuplicate(base, baseUrl) : undefined;

  if (base[API_KEY_VARIABLE] === undefined && exporters === undefined) return env;
  const { [API_KEY_VARIABLE]: _key, ...rest } = base;

  return exporters === undefined ? rest : { ...rest, OTEL_TRACES_EXPORTER: exporters };
}

/** Records each decision of the application's `canUseTool` on the span of its tool call. */
function recordDecisions(
  canUseTool: CanUseTool | undefined,
  tracer: QueryTracer,
): CanUseTool | undefined {
  if (!canUseTool) return undefined;

  return async (toolName, input, options) => {
    const result = await canUseTool(toolName, input, options);

    try {
      if (result) {
        tracer.decided(options.toolUseID, {
          decision: result.behavior === "allow" ? "allow" : "deny",
          source: result.decisionClassification ?? "can_use_tool",
          reason: result.behavior === "deny" ? result.message : undefined,
        });
      }
    } catch (error) {
      diag.warn(`claude-agent-sdk: could not record a permission decision: ${String(error)}`);
    }

    return result;
  };
}

/**
 * The message the application gets: the wrapper asks Claude Code for partial messages and for
 * the text of subagents, and removes them unless the application asked for them too.
 */
function callerView(message: SDKMessage, options: Options | undefined): SDKMessage | undefined {
  if (message.type === "stream_event") {
    return options?.includePartialMessages === true ? message : undefined;
  }

  // Without forwardSubagentText the SDK still sends a subagent's prompt and its tool blocks, but
  // no text or thinking of its replies.
  if (
    options?.forwardSubagentText === true ||
    message.type !== "assistant" ||
    message.parent_tool_use_id === null
  ) {
    return message;
  }

  const content: unknown = message.message.content;

  if (!Array.isArray(content)) return undefined;
  const kept = content.filter((block: { type?: string }) => block.type === "tool_use");

  if (kept.length === 0) return undefined;

  if (kept.length === content.length) return message;

  // Only the content changes, so the copy is still an assistant message.
  return { ...message, message: { ...message.message, content: kept } } as SDKMessage;
}

/** Records each message of a prompt stream as the application sends it. */
async function* recordSent(
  prompt: AsyncIterable<SDKUserMessage>,
  tracer: QueryTracer,
): AsyncGenerator<SDKUserMessage, void> {
  for await (const message of prompt) {
    try {
      tracer.sent(message);
    } catch (error) {
      diag.warn(`claude-agent-sdk: could not record a prompt message: ${String(error)}`);
    }

    yield message;
  }
}

async function* traced(
  inner: AsyncIterable<SDKMessage>,
  tracer: QueryTracer,
  options: Options | undefined,
): AsyncGenerator<SDKMessage, void> {
  let failure: unknown;

  try {
    for await (const message of inner) {
      try {
        tracer.observe(message);
      } catch (error) {
        diag.warn(`claude-agent-sdk: could not trace a ${message.type} message: ${String(error)}`);
      }

      const view = callerView(message, options);

      if (view) yield view;
    }
  } catch (error) {
    failure = error;
    throw error;
  } finally {
    tracer.finish(failure);
  }
}

function wrapQuery(
  original: Query,
  config: TelemetryDevClaudeAgentSDKOptions,
  overrides: ClientOverrides | undefined,
): Query {
  return (params) => {
    if (!ensureInit(config, overrides)) {
      // Nothing is traced, but the agent still must not read the key.
      const env = childEnv(params.options?.env, undefined, false);

      return original(
        env === params.options?.env ? params : { ...params, options: { ...params.options, env } },
      );
    }

    const options = params.options;

    const tracer = new QueryTracer({
      parent: activeContext(),
      agentName: config.agentName,
      options,
    });

    let prompt = params.prompt;

    if (typeof prompt === "string") {
      tracer.sent({
        type: "user",
        message: { role: "user", content: prompt },
        parent_tool_use_id: null,
      });
    } else {
      prompt = recordSent(prompt, tracer);
    }

    let inner: ReturnType<Query>;

    try {
      inner = original({
        prompt,
        options: {
          ...options,
          includePartialMessages: true,
          forwardSubagentText: true,
          canUseTool: recordDecisions(options?.canUseTool, tracer),
          env: childEnv(options?.env, config.baseUrl || process.env.TELEMETRY_DEV_BASE_URL),
        },
      });
    } catch (error) {
      tracer.finish(error);
      throw error;
    }

    const stream = traced(inner, tracer, options);

    // Iteration, close(), interrupt() and streamInput() go through the tracer; the other methods of Query
    // go to the SDK's query unchanged.
    const wrapped: ReturnType<Query> = new Proxy(inner, {
      get(target, key) {
        switch (key) {
          case "next":
            return stream.next.bind(stream);
          // The SDK's query stops first: the tracer's generator runs return() and throw() only
          // after a pending next() settles, which a stopped query makes it do. A generator that
          // never started skips its finally, so the tracer is finished here too.
          case "return":
            return async (value?: void) => {
              // The application stopped reading, such as with `break`: an open turn is cancelled.
              tracer.interrupted = true;

              try {
                await target.return(value);
              } finally {
                try {
                  await stream.return(value);
                } finally {
                  tracer.finish();
                }
              }

              return { done: true, value };
            };
          case "throw":
            return async (error?: unknown) => {
              // Before the SDK's query stops: that settles a pending next() as done, and the
              // turn would end without the error.
              if (error === undefined) tracer.interrupted = true;
              tracer.finish(error);

              try {
                await target.return();
              } finally {
                await stream.throw(error);
              }

              return { done: true, value: undefined };
            };
          case Symbol.asyncIterator:
            return () => wrapped;
          case Symbol.asyncDispose:
            return () => wrapped.return();
          case "close":
            return () => {
              tracer.interrupted = true;

              try {
                target.close();
              } finally {
                tracer.finish();
              }
            };
          case "interrupt":
            return (...args: Parameters<typeof target.interrupt>) => {
              tracer.interrupted = true;

              return target.interrupt(...args);
            };
          case "streamInput":
            return (messages: AsyncIterable<SDKUserMessage>) =>
              target.streamInput(recordSent(messages, tracer));
        }

        const value: unknown = Reflect.get(target, key, target);

        return typeof value === "function" ? (value as () => unknown).bind(target) : value;
      },
    });

    return wrapped;
  };
}

/**
 * `startup()` or `prewarm()`, which start Claude Code ahead of a query and are not traced, with
 * the telemetry.dev API key removed from the environment of that Claude Code process.
 */
function withoutApiKey<F extends Startup | Prewarm>(original: F): F {
  // The function takes the same parameters as `original` and returns what it returns.
  return ((params?: Parameters<F>[0]) => {
    const env = childEnv(params?.options?.env, undefined, false);

    return original(
      env === params?.options?.env ? params : { ...params, options: { ...params?.options, env } },
    );
  }) as F;
}

/**
 * Wraps the handler of each tool so that the spans it makes are children of the span of its
 * tool call, and keeps the definitions of the tools for the `chat` spans.
 */
function wrapCreateSdkMcpServer(original: CreateSdkMcpServer): CreateSdkMcpServer {
  return (options) => {
    const tools = options.tools?.map((tool) => {
      const name = `mcp__${mcpName(options.name)}__${mcpName(tool.name)}`;

      sdkToolDefinitions.set(name, {
        type: "function",
        name,
        description: tool.description,
        ...(tool.annotations ? { annotations: tool.annotations } : {}),
      });

      const handler: typeof tool.handler = async (args, extra) => {
        // The SDK types `extra` as unknown; the MCP request context it passes has an optional
        // `_meta` record, and the value is checked before use.
        const meta = (extra as { _meta?: Record<string, unknown> } | undefined)?._meta;
        const id = meta?.[TOOL_USE_ID_META];
        const span = typeof id === "string" ? await toolSpan(id, TOOL_SPAN_WAIT_MS) : undefined;

        return span
          ? withContext(span.context, () => tool.handler(args, extra))
          : tool.handler(args, extra);
      };

      return { ...tool, handler };
    });

    return original({ ...options, tools });
  };
}

/**
 * Wraps the Claude Agent SDK module: each `query()` sends its turns, model calls, tool calls, and
 * subagents to telemetry.dev, and the spans made in `tool()` handlers nest under their tool call.
 * The other exports pass through unchanged.
 */
export function wrapClaudeAgentSDK<
  T extends {
    query?: Query;
    createSdkMcpServer?: CreateSdkMcpServer;
    startup?: Startup;
    prewarm?: Prewarm;
  },
>(sdk: T, options: TelemetryDevClaudeAgentSDKOptions = {}, overrides?: ClientOverrides): T {
  return {
    ...sdk,
    ...(sdk.query ? { query: wrapQuery(sdk.query, options, overrides) } : {}),
    ...(sdk.startup ? { startup: withoutApiKey(sdk.startup) } : {}),
    ...(sdk.prewarm ? { prewarm: withoutApiKey(sdk.prewarm) } : {}),
    ...(sdk.createSdkMcpServer
      ? { createSdkMcpServer: wrapCreateSdkMcpServer(sdk.createSdkMcpServer) }
      : {}),
  };
}
