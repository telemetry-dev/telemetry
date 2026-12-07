import { log, type LogLevel } from "@telemetry-dev/sdk";
import type { HookContext, HookDefinition, HookEvent } from "eve/hooks";

import { ensureInit, type ClientOverrides, type TelemetryDevEveOptions } from "./config.ts";

type Attributes = Record<string, string | number | undefined>;

interface ErrorInfo {
  readonly code: string;
  readonly message: string;
  readonly id?: string;
}

interface Capability {
  readonly kind: string;
  readonly name: string;
}

// call.settled and interaction.settled do not repeat what their opening event named, so the name
// is kept from the opening event until the settlement. A settlement handled by another process
// than its opening event, such as after a restart, logs without the name. The bound keeps calls
// that never settle from growing the maps. Keys include the session: call ids come from the model
// and repeat across sessions.
const MAX_OPEN = 10_000;
const openCalls = new Map<string, Capability>();
const openInteractions = new Map<string, string>();

function remember<V>(map: Map<string, V>, key: string, value: V): void {
  if (map.size >= MAX_OPEN) map.delete(map.keys().next().value!);
  map.set(key, value);
}

const openKey = (ctx: HookContext<"*">, id: string): string => `${ctx.session.id}\u0000${id}`;

function take<V>(map: Map<string, V>, key: string): V | undefined {
  const value = map.get(key);
  map.delete(key);

  return value;
}

function reportError(onError: ((error: Error) => void) | undefined, error: unknown): void {
  try {
    onError?.(error instanceof Error ? error : new Error(String(error)));
  } catch {
    // telemetry hooks must never fail an Eve turn.
  }
}

function errorAttributes(error: ErrorInfo | undefined): Attributes {
  return { "error.code": error?.code, "eve.error.id": error?.id };
}

function capabilityAttributes(capability: Capability | undefined): Attributes {
  if (capability?.kind === "agent") {
    return {
      "gen_ai.tool.name": `eve:subagent:${capability.name}`,
      "eve.subagent.name": capability.name,
    };
  }

  return { "gen_ai.tool.name": capability?.name, "eve.capability.kind": capability?.kind };
}

function emit(
  event: HookEvent<"*">,
  ctx: HookContext<"*">,
  level: LogLevel,
  message: string,
  attributes: Attributes = {},
): void {
  log(message, {
    level,
    eventName: event.type,
    attributes: {
      "gen_ai.conversation.id": ctx.session.id,
      "gen_ai.agent.name": ctx.agent.name,
      "eve.channel.kind": ctx.channel.kind,
      "eve.turn.id": event.scope?.turnId,
      "eve.run.id": event.scope?.runId,
      ...attributes,
    },
  });
}

/** Logs session, turn, model, call, input, subagent, and compaction events, never their content. */
function logEvent(event: HookEvent<"*">, ctx: HookContext<"*">): void {
  switch (event.type) {
    case "session.started": {
      const { data } = event;
      emit(event, ctx, "info", "Session started", {
        "eve.version": data.runtime?.eveVersion,
        "eve.agent.id": data.runtime?.agentId,
        "eve.trace.id": data.trace?.traceId,
        "eve.parent.session_id": data.parent?.sessionId,
        "eve.parent.call_id": data.parent?.callId,
      });

      return;
    }

    case "session.ended": {
      const { data } = event;

      if (data.outcome === "failed") {
        emit(event, ctx, "error", `Session failed: ${data.error?.message ?? ""}`, {
          ...errorAttributes(data.error),
        });
      } else {
        emit(event, ctx, "info", "Session completed");
      }

      return;
    }

    case "delivery.consumed":
      emit(event, ctx, "debug", "Message received", {
        "eve.delivery.id": event.data.deliveryId,
      });

      return;
    case "delivery.settled": {
      const { data } = event;

      if (data.outcome === "failed" || data.outcome === "refused") {
        emit(event, ctx, data.outcome === "failed" ? "error" : "warn", `Message ${data.outcome}`, {
          "eve.delivery.id": data.deliveryId,
          "eve.delivery.outcome": data.outcome,
          "eve.delivery.reason": data.reason,
        });
      }

      return;
    }

    case "turn.started":
      emit(event, ctx, "debug", "Turn started");

      return;
    case "turn.paused":
      emit(event, ctx, "info", "Turn waiting for input", {
        "eve.input.request_count": event.data.awaiting.length,
      });

      return;
    case "turn.settled": {
      const { data } = event;

      if (data.outcome === "failed") {
        emit(event, ctx, "error", `Turn failed: ${data.error?.message ?? ""}`, {
          ...errorAttributes(data.error),
        });
      } else if (data.outcome === "cancelled") {
        emit(event, ctx, "warn", "Turn cancelled");
      } else {
        emit(event, ctx, "info", "Turn completed");
      }

      return;
    }

    case "model.started":
      emit(event, ctx, "debug", "Model call started", {
        "gen_ai.request.model": event.data.modelId,
        "eve.model.attempt": event.data.attempt,
      });

      return;
    case "model.retried":
      emit(event, ctx, "warn", `Model call retried: ${event.data.error.message}`, {
        "eve.model.attempt": event.data.attempt,
        ...errorAttributes(event.data.error),
      });

      return;
    case "model.settled": {
      const { data } = event;

      if (data.outcome === "completed") {
        emit(event, ctx, "debug", `Model call completed (${data.finishReason ?? "unknown"})`, {
          "gen_ai.response.finish_reasons": data.finishReason,
        });
      } else {
        emit(
          event,
          ctx,
          data.outcome === "failed" ? "error" : "warn",
          `Model call ${data.outcome}: ${data.error?.message ?? ""}`,
          { "eve.model.outcome": data.outcome, ...errorAttributes(data.error) },
        );
      }

      return;
    }

    case "usage.recorded": {
      const { usage } = event.data;
      emit(
        event,
        ctx,
        "info",
        `Usage recorded (${event.data.kind}): ${usage.inputTokens} in / ${usage.outputTokens} out tokens`,
        {
          "eve.usage.kind": event.data.kind,
          "gen_ai.usage.input_tokens": usage.inputTokens,
          "gen_ai.usage.output_tokens": usage.outputTokens,
          "eve.usage.cache_read_tokens": usage.cacheReadTokens,
          "eve.usage.cache_write_tokens": usage.cacheWriteTokens,
        },
      );

      return;
    }

    case "call.requested":
      remember(openCalls, openKey(ctx, event.data.callId), event.data.capability);

      return;
    case "call.settled": {
      const { data } = event;
      const capability = take(openCalls, openKey(ctx, data.callId));

      if (data.outcome === "completed") return;
      emit(
        event,
        ctx,
        data.outcome === "failed" ? "error" : "warn",
        `${capability?.kind === "agent" ? "Subagent" : "Tool"} ${data.outcome}: ${
          data.error?.message ?? data.reason ?? ""
        }`,
        {
          "gen_ai.tool.call.id": data.callId,
          "eve.call.outcome": data.outcome,
          ...capabilityAttributes(capability),
          ...errorAttributes(data.error),
        },
      );

      return;
    }

    case "interaction.opened": {
      const { data } = event;
      remember(openInteractions, openKey(ctx, data.interactionId), data.request.kind);

      if (data.request.kind === "sign-in") {
        emit(event, ctx, "warn", `Authorization required: ${data.request.signIn?.name ?? ""}`, {
          "eve.interaction.id": data.interactionId,
          "eve.authorization.name": data.request.signIn?.name,
        });
      } else {
        emit(event, ctx, "info", `Input requested (${data.request.kind})`, {
          "eve.interaction.id": data.interactionId,
          "eve.interaction.kind": data.request.kind,
        });
      }

      return;
    }

    case "interaction.settled": {
      const { data } = event;
      const kind = take(openInteractions, openKey(ctx, data.interactionId));
      emit(
        event,
        ctx,
        data.outcome === "accepted" ? "info" : "warn",
        `Input ${data.outcome}${kind ? ` (${kind})` : ""}`,
        {
          "eve.interaction.id": data.interactionId,
          "eve.interaction.kind": kind,
          "eve.interaction.outcome": data.outcome,
          "eve.interaction.reason": data.reason,
        },
      );

      return;
    }

    case "child.opened": {
      const { data } = event;
      emit(event, ctx, "info", `Subagent started: ${data.name}`, {
        "eve.subagent.name": data.name,
        "eve.child.session_id": data.sessionId,
        "gen_ai.tool.call.id": "callId" in data.owner ? data.owner.callId : undefined,
        "eve.task.id": "taskId" in data.owner ? data.owner.taskId : undefined,
      });

      return;
    }

    case "context.started":
      emit(event, ctx, "info", `Context ${event.data.kind} started`, {
        "eve.context.kind": event.data.kind,
        "gen_ai.usage.input_tokens": event.data.trigger?.inputTokens,
      });

      return;
    case "context.settled": {
      const { data } = event;
      emit(
        event,
        ctx,
        data.outcome === "completed" ? "debug" : data.outcome === "failed" ? "error" : "warn",
        data.outcome === "completed"
          ? `Context ${data.kind} completed`
          : `Context ${data.kind} ${data.outcome}: ${data.error?.message ?? ""}`,
        {
          "eve.context.kind": data.kind,
          "eve.context.outcome": data.outcome,
          ...errorAttributes(data.error),
        },
      );

      return;
    }

    default:
      return;
  }
}

export function telemetryDevHook(
  options: TelemetryDevEveOptions = {},
  overrides?: ClientOverrides,
): HookDefinition {
  return {
    events: {
      "*"(event, ctx) {
        try {
          ensureInit(options, overrides);
          logEvent(event, ctx);
        } catch (error) {
          reportError(options.onError, error);
        }
      },
    },
  };
}
