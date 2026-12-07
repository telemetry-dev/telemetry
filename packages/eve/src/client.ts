import { startSpan, type ClientOverrides, type SpanHandle } from "@telemetry-dev/sdk";
import type {
  Client,
  ClientSession,
  ClientSessions,
  CreatedClientSession,
  CreatedIdleClientSession,
  CreateSessionOptions,
  SendTurnInput,
  SendTurnOptions,
  SessionStreamEvent,
} from "eve/client";

import { ensureInit, type TelemetryDevEveOptions } from "./config.ts";

export interface WrapEveClientOptions extends TelemetryDevEveOptions {
  /** gen_ai.agent.name on turn spans. */
  agentName?: string;
  /** Span name for each turn. Default "invoke_agent". */
  spanName?: string;
}

type Delivery = CreatedClientSession["delivery"];
type DeliveryIds = Pick<Delivery, "sessionId" | "deliveryId">;

interface ErrorInfo {
  readonly code: string;
  readonly message: string;
}

function failure(code: string, message: string): Error {
  const error = new Error(message);
  error.name = code;

  return error;
}

function bindOrReturn<T extends object>(target: T, prop: string | symbol) {
  const value = target[prop as keyof T];

  return value instanceof Function ? value.bind(target) : value;
}

interface ReadOptions {
  /** The session's stream cursor before the request: where the request's events start. */
  readonly startIndex: number;
  /** The request's own headers and reconnect policy, which eve also uses for its reads. */
  readonly headers?: Readonly<Record<string, string>>;
  readonly reconnect?: SendTurnOptions["reconnect"];
  /** Receives the cursor where the read stopped. */
  readonly onRead?: (sessionId: string, cursor: number) => void;
}

type Follow = (
  options: Pick<ReadOptions, "startIndex" | "headers" | "reconnect">,
) => AsyncIterable<SessionStreamEvent>;

/**
 * Follows the session with the request's headers. eve's public stream() passes headers on at
 * runtime, but its type leaves them out, so the internal follow method (keyed by a symbol eve
 * does not export), whose type has them, comes first.
 */
function follow(reader: ClientSession, read: ReadOptions): AsyncIterable<SessionStreamEvent> {
  const symbol = Object.getOwnPropertySymbols(Object.getPrototypeOf(reader)).find(
    (key) => key.description === "followClientSession",
  );
  const method = symbol && (Reflect.get(reader, symbol) as Follow | undefined);
  const { startIndex, headers, reconnect } = read;

  return typeof method === "function"
    ? method.call(reader, { startIndex, headers, reconnect })
    : // stream() passes headers on too; only its type leaves them out.
      reader.stream({ startIndex, headers, reconnect } as Parameters<ClientSession["stream"]>[0]);
}

/**
 * Reads the delivery's events through a session handle of its own, from the cursor the session
 * had before the request through the commit that settles the delivery, and ends the span with
 * what the turn did. Reading through the caller's handle would move its stored cursor
 * (`session.state`) past the turn and take the stream eve opens early for the caller's first read.
 */
async function observe(
  reader: ClientSession,
  read: ReadOptions,
  deliveryId: string,
  span: SpanHandle,
  start: number,
): Promise<void> {
  const parts = new Map<string, { readonly kind: string; readonly value: unknown }>();
  let admitted = false;
  let reply: string | undefined;
  let data: unknown;
  let turnId: string | undefined;
  let finishReason: string | undefined;
  let timeToFirstChunkMs: number | undefined;
  let error: Error | undefined;
  let settled = false;
  let turnFailed = false;

  // The first failure names the turn: a failed turn also fails its delivery.
  const fail = (info: ErrorInfo | undefined, fallback: string): void => {
    if (error) return;
    const code = info?.code ?? fallback;
    error = failure(code, info?.message || code);
    span.span.setAttribute("error.code", code);
  };

  try {
    for await (const event of follow(reader, read)) {
      if (!admitted) {
        admitted = event.type === "delivery.admitted" && event.data.deliveryId === deliveryId;

        if (event.type === "session.ended") {
          fail(event.data.error, "session_ended");
          break;
        }

        continue;
      }

      // A queued message is admitted while an earlier turn still runs, so its content, model,
      // subagent, and input events belong to this turn only after this delivery is consumed.
      const ofThisTurn =
        turnId !== undefined &&
        (event.scope?.turnId === undefined || event.scope.turnId === turnId);

      switch (event.type) {
        case "delivery.consumed":
          if (event.data.deliveryId === deliveryId) {
            turnId = event.data.turnId;
            span.span.setAttribute("eve.turn.id", turnId);
          }

          break;
        case "content.delta":
          if (ofThisTurn) timeToFirstChunkMs ??= performance.now() - start;

          break;
        case "content.completed":
          // A steered message is consumed by a turn that already wrote parts; the settlement's
          // reply list picks this turn's parts, as eve's result() does.
          if (event.data.kind === "text" || event.data.kind === "result") {
            parts.set(event.data.partId, { kind: event.data.kind, value: event.data.value });
          }

          if (ofThisTurn) timeToFirstChunkMs ??= performance.now() - start;

          break;
        case "model.settled":
          if (ofThisTurn) finishReason = event.data.finishReason ?? finishReason;

          break;
        case "child.opened":
          if (!ofThisTurn) break;
          span.span.addEvent("subagent.called", {
            "eve.subagent.name": event.data.name,
            "eve.child.session_id": event.data.sessionId,
          });

          break;
        case "interaction.opened":
          if (!ofThisTurn) break;
          span.span.addEvent(
            event.data.request.kind === "sign-in" ? "authorization.required" : "input.requested",
            { "eve.interaction.kind": event.data.request.kind },
          );

          break;
        case "turn.settled": {
          if (event.data.turnId !== turnId) break;
          // What eve's own result() reads: the text and result parts the settlement lists.
          const listed = (event.data.reply ?? []).flatMap((id) => parts.get(id) ?? []);
          const texts = listed.filter((part) => part.kind === "text").map((part) => part.value);
          reply = texts.filter((text) => typeof text === "string").join("\n") || undefined;
          data = listed.find((part) => part.kind === "result")?.value;

          if (event.data.outcome === "failed") {
            turnFailed = true;
            fail(event.data.error, "turn_failed");
            finishReason = "error";
          } else if (event.data.outcome === "cancelled") {
            error ??= failure("cancelled", "cancelled");
            finishReason = "cancelled";
          }

          break;
        }
        case "delivery.settled":
          if (event.data.deliveryId !== deliveryId) break;
          settled = true;
          span.span.setAttribute("eve.delivery.outcome", event.data.outcome);

          if (event.data.outcome === "failed" || event.data.outcome === "refused") {
            fail(
              { code: `delivery_${event.data.outcome}`, message: event.data.reason ?? "" },
              "delivery_failed",
            );
          }

          break;
        case "session.ended":
          // A failed session cancels its turn, or fails a delivery no turn consumed yet, and names
          // the error here instead.
          if (event.data.outcome === "failed" && !turnFailed) {
            error = undefined;
            fail(event.data.error, "session_failed");
            finishReason = "error";
          }

          break;
        default:
          break;
      }

      // The settlement's commit can also end the session, so read to the end of its line.
      if (settled && event.meta.endOfLine !== false) break;
    }

    if (!settled && !error) {
      fail({ code: "stream_incomplete", message: "stream ended before the delivery settled" }, "");
    }
  } catch (caught) {
    // The wrapper's own read failed; the caller's delivery may still have completed.
    const message = caught instanceof Error ? caught.message : String(caught);
    if (!settled && !error) {
      fail({ code: "stream_failed", message: `could not read the turn: ${message}` }, "");
    }
  }

  read.onRead?.(reader.id, reader.state.streamIndex);

  span.end({
    output: data ?? reply,
    finishReason: error && !finishReason ? "error" : finishReason,
    timeToFirstChunkMs,
    error,
  });
}

interface Turn<T> {
  readonly sessionId: string | undefined;
  readonly read: ReadOptions;
  readonly send: () => Promise<T>;
  readonly deliveryOf: (result: T) => DeliveryIds;
}

/**
 * Traces one turn. The session id is known only once the request resolves, so the span starts
 * then, with the request's start time, and joins the session's server spans through
 * `gen_ai.conversation.id`.
 */
async function tracedTurn<T>(
  options: WrapEveClientOptions,
  sessions: ClientSessions,
  input: unknown,
  turn: Turn<T>,
): Promise<T> {
  const startTime = new Date();
  const start = performance.now();

  const spanFor = (sessionId: string | undefined) =>
    startSpan(options.spanName ?? "invoke_agent", {
      type: "agent",
      agentName: options.agentName,
      input,
      startTime,
      attributes: sessionId === undefined ? undefined : { "gen_ai.conversation.id": sessionId },
    });

  let result: T;

  try {
    result = await turn.send();
  } catch (error) {
    spanFor(turn.sessionId).end({
      error: error instanceof Error ? error : new Error(String(error)),
    });

    throw error;
  }

  const delivery = turn.deliveryOf(result);
  const span = spanFor(delivery.sessionId);

  // Without an API key the span records nothing, so the turn is not read.
  if (span.isRecording) {
    span.span.setAttribute("eve.delivery.id", delivery.deliveryId);
    const reader = sessions.attach(delivery.sessionId, { streamIndex: turn.read.startIndex });
    void observe(reader, turn.read, delivery.deliveryId, span, start);
  }

  return result;
}

// eve's SessionStore and UI bindings send every turn after the first through this method of
// ClientSession, keyed by a symbol eve does not export.
const isSendFollowed = (prop: string | symbol): prop is symbol =>
  typeof prop === "symbol" && prop.description === "sendFollowedClientSession";

type SendFollowed = (input: SendTurnInput & { answers?: unknown }) => Promise<Delivery>;

type RequestOptions = Pick<SendTurnOptions, "headers" | "reconnect"> | undefined;

const MAX_CURSORS = 10_000;

/** Shared by the sessions of one wrapped client. */
interface Wrapped {
  readonly options: WrapEveClientOptions;
  /** The unwrapped sessions, whose handles the wrapper reads through. */
  readonly sessions: ClientSessions;
  /**
   * Where the wrapper's last finished read of each session stopped. A caller that never reads
   * leaves its own cursor at the start, so without this each turn would read the whole session
   * again. A finished read stopped before any later request's events, so it is a safe start.
   */
  readonly cursors: Map<string, number>;
}

function readOptions(
  wrapped: Wrapped,
  sessionId: string | undefined,
  callerCursor: number,
  request: RequestOptions,
): ReadOptions {
  const known = sessionId === undefined ? undefined : wrapped.cursors.get(sessionId);

  return {
    startIndex: Math.max(callerCursor, known ?? 0),
    headers: request?.headers,
    reconnect: request?.reconnect,
    onRead(id, cursor) {
      const { cursors } = wrapped;
      const next = Math.max(cursor, cursors.get(id) ?? 0);
      // Re-inserting keeps the map in order of last use, so the idlest session goes first.
      cursors.delete(id);
      const idlest = cursors.size >= MAX_CURSORS ? cursors.keys().next().value : undefined;
      if (idlest !== undefined) cursors.delete(idlest);
      cursors.set(id, next);
    },
  };
}

function wrapSession(session: ClientSession, wrapped: Wrapped): ClientSession {
  const turn = <D extends DeliveryIds>(
    input: unknown,
    request: RequestOptions,
    send: () => Promise<D>,
  ): Promise<D> =>
    tracedTurn(wrapped.options, wrapped.sessions, input, {
      sessionId: session.id,
      read: readOptions(wrapped, session.id, session.state.streamIndex, request),
      send,
      deliveryOf: (delivery) => delivery,
    });

  return new Proxy(session, {
    get(target, prop) {
      if (prop === "send") {
        const send: ClientSession["send"] = (message, turnOptions) =>
          turn(message, turnOptions, () => target.send(message, turnOptions));

        return send;
      }

      if (prop === "respond") {
        const respond: ClientSession["respond"] = (answers, turnOptions) =>
          turn(answers, turnOptions, () => target.respond(answers, turnOptions));

        return respond;
      }

      if (isSendFollowed(prop)) {
        const original = Reflect.get(target, prop) as SendFollowed | undefined;
        if (typeof original !== "function") return original;
        const sendFollowed: SendFollowed = (input) =>
          turn(input.message ?? input.answers, input, () => original.call(target, input));

        return sendFollowed;
      }

      return bindOrReturn(target, prop);
    },
  });
}

function wrapSessions(sessions: ClientSessions, options: WrapEveClientOptions): ClientSessions {
  const wrapped: Wrapped = { options, sessions, cursors: new Map() };

  async function create<TOutput = unknown>(
    input: SendTurnInput<TOutput> & CreateSessionOptions,
  ): Promise<CreatedClientSession<TOutput>>;
  async function create(options?: CreateSessionOptions): Promise<CreatedIdleClientSession>;
  async function create(
    input?: CreateSessionOptions & Partial<SendTurnInput>,
  ): Promise<CreatedClientSession | CreatedIdleClientSession> {
    if (input?.message === undefined) {
      const created = await sessions.create(input);

      return { ...created, session: wrapSession(created.session, wrapped) };
    }

    const message = input.message;

    const created = await tracedTurn(options, sessions, message, {
      sessionId: undefined,
      read: readOptions(wrapped, undefined, 0, input),
      send: () => sessions.create({ ...input, message }),
      deliveryOf: (result) => result.delivery,
    });

    return { ...created, session: wrapSession(created.session, wrapped) };
  }

  return new Proxy(sessions, {
    get(target, prop) {
      if (prop === "create") return create;

      if (prop === "attach") {
        const attach: ClientSessions["attach"] = (sessionId, attachOptions) =>
          wrapSession(target.attach(sessionId, attachOptions), wrapped);

        return attach;
      }

      return bindOrReturn(target, prop);
    },
  });
}

export function wrapEveClient<C extends Client>(
  client: C,
  options: WrapEveClientOptions = {},
  overrides?: ClientOverrides,
): C {
  const { agentName: _agentName, spanName: _spanName, ...sdkOptions } = options;
  ensureInit(sdkOptions, overrides);
  const sessions = wrapSessions(client.sessions, options);

  return new Proxy(client, {
    get(target, prop) {
      if (prop === "sessions") return sessions;

      return bindOrReturn(target, prop);
    },
  }) as C;
}
