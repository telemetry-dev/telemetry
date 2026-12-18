import type {
  Options,
  SDKAssistantMessage,
  SDKMessage,
  SDKPartialAssistantMessage,
  SDKResultMessage,
  SDKUserMessage,
} from "@anthropic-ai/claude-agent-sdk";
import { diag, propagatedFromContext } from "@telemetry-dev/otel";
import { type SpanFields, type SpanHandle, startSpan } from "@telemetry-dev/sdk";

import {
  addTokens,
  messageTokens,
  modelKey,
  NO_TOKENS,
  spanUsage,
  type Tokens,
  UsageLedger,
} from "./usage.ts";

type Context = SpanHandle["context"];
type Attrs = NonNullable<SpanFields["attributes"]>;
type MessageParam = SDKUserMessage["message"];

/**
 * A Messages API content block as Claude Code sends it. Only the fields read here are typed, and
 * each is checked before use.
 */
interface Block {
  type: string;
  id?: string;
  name?: string;
  input?: unknown;
  tool_use_id?: string;
  content?: unknown;
  is_error?: boolean;
  text?: string;
}

/**
 * The tool spans that are open, by tool call ID, so that a `tool()` handler runs inside its span.
 * The SDK runs handlers for every query of the process, so the map is shared.
 */
export const openToolSpans = new Map<string, SpanHandle>();

const toolSpanWaiters = new Map<string, Set<(span: SpanHandle | undefined) => void>>();

/** Queries being traced; with none, no tool span can open. */
let liveTracers = 0;

/**
 * The span of a tool call, waiting up to `timeoutMs` for it. Claude Code can call a `tool()`
 * handler before the application has read the assistant message that asks for the tool, which is
 * when the tracer starts the tool's span.
 */
export function toolSpan(id: string, timeoutMs: number): Promise<SpanHandle | undefined> {
  const open = openToolSpans.get(id);

  if (open || liveTracers === 0) return Promise.resolve(open);

  return new Promise((resolve) => {
    const waiters = toolSpanWaiters.get(id) ?? new Set();
    toolSpanWaiters.set(id, waiters);

    const settle = (span: SpanHandle | undefined) => {
      clearTimeout(timer);
      waiters.delete(settle);

      if (waiters.size === 0 && toolSpanWaiters.get(id) === waiters) toolSpanWaiters.delete(id);
      resolve(span);
    };

    const timer = setTimeout(() => settle(undefined), timeoutMs);
    waiters.add(settle);
  });
}

/** Definitions of the tools of SDK MCP servers, by the name the model calls them with. */
export const sdkToolDefinitions = new Map<string, Record<string, unknown>>();

// The model name of the assistant messages that Claude Code writes itself, such as an API error
// or "Not logged in"; they are not model calls.
const SYNTHETIC_MODEL = "<synthetic>";

// MCP servers in these states never gave the agent their tools.
const FAILED_MCP_STATUSES = new Set(["failed", "needs-auth"]);

interface Retry {
  at: number;
  attrs: Attrs;
}

interface Chat {
  id: string;
  span: SpanHandle;
  model: string;
  lastAt: number;
  /** The call has stream events, so it ends at `message_stop` and not at the next user message. */
  streamed?: boolean;
  inHistory?: boolean;
  content: unknown[];
  /** Exact tokens from the stream events of the call; absent without stream events. */
  tokens?: Tokens;
  stopReason?: string;
  requestId?: string;
  error?: string;
}

/** The main loop or one subagent: the messages its model calls see, and its open model call. */
interface Thread {
  history: unknown[];
  system?: unknown;
  chat?: Chat;
  retries: Retry[];
  /** The span of a subagent; the main loop uses the span of the current turn. */
  span?: SpanHandle;
  ended?: boolean;
  background?: boolean;
}

interface ToolUse {
  id: string;
  name: string;
  input?: unknown;
}

interface Tool {
  span: SpanHandle;
  thread: Thread;
  /** An error result with no decision yet, kept until the turn's result tells if it was denied. */
  failed?: { output: unknown; at: number };
}

interface PendingInput {
  uuid?: string;
  message: MessageParam;
  origin?: string;
  at: number;
}

interface Turn {
  span: SpanHandle;
  /** The turn answers a message of the application, not a task notification. */
  fromUser: boolean;
  /** The messages the turn answers. */
  inputs: PendingInput[];
  /** The inputs are messages sent without a UUID, which no message of Claude Code named. */
  guessed: boolean;
  cancelled: boolean;
  error?: Error;
}

export interface Decision {
  decision: "allow" | "deny";
  /** Who decided, such as `can_use_tool`, a classification that `canUseTool` returned, or `rule`. */
  source?: string;
  reason?: string;
}

interface Task {
  subagentType?: string;
  prompt?: string;
  background?: boolean;
}

export interface TracerConfig {
  /** The context active when the application called `query()`. */
  parent: Context;
  agentName?: string;
  /** The options that the application gave `query()`. */
  options: Options | undefined;
}

const typedError = (type: string, message: string): Error =>
  Object.assign(new Error(message), { type });

const now = () => Date.now();

function textOf(content: unknown): string {
  if (typeof content === "string") return content;

  if (!Array.isArray(content)) return "";

  return (content as Block[])
    .flatMap((block) =>
      block.type === "text" && typeof block.text === "string" ? [block.text] : [],
    )
    .join("\n");
}

function defined(attrs: Record<string, Attrs[string] | undefined>): Attrs {
  return Object.fromEntries(
    Object.entries(attrs).filter(([, value]) => value !== undefined),
  ) as Attrs;
}

/** The custom system prompt, or the `append` text of the preset. */
function systemPromptOf(options: Options | undefined): { text?: unknown; preset?: string } {
  const prompt = options?.systemPrompt;

  if (prompt === undefined) return {};

  if (typeof prompt === "string" || Array.isArray(prompt)) return { text: prompt };

  if (prompt.type === "preset") return { text: prompt.append, preset: prompt.preset };

  return { text: prompt.prompt };
}

/**
 * Turns the message stream of one `query()` into spans: one `invoke_agent` span for each turn,
 * which ends at the turn's `result` message, a `chat` span for each assistant message ID, an
 * `execute_tool` span for each tool call, and an `invoke_agent` span for each subagent, under the
 * span of its Agent tool call, plus usage-only `chat` spans for the tokens no other span has. It
 * reads the stream as the application consumes it, and the prompt messages and `canUseTool`
 * decisions that the wrapper passes in.
 */
export class QueryTracer {
  private readonly pending: PendingInput[] = [];
  private readonly main: Thread;
  private readonly subagents = new Map<string, Thread>();
  private readonly tasks = new Map<string, Task>();
  /** The Agent tool call of each task, by task ID. */
  private readonly taskTools = new Map<string, string>();
  private readonly tools = new Map<string, Tool>();
  private readonly decisions = new Map<string, Decision>();
  private readonly ledger: UsageLedger;
  private readonly preset?: string;
  private turn?: Turn;
  private lastTurnEnd?: number;
  /** Tokens that the `chat` spans of the current turn recorded, by model. */
  private recorded = new Map<string, Tokens>();
  private sessionId?: string;
  /**
   * Set when the application interrupts, closes, or stops reading the query: the turn is
   * cancelled, not failed. Resets at each result.
   */
  interrupted = false;
  /** Tool calls whose span ended in the current turn. */
  private ended = new Set<string>();
  private failedMcpServers?: string[];
  private toolDefinitions?: string;

  private finished = false;

  constructor(private readonly config: TracerConfig) {
    liveTracers++;
    const { text, preset } = systemPromptOf(config.options);
    this.main = { history: [], system: text, retries: [] };
    this.preset = preset;
    this.ledger = new UsageLedger(
      config.options?.resume !== undefined || config.options?.continue === true,
    );
  }

  /** A user message that the application sent, with the time it sent it. */
  sent(message: SDKUserMessage): void {
    this.pending.push({
      uuid: message.uuid,
      message: message.message,
      origin: message.origin?.kind,
      at: now(),
    });
  }

  observe(message: SDKMessage): void {
    // After close() the SDK still hands over the messages it had read; their spans are ended.
    if (this.finished) return;

    switch (message.type) {
      case "conversation_reset":
        // The next model call sees none of the conversation before the reset.
        this.main.history = [];
        break;
      case "system":
        this.system(message);
        break;
      case "stream_event":
        this.streamEvent(message);
        break;
      case "assistant":
        this.assistant(message);
        break;
      case "user":
        if (!("isReplay" in message && message.isReplay)) this.user(message);
        break;
      case "result":
        this.result(message);
        break;
    }
  }

  /**
   * Ends every open span: the stream ended, the application stopped reading it, or it threw.
   * An abort marks the turn cancelled, not failed.
   */
  finish(error?: unknown): void {
    if (this.finished) return;
    liveTracers--;
    this.finished = true;

    try {
      this.endAll(error);
    } catch (failure) {
      diag.warn(`claude-agent-sdk: could not end the spans of a query: ${String(failure)}`);
    }
  }

  private endAll(error: unknown): void {
    // An interrupt makes the stream throw without a result message. The SDK's AbortError keeps
    // the name "Error", so an abort through the query's controller is read from its signal.
    const aborted =
      this.interrupted ||
      this.config.options?.abortController?.signal.aborted === true ||
      (error instanceof Error && error.name === "AbortError");
    const failure = error === undefined || aborted ? undefined : error;

    for (const thread of this.subagents.values()) this.endThread(thread, { error: failure });

    this.endChat(this.main);

    for (const [id, tool] of this.tools) this.endTool(id, tool, { error: failure });

    if (this.turn) {
      this.turn.span.end({
        input: this.turn.inputs.length > 0 ? this.turn.inputs.map((i) => i.message) : undefined,
        error: failure ?? this.turn.error,
        attributes: aborted ? { "claude_agent_sdk.turn.cancelled": true } : undefined,
      });
      this.turn = undefined;
    }
  }

  private system(message: SDKMessage & { type: "system" }): void {
    switch (message.subtype) {
      case "init": {
        this.sessionId = message.session_id;
        this.failedMcpServers = message.mcp_servers
          .filter((server) => FAILED_MCP_STATUSES.has(server.status))
          .map((server) => server.name);
        this.toolDefinitions = JSON.stringify(
          message.tools.map((name) => sdkToolDefinitions.get(name) ?? { type: "function", name }),
        );
        break;
      }
      case "compact_boundary":
        // Model calls after a compaction no longer see the messages before it.
        this.main.history = [];
        break;
      case "api_retry":
        // The message names no turn or subagent: the retries go on the next main-loop call.
        this.main.retries.push({
          at: now(),
          attrs: defined({
            "claude_agent_sdk.retry.attempt": message.attempt,
            "claude_agent_sdk.retry.max_retries": message.max_retries,
            "claude_agent_sdk.retry.delay_ms": message.retry_delay_ms,
            "error.type": message.error,
            "http.response.status_code": message.error_status ?? undefined,
          }),
        });
        break;
      case "permission_denied":
        // A denial of canUseTool keeps the source that it returned.
        if (this.decisions.get(message.tool_use_id)?.decision === "deny") break;
        this.decided(message.tool_use_id, {
          decision: "deny",
          source: message.decision_reason_type,
          reason: message.decision_reason ?? message.message,
        });
        break;
      case "task_started":
        if (message.tool_use_id) {
          this.taskTools.set(message.task_id, message.tool_use_id);
          this.tasks.set(message.tool_use_id, {
            subagentType: message.subagent_type,
            prompt: message.prompt,
            background: message.is_backgrounded,
          });

          // A subagent starts here, under its Agent tool call, which ends right away when the
          // subagent runs in the background.
          if (message.subagent_type && this.tools.has(message.tool_use_id)) {
            this.threadFor(message.tool_use_id);
          }
        }
        break;
      case "task_updated": {
        const toolUseId = this.taskTools.get(message.task_id);

        if (toolUseId !== undefined && message.patch.is_backgrounded) {
          const task = this.tasks.get(toolUseId);
          const thread = this.subagents.get(toolUseId);

          if (task) task.background = true;

          if (thread) thread.background = true;
        }
        break;
      }
      case "task_notification": {
        const thread = message.tool_use_id ? this.subagents.get(message.tool_use_id) : undefined;

        if (thread?.background) {
          this.endThread(thread, {
            output: message.summary,
            error:
              message.status === "failed" ? typedError("task_failed", message.summary) : undefined,
          });
        }

        // The task finished: no later message names it.
        if (message.tool_use_id) this.tasks.delete(message.tool_use_id);
        this.taskTools.delete(message.task_id);
        break;
      }
    }
  }

  private streamEvent(message: SDKPartialAssistantMessage): void {
    this.touchTurn(message.parent_tool_use_id, message);
    const thread = this.threadFor(message.parent_tool_use_id);
    const { event } = message;
    const at = now();

    if (event.type === "message_start") {
      const chat = this.startChat(thread, event.message.id, event.message.model, at);
      chat.tokens = messageTokens(event.message.usage);
      chat.streamed = true;

      return;
    }

    const chat = thread.chat;

    if (!chat) return;
    chat.lastAt = at;

    if (event.type === "message_stop") {
      this.endChat(thread);
    } else if (event.type === "message_delta") {
      chat.stopReason = event.delta.stop_reason ?? chat.stopReason;
      chat.tokens = messageTokens(event.usage, chat.tokens);
    } else if (event.type === "content_block_delta") {
      // No time to first chunk: the stream does not show when the request was sent.
      chat.span.recordOutputChunk();
    }
  }

  private assistant(message: SDKAssistantMessage): void {
    const turn = this.touchTurn(message.parent_tool_use_id, message);

    if (message.aborted && turn) turn.cancelled = true;

    if (message.message.model === SYNTHETIC_MODEL) {
      if (turn)
        turn.error ??= typedError(message.error ?? "error", textOf(message.message.content));

      return;
    }

    const thread = this.threadFor(message.parent_tool_use_id, message);
    const at = now();

    const chat =
      thread.chat?.id === message.message.id
        ? thread.chat
        : this.startChat(thread, message.message.id, message.message.model, at);

    chat.content.push(...message.message.content);
    chat.lastAt = at;
    chat.stopReason ??= message.message.stop_reason ?? undefined;
    chat.requestId ??= message.request_id;

    if (message.error) chat.error = message.error;

    for (const block of message.message.content as Block[]) {
      if (block.type === "tool_use" && block.id && block.name) {
        this.startTool(thread, { id: block.id, name: block.name, input: block.input });
      }
    }
  }

  private user(message: SDKUserMessage): void {
    this.touchTurn(message.parent_tool_use_id);
    const thread = this.threadFor(message.parent_tool_use_id);

    // A tool result can arrive before the last stream events of the call that asked for the
    // tool, such as for a denied call: that call keeps its span until `message_stop`.
    if (thread.chat?.streamed) this.addToHistory(thread, thread.chat);
    else this.endChat(thread);
    const { content } = message.message;
    // A WebFetch or WebSearch call that stepped aside for a new user message: its real result
    // reaches the model in a later turn, which the tracer does not follow.
    const detached =
      (message.tool_use_result as { detachedToolCall?: boolean } | undefined)?.detachedToolCall ===
      true;

    if (Array.isArray(content)) {
      for (const block of content as Block[]) {
        if (block.type !== "tool_result" || !block.tool_use_id) continue;
        const tool = this.tools.get(block.tool_use_id);

        if (tool) this.toolResult(block.tool_use_id, tool, block, detached);
      }
    }

    thread.history.push(message.message);
  }

  private result(message: SDKResultMessage): void {
    const turn = this.ensureTurn(message);
    this.endChat(this.main);

    for (const thread of this.subagents.values()) {
      if (!thread.background) this.endThread(thread);
    }

    for (const denial of message.permission_denials) {
      if (this.decisions.get(denial.tool_use_id)?.decision !== "deny") {
        this.decided(denial.tool_use_id, { decision: "deny" });
      }

      if (!this.tools.has(denial.tool_use_id) && !this.ended.has(denial.tool_use_id)) {
        this.startTool(this.main, {
          id: denial.tool_use_id,
          name: denial.tool_name,
          input: denial.tool_input,
        });
      }
    }

    for (const [id, tool] of this.tools) {
      if (tool.thread === this.main) this.endTool(id, tool);
    }

    for (const [model, tokens] of this.ledger.unrecorded(message.modelUsage, this.recorded)) {
      startSpan(`chat ${modelKey(model)}`, {
        type: "generation",
        provider: "anthropic",
        model: modelKey(model),
        parent: turn.span.context,
        attributes: { "claude_agent_sdk.usage_only": true },
      }).end({ usage: spanUsage(tokens) });
    }

    this.addRetries(turn.span, this.main);

    const cancelled = turn.cancelled || (message.terminal_reason?.startsWith("aborted") ?? false);
    const origin = message.origin?.kind;
    // Claude Code started the turn itself, such as for a task notification or a channel, unless a
    // message it took has the turn's origin: messages without a UUID that it took belong to the
    // next turn.
    const selfStarted =
      origin !== undefined &&
      origin !== "human" &&
      !turn.inputs.some((input) => input.origin === origin);
    // With an unchecked denial a success result is the final reply, not an error.
    const answered =
      message.subtype === "success" &&
      (!message.is_error || message.permission_denials.some((d) => d.auto_mode_unchecked));

    if (selfStarted && turn.guessed && turn.inputs.length > 0) {
      this.pending.unshift(...turn.inputs);

      // The last copy only: an application can send one message object in many turns.
      for (const input of turn.inputs) {
        const index = this.main.history.lastIndexOf(input.message);

        if (index >= 0) this.main.history.splice(index, 1);
      }
      turn.inputs = [];
      turn.fromUser = false;
    }
    const errors = "errors" in message ? message.errors.join("; ") : "";

    turn.span.end({
      input: turn.inputs.length > 0 ? turn.inputs.map((input) => input.message) : undefined,
      output: answered ? [{ role: "assistant", content: message.result }] : undefined,
      finishReason: message.stop_reason ?? undefined,
      error:
        cancelled || !message.is_error || answered
          ? undefined
          : (turn.error ??
            typedError(
              message.subtype,
              errors || ("result" in message ? message.result : message.subtype),
            )),
      attributes: defined({
        "claude_agent_sdk.result.subtype": message.subtype,
        "claude_agent_sdk.terminal_reason": message.terminal_reason,
        "claude_agent_sdk.num_turns": message.num_turns,
        "claude_agent_sdk.turn.origin":
          origin !== undefined && origin !== "human"
            ? origin
            : turn.fromUser
              ? "user"
              : (origin ?? "other"),
        "claude_agent_sdk.turn.cancelled": cancelled || undefined,
        "claude_agent_sdk.permission_denials": message.permission_denials.length || undefined,
        "claude_agent_sdk.mcp_servers.failed": this.failedMcpServers?.length
          ? this.failedMcpServers
          : undefined,
        "claude_agent_sdk.system_prompt.preset": this.preset,
      }),
    });

    this.turn = undefined;
    this.lastTurnEnd = now();
    this.recorded = new Map();
    this.ended = new Set();
    this.interrupted = false;
  }

  /**
   * The current turn, or none for a message of a subagent already running: a background
   * subagent keeps sending messages after the result of the turn that started it.
   */
  private touchTurn(
    parentToolUseId: string | null,
    message?: Pick<SDKAssistantMessage, "user_message_uuids" | "user_message_uuid">,
  ): Turn | undefined {
    if (parentToolUseId !== null && this.subagents.has(parentToolUseId)) return this.turn;

    return this.ensureTurn(message);
  }

  /**
   * The span of the current turn, started at the first message of the turn. Its input is the
   * user messages that the message names in `user_message_uuids`, or, when it names none that
   * the application sent, the messages sent without a UUID.
   */
  private ensureTurn(
    message?: Pick<SDKAssistantMessage, "user_message_uuids" | "user_message_uuid">,
  ): Turn {
    if (this.turn) return this.turn;
    const { inputs, guessed } = this.takeInputs(
      message?.user_message_uuids ??
        (message?.user_message_uuid ? [message.user_message_uuid] : undefined),
    );
    const parent = this.config.parent;
    const appSession = propagatedFromContext(parent)?.["gen_ai.conversation.id"];
    const name = this.config.agentName ?? this.config.options?.agent;

    const sentAt = inputs.length > 0 ? Math.min(...inputs.map((input) => input.at)) : undefined;

    const span = startSpan(name ? `invoke_agent ${name}` : "invoke_agent", {
      type: "agent",
      agentName: name,
      parent,
      // A message sent while the previous turn ran waits for it, so the turn starts no earlier
      // than that turn ended.
      startTime: sentAt === undefined ? now() : Math.max(sentAt, this.lastTurnEnd ?? sentAt),
      attributes:
        appSession === undefined && this.sessionId
          ? { "gen_ai.conversation.id": this.sessionId }
          : undefined,
    });

    this.main.history.push(...inputs.map((input) => input.message));
    this.turn = { span, fromUser: inputs.length > 0, inputs, guessed, cancelled: false };

    return this.turn;
  }

  private takeInputs(uuids: string[] | undefined): { inputs: PendingInput[]; guessed: boolean } {
    let taken = uuids?.length
      ? this.pending.filter((input) => input.uuid !== undefined && uuids.includes(input.uuid))
      : [];
    const guessed = taken.length === 0;

    // Claude Code names a prompt sent without a UUID by a UUID of its own, or by none.
    if (guessed) taken = this.pending.filter((input) => input.uuid === undefined);

    for (const input of taken) this.pending.splice(this.pending.indexOf(input), 1);

    return { inputs: taken, guessed };
  }

  /**
   * The main loop, or the subagent that an Agent tool call started. A subagent's span starts at
   * its first message, under the span of the tool call.
   */
  private threadFor(parentToolUseId: string | null, message?: SDKAssistantMessage): Thread {
    if (parentToolUseId === null) return this.main;
    const existing = this.subagents.get(parentToolUseId);

    if (existing) {
      if (message?.agent_id) existing.span?.update({ agentId: message.agent_id });

      return existing;
    }

    const tool = this.tools.get(parentToolUseId);
    const task = this.tasks.get(parentToolUseId);
    const type = message?.subagent_type ?? task?.subagentType;
    const prompt = task?.prompt;

    const span = startSpan(type ? `invoke_agent ${type}` : "invoke_agent", {
      type: "agent",
      agentName: type,
      agentId: message?.agent_id,
      parent: (tool?.span ?? this.ensureTurn().span).context,
      input: prompt === undefined ? undefined : [{ role: "user", content: prompt }],
    });

    const thread: Thread = {
      history: [],
      system: type ? this.config.options?.agents?.[type]?.prompt : undefined,
      retries: [],
      span,
      background: task?.background,
    };

    this.subagents.set(parentToolUseId, thread);

    return thread;
  }

  private spanOf(thread: Thread): SpanHandle {
    return thread.span ?? this.ensureTurn().span;
  }

  private startChat(thread: Thread, id: string, model: string, at: number): Chat {
    this.endChat(thread);
    const tools = thread === this.main ? this.toolDefinitions : undefined;

    const span = startSpan(`chat ${model}`, {
      type: "generation",
      provider: "anthropic",
      model,
      responseId: id,
      parent: this.spanOf(thread).context,
      startTime: at,
      input: [...thread.history],
      systemInstructions: thread.system,
      attributes: defined({
        "gen_ai.tool.definitions": tools,
        // The api_retry messages before a model call are the resends of its request.
        "http.request.resend_count": thread.retries.length || undefined,
      }),
    });

    this.addRetries(span, thread);
    thread.chat = { id, span, model, lastAt: at, content: [] };

    return thread.chat;
  }

  private endChat(thread: Thread): void {
    const chat = thread.chat;

    if (!chat) return;
    thread.chat = undefined;
    const output = this.addToHistory(thread, chat);

    if (chat.tokens) {
      const key = modelKey(chat.model);
      this.recorded.set(key, addTokens(this.recorded.get(key) ?? NO_TOKENS, chat.tokens));
    }

    chat.span.end({
      output: [output],
      usage: chat.tokens ? spanUsage(chat.tokens) : undefined,
      finishReason: chat.stopReason,
      error: chat.error ? typedError(chat.error, chat.error) : undefined,
      attributes: chat.requestId ? { "anthropic.request.id": chat.requestId } : undefined,
      endTime: chat.lastAt,
    });
  }

  private addToHistory(thread: Thread, chat: Chat): { role: string; content: unknown[] } {
    // The same array: blocks that arrive later are part of the same reply.
    const output = { role: "assistant", content: chat.content };

    if (!chat.inHistory) thread.history.push(output);
    chat.inHistory = true;

    return output;
  }

  private addRetries(span: SpanHandle, thread: Thread): void {
    for (const retry of thread.retries) span.span.addEvent("api_retry", retry.attrs, retry.at);
    thread.retries = [];
  }

  private startTool(thread: Thread, { id, name, input }: ToolUse): void {
    if (this.tools.has(id)) return;
    const mcpServer = name.startsWith("mcp__") ? name.split("__")[1] : undefined;

    const span = startSpan(`execute_tool ${name}`, {
      type: "tool",
      toolName: name,
      toolCallId: id,
      input,
      parent: this.spanOf(thread).context,
      attributes: mcpServer ? { "claude_agent_sdk.mcp_server": mcpServer } : undefined,
    });

    this.tools.set(id, { span, thread });
    openToolSpans.set(id, span);
    // A Set keeps iterating when the current waiter removes itself.
    for (const settle of toolSpanWaiters.get(id) ?? []) settle(span);
  }

  private toolResult(id: string, tool: Tool, block: Block, detached: boolean): void {
    const subagent = this.subagents.get(id);

    if (subagent && !subagent.background) this.endThread(subagent, { output: block.content });

    const decision = this.decisions.get(id);

    // A hook or a path rule that denies a call sends no permission_denied: only the result's
    // permission_denials names it, so the span waits for the result.
    if (block.is_error && !decision && tool.thread === this.main && !detached) {
      tool.failed = { output: block.content, at: now() };

      return;
    }

    const denied = decision?.decision === "deny";

    this.endTool(id, tool, {
      attributes: detached ? { "claude_agent_sdk.tool.detached": true } : undefined,
      output: block.content,
      error:
        block.is_error && !denied ? typedError("tool_error", textOf(block.content)) : undefined,
    });
  }

  private endTool(id: string, tool: Tool, fields: SpanFields = {}): void {
    const decision = this.decisions.get(id);
    this.decisions.delete(id);
    this.tools.delete(id);
    this.ended.add(id);
    openToolSpans.delete(id);
    const { failed } = tool;

    tool.span.end({
      ...fields,
      ...(failed && {
        output: failed.output,
        endTime: failed.at,
        error:
          decision?.decision === "deny"
            ? undefined
            : typedError("tool_error", textOf(failed.output)),
      }),
      attributes: defined({
        ...fields.attributes,
        "claude_agent_sdk.permission.decision": decision?.decision,
        "claude_agent_sdk.permission.source": decision?.source,
        "claude_agent_sdk.permission.reason": decision?.reason || undefined,
      }),
    });
  }

  /**
   * A permission decision on a tool call: from `canUseTool` of the application, which can ask a
   * person, or from Claude Code, whose `permission_denied` message names the component that
   * denied it, such as a rule or the mode.
   */
  decided(toolUseId: string, decision: Decision): void {
    this.decisions.set(toolUseId, decision);
  }

  private endThread(thread: Thread, fields: SpanFields = {}): void {
    this.endChat(thread);

    if (thread.ended) return;
    thread.ended = true;

    for (const [id, tool] of this.tools) {
      if (tool.thread === thread) this.endTool(id, tool, { error: fields.error });
    }

    if (thread.span) this.addRetries(thread.span, thread);
    thread.span?.end(fields);
    // The entry stays so that late messages of the subagent open nothing; its content goes.
    thread.history = [];
    thread.system = undefined;
  }
}
