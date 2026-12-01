import { getCurrentSpan } from "@openai/agents";
import type { SandboxClient } from "@openai/agents/sandbox";

type SessionState = { sandboxId?: unknown; containerId?: unknown; sandboxName?: unknown };
type Session = { state?: SessionState };

/**
 * The session of each sandbox, by the Agents span that created or resumed it. The id stays out of
 * the span's own data, because every trace processor reads that data, including the default
 * exporter that sends it to OpenAI.
 */
export const sandboxSessions = new WeakMap<object, Session>();

/**
 * The provider's id in a session's current state: `sandboxId`, else `containerId` (Docker), else
 * `sandboxName` (Blaxel). Read it when a span ends, not when the session is created: Modal and
 * Vercel set the id only when the session starts.
 */
export function sandboxIdOf(session: Session | undefined): string | undefined {
  const state = session?.state;

  for (const id of [state?.sandboxId, state?.containerId, state?.sandboxName]) {
    if (typeof id === "string" && id.length > 0) return id;
  }

  return undefined;
}

type SessionFactory = (...args: never[]) => Promise<Session>;

/**
 * Records the provider's id of each sandbox that `client` creates or resumes, such as E2B's or
 * Modal's `sandboxId` or Docker's `containerId`, so `telemetryDevProcessor` sends it as
 * `sandbox.id` on the spans that run there. Patches `create` and `resume` on this client instance
 * and returns the same instance.
 */
export function instrumentSandboxClient<T extends SandboxClient>(client: T): T {
  // `create` and `resume` are generic over each client's options and state. The wrapper only
  // forwards its arguments and keeps the session, so one loose signature is enough.
  const target = client as unknown as Record<"create" | "resume", SessionFactory | undefined>;

  for (const method of ["create", "resume"] as const) {
    const original = target[method];

    if (original === undefined) continue;

    target[method] = async (...args) => {
      const session = await original.apply(client, args);

      try {
        const span = getCurrentSpan();

        if (session && typeof session === "object" && span) sandboxSessions.set(span, session);
      } catch {
        // Telemetry must never fail creating or resuming a sandbox.
      }

      return session;
    };
  }

  return client;
}
