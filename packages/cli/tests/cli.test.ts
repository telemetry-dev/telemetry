import { execFile, spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  rm,
  stat,
  symlink,
  utimes,
  writeFile,
} from "node:fs/promises";
import { type AddressInfo, createServer } from "node:net";
import { hostname, tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";

import { afterAll, beforeAll, beforeEach, expect, test, vi } from "vitest";

import { VERSION } from "../src/api.ts";
import { type Session, sessionFile, updateSession } from "../src/session.ts";
import { formatDuration } from "../src/terminal.ts";
import {
  beforeRefresh,
  beforeTool,
  calls,
  EMAIL,
  findings,
  logs,
  LONG_TRACE_ID,
  PARALLEL_TRACE_ID,
  PAYLOADS,
  PROJECTS,
  QUIET_TRACE_ID,
  QUIET_TRACE_URL,
  REFRESH_TOKEN,
  registry,
  serverState,
  startFixture,
  TOKEN,
  TRACE_ID,
  traces,
} from "./fixture.ts";

const CLI = fileURLToPath(new URL("../src/cli.ts", import.meta.url));

let fixture: Awaited<ReturnType<typeof startFixture>>;
let home: string;

beforeAll(async () => {
  fixture = await startFixture();
});

afterAll(async () => {
  await fixture.close();
});

const sessionPath = () => join(home, sessionFile(fixture.url));

const signIn = (
  project?: (typeof PROJECTS)[number],
  scope = "openid email offline_access telemetry:read telemetry:payloads",
) =>
  writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: TOKEN, token_type: "Bearer", scope },
      email: "ada@acme.dev",
      ...(project ? { project: { id: project.id, name: "support-bot" } } : {}),
    }),
    { mode: 0o600 },
  );

beforeEach(async () => {
  home = await mkdtemp(join(tmpdir(), "telemetry-cli-"));
  calls.length = 0;
  delete beforeRefresh.run;
  delete beforeTool.wait;
  Object.assign(registry, {
    latest: undefined,
    hang: false,
    requests: 0,
    onRequest: undefined,
    onAnswer: undefined,
  });
  Object.assign(serverState, {
    failProjects: false,
    removedFromWorkspace: false,
    errorCodes: true,
    traceUrl: QUIET_TRACE_URL,
    windows: true,
    agentAndTool: true,
    empty: false,
    findings: true,
    possibleIssues: true,
    runFailures: true,
    runFailureOccurrences: 3,
    onlyPossibleIssues: false,
    refuseKind: false,
    usageUnread: { current: false, breakdown: false },
  });

  return () => rm(home, { recursive: true, force: true });
});

const runScript = (script: string | string[], env: Record<string, string>, ...args: string[]) =>
  new Promise<{ code: number; stdout: string; stderr: string }>((resolve) => {
    execFile(
      process.execPath,
      [...[script].flat(), ...args],
      {
        env: {
          PATH: process.env.PATH,
          HOME: home,
          TELEMETRY_DEV_URL: fixture.url,
          TELEMETRY_DEV_CONFIG_DIR: home,
          NO_COLOR: "1",
          ...env,
        },
      },
      (error, stdout, stderr) => resolve({ code: error ? Number(error.code) : 0, stdout, stderr }),
    );
  });

const runWith = (env: Record<string, string>, ...args: string[]) => runScript(CLI, env, ...args);

const run = (...args: string[]) => runWith({}, ...args);

/** The address of a port that was just closed, which refuses connections. */
const closedServer = () =>
  new Promise<string>((resolve) => {
    const server = createServer().listen(0, "127.0.0.1", () => {
      const { port } = server.address() as AddressInfo;
      server.close(() => resolve(`http://127.0.0.1:${port}`));
    });
  });

const CONTROL = new RegExp(String.raw`[\u0000-\u0008\u000b-\u001f\u007f-\u009f]`);

test("human output never passes terminal escapes from captured text, and --json keeps the data", async () => {
  await signIn(PROJECTS[0]);

  const human = await run("traces");
  expect(human.code).toBe(0);
  expect(human.stdout).toContain("triage classify ticket");
  expect(human.stdout).not.toMatch(CONTROL);

  // Project names are written by any workspace member, and `use` echoes the one chosen.
  for (const result of [await run("projects"), await run("use", "eval-runner")]) {
    expect(result.code).toBe(0);
    expect(result.stdout + result.stderr).toContain("eval-runner");
    expect(result.stdout + result.stderr).not.toMatch(CONTROL);
  }

  // Alert summaries quote tool and model names that the application chose.
  const found = await run("findings");
  expect(found.code).toBe(3);
  expect(found.stdout).toContain("lookup_order failed on 40% of calls.");
  expect(found.stdout).not.toMatch(CONTROL);

  const json = await run("traces", "--json");
  expect(json.code).toBe(0);
  expect(json.stdout).not.toContain("\u001b");
  expect(JSON.parse(json.stdout).traces.map((trace: { name: string }) => trace.name)).toEqual(
    traces().traces.map((trace) => trace.name),
  );
});

test("--project matches a name in any case, and an unknown name is a usage error that lists the projects", async () => {
  await signIn();

  const matched = await run("traces", "--project", "EVAL-RUNNER", "--errors", "--json");
  expect(matched.code).toBe(0);
  expect(calls.find((call) => call.tool === "search_traces")?.args).toMatchObject({
    project_id: PROJECTS[1]!.id,
    status: "error",
  });

  const unknown = await run("traces", "-p", "billing");
  expect(unknown.code).toBe(2);
  expect(unknown.stderr).toContain("support-bot, eval-runner");
});

test("a workspace with several projects and no default asks for one instead of guessing", async () => {
  await signIn();

  const result = await run("usage");
  expect(result.code).toBe(2);
  expect(result.stderr).toContain("telemetry use");
  expect(calls.some((call) => call.tool === "get_usage_summary")).toBe(false);
});

test("commands exit 4 when signed out, and status reports it", async () => {
  const traced = await run("traces");
  expect(traced.code).toBe(4);
  expect(traced.stderr).toContain("telemetry login");

  const status = await run("status", "--json");
  expect(status.code).toBe(4);
  expect(JSON.parse(status.stdout)).toMatchObject({ signed_in: false });

  // A saved sign-in the server no longer accepts, with no refresh token to renew it.
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: "revoked", token_type: "Bearer" },
      email: EMAIL,
    }),
    { mode: 0o600 },
  );

  const refused = await run("status");
  expect(refused.code).toBe(4);
  expect(refused.stdout).toContain("Your sign-in has expired or was disconnected.");
  expect(refused.stdout).not.toContain("Signed in");
  expect(JSON.parse((await run("status", "--json")).stdout)).toMatchObject({
    signed_in: false,
    email: EMAIL,
  });

  // One that can't be checked, here for want of a server, is still reported as saved.
  const closed = await closedServer();
  await writeFile(
    join(home, sessionFile(closed)),
    JSON.stringify({ server: closed, tokens: { access_token: TOKEN, token_type: "Bearer" } }),
  );
  const unchecked = await runWith({ TELEMETRY_DEV_URL: closed }, "status");
  expect(unchecked.code).toBe(0);
  expect(unchecked.stdout).toContain("Signed in");
  expect(unchecked.stderr).toContain(
    `Couldn't check the sign-in: Couldn't reach ${new URL(closed).host} (ECONNREFUSED).`,
  );
  expect(
    JSON.parse((await runWith({ TELEMETRY_DEV_URL: closed }, "status", "--json")).stdout),
  ).toMatchObject({ signed_in: true, sign_in_verified: false });

  // A refresh the server can't answer, here an outage, isn't a refused sign-in either.
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: "expired", token_type: "Bearer", refresh_token: REFRESH_TOKEN },
      email: EMAIL,
    }),
    { mode: 0o600 },
  );
  beforeRefresh.run = async () => "unavailable";
  const outage = await run("status");
  expect(outage.code).toBe(0);
  expect(outage.stdout).toContain("Signed in");
  expect(outage.stderr).toContain(
    `Couldn't check the sign-in: Couldn't renew the sign-in with ${new URL(fixture.url).host}.`,
  );
  expect(JSON.parse((await run("status", "--json")).stdout)).toMatchObject({
    signed_in: true,
    sign_in_verified: false,
  });
  expect((await run("traces")).code).toBe(1);

  // Tokens another authorization server issued can't be renewed here, outage or not.
  const session = JSON.parse(await readFile(sessionPath(), "utf8")) as Session;
  await writeFile(
    sessionPath(),
    JSON.stringify({ ...session, tokens: { ...session.tokens, issuer: "https://elsewhere.test" } }),
    { mode: 0o600 },
  );
  expect((await run("status")).code).toBe(4);

  delete beforeRefresh.run;
  await writeFile(sessionPath(), JSON.stringify(session), { mode: 0o600 });
  expect(JSON.parse((await run("status", "--json")).stdout)).toMatchObject({
    signed_in: true,
    sign_in_verified: true,
  });
});

test("payload --field prints the whole text across pages", async () => {
  await signIn(PROJECTS[0]);

  const result = await run(
    "payload",
    "4bf92f3577b34da6a3ce929d0e0e4736",
    "f6",
    "--field",
    "output",
  );
  expect(result.code).toBe(0);
  expect(result.stdout).toBe(PAYLOADS.output);
  expect(calls.filter((call) => call.tool === "get_span_payload").length).toBeGreaterThan(1);
});

test("payload counts what it read of a long text in characters, not UTF-16 code units", async () => {
  await signIn(PROJECTS[0]);

  const result = await run("payload", "4bf92f3577b34da6a3ce929d0e0e4736", "f6", "--field", "error");
  expect(result.code).toBe(0);
  expect(result.stdout).toBe("🙂".repeat(2_000));
  expect(result.stderr).toContain("The CLI read the first 2,000 of 2,100 characters.");
});

test("trace leads with where the run failed and which calls repeated, counting parallel calls once", async () => {
  await signIn(PROJECTS[0]);

  const result = await run("trace", PARALLEL_TRACE_ID);
  expect(result.code).toBe(0);

  const lines = result.stdout.split("\n");
  // Three 1 s searches started 50 ms apart cover 100 ms to 1,200 ms: 1.1 s of the 3 s
  // trace, where adding them up would say 3 s and 100%.
  expect(lines).toContain("  execute_tool web_search  ×3  1.10s  37%");
  // The request that failed, under the tool that made it, under the agent.
  expect(lines).toContain(
    "  invoke_agent researcher › execute_tool fetch_page › GET /page  TimeoutError: Request timed out after 700 ms",
  );
  // Each failed span's id is in the tree, where payload can take it from.
  expect(lines.filter((line) => /^\s*[│ ]*\s+span \S+/.test(line))).toEqual(
    expect.arrayContaining([expect.stringMatching(/span t2: .*700 ms/)]),
  );
  expect(lines.indexOf("Errors (1)")).toBeGreaterThan(0);
  expect(lines.indexOf("Repeated (1)")).toBeGreaterThan(lines.indexOf("Errors (1)"));
  expect(lines.findIndex((line) => line.startsWith("SPAN"))).toBeGreaterThan(
    lines.indexOf("Repeated (1)"),
  );
  // Only the request where the failure began is listed and offered, not the tool and the
  // agent it passed through.
  expect(result.stderr.match(/telemetry payload .*/g)).toEqual([
    `telemetry payload ${PARALLEL_TRACE_ID} t2 --field=error`,
  ]);

  // Two chat calls that don't overlap cover 1.18 s + 1.42 s of the 4.21 s trace. Measuring
  // from the first start to the last end would say 2.64 s.
  const sequential = await run("trace", TRACE_ID);
  expect(sequential.stdout.split("\n")).toContain("  chat gpt-5  ×2  2.60s  62%");

  // A sign-in without the payloads scope isn't pointed at a command that would refuse it.
  await signIn(PROJECTS[0], "openid email offline_access telemetry:read");
  const unscoped = await run("trace", PARALLEL_TRACE_ID);
  expect(unscoped.code).toBe(0);
  expect(unscoped.stderr).not.toContain("telemetry payload");
});

test("a trace with no failures and no repeated calls goes straight to the span tree", async () => {
  await signIn(PROJECTS[0]);

  const result = await run("trace", QUIET_TRACE_ID);
  expect(result.code).toBe(0);
  expect(result.stdout).toMatch(/^SPAN /m);
  expect(result.stdout).not.toMatch(/^(Errors|Repeated) /m);
  expect(result.stderr).toBe("");
});

test("trace reads 2,000 spans or logs however few fit a page, and says what it left out", async () => {
  await signIn(PROJECTS[0]);

  serverState.longTrace = { spans: 1_990, logs: 10 };
  const whole = JSON.parse((await run("trace", LONG_TRACE_ID, "--json")).stdout);
  expect(whole.complete).toBe(true);
  expect(whole.spans).toHaveLength(1_990);
  expect(whole.logs).toHaveLength(10);

  serverState.longTrace = { spans: 2_500, logs: 1 };
  const cut = JSON.parse((await run("trace", LONG_TRACE_ID, "--json")).stdout);
  expect(cut.complete).toBe(false);
  expect(cut.spans).toHaveLength(2_040);
  expect((await run("trace", LONG_TRACE_ID)).stderr).toContain(
    "Showing the first 2,040 of 2,500 spans and 0 of 1 logs.",
  );

  serverState.longTrace = { spans: 5, logs: 2_500 };
  expect((await run("trace", LONG_TRACE_ID)).stderr).toContain(
    "Showing the first 5 of 5 spans and 2,035 of 2,500 logs.",
  );
});

test("a duration just under a full minute rounds up to it", () => {
  expect([119_499, 119_500, 3_599_700].map(formatDuration)).toEqual([
    "1m 59s",
    "2m 00s",
    "60m 00s",
  ]);
});

test("usage shows no numbers for what telemetry.dev couldn't read", async () => {
  await signIn(PROJECTS[0]);

  serverState.usageUnread = { current: true, breakdown: false };
  const totals = await run("usage");
  expect(totals.stdout).toMatch(/^Requests +–$/m);
  expect(totals.stdout).toMatch(/^Cost +–$/m);
  expect(totals.stdout).not.toContain("↓");
  expect(totals.stdout).toContain("gpt-5-mini");
  expect(totals.stderr).toContain("telemetry.dev couldn't read the totals. Run the command again.");

  serverState.usageUnread = { current: false, breakdown: true };
  const breakdown = await run("usage");
  expect(breakdown.stdout).toMatch(/^Requests +12\.5K /m);
  expect(breakdown.stderr).toContain("couldn't read the breakdown.");
  expect(breakdown.stderr).not.toContain("may be low");
});

test("trace links its dashboard page only when the server sends a web address", async () => {
  await signIn(PROJECTS[0]);

  const lines = (await run("trace", QUIET_TRACE_ID)).stdout.split("\n");
  const ids = lines.findIndex((line) => line.startsWith("  trace "));
  expect(lines[ids + 1]).toBe(`  View: ${QUIET_TRACE_URL}`);

  // A server from before trace links sends no url; the rest aren't web addresses. Each still
  // shows the trace, just without the line.
  for (const url of [undefined, "javascript:alert(1)", "file:///etc/passwd", "not a url"]) {
    serverState.traceUrl = url;
    const result = await run("trace", QUIET_TRACE_ID);
    expect(result.code).toBe(0);
    expect(result.stdout).toMatch(/^SPAN /m);
    expect(result.stdout).not.toContain("View:");
  }

  // An escape sequence in the link can't reach the terminal; the URL parser encodes it.
  serverState.traceUrl = "https://telemetry.dev/traces/\u001b]8;;https://evil.example\u0007x";
  const hostile = await run("trace", QUIET_TRACE_ID);
  expect(hostile.stdout).not.toContain("\u001b");
  expect(hostile.stdout.split("\n")).toContain(
    "  View: https://telemetry.dev/traces/%1B]8;;https://evil.example%07x",
  );

  // --json passes the server's text through as sent; only the terminal line is normalized.
  const json = await run("trace", QUIET_TRACE_ID, "--json");
  expect(JSON.parse(json.stdout).trace.url).toBe(serverState.traceUrl);
});

/** The words a POSIX shell makes of a pasted command line. */
const shellWords = (command: string) =>
  new Promise<string[]>((resolve, reject) => {
    execFile("sh", ["-c", `printf '%s\\n' ${command}`], (error, stdout) =>
      error ? reject(error) : resolve(stdout.trimEnd().split("\n")),
    );
  });

test("suggested next commands run as pasted, in the same project, and never print with --json", async () => {
  await signIn();

  // The newest trace succeeded, so the suggestion names the failed one after it.
  const listed = await run("traces", "-p", "support-bot");
  expect(listed.code).toBe(0);
  const inspect = listed.stderr.match(/Inspect the newest failure: (.*)/)?.[1];
  expect(await shellWords(inspect!)).toEqual([
    "telemetry",
    "trace",
    TRACE_ID,
    "--project=support-bot",
  ]);

  const sessions = await run("sessions", "--project=support-bot");
  expect(sessions.code).toBe(0);
  const words = await shellWords(sessions.stderr.match(/telemetry traces .*/)![0]);
  expect(words).toEqual([
    "telemetry",
    "traces",
    "--session=Ada's thread 42",
    "--project=support-bot",
  ]);

  // Run as pasted, it asks for that session in that project.
  calls.length = 0;
  expect((await run(...words.slice(1))).code).toBe(0);
  expect(calls.find((call) => call.tool === "search_traces")?.args).toMatchObject({
    project_id: PROJECTS[0]!.id,
    session_id: "Ada's thread 42",
  });

  for (const args of [["traces"], ["sessions"], ["trace", PARALLEL_TRACE_ID]]) {
    const result = await run(...args, "-p", "support-bot", "--json");
    expect(result.code).toBe(0);
    expect(result.stderr).toBe("");
  }
});

test("use saves the default project in a file only its owner can read", async () => {
  await signIn();

  const result = await run("use", "eval-runner");
  expect(result.code).toBe(0);

  const path = sessionPath();
  expect((await stat(path)).mode & 0o777).toBe(0o600);
  expect(JSON.parse(await readFile(path, "utf8"))).toMatchObject({
    project: { id: PROJECTS[1]!.id, name: "eval-runner" },
    tokens: { access_token: TOKEN },
  });
});

test("a mistyped command suggests the closest one and exits 2", async () => {
  const result = await run("tarces");
  expect(result.code).toBe(2);
  expect(result.stderr).toContain("telemetry traces");

  // Options before the command get the command moved to the front, ready to run.
  const reordered = await run("-p", "my bot", "traces", "--errors");
  expect(reordered.code).toBe(2);
  expect(reordered.stderr).toContain(
    "Put the command before its options: telemetry traces -p 'my bot' --errors",
  );
  expect(JSON.parse((await run("--json", "traces")).stderr).error).toMatchObject({
    code: "invalid_arguments",
    hint: "telemetry traces --json",
  });

  // With two command names, one could be an option's value, so no order is guessed.
  for (const unsure of [await run("--name", "logs", "traces"), await run("--name", "trace")]) {
    expect(unsure.stderr).toContain("Put the command before its options, as in telemetry traces");
    expect(unsure.stderr).not.toContain("--name");
  }

  // Commands in messages paste as they are: in a POSIX shell, backticks would run them.
  for (const message of [await run("traces"), await run("traces", "--bogus")]) {
    expect(message.stderr).not.toContain("`");
  }
});

test("-v prints the version, like --version", async () => {
  for (const flag of ["-v", "--version"]) {
    expect(await run(flag)).toMatchObject({ code: 0, stdout: `${VERSION}\n` });
  }

  // After a command, it prints the version instead of running the command.
  await signIn(PROJECTS[0]);

  for (const argv of [
    ["logout", "--version"],
    ["traces", "-v"],
  ]) {
    expect(await run(...argv)).toMatchObject({ code: 0, stdout: `${VERSION}\n` });
  }

  expect(calls).toEqual([]);
  expect((await savedSession()).tokens).toBeDefined();
});

test("help takes --no-color before its topic, or without one", async () => {
  expect(await run("help", "--no-color")).toMatchObject({
    code: 0,
    stdout: expect.stringContaining("telemetry <command> [options]"),
  });
  expect(await run("help", "--no-color", "traces")).toMatchObject({
    code: 0,
    stdout: expect.stringContaining("telemetry traces [options]"),
  });
});

test("an empty option value, as from an unset shell variable, is refused, but an empty --cursor is the first page", async () => {
  await signIn(PROJECTS[0]);

  for (const [command, option] of [
    ["traces", "--project"],
    ["traces", "--session"],
    ["sessions", "--user"],
    ["findings", "--kind"],
    ["logs", "--since"],
  ] as const) {
    const result = await run(command, option, "");
    expect(result.code).toBe(2);
    expect(result.stderr).toContain(`${option} needs a value.`);
  }

  expect(calls).toEqual([]);
  expect((await run("traces", "--cursor", "")).code).toBe(0);
});

test("input that isn't valid exits 2 before calling telemetry.dev, even from a script", async () => {
  await signIn(PROJECTS[0]);

  const invalid = [
    await run("--bogus"),
    await run("constructor"),
    await run("help", "constructor"),
    await run("usage", "--range", "constructor"),
    await run("logs", "--level", "__proto__"),
    await run("traces", "checkout", "failed"),
    await run("login", "--finish", ""),
    await runWith({ TELEMETRY_DEV_URL: "telemetry.dev" }, "status"),
  ];

  expect(invalid.map((result) => result.code)).toEqual(invalid.map(() => 2));
  expect(calls).toEqual([]);
});

test("with --json, an error is one JSON line on stderr with a code to branch on, and stdout stays empty", async () => {
  const errorOf = async (result: { code: number; stdout: string; stderr: string }) => {
    expect(result.stdout).toBe("");
    expect(result.stderr.trim().split("\n")).toHaveLength(1);

    return { exit: result.code, ...JSON.parse(result.stderr).error };
  };

  expect(await errorOf(await run("traces", "--json"))).toMatchObject({
    exit: 4,
    code: "not_signed_in",
    hint: "telemetry login",
    retryable: false,
    exit_code: 4,
  });

  await signIn(PROJECTS[0]);

  expect(await errorOf(await run("traces", "--limit", "99", "--json"))).toMatchObject({
    exit: 2,
    code: "invalid_arguments",
    exit_code: 2,
  });
  expect(await errorOf(await run("traces", "--project", "nope", "--json"))).toMatchObject({
    exit: 2,
    code: "project_not_found",
    hint: "telemetry projects",
  });
  expect(await errorOf(await run("trace", "0000", "--json"))).toMatchObject({
    exit: 1,
    code: "trace_not_found",
    message: "Trace not found or outside retention",
  });

  const closed = await closedServer();
  await writeFile(
    join(home, sessionFile(closed)),
    JSON.stringify({ server: closed, tokens: { access_token: TOKEN, token_type: "Bearer" } }),
  );
  expect(
    await errorOf(
      await runWith(
        { TELEMETRY_DEV_URL: closed },
        "traces",
        "--project",
        PROJECTS[0]!.id,
        "--json",
      ),
    ),
  ).toMatchObject({ exit: 1, code: "unreachable", retryable: true });

  // The error names the deployment it couldn't reach, and a proxy that Node.js ignores.
  const unreachable = (env: Record<string, string>) =>
    runWith({ TELEMETRY_DEV_URL: closed, ...env }, "traces", "--project", PROJECTS[0]!.id);
  const host = new URL(closed).host;
  const proxied = await unreachable({ HTTPS_PROXY: "http://proxy.example.test:8080" });
  expect(proxied.stderr).toContain(`Couldn't reach ${host} (ECONNREFUSED).`);
  expect(proxied.stderr).toContain("NODE_USE_ENV_PROXY=1");
  expect((await unreachable({})).stderr).not.toContain("proxy");
  const enabled = await unreachable({
    HTTPS_PROXY: "http://proxy.example.test:8080",
    NODE_USE_ENV_PROXY: "1",
  });
  expect(enabled.stderr).toContain(`Couldn't reach ${host}`);
  expect(enabled.stderr).not.toContain("proxy");

  // After `--`, --json is a value, so the error stays the line a person reads.
  const value = await run("use", "--", "--json");
  expect(value.code).toBe(2);
  expect(value.stderr).toMatch(/^error No project "--json"/);

  // The same failures without --json keep the line a person reads.
  const human = await run("trace", "0000");
  expect(human.code).toBe(1);
  expect(human.stderr).toBe("error Trace not found or outside retention\n");
});

test("the code telemetry.dev gives a tool error becomes the CLI's code, exit code, and hint", async () => {
  const errorOf = async (...args: string[]) => {
    const result = await run(...args, "--json");
    expect(result.stdout).toBe("");

    return { exit: result.code, ...JSON.parse(result.stderr).error };
  };

  // A default project or a project id goes to telemetry.dev without a lookup first.
  const deleted = "0f0e0d0c-0b0a-4908-8706-050403020100";
  await signIn({ ...PROJECTS[0]!, id: deleted });
  expect(await errorOf("traces")).toMatchObject({
    exit: 2,
    code: "project_not_found",
    hint: "telemetry projects",
  });
  expect(await errorOf("traces", "--project", deleted)).toMatchObject({
    code: "project_not_found",
  });
  // People read the CLI's own words, not the text written for an agent.
  expect((await run("traces", "--project", deleted)).stderr).toMatch(
    /^error That project isn't in this workspace/,
  );

  await signIn(PROJECTS[0]);
  expect(await errorOf("traces", "--cursor", "bm90LWEtY3Vyc29y")).toMatchObject({
    exit: 2,
    code: "invalid_cursor",
    retryable: false,
  });

  serverState.failProjects = true;
  expect(await errorOf("projects")).toMatchObject({
    exit: 1,
    code: "server_error",
    message: "telemetry.dev could not complete this request. Try again shortly.",
    retryable: true,
  });

  serverState.removedFromWorkspace = true;
  expect(await errorOf("traces")).toMatchObject({
    exit: 4,
    code: "access_denied",
    hint: "telemetry login",
  });

  // A server from before the codes, and a code this CLI doesn't know, stay tool_error.
  serverState.errorCodes = false;
  expect(await errorOf("traces")).toMatchObject({
    exit: 1,
    code: "tool_error",
    message: "Not a member of this workspace",
    retryable: false,
  });

  const { toolError } = await import("../src/errors.ts");
  expect(
    toolError("Plan limit reached", { "dev.telemetry/error": { code: "plan_limit" } }),
  ).toMatchObject({
    code: "tool_error",
    message: "Plan limit reached",
  });
  expect(
    toolError("…", { "dev.telemetry/error": { code: "payloads_not_allowed", retryable: false } }),
  ).toMatchObject({ code: "payloads_not_allowed", exitCode: 4, hint: "telemetry login" });
  expect(
    toolError("Span not found", {
      "dev.telemetry/error": { code: "span_not_found", retryable: false },
    }),
  ).toMatchObject({ code: "span_not_found", exitCode: 1, message: "Span not found" });
});

const argsOf = (tool: string) => calls.find((call) => call.tool === tool)?.args;

test("a deployment from before --since and the new traces filters fails instead of printing results it didn't filter", async () => {
  await signIn(PROJECTS[0]);
  serverState.windows = false;

  const human = await run("traces", "--since", "2h");
  expect(human).toMatchObject({ code: 1, stdout: "" });
  expect(human.stderr).toBe(
    "error This telemetry.dev deployment doesn't support --since yet and would have ignored it. Run the command without it.\n",
  );

  const failures = await Promise.all(
    [
      ["traces", "--model", "gpt-5"],
      ["traces", "--until", "1h", "--operation", "chat"],
      ["traces", "--tool", "refund"],
      ["sessions", "--since", "7d"],
    ].map((args) => run(...args, "--json")),
  );

  for (const result of failures) {
    expect(result).toMatchObject({ code: 1, stdout: "" });
    expect(JSON.parse(result.stderr).error).toMatchObject({
      code: "server_unsupported",
      retryable: false,
      exit_code: 1,
    });
  }

  expect(failures.map((result) => JSON.parse(result.stderr).error.message)).toEqual([
    "This telemetry.dev deployment doesn't support --model yet and would have ignored it. Run the command without it.",
    "This telemetry.dev deployment doesn't support --until and --operation yet and would have ignored them. Run the command without them.",
    "This telemetry.dev deployment doesn't support --tool yet and would have ignored it. Run the command without it.",
    "This telemetry.dev deployment doesn't support --since yet and would have ignored it. Run the command without it, or use --range.",
  ]);

  // Without them, and with `--until now`, which sends nothing, the same server answers.
  calls.length = 0;
  for (const args of [["traces"], ["traces", "--until", "now"], ["sessions", "--range", "7d"]]) {
    expect((await run(...args)).code).toBe(0);
  }
  expect(calls.map((call) => Object.hasOwn(call.args, "until"))).toEqual([false, false, false]);
});

test("a deployment that refuses --agent and --tool fails with server_unsupported", async () => {
  await signIn(PROJECTS[0]);
  serverState.agentAndTool = false;

  const refused = await run("traces", "--model", "gpt-5", "--tool", "refund", "--json");
  expect(refused).toMatchObject({ code: 1, stdout: "" });
  expect(JSON.parse(refused.stderr).error).toMatchObject({
    code: "server_unsupported",
    message:
      "This telemetry.dev deployment doesn't support --tool yet. Run the command without it.",
  });

  // The server names only the first, but it has neither.
  const both = await run("traces", "--agent", "planner", "--tool", "refund", "--json");
  expect(JSON.parse(both.stderr).error.message).toBe(
    "This telemetry.dev deployment doesn't support --agent and --tool yet. Run the command without them.",
  );

  // Its other errors stay as they are.
  expect(JSON.parse((await run("traces", "--cursor", "nope", "--json")).stderr).error.code).toBe(
    "invalid_cursor",
  );
  expect((await run("traces", "--model", "gpt-5")).code).toBe(0);
});

test("--since and --until are checked before any call, and --range can't be combined with them", async () => {
  await signIn(PROJECTS[0]);

  const invalid = [
    ["traces", "--since", "yesterday"],
    ["traces", "--since", "0h"],
    ["traces", "--since", "100000d"],
    ["traces", "--since", "90s"],
    ["traces", "--since", "now"],
    ["traces", "--since", "2026-02-30"],
    ["traces", "--since", "2026-10-30T24:00"],
    ["traces", "--since", "2026-10-30T14:00Z"],
    ["traces", "--since", "2026-10-30T14:00:00+16:00"],
    ["traces", "--until", "2026-10-30 14:00"],
    ["traces", "--since", "2026-10-30", "--until", "2026-10-29"],
    // The same instant written in two zones.
    ["traces", "--since", "2026-10-30T10:00:00Z", "--until", "2026-10-30T06:00:00-04:00"],
    ["sessions", "--range", "7d", "--since", "2h"],
    ["sessions", "--range", "24h", "--until", "2026-10-30"],
    // As from an unset shell variable.
    ["logs", "--since", ""],
    ["traces", "--since", "2026-10-30T14:00:00.1234567890Z"],
  ];
  // With a project named, a check made after the project lookup would show as a call.
  const results = await Promise.all(invalid.map((args) => run(...args, "-p", "support-bot")));

  expect(results.map((result) => result.code)).toEqual(invalid.map(() => 2));
  expect(calls).toEqual([]);
  expect(results[0]!.stderr).toBe(
    'error --since must be a duration such as 30m, 2h, or 7d, a date such as 2026-10-30, or a time such as 2026-10-30T14:00 or 2026-10-30T14:00:00Z, not "yesterday".\n',
  );
  expect(results[10]!.stderr).toBe(
    "error --since must be earlier than --until: 2026-10-30 is not before 2026-10-29.\n",
  );
  expect(results[12]!.stderr).toBe(
    "error --range can't be combined with --since or --until. Use one or the other.\n",
  );
});

test("a date or a time without a zone is read in this machine's zone, with the offset in force that day", async () => {
  await signIn(PROJECTS[0]);

  // New York moved its clocks from 2:00 to 3:00 on 2026-03-08, so that day began at
  // -05:00 and its noon was at -04:00. The fixture may refuse dates past retention; the
  // arguments sent are what this checks.
  await runWith(
    { TZ: "America/New_York" },
    "traces",
    "--since",
    "2026-03-08",
    "--until",
    "2026-03-08T12:00",
    "--json",
  );
  expect(argsOf("search_traces")).toMatchObject({
    since: "2026-03-08T00:00:00-05:00",
    until: "2026-03-08T12:00:00-04:00",
  });

  calls.length = 0;
  await runWith({ TZ: "Asia/Tokyo" }, "sessions", "--since", "2026-03-08T09:30:15.5", "--json");
  expect(argsOf("search_sessions")).toMatchObject({ since: "2026-03-08T09:30:15.500+09:00" });

  // A time the clocks skip moves past the gap and is sent as the clock then reads, so the
  // instant sent is the one the CLI compared. Offsets keep their minutes: Chatham changes
  // from +12:45 to +13:45 on 2026-09-27, and Kolkata is +05:30.
  for (const [zone, typed, sent] of [
    ["America/New_York", "2026-03-08T02:30", "2026-03-08T03:30:00-04:00"],
    ["Pacific/Chatham", "2026-09-06T10:00", "2026-09-06T10:00:00+12:45"],
    ["Pacific/Chatham", "2026-10-06T10:00", "2026-10-06T10:00:00+13:45"],
    ["Asia/Kolkata", "2026-10-30", "2026-10-30T00:00:00+05:30"],
  ] as const) {
    calls.length = 0;
    await runWith({ TZ: zone }, "traces", "--since", typed, "--json");
    expect(argsOf("search_traces")).toMatchObject({ since: sent });
  }
});

test("durations and times with a zone go to telemetry.dev as typed, and --json keeps the window", async () => {
  await signIn(PROJECTS[0]);

  const listed = await run("traces", "--since", "90m", "--until", "30m", "--json");
  expect(listed.code).toBe(0);
  expect(argsOf("search_traces")).toMatchObject({ since: "90m", until: "30m" });

  const { window } = JSON.parse(listed.stdout);
  expect(Date.parse(window.until) - Date.parse(window.since)).toBe(60 * 60_000);
  expect(window.capped_by_retention).toBe(false);

  // 09:00 UTC is before 06:00 at UTC-4, which is 10:00 UTC. The day is yesterday, because the
  // server rejects a window that ends before the project's retention.
  const day = new Date(Date.now() - 24 * 60 * 60_000).toISOString().slice(0, 10);
  const since = `${day}T09:00:00Z`;
  const until = `${day}T06:00:00-04:00`;
  calls.length = 0;
  const zoned = await run("sessions", "--since", since, "--until", until, "--json");
  expect(zoned.code).toBe(0);
  expect(argsOf("search_sessions")).toMatchObject({ since, until });
});

test("a --since past the project's retention is noted, and the default whole-retention window isn't", async () => {
  // This project keeps 30 days.
  await signIn(PROJECTS[0]);

  const capped = await run("traces", "--since", "45d");
  expect(capped.code).toBe(0);
  expect(capped.stderr).toMatch(/This project keeps data from .* on, so the window starts there\./);

  // An empty list is when the note matters most.
  const empty = await run("logs", "--since", "45d", "--level", "debug");
  expect(empty.code).toBe(0);
  expect(empty.stderr).toContain("No logs match.");
  expect(empty.stderr).toMatch(/This project keeps data from .* on, so the window starts there\./);

  // Without --since, traces searches the whole retention, which the server marks as capped.
  const plain = await run("traces");
  expect(plain.code).toBe(0);
  expect(plain.stderr).not.toContain("keeps data from");
});

test("the next-page command keeps --since and the filters, and runs as pasted", async () => {
  await signIn(PROJECTS[0]);

  const argv = ["traces", "--since", "2h", "--model", "gpt-5", "--agent", "planner", "--errors"];
  const listed = await run(...argv);
  expect(listed.code).toBe(0);

  const words = await shellWords(listed.stderr.match(/More: (.*)/)![1]!);
  expect(words).toEqual(["telemetry", ...argv, `--cursor=${traces().next_cursor}`]);

  calls.length = 0;
  expect((await run(...words.slice(1))).code).toBe(0);
  expect(argsOf("search_traces")).toMatchObject({
    since: "2h",
    model: "gpt-5",
    agent: "planner",
    status: "error",
    cursor: traces().next_cursor,
  });
});

test("a window telemetry.dev refuses is a usage error with its reason", async () => {
  await signIn(PROJECTS[0]);

  // Only the server's clock can say that 1h ago comes after 2h ago.
  const reversed = await run("traces", "--since", "1h", "--until", "2h", "--json");
  expect(reversed).toMatchObject({ code: 2, stdout: "" });
  expect(JSON.parse(reversed.stderr).error).toMatchObject({
    code: "invalid_arguments",
    message: expect.stringMatching(/^since \S+Z must be earlier than until \S+Z\.$/),
    retryable: false,
    exit_code: 2,
  });

  const expired = await run("sessions", "--since", "2000-01-01", "--until", "2000-01-02");
  expect(expired.code).toBe(2);
  expect(expired.stderr).toMatch(
    /^error until 2000-01-02T\S+ is not after the start of this project's 30-day retention, \S+, so no data is left in the window\. Use a later until\.\n$/,
  );
  expect(calls.map((call) => call.tool)).toEqual(["search_traces", "search_sessions"]);
});

const messages = (stdout: string) =>
  (JSON.parse(stdout) as { logs: { message: string }[] }).logs.map((log) => log.message);

test("logs --cursor against a deployment from before log pages fails instead of printing the first page again", async () => {
  await signIn(PROJECTS[0]);

  const { next_cursor: cursor } = JSON.parse((await run("logs", "--limit", "2", "--json")).stdout);
  expect(cursor).toEqual(expect.any(String));

  serverState.windows = false;
  calls.length = 0;

  const human = await run("logs", "--limit", "2", "--cursor", cursor);
  expect(human).toMatchObject({ code: 1, stdout: "" });
  expect(human.stderr).toBe(
    "error This telemetry.dev deployment doesn't support --cursor yet and would have ignored it. Run the command without it.\n",
  );

  const json = await run("logs", "--limit", "2", "--cursor", cursor, "--json");
  expect(json).toMatchObject({ code: 1, stdout: "" });
  expect(JSON.parse(json.stderr).error).toMatchObject({
    code: "server_unsupported",
    retryable: false,
  });
  expect(calls.filter((call) => call.tool === "list_logs")).toHaveLength(2);

  const windowed = await run("logs", "--since", "2h", "--json");
  expect(JSON.parse(windowed.stderr).error).toMatchObject({
    code: "server_unsupported",
    message:
      "This telemetry.dev deployment doesn't support --since yet and would have ignored it. Run the command without it, or use --range.",
  });

  // Without a cursor, the same server lists its newest logs, with no next page to offer.
  const plain = await run("logs");
  expect(plain.code).toBe(0);
  expect(plain.stdout).toMatch(/^10,128 logs in the last 7 days · /);
  expect(plain.stderr).toContain("Raise --limit");
  expect(plain.stderr).not.toContain("More:");
});

test("a logs cursor reused with another --level is refused, and with another --limit it continues", async () => {
  await signIn(PROJECTS[0]);

  const first = JSON.parse((await run("logs", "--limit", "1", "--json")).stdout);
  const cursor = first.next_cursor as string;

  const changed = await run("logs", "--level", "error", "--limit", "1", "--cursor", cursor);
  expect(changed).toMatchObject({ code: 2, stdout: "" });
  expect(changed.stderr).toBe(
    "error That cursor isn't from an earlier page of this command with these options. Run it again without --cursor.\n",
  );
  expect(calls.at(-1)?.args).toMatchObject({ level: "error", cursor });

  const relimited = await run("logs", "--limit", "2", "--cursor", cursor, "--json");
  expect(relimited.code).toBe(0);
  expect(messages(relimited.stdout)).toEqual(
    logs()
      .logs.slice(1, 3)
      .map((log) => log.message),
  );
});

test("logs pages through with the More command, without repeating a log", async () => {
  await signIn(PROJECTS[0]);

  let argv = ["logs", "--limit", "2", "--since", "2h"];
  const seen: string[] = [];

  for (let page = 1; page <= 4; page += 1) {
    const human = await run(...argv);
    expect(human.code).toBe(0);
    // With --since, the header says which times the counts cover.
    expect(human.stdout).toMatch(/^10,128 logs from \w{3} \d+ \d\d:\d\d:\d\d to \w{3} \d+ /);

    const json = await run(...argv, "--json");
    expect(JSON.parse(json.stdout).range_days).toBeNull();
    seen.push(...messages(json.stdout));

    const more = human.stderr.match(/More: (.*)/)?.[1];

    if (more === undefined) {
      expect(JSON.parse(json.stdout).next_cursor).toBeNull();
      break;
    }

    argv = (await shellWords(more)).slice(1);
    expect(argv.slice(0, 5)).toEqual(["logs", "--limit", "2", "--since", "2h"]);
  }

  expect(seen).toEqual(logs().logs.map((log) => log.message));
});

test("a request that times out inside fetch is a retryable timeout, not a failed request", async () => {
  const { Api } = await import("../src/api.ts");

  for (const code of [
    "UND_ERR_CONNECT_TIMEOUT",
    "UND_ERR_HEADERS_TIMEOUT",
    "UND_ERR_BODY_TIMEOUT",
  ]) {
    vi.stubGlobal("fetch", () =>
      Promise.reject(
        new TypeError("fetch failed", { cause: Object.assign(new Error(""), { code }) }),
      ),
    );

    const api = new Api({
      server: fixture.url,
      tokens: { access_token: TOKEN, token_type: "Bearer" },
    });

    try {
      await expect(api.call("list_projects")).rejects.toMatchObject({
        code: "timeout",
        retryable: true,
        exitCode: 1,
      });
    } finally {
      vi.unstubAllGlobals();
      await api.close();
    }
  }
});

const savedSession = async () => JSON.parse(await readFile(sessionPath(), "utf8"));

test("a shell without a terminal signs in with --no-browser, then --finish, keeping the old sign-in until then and revoking it after", async () => {
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: TOKEN, token_type: "Bearer", refresh_token: "previous-refresh" },
      project: { id: PROJECTS[1].id, name: "eval-runner" },
    }),
    { mode: 0o600 },
  );

  const started = await run("login", "--no-browser");
  expect(started.code).toBe(0);
  expect(started.stderr).toContain("telemetry login --finish");

  const link = started.stderr.match(/http:\/\/127\.0\.0\.1:\d+\/authorize\?\S+/)?.[0];
  expect(link).toBeDefined();
  expect(await savedSession()).toMatchObject({ tokens: { access_token: TOKEN }, pending: {} });

  // The browser, after the person selects Allow.
  const approved = await fetch(link!, { redirect: "manual" });
  const address = approved.headers.get("location")!;

  // A code the server refuses, such as an expired one, ends with a reason, not a stack.
  const refusedAddress = new URL(address);
  refusedAddress.searchParams.set("code", "expired");
  const refused = await run("login", "--finish", refusedAddress.href);
  expect(refused.code).toBe(4);
  expect(refused.stderr).toContain("telemetry login");
  expect(refused.stderr).not.toContain("    at ");
  expect(calls.some((call) => call.tool === "oauth:revoke")).toBe(false);
  expect(await savedSession()).toMatchObject({ tokens: { access_token: TOKEN }, pending: {} });

  const finished = await run("login", "--finish", address);
  expect(finished.code).toBe(0);
  expect(finished.stderr).toContain("eval-runner");
  expect(finished.stderr).not.toMatch(CONTROL);

  // The workspace has two projects, so only the previous default can say which to keep.
  const session = await savedSession();
  expect(session).toMatchObject({
    email: EMAIL,
    tokens: { refresh_token: REFRESH_TOKEN },
    project: { id: PROJECTS[1].id },
  });
  expect(session.pending).toBeUndefined();

  // The sign-in it replaced no longer works at the server.
  expect(calls.filter((call) => call.tool === "oauth:revoke").map((call) => call.args)).toEqual([
    expect.objectContaining({ token: "previous-refresh", client_id: "fixture-client" }),
  ]);

  // The fixture rejects a code without the verifier its challenge came from.
  expect(calls.some((call) => call.tool === "oauth:authorization_code")).toBe(true);

  const again = await run("login", "--finish", address);
  expect(again.code).toBe(4);
});

test("a browser sign-in also takes the pasted address, for a browser that never opened or is on another device", async () => {
  // Openers that open nothing, as when xdg-open is missing or has no browser to hand to.
  const bin = await mkdtemp(join(tmpdir(), "telemetry-cli-bin-"));
  for (const name of ["open", "xdg-open"]) {
    await writeFile(join(bin, name), "#!/bin/sh\n", { mode: 0o755 });
  }

  // `login` on a terminal, once its paste prompt is up.
  const prompted = async (...args: string[]) => {
    const child = spawn(
      process.execPath,
      ["--import", "data:text/javascript,process.stdin.isTTY=true", CLI, "login", ...args],
      {
        env: {
          PATH: `${bin}:${process.env.PATH}`,
          HOME: home,
          TELEMETRY_DEV_URL: fixture.url,
          TELEMETRY_DEV_CONFIG_DIR: home,
          NO_COLOR: "1",
          DISPLAY: ":0",
        },
      },
    );
    const output = { stderr: "" };
    child.stderr.on("data", (chunk: Buffer) => {
      output.stderr += chunk.toString();
    });
    const exited = new Promise<number | null>((resolve) => child.on("exit", resolve));

    for (let waited = 0; !output.stderr.includes("paste its address here"); waited += 25) {
      if (waited > 4000) {
        child.kill();
        throw new Error(`no paste prompt:\n${output.stderr}`);
      }
      await sleep(25);
    }

    const link = output.stderr.match(/http:\/\/127\.0\.0\.1:\d+\/authorize\?\S+/)![0];

    return { child, output, exited, link };
  };

  try {
    const pasted = await prompted();
    expect(pasted.output.stderr).toContain("Opening your browser");

    // Approved on a device that can't reach this machine's loopback address.
    const approved = await fetch(pasted.link, { redirect: "manual" });
    pasted.child.stdin.end(`${approved.headers.get("location")}\n`);
    expect(await pasted.exited).toBe(0);
    expect(pasted.output.stderr).toContain(`Signed in as ${EMAIL}`);
    expect(await savedSession()).toMatchObject({ tokens: { refresh_token: REFRESH_TOKEN } });

    // Ctrl-D only ends the prompt; the browser on this machine still finishes.
    const closed = await prompted();
    closed.child.stdin.end();
    await sleep(100);
    await fetch(closed.link);
    expect(await closed.exited).toBe(0);
    expect(closed.output.stderr).toContain(`Signed in as ${EMAIL}`);

    // Without a browser, Ctrl-D leaves nothing to wait for.
    const cancelled = await prompted("--no-browser");
    cancelled.child.stdin.end();
    expect(await cancelled.exited).toBe(4);
    expect(cancelled.output.stderr).toContain("error Sign-in was cancelled.");
    expect(cancelled.output.stderr).not.toContain("    at ");
  } finally {
    await rm(bin, { recursive: true, force: true });
  }
});

// Windows as far as the CLI can tell; Node's path module was already chosen at startup.
const WINDOWS = [
  "--import",
  "data:text/javascript,Object.defineProperty(process,'platform',{value:'win32'})",
];

test("on Windows, printed commands use the double quotes cmd.exe and PowerShell share, or aren't printed", async () => {
  const windows = (...args: string[]) => runScript([...WINDOWS, CLI], {}, ...args);

  const started = await windows("login", "--no-browser");
  expect(started.stderr).toContain(`  telemetry login --finish "<address>"`);
  expect(JSON.parse((await windows("login", "--json")).stdout).next).toBe(
    `telemetry login --finish "<address>"`,
  );

  await signIn(PROJECTS[0]);
  const spaced = await windows("traces", "--name", "support answer");
  expect(spaced.code).toBe(0);
  expect(spaced.stderr).toMatch(/More: telemetry traces --name "support answer" --cursor=\S+/);

  // cmd.exe expands %name% even in quotes, and a backslash before the closing quote
  // escapes it, so only the cursor is printed for these.
  for (const name of ["100%done%", "build\\"]) {
    const unquotable = await windows("traces", "--name", name);
    expect(unquotable.code).toBe(0);
    expect(unquotable.stderr).not.toContain("More: telemetry");
    expect(unquotable.stderr).toMatch(/More: run the same command with --cursor=\S+/);
  }
});

test("started by npx, every next step runs through npx, since npx leaves no telemetry on PATH", async () => {
  // Where npx unpacks a package, with the bin linked the way npx links it.
  const bin = join(home, ".npm", "_npx", "ce03004f394ebab2", "node_modules", ".bin");
  await mkdir(bin, { recursive: true });
  await symlink(CLI, join(bin, "telemetry.ts"));
  const npx = (...args: string[]) => runScript(join(bin, "telemetry.ts"), {}, ...args);

  // A default project deleted since, which the new sign-in must not keep.
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      project: { id: "0f0e0d0c-0b0a-4908-8706-050403020100", name: "deleted" },
    }),
    { mode: 0o600 },
  );

  const started = await npx("login", "--no-browser");
  expect(started.stderr).toContain("  npx @telemetry-dev/cli login --finish '<address>'");

  const link = started.stderr.match(/http:\/\/127\.0\.0\.1:\d+\/authorize\?\S+/)![0];
  const approved = await fetch(link, { redirect: "manual" });
  const finished = await npx("login", "--finish", approved.headers.get("location")!);
  expect(finished.code).toBe(0);
  expect(finished.stderr).toContain("Choose a default: npx @telemetry-dev/cli use support-bot");
  expect(finished.stderr).toContain(
    "To run it as telemetry, install it: npm install --global @telemetry-dev/cli",
  );
  expect(finished.stderr).not.toMatch(/(?<!-)telemetry (use|login|traces)/);

  expect((await npx("traces", "--bogus")).stderr).toContain(
    "Run npx @telemetry-dev/cli traces --help.",
  );

  const unset = await npx("traces", "--json");
  expect(JSON.parse(unset.stderr).error).toMatchObject({
    code: "project_required",
    hint: "npx @telemetry-dev/cli projects",
  });
});

// A person's terminal: the CLI checks for updates only when its output is read on one.
const TERMINAL = [
  "--import",
  "data:text/javascript,process.stdout.isTTY=process.stderr.isTTY=true;process.stdout.columns=200",
];

const NEWER = `${Number(VERSION.split(".")[0]) + 1}.0.0`;
const NOTICE = `telemetry ${NEWER} is available (you have ${VERSION}).`;

const updateCheckPath = () => join(home, "update-check.json");

/** The CLI started from `script` on a terminal, asking the fixture for npm's dist-tags. */
const onTerminal = (script: string, env: Record<string, string>, ...args: string[]) =>
  runScript([...TERMINAL, script], { npm_config_registry: `${fixture.url}/`, ...env }, ...args);

/** A link to the CLI where a package manager would start it from. */
const installedAt = async (...path: string[]) => {
  const script = join(home, ...path);
  await mkdir(join(script, ".."), { recursive: true });
  await symlink(CLI, script);

  return script;
};

const checkedToday = (latest: string) =>
  writeFile(updateCheckPath(), JSON.stringify({ latest, checked_at: new Date().toISOString() }), {
    mode: 0o600,
  });

test("on a terminal, a newer CLI on npm is announced after the output with the update for how it was installed, and npm is asked once a day", async () => {
  await signIn(PROJECTS[0]);
  registry.latest = NEWER;

  // telemetry.dev answers after npm, as it does for a command that waits on a query.
  beforeTool.wait = new Promise<void>((resolve) => {
    registry.onAnswer = resolve;
  });

  const first = await onTerminal(CLI, {}, "traces");
  expect(first.code).toBe(0);
  expect(first.stdout).toContain("triage classify ticket");
  expect(
    first.stderr.endsWith(`\n${NOTICE} Update: npm install --global @telemetry-dev/cli@latest\n`),
  ).toBe(true);
  expect((await stat(updateCheckPath())).mode & 0o777).toBe(0o600);

  // Within the day, npm isn't asked again, even by a command that gives it time to answer.
  beforeTool.wait = Promise.race([
    new Promise<void>((resolve) => {
      registry.onRequest = resolve;
    }),
    sleep(500),
  ]);
  expect((await onTerminal(CLI, {}, "traces")).stderr).toContain(NOTICE);
  expect(registry.requests).toBe(1);
  delete beforeTool.wait;

  // The day's answer is saved, so a command that ends at once still says it.
  const status = await onTerminal(CLI, {}, "status");
  expect(status.stderr).toContain(NOTICE);
  expect(registry.requests).toBe(1);

  // Runner paths are the ones npx, pnpm dlx with its cache moved, Yarn's dlx, and bunx
  // use. npm's global folder can have any prefix, with Windows' shim next to it.
  const PKG = ["node_modules", "@telemetry-dev", "cli", "cli.ts"];
  await mkdir(join(home, "npm-global"), { recursive: true });
  await writeFile(join(home, "npm-global", "telemetry.cmd"), "");
  const updates: [string[], string][] = [
    [
      [".npm", "_npx", "ce03004f394ebab2", "node_modules", ".bin", "telemetry.ts"],
      "Run npx @telemetry-dev/cli@latest, or install it: npm install --global @telemetry-dev/cli",
    ],
    [
      [
        "cache",
        "dlx",
        "c2d73a85dbd5d3bd60e628be629939cd",
        "mw15n7mj-nzn",
        "node_modules",
        ".bin",
        "telemetry.ts",
      ],
      "Run pnpm dlx @telemetry-dev/cli@latest, or install it: pnpm add --global @telemetry-dev/cli",
    ],
    [
      ["xfs-768a7bf7", "dlx-32213", ".yarn", "cache", "cli.zip", ...PKG],
      "Run yarn dlx @telemetry-dev/cli@latest, or install it: npm install --global @telemetry-dev/cli",
    ],
    [
      ["bunx-501-@telemetry-dev", "cli@latest", ...PKG],
      "Run bunx @telemetry-dev/cli@latest, or install it: bun add --global @telemetry-dev/cli",
    ],
    [
      ["pnpm", "global", "v11", "a1", ...PKG],
      "Update: pnpm add --global @telemetry-dev/cli@latest",
    ],
    [["npm-global", ...PKG], "Update: npm install --global @telemetry-dev/cli@latest"],
    [[".npm-global", "lib", ...PKG], "Update: npm install --global @telemetry-dev/cli@latest"],
    [
      [".volta", "tools", "image", "packages", "@telemetry-dev", "cli", "lib", ...PKG],
      "Update: volta install @telemetry-dev/cli@latest",
    ],
    [
      ["AppData", "Local", "Volta", "tools", "image", "packages", "@telemetry-dev", "cli", ...PKG],
      "Update: volta install @telemetry-dev/cli@latest",
    ],
    [
      [".my-pnpm", "global", "v11", "a".repeat(64), ...PKG],
      "Update: pnpm add --global @telemetry-dev/cli@latest",
    ],
    [[".bun", "install", "global", ...PKG], "Update: bun add --global @telemetry-dev/cli@latest"],
    [
      ["AppData", "Local", "Yarn", "Data", "global", ...PKG],
      "Update: yarn global add @telemetry-dev/cli@latest",
    ],
  ];

  for (const [path, update] of updates) {
    expect((await onTerminal(await installedAt(...path), {}, "status")).stderr).toContain(
      `${NOTICE} ${update}`,
    );
  }

  // A project's lockfile pins its version, so it neither asks npm nor says anything:
  // also in a folder named like npm's global one, bunx's, or pnpm dlx's, and from Yarn's
  // Plug'n'Play cache, which has no package.json next to its node_modules.
  await rm(updateCheckPath());

  for (const [project, ...path] of [
    ["lib", ...PKG],
    ["bunx-demo", "node_modules", ".bin", "telemetry.ts"],
    ["dlx", "apps", "web", "node_modules", ".bin", "telemetry.ts"],
  ] as const) {
    await mkdir(join(home, project), { recursive: true });
    await writeFile(join(home, project, "package.json"), "{}");
    const dependency = await onTerminal(await installedAt(project, ...path), {}, "status");
    expect(dependency.stderr).not.toContain("is available");
  }

  const pnp = [".yarn", "berry", "cache", "@telemetry-dev-cli-npm-0.1.6-abc-10c0.zip", ...PKG];
  expect((await onTerminal(await installedAt(...pnp), {}, "status")).stderr).not.toContain(
    "is available",
  );

  expect(registry.requests).toBe(1);

  // Agents read the saved answer from status --json, which never asks npm itself.
  await checkedToday(NEWER);
  expect(JSON.parse((await run("status", "--json")).stdout)).toMatchObject({
    cli_version: VERSION,
    latest_cli_version: NEWER,
  });
  expect(
    JSON.parse((await runWith({ TELEMETRY_DEV_NO_UPDATE_CHECK: "1" }, "status", "--json")).stdout),
  ).toMatchObject({ cli_version: VERSION, latest_cli_version: null });
  // An answer from before this CLI was updated is older than it, so not the latest.
  await checkedToday("0.0.1");
  expect(JSON.parse((await run("status", "--json")).stdout)).toMatchObject({
    latest_cli_version: null,
  });
  expect(registry.requests).toBe(1);
});

test("the update check never delays a command, and stays out of --json, pipes, CI, and when turned off", async () => {
  await signIn(PROJECTS[0]);
  registry.latest = NEWER;
  registry.hang = true;

  // The command finishes while npm's answer is still owed.
  beforeTool.wait = new Promise<void>((resolve) => {
    registry.onRequest = resolve;
  });
  const started = Date.now();
  const stalled = await onTerminal(CLI, {}, "traces");
  expect(stalled.code).toBe(0);
  expect(Date.now() - started).toBeLessThan(3000);
  expect(stalled.stderr).not.toContain("is available");
  await expect(stat(updateCheckPath())).rejects.toThrow();
  delete beforeTool.wait;

  // With an answer saved that a person on a terminal would be shown:
  await checkedToday(NEWER);
  registry.requests = 0;

  for (const quiet of [
    await onTerminal(CLI, {}, "status", "--json"),
    await runWith({ npm_config_registry: `${fixture.url}/` }, "status"),
    await onTerminal(CLI, { CI: "true" }, "status"),
    await onTerminal(CLI, { TELEMETRY_DEV_NO_UPDATE_CHECK: "1" }, "status"),
    await onTerminal(CLI, { NO_UPDATE_NOTIFIER: "1" }, "status"),
  ]) {
    expect(quiet.code).toBe(0);
    expect(quiet.stderr).not.toContain("is available");
  }

  // A day-old answer is asked again.
  await writeFile(
    updateCheckPath(),
    JSON.stringify({
      latest: NEWER,
      checked_at: new Date(Date.now() - 25 * 3600_000).toISOString(),
    }),
  );
  registry.hang = false;
  beforeTool.wait = new Promise<void>((resolve) => {
    registry.onAnswer = resolve;
  });
  await onTerminal(CLI, {}, "traces");
  expect(registry.requests).toBe(1);
});

test("npm's answer is announced only when it is a newer stable version, and never reaches the terminal as given", async () => {
  await signIn(PROJECTS[0]);

  for (const latest of [`${NEWER}-rc.1`, "0.0.1", VERSION, `${NEWER}\u001b]52;c;aGk=\u0007`]) {
    await rm(updateCheckPath(), { force: true });
    registry.latest = latest;
    beforeTool.wait = new Promise<void>((resolve) => {
      registry.onAnswer = resolve;
    });

    const result = await onTerminal(CLI, {}, "traces");
    expect(result.code).toBe(0);
    expect(result.stderr).not.toContain("is available");
    expect(result.stderr).not.toContain("]52;");
  }

  // A corrupt saved answer is asked again and replaced.
  await writeFile(updateCheckPath(), "{not json");
  registry.latest = NEWER;
  beforeTool.wait = new Promise<void>((resolve) => {
    registry.onAnswer = resolve;
  });
  expect((await onTerminal(CLI, {}, "traces")).stderr).toContain(NOTICE);
  expect(JSON.parse(await readFile(updateCheckPath(), "utf8"))).toMatchObject({ latest: NEWER });
});

test("right after sign-in, the next step fits what the workspace has: a project to choose, or traces to send", async () => {
  // With several projects and no default, the welcome leads with choosing one.
  await signIn();
  const welcome = await onTerminal(CLI, { TELEMETRY_DEV_NO_UPDATE_CHECK: "1" });
  expect(welcome.code).toBe(0);
  expect(welcome.stdout).toContain(
    "No default project. To set one: telemetry projects, then telemetry use <name>",
  );
  // TELEMETRY_DEV_PROJECT picks one for every command, so there is nothing to choose.
  expect(
    (
      await onTerminal(CLI, {
        TELEMETRY_DEV_NO_UPDATE_CHECK: "1",
        TELEMETRY_DEV_PROJECT: PROJECTS[1].name,
      })
    ).stdout,
  ).not.toContain("No default project");

  await signIn(PROJECTS[0]);
  expect((await onTerminal(CLI, { TELEMETRY_DEV_NO_UPDATE_CHECK: "1" })).stdout).not.toContain(
    "No default project",
  );

  // A project no traces were sent to yet points at setting up the SDK.
  serverState.empty = true;
  const first = await run("traces");
  expect(first.code).toBe(0);
  expect(first.stderr).toContain(
    "No traces in support-bot outside experiments, which --env experiment lists. To send some, see https://telemetry.dev/docs/quickstart",
  );

  // A search that was narrowed found nothing for its own reasons.
  for (const narrowed of [["--errors"], ["--name", "checkout"], ["--since", "2h"]]) {
    const result = await run("traces", ...narrowed);
    expect(result.stderr).toContain("No traces match");
    expect(result.stderr).not.toContain("quickstart");
  }

  // An empty sessions search suggests only windows wider than the one it searched.
  const widen = async (...range: string[]) => (await run("sessions", ...range)).stderr.trim();
  expect(await widen()).toBe("No sessions match. Widen the window with --range 7d or --range 30d.");
  expect(await widen("--range", "7d")).toBe(
    "No sessions match. Widen the window with --range 30d.",
  );
  expect(await widen("--range", "7D")).toBe(
    "No sessions match. Widen the window with --range 30d.",
  );
  expect(await widen("--range", "30d")).toBe("No sessions match.");
});

test("login --json prints the link without opening a browser or waiting, and --finish --json prints the sign-in", async () => {
  // A browser that could open: an `open` and `xdg-open` that record being run.
  const bin = await mkdtemp(join(tmpdir(), "telemetry-cli-bin-"));
  const opened = join(bin, "opened");
  for (const name of ["open", "xdg-open"]) {
    await writeFile(join(bin, name), `#!/bin/sh\ntouch '${opened}'\n`, { mode: 0o755 });
  }
  const browser = { PATH: `${bin}:${process.env.PATH}`, DISPLAY: ":0" };

  try {
    const started = await runWith(browser, "login", "--json");
    expect(started).toMatchObject({ code: 0, stderr: "" });

    const pending = JSON.parse(started.stdout);
    expect(pending).toEqual({
      status: "pending",
      authorization_url: expect.stringMatching(/^http:\/\/127\.0\.0\.1:\d+\/authorize\?/),
      next: "telemetry login --finish '<address>'",
    });

    const approved = await fetch(pending.authorization_url, { redirect: "manual" });
    const finished = await run("login", "--finish", approved.headers.get("location")!, "--json");
    expect(finished).toMatchObject({ code: 0, stderr: "" });

    const status = JSON.parse((await run("status", "--json")).stdout);
    expect(status).toMatchObject({ signed_in: true, email: EMAIL });
    expect(JSON.parse(finished.stdout)).toEqual({ status: "signed_in", ...status });

    const again = await run("login", "--finish", approved.headers.get("location")!, "--json");
    expect(again).toMatchObject({ code: 4, stdout: "" });
    expect(JSON.parse(again.stderr).error.code).toBe("no_pending_sign_in");

    expect(JSON.parse((await run("logout", "--json")).stdout)).toEqual({
      was_signed_in: true,
      revoked: true,
    });
    expect(JSON.parse((await run("logout", "--json")).stdout)).toEqual({
      was_signed_in: false,
      revoked: null,
    });

    // `open` runs detached, so by now, several commands later, it would have left its mark.
    await expect(stat(opened)).rejects.toThrow();
  } finally {
    await rm(bin, { recursive: true });
  }
});

test("login --json returns the link at once even when stdin is a terminal", async () => {
  const { login } = await import("../src/auth.ts");
  const { loadSession } = await import("../src/session.ts");

  vi.stubEnv("TELEMETRY_DEV_CONFIG_DIR", home);
  const isTTY = Object.getOwnPropertyDescriptor(process.stdin, "isTTY");
  Object.defineProperty(process.stdin, "isTTY", { value: true, configurable: true });

  try {
    const result = await login({
      session: await loadSession(fixture.url),
      browser: false,
      defer: true,
      onAuthorizationUrl: () => {},
      onWaiting: () => {
        throw new Error("login waited for a person");
      },
    });

    expect(result).toEqual({ status: "pending" });
    expect((await loadSession(fixture.url)).pending).toBeDefined();
  } finally {
    if (isTTY) Object.defineProperty(process.stdin, "isTTY", isTTY);
    else delete (process.stdin as { isTTY?: boolean }).isTTY;
    vi.unstubAllEnvs();
  }
});

test("a sign-in whose project list fails still signs in, without a default project", async () => {
  serverState.failProjects = true;

  for (const format of [[], ["--json"]]) {
    const started = await run("login", "--json");
    const approved = await fetch(JSON.parse(started.stdout).authorization_url, {
      redirect: "manual",
    });
    const finished = await run("login", "--finish", approved.headers.get("location")!, ...format);

    expect(finished.code).toBe(0);
    if (format.length) expect(JSON.parse(finished.stdout)).toMatchObject({ project: null });
    else expect(finished.stderr).toContain("Couldn't load your projects");
  }

  expect(JSON.parse((await run("status", "--json")).stdout)).toMatchObject({
    signed_in: true,
    project: null,
  });
});

test("a sign-in that can't reach the server says so, like any other command", async () => {
  const result = await runWith({ TELEMETRY_DEV_URL: await closedServer() }, "login", "--json");
  expect(result).toMatchObject({ code: 1, stdout: "" });
  expect(JSON.parse(result.stderr).error).toMatchObject({ code: "unreachable", retryable: true });
});

test("an expired access token is refreshed and the new one saved", async () => {
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: "expired", token_type: "Bearer", refresh_token: REFRESH_TOKEN },
    }),
    { mode: 0o600 },
  );

  const result = await run("projects", "--json");
  expect(result.code).toBe(0);
  expect(JSON.parse(result.stdout).projects).toHaveLength(2);
  expect(calls.some((call) => call.tool === "oauth:refresh_token")).toBe(true);
  expect(await savedSession()).toMatchObject({
    tokens: { access_token: TOKEN, refresh_token: REFRESH_TOKEN },
  });
});

test("a refresh that loses a race with another command uses that command's sign-in and keeps its changes", async () => {
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: "expired", token_type: "Bearer", refresh_token: "rotated-away" },
    }),
    { mode: 0o600 },
  );

  // Another command refreshes first and sets a default project, so the server has
  // already rotated this command's refresh token when it arrives.
  beforeRefresh.run = async (refreshToken) => {
    if (refreshToken !== "rotated-away") return;

    await writeFile(
      sessionPath(),
      JSON.stringify({
        server: fixture.url,
        client: { client_id: "fixture-client" },
        tokens: { access_token: "expired", token_type: "Bearer", refresh_token: REFRESH_TOKEN },
        project: { id: PROJECTS[0]!.id, name: "support-bot" },
      }),
    );
  };

  const result = await run("projects", "--json");
  expect(result.code).toBe(0);
  expect(await savedSession()).toMatchObject({
    tokens: { access_token: TOKEN, refresh_token: REFRESH_TOKEN },
    project: { id: PROJECTS[0]!.id },
  });
});

test("when the server refuses one command's refresh before another's is saved, both keep the new sign-in", async () => {
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: "expired", token_type: "Bearer", refresh_token: "rotating" },
    }),
    { mode: 0o600 },
  );

  // The server rotates "rotating" for the first command but answers slowly, and refuses
  // the second command's refresh with the same token at once.
  let first = true;
  beforeRefresh.run = async (refreshToken) => {
    if (refreshToken !== "rotating") return undefined;

    if (!first) return "refuse";
    first = false;
    await new Promise((resolve) => setTimeout(resolve, 1500));

    return "accept";
  };

  const winner = run("projects", "--json");
  await new Promise((resolve) => setTimeout(resolve, 500));
  const loser = run("projects", "--json");

  expect((await winner).code).toBe(0);
  expect((await loser).code).toBe(0);
  expect((await savedSession()).tokens).toMatchObject({
    access_token: TOKEN,
    refresh_token: REFRESH_TOKEN,
  });
  expect((await run("projects", "--json")).code).toBe(0);
});

test("logout revokes the refresh token and keeps the client registration and other servers' sign-ins", async () => {
  const production = JSON.stringify({
    server: "https://telemetry.dev",
    tokens: { access_token: "x" },
  });
  await writeFile(join(home, "session.json"), production);
  await writeFile(
    sessionPath(),
    JSON.stringify({
      server: fixture.url,
      client: { client_id: "fixture-client" },
      tokens: { access_token: TOKEN, token_type: "Bearer", refresh_token: REFRESH_TOKEN },
    }),
    { mode: 0o600 },
  );

  const result = await run("logout");
  expect(result.code).toBe(0);
  expect(calls.find((call) => call.tool === "oauth:revoke")?.args).toMatchObject({
    token: REFRESH_TOKEN,
  });

  const session = await savedSession();
  expect(session.client).toEqual({ client_id: "fixture-client" });
  expect(session.tokens).toBeUndefined();
  expect(await readFile(join(home, "session.json"), "utf8")).toBe(production);
});

const lockPath = () => `${sessionPath()}.lock`;
const markerFor = (path: string, token: string) =>
  `${path}.${createHash("sha256").update(token).digest("hex").slice(0, 16)}`;
const holdLock = async (path: string, token: string, pid: number, host = hostname()) =>
  writeFile(path, JSON.stringify({ token, pid, host }));
const backdate = async (path: string) => {
  const minuteAgo = new Date(Date.now() - 60_000);
  await utimes(path, minuteAgo, minuteAgo);
};
const exitedPid = () => spawnSync(process.execPath, ["-e", ""]).pid;

const record = (write: number) =>
  updateSession(
    fixture.url,
    (saved) =>
      ({
        ...saved,
        writes: [...((saved as { writes?: number[] }).writes ?? []), write],
      }) as Session,
  );
const recorded = async () =>
  ((await savedSession().catch(() => ({}))) as { writes?: number[] }).writes?.toSorted(
    (a, b) => a - b,
  ) ?? [];

// updateSession reads the config directory from the environment on each call.
const inConfigDir = async (run: () => Promise<void>) => {
  const configured = process.env.TELEMETRY_DEV_CONFIG_DIR;
  process.env.TELEMETRY_DEV_CONFIG_DIR = home;

  try {
    await run();
  } finally {
    if (configured === undefined) delete process.env.TELEMETRY_DEV_CONFIG_DIR;
    else process.env.TELEMETRY_DEV_CONFIG_DIR = configured;
  }
};

test("the sign-in lock waits for a running holder however long it holds, and for a command already removing an abandoned lock", async () => {
  const running = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"]);

  try {
    await inConfigDir(async () => {
      await holdLock(lockPath(), "running", running.pid!);
      await backdate(lockPath());

      const waiting = Promise.all([0, 1, 2, 3].map(record));
      await sleep(500);
      expect(await recorded()).toEqual([]);

      await rm(lockPath());
      await waiting;
      expect(await recorded()).toEqual([0, 1, 2, 3]);

      // Another machine's lock is judged by its age, and this one is fresh.
      await holdLock(lockPath(), "other-machine", process.ppid, "another-machine");
      const behindOtherMachine = record(5);
      await sleep(500);
      expect(await recorded()).toEqual([0, 1, 2, 3]);

      await rm(lockPath());
      await behindOtherMachine;
      expect(await recorded()).toEqual([0, 1, 2, 3, 5]);

      await holdLock(lockPath(), "abandoned", exitedPid());
      const marker = markerFor(lockPath(), "abandoned");
      await holdLock(marker, "breaking", running.pid!);

      const behindBreaker = record(4);
      await sleep(500);
      expect(await recorded()).toEqual([0, 1, 2, 3, 5]);

      await rm(marker);
      await behindBreaker;
      expect(await recorded()).toEqual([0, 1, 2, 3, 4, 5]);
    });
  } finally {
    running.kill();
  }
});

test("the sign-in lock is taken over at once, without lost writes, when its holder or a command breaking it has exited", async () => {
  await inConfigDir(async () => {
    const takeOver = async (writes: number[]) => {
      const started = Date.now();
      await Promise.all(writes.map(record));
      expect(Date.now() - started).toBeLessThan(2000);
    };

    await holdLock(lockPath(), "exited", exitedPid());
    await takeOver([0, 1, 2, 3, 4, 5, 6, 7]);

    await holdLock(lockPath(), "exited-again", exitedPid());
    await holdLock(markerFor(lockPath(), "exited-again"), "exited-breaker", exitedPid());
    await takeOver([8]);

    // Left by an earlier process that had this one's pid.
    await holdLock(lockPath(), "same-pid", process.pid);
    await takeOver([9]);

    // Another machine's lock can only be judged by its age.
    await holdLock(lockPath(), "other-machine", process.ppid, "another-machine");
    await backdate(lockPath());
    await takeOver([10]);

    expect(await recorded()).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    expect(await readdir(home)).toEqual([sessionFile(fixture.url)]);
  });
});

test("findings lists what went wrong since a time and exits 3, or 0 when nothing did", async () => {
  await signIn(PROJECTS[0]);

  const human = await run("findings", "--since", "2026-11-06T14:00:00Z");
  expect(human.code).toBe(3);
  expect(human.stdout).toMatch(
    /^5 findings from .* · 1 alert \(1 open\) · 1 failed check · 3 possible issues, judged by a model, which don't set exit code 3\n/,
  );
  expect(human.stdout).toContain("reported_failure  not_a_problem");
  expect(human.stdout).toContain(
    "Backend timeout (3 runs): The billing_lookup tool timed out at turn 2.",
  );
  expect(human.stdout).toContain(
    "lookup_order fails more often: lookup_order failed on 40% of calls.",
  );
  expect(human.stdout).toContain(`/traces/${TRACE_ID}?span=f6`);
  expect(human.stderr).toContain(`Inspect the newest failed check: telemetry trace ${TRACE_ID}`);
  expect(calls.at(-1)).toMatchObject({
    tool: "list_findings",
    args: { project_id: PROJECTS[0]!.id, since: "2026-11-06T14:00:00Z" },
  });

  // JSON is the tool's result, and the exit code still says something was found.
  // The counts of the kind that --kind leaves out are not data, so they don't show.
  const checks = await run("findings", "--since", "2h", "--kind", "check");
  expect(checks.stdout).toMatch(/^1 finding from [^·]* · 1 failed check\n/);

  const paged = await run("findings", "--limit", "1");
  expect(paged.code).toBe(3);
  expect(paged.stderr).toContain("More: telemetry findings --limit 1 --cursor=page-2");

  const json = await run("findings", "--since", "2h", "--kind", "check", "--json");
  expect(json.code).toBe(3);
  expect(JSON.parse(json.stdout)).toMatchObject({
    findings: findings()
      .findings.filter((finding) => finding.kind === "check")
      .map(({ id }) => ({ id })),
  });
  expect(calls.at(-1)?.args).toMatchObject({ kind: "check", since: "2h" });

  serverState.empty = true;
  const quiet = await run("findings", "--since", "2h");
  expect(quiet).toMatchObject({ code: 0 });
  expect(quiet.stderr).toContain("Nothing found wrong in this window.");

  const bad = await run("findings", "--kind", "alerts");
  expect(bad.code).toBe(2);
});

test("findings lists possible issues without failing a run on them unless --kind names them", async () => {
  await signIn(PROJECTS[0]);

  // Naming a possible kind sets exit 3 when there is one; a model judges them, so a run that
  // doesn't name them fails only on alerts and checks.
  const possible = await run("findings", "--kind", "reported_failure");
  expect(possible.code).toBe(3);
  expect(possible.stdout).toMatch(/^1 finding from [^·]* · 1 reported failure\n/);
  expect(possible.stdout).not.toContain("failed check");
  expect(possible.stderr).toContain(
    `Inspect the run of the newest possible issue: telemetry trace ${PARALLEL_TRACE_ID}`,
  );
  expect(calls.at(-1)?.args).toMatchObject({ kind: "reported_failure" });

  const runFailures = await run("findings", "--kind", "run_failure");
  expect(runFailures.code).toBe(3);
  expect(runFailures.stdout).toMatch(/^1 finding from [^·]* · 1 run failure\n/);
  expect(runFailures.stdout).toContain("run_failure");
  expect(runFailures.stdout).toContain(
    "Backend timeout (3 runs): The billing_lookup tool timed out at turn 2.",
  );
  expect(runFailures.stderr).toContain(
    `Inspect the run of the newest possible issue: telemetry trace ${QUIET_TRACE_ID}`,
  );
  expect(calls.at(-1)?.args).toMatchObject({ kind: "run_failure" });

  const runFailuresJson = await run("findings", "--kind", "run_failure", "--json");
  expect(runFailuresJson.code).toBe(3);
  expect(JSON.parse(runFailuresJson.stdout)).toMatchObject({
    counts: { run_failures: 1 },
    findings: [{ kind: "run_failure", occurrences: 3 }],
  });

  // A single-run failure omits the run count suffix, and an empty window exits 0.
  serverState.runFailureOccurrences = 1;
  const singleRun = await run("findings", "--kind", "run_failure");
  expect(singleRun.code).toBe(3);
  expect(singleRun.stdout).toContain(
    "Backend timeout: The billing_lookup tool timed out at turn 2.",
  );
  expect(singleRun.stdout).not.toContain("(1 run");
  serverState.runFailureOccurrences = 3;

  serverState.empty = true;
  const emptyRunFailures = await run("findings", "--kind", "run_failure");
  expect(emptyRunFailures.code).toBe(0);
  serverState.empty = false;

  const breaks = await run("findings", "--kind", "policy_break");
  expect(breaks.code).toBe(3);
  expect(breaks.stdout).toMatch(/^1 finding from [^·]* · 1 policy break\n/);
  expect(breaks.stdout).toContain("policy_break");

  serverState.onlyPossibleIssues = true;
  const unnamed = await run("findings");
  expect(unnamed.code).toBe(0);
  expect(unnamed.stdout).toMatch(
    /^3 findings from .* · 3 possible issues, judged by a model, which don't set exit code 3\n/,
  );
  serverState.onlyPossibleIssues = false;

  // The newest failed check stays the suggestion when a possible issue is newer.
  const all = await run("findings");
  expect(all.stderr).toContain(`Inspect the newest failed check: telemetry trace ${TRACE_ID}`);
});

test("findings against a deployment from before run failures counts what it lists", async () => {
  await signIn(PROJECTS[0]);
  serverState.runFailures = false;

  const human = await run("findings");
  expect(human.code).toBe(3);
  expect(human.stdout).toMatch(
    /^4 findings from .* · 1 alert \(1 open\) · 1 failed check · 2 possible issues, judged by a model, which don't set exit code 3\n/,
  );

  const refused = await run("findings", "--kind", "run_failure", "--json");
  expect(refused).toMatchObject({ code: 1, stdout: "" });
  expect(JSON.parse(refused.stderr).error).toMatchObject({ code: "server_unsupported" });
});

test("findings against a deployment from before possible issues counts what it lists", async () => {
  await signIn(PROJECTS[0]);
  serverState.possibleIssues = false;

  const human = await run("findings");
  expect(human.code).toBe(3);
  expect(human.stdout).toMatch(/^2 findings from .* · 1 alert \(1 open\) · 1 failed check\n/);

  const refused = await run("findings", "--kind", "policy_break", "--json");
  expect(refused).toMatchObject({ code: 1, stdout: "" });
  expect(JSON.parse(refused.stderr).error).toMatchObject({ code: "server_unsupported" });

  // Only the refusal of a possible kind means an older server: other refusals stay tool errors.
  serverState.refuseKind = true;
  const other = await run("findings", "--kind", "check", "--json");
  expect(JSON.parse(other.stderr).error).toMatchObject({ code: "tool_error" });
});

test("findings against a deployment from before findings says so instead of a raw tool error", async () => {
  await signIn(PROJECTS[0]);
  serverState.findings = false;

  const json = await run("findings", "--json");
  expect(json).toMatchObject({ code: 1, stdout: "" });
  expect(JSON.parse(json.stderr).error).toMatchObject({ code: "server_unsupported" });
});
