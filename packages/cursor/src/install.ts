import { randomUUID } from "node:crypto";
import {
  closeSync,
  fchmodSync,
  lstatSync,
  mkdirSync,
  openSync,
  readFileSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  writeFileSync,
} from "node:fs";
import { createConnection, type Socket } from "node:net";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { parseArgs } from "node:util";

import { configPath, readConfigFile } from "./config.ts";
import { socketPath, tryLock, unlock } from "./daemon.ts";
import { HOOK_EVENTS } from "./telemetry.ts";

type JsonValue = string | number | boolean | null | undefined | JsonValue[] | JsonRecord;

interface JsonRecord {
  [key: string]: JsonValue;
}

interface HookEntry extends JsonRecord {
  command: string;
}

/** Longer than the stale-lock age, so a crashed install's lock is broken while waiting. */
const LOCK_WAIT_MS = 15_000;
const LOCK_RETRY_MS = 50;

/**
 * Wires every observed hook event in ~/.cursor/hooks.json to this CLI and
 * writes the api key to ~/.cursor/telemetry-dev.json. Idempotent: existing
 * telemetry-dev entries are replaced, other hooks are preserved.
 */
export async function runInstall(cliPath: string, args: string[]): Promise<void> {
  const flags = parseFlags(args);
  const apiKey = flags["api-key"] ?? process.env.TELEMETRY_DEV_API_KEY;

  if (!apiKey) {
    process.stderr.write(
      "Missing api key. Pass --api-key td_live_… or set TELEMETRY_DEV_API_KEY.\n",
    );
    process.exit(1);
  }

  const config = Object.fromEntries([["apiKey", apiKey]]);
  const baseUrl = flags["base-url"] ?? process.env.TELEMETRY_DEV_BASE_URL;

  if (baseUrl) config.baseUrl = baseUrl;
  const environment = flags.environment ?? process.env.TELEMETRY_DEV_ENVIRONMENT;

  if (environment) config.environment = environment;
  const captureInputFlag = readBoolean("--capture-input", flags["capture-input"]);
  const captureOutputFlag = readBoolean("--capture-output", flags["capture-output"]);
  const file = configPath();
  const hooksPath = join(homedir(), ".cursor", "hooks.json");
  const command = hookCommand(cliPath);

  // The lock keeps an overlapping install from reading the file before this
  // one replaces it and then writing back the old capture settings.
  const refusal = await withConfigLock(() => {
    // Reinstalling, e.g. to rotate the key, must not silently turn capture back on,
    // so a config file that cannot be read stops the install instead of being replaced.
    let previous: JsonRecord;

    try {
      previous = readConfigFile() ?? {};
    } catch {
      // Not the parser's message: it can quote file content, including the key.
      return `${file} is not a readable JSON object. Fix or remove it`;
    }

    const hooks = readHooks(hooksPath);

    // Removing hooks.json would remove the user's own hooks, so only the config file may go.
    if (typeof hooks === "string") return `${hooksPath} ${hooks}. Fix it`;

    const captureInput = captureInputFlag ?? previous.captureInput;
    const captureOutput = captureOutputFlag ?? previous.captureOutput;
    writeJsonFile(
      file,
      { ...config, enabled: previous.enabled, captureInput, captureOutput },
      0o600,
    );

    const table = (hooks.hooks ?? {}) as Record<string, HookEntry[]>;

    for (const event of HOOK_EVENTS) {
      const kept = (table[event] ?? []).filter((entry) => entry.telemetryDev !== true);
      kept.push({ command, telemetryDev: true });
      table[event] = kept;
    }

    writeHooks(hooksPath, { version: 1, ...hooks, hooks: table });

    return undefined;
  });

  if (refusal !== undefined) {
    process.stderr.write(`${refusal}, then run install again.\n`);
    process.exit(1);
  }

  // A running daemon read the old config at startup; stop it so the next hook
  // restarts it with the new settings.
  await stopDaemon();

  process.stdout.write(`Wrote ${hooksPath} and ${configPath()}.\n`);
  process.stdout.write("Restart Cursor (or save any hooks.json) to load the hooks.\n");
}

/** Removes telemetry-dev entries from ~/.cursor/hooks.json. */
export async function runUninstall(): Promise<void> {
  const hooksPath = join(homedir(), ".cursor", "hooks.json");

  const problem = await withConfigLock(() => {
    const hooks = readHooks(hooksPath);

    if (typeof hooks === "string") return hooks;

    const table = (hooks.hooks ?? {}) as Record<string, HookEntry[]>;

    for (const [event, entries] of Object.entries(table)) {
      table[event] = entries.filter((entry) => entry.telemetryDev !== true);

      if (table[event].length === 0) delete table[event];
    }

    writeHooks(hooksPath, { ...hooks, hooks: table });

    return undefined;
  });

  if (problem !== undefined) {
    process.stderr.write(`${hooksPath} ${problem}. Fix it, then run uninstall again.\n`);
    process.exit(1);
  }

  await stopDaemon();
  process.stdout.write(`Removed telemetry-dev hooks from ${hooksPath}.\n`);
}

/** Runs `change` while holding the lock that install and uninstall share. */
async function withConfigLock<T>(change: () => T): Promise<T> {
  const file = configPath();
  mkdirSync(dirname(file), { recursive: true });
  const deadline = performance.now() + LOCK_WAIT_MS;
  let owner = tryLock(file, true);

  while (!owner) {
    if (performance.now() > deadline) {
      process.stderr.write(
        `Another telemetry-dev install or uninstall is still running. Run this again when it finishes, or remove ${file}.lock if none is running.\n`,
      );
      process.exit(1);
    }

    await sleep(LOCK_RETRY_MS);
    owner = tryLock(file, true);
  }

  try {
    return change();
  } finally {
    unlock(file, owner);
  }
}

/** Asks a running daemon to exit; resolves quietly when none is listening. */
function stopDaemon(): Promise<void> {
  const { promise, resolve } = Promise.withResolvers<void>();
  let socket: Socket | undefined;

  const finish = (): void => {
    clearTimeout(timer);
    socket?.destroy();
    resolve();
  };

  const timer = setTimeout(() => finish(), 2000);

  try {
    socket = createConnection(socketPath());
    socket.once("error", finish);
    socket.once("data", finish);
    socket.once("connect", () => socket?.write('{"telemetry_dev_control":"shutdown"}\n'));
  } catch {
    finish();
  }

  return promise;
}

/** Stops on an unknown flag: ignoring a mistyped capture flag would leave capture on. */
function parseFlags(args: string[]) {
  const option = { type: "string" } as const;

  try {
    return parseArgs({
      args,
      options: {
        "api-key": option,
        "base-url": option,
        environment: option,
        "capture-input": option,
        "capture-output": option,
      },
    }).values;
  } catch (error) {
    const { code, message } = error as NodeJS.ErrnoException;

    const problem =
      code === "ERR_PARSE_ARGS_INVALID_OPTION_VALUE"
        ? `Missing value for ${/--[\w-]+/.exec(message)?.[0]}`
        : message;

    process.stderr.write(`${problem}.\n`);
    process.exit(1);
  }
}

function readBoolean(name: string, value: string | undefined): boolean | undefined {
  if (value === undefined) return undefined;

  if (value === "true" || value === "false") return value === "true";
  process.stderr.write(`${name} must be true or false.\n`);
  process.exit(1);
}

function hookCommand(cliPath: string): string {
  if (process.platform === "win32") {
    const exe = process.execPath.replaceAll("'", "''");
    const cli = cliPath.replaceAll("'", "''");
    const script = `& '${exe}' '${cli}' hook`;
    const encoded = Buffer.from(script, "utf16le").toString("base64");

    return `powershell.exe -NoProfile -NonInteractive -EncodedCommand ${encoded}`;
  }

  const exe = `'${process.execPath.replaceAll("'", "'\\''")}'`;
  const cli = `'${cliPath.replaceAll("'", "'\\''")}'`;

  return `${exe} ${cli} hook`;
}

/**
 * Reads ~/.cursor/hooks.json, which holds the user's own hooks too. Returns its record, or an
 * empty record when the file is absent or blank. When the file cannot be read or has the wrong
 * shape, returns the problem instead, so that a typo in it does not lose or break the user's
 * hooks.
 */
function readHooks(path: string): JsonRecord | string {
  let text: string;

  try {
    // Windows PowerShell 5 writes UTF-8 with a byte order mark.
    text = readFileSync(path, "utf8").replace(/^\uFEFF/, "");
  } catch (error) {
    const code = error instanceof Error && "code" in error ? String(error.code) : "unknown";

    if (code !== "ENOENT") return `cannot be read (${code})`;

    return lstatSync(path, { throwIfNoEntry: false }) ? "is a symlink whose target is missing" : {};
  }

  // An empty file, such as one made with touch, holds no hooks to keep.
  if (text.trim() === "") return {};

  let parsed: unknown;

  try {
    parsed = JSON.parse(text);
  } catch {
    // Not the parser's message: it can quote the file.
    return "is not valid JSON";
  }

  const hooks = isRecord(parsed) ? parsed.hooks : [];
  const valid =
    hooks === undefined ||
    hooks === null ||
    (isRecord(hooks) &&
      Object.values(hooks).every((entries) => Array.isArray(entries) && entries.every(isRecord)));

  return valid ? (parsed as JsonRecord) : "does not hold a list of hooks for each event";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Writes through a symlink, such as one into a dotfiles repository, and keeps the file's mode. */
function writeHooks<T>(path: string, value: T): void {
  const target = lstatSync(path, { throwIfNoEntry: false }) ? realpathSync(path) : path;
  const mode = statSync(target, { throwIfNoEntry: false })?.mode;

  writeJsonFile(target, value, mode === undefined ? 0o644 : mode & 0o777);
}

/** Writes a temp file and renames it, so that a crash never leaves a cut file. */
function writeJsonFile<T>(path: string, value: T, mode: number): void {
  const dir = dirname(path);
  mkdirSync(dir, { recursive: true });
  const current = lstatSync(path, { throwIfNoEntry: false });

  if (current && !current.isFile()) {
    throw new Error(`refusing to replace non-regular file ${path}`);
  }

  const temp = join(dir, `.${basename(path)}.${process.pid}.${randomUUID()}`);
  let handle: number | undefined;

  try {
    handle = openSync(temp, "wx", mode);
    fchmodSync(handle, mode);
    writeFileSync(handle, `${JSON.stringify(value, null, 2)}\n`, "utf8");
    closeSync(handle);
    handle = undefined;
    renameSync(temp, path);
  } finally {
    if (handle !== undefined) closeSync(handle);
    rmSync(temp, { force: true });
  }
}
