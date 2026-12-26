import { fileURLToPath } from "node:url";
import { defineConfig } from "vite-plus";
import { lintConfig, packConfig } from "../../scripts/package-exports.mjs";

export default defineConfig(({ mode }) => ({
  resolve:
    mode === "test"
      ? {
          alias: {
            "@telemetry-dev/otel": fileURLToPath(new URL("../otel/src/index.ts", import.meta.url)),
          },
        }
      : undefined,
  pack: packConfig(),
  lint: lintConfig,
  fmt: {},
}));
