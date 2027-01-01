import { fileURLToPath } from "node:url";

import { defineConfig } from "vite-plus";
import { lintConfig, packConfig } from "../../scripts/package-exports.mjs";

export default defineConfig(({ mode }) => ({
  resolve:
    mode === "test"
      ? {
          alias: {
            "@telemetry-dev/sdk": fileURLToPath(new URL("../sdk/src/index.ts", import.meta.url)),
          },
        }
      : undefined,
  pack: packConfig(["src/index.ts", "src/register.ts"]),
  lint: lintConfig,
  fmt: {},
}));
