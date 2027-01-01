import { defineConfig } from "vite-plus";
import { lintConfig, packConfig } from "../../scripts/package-exports.mjs";

export default defineConfig({
  resolve: {
    alias: {
      "@telemetry-dev/sdk": new URL("../sdk/src/index.ts", import.meta.url).pathname,
    },
  },
  pack: packConfig(["src/index.ts", "src/agents.ts"]),
  lint: lintConfig,
  fmt: {},
});
