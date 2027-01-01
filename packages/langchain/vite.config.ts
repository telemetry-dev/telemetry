import { defineConfig } from "vite-plus";
import { lintConfig, packConfig } from "../../scripts/package-exports.mjs";

export default defineConfig({
  resolve: {
    alias: [
      {
        find: "@telemetry-dev/sdk",
        replacement: new URL("../sdk/src/index.ts", import.meta.url).pathname,
      },
    ],
  },
  pack: packConfig(),
  lint: lintConfig,
  fmt: {},
});
