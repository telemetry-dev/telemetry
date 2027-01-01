import { defineConfig } from "vite-plus";
import { lintConfig, packConfig } from "../../scripts/package-exports.mjs";

export default defineConfig({
  pack: packConfig(["src/index.ts", "src/v6.ts"]),
  lint: lintConfig,
  fmt: {},
});
