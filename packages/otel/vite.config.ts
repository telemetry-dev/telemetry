import { defineConfig } from "vite-plus";
import { lintConfig, packConfig } from "../../scripts/package-exports.mjs";

export default defineConfig({
  pack: packConfig(),
  lint: lintConfig,
  fmt: {},
});
