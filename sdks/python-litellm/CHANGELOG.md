# Changelog

## [0.2.10](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.9...python-litellm-v0.2.10) (2026-12-01)


### Bug Fixes

* **sdk:** keep a span's own sandbox inside a sandbox scope ([#242](https://github.com/telemetry-dev/telemetry/issues/242)) ([4783567](https://github.com/telemetry-dev/telemetry/commit/4783567ecb87b9f5ebc58533fc391125ff18e0f5))

## [0.2.9](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.8...python-litellm-v0.2.9) (2026-11-26)


### Bug Fixes

* **sdk-python:** require telemetry-dev 0.3.9 in the python integrations ([#237](https://github.com/telemetry-dev/telemetry/issues/237)) ([9b34d54](https://github.com/telemetry-dev/telemetry/commit/9b34d54dc36ecf38f36e2ce6259610bafb14377b))

## [0.2.8](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.7...python-litellm-v0.2.8) (2026-11-26)


### Features

* **sdk:** record tool descriptions and schemas as captured input ([#235](https://github.com/telemetry-dev/telemetry/issues/235)) ([091692b](https://github.com/telemetry-dev/telemetry/commit/091692b3902adceaa88bd1291c6ad2be1cf5dcc2))

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.6...python-litellm-v0.2.7) (2026-11-21)


### Bug Fixes

* **sdk-litellm:** keep the router's deployment config out of span metadata ([#230](https://github.com/telemetry-dev/telemetry/issues/230)) ([07f38f6](https://github.com/telemetry-dev/telemetry/commit/07f38f66087cfdbf3544b049575d8743f8590ab2))

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.5...python-litellm-v0.2.6) (2026-11-10)


### Features

* **sdk:** record the provider's error code in error.type ([#220](https://github.com/telemetry-dev/telemetry/issues/220)) ([853e4aa](https://github.com/telemetry-dev/telemetry/commit/853e4aad909609dafb6c9f7defc6aa869cf26ba1))

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.4...python-litellm-v0.2.5) (2026-11-05)


### Documentation

* **sdk:** use current models in the READMEs and examples ([#210](https://github.com/telemetry-dev/telemetry/issues/210)) ([a3e9a59](https://github.com/telemetry-dev/telemetry/commit/a3e9a5936ba6eca37f440fdd0a755c340831fc2d))

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.3...python-litellm-v0.2.4) (2026-11-03)


### Bug Fixes

* **sdk:** name why exports fail and stop experiments on a revoked key ([#193](https://github.com/telemetry-dev/telemetry/issues/193)) ([012b778](https://github.com/telemetry-dev/telemetry/commit/012b7785c347c35f39bc05a43ba20b3e189fa2be))

## [0.2.3](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.2...python-litellm-v0.2.3) (2026-11-03)


### Bug Fixes

* **sdk-python:** batch streamed deltas before writing them to StringIO ([#185](https://github.com/telemetry-dev/telemetry/issues/185)) ([1d71068](https://github.com/telemetry-dev/telemetry/commit/1d7106869cbad45208a0b484392ad4a4cc692e70))
* **sdk-python:** keep module locks usable in a forked child ([#184](https://github.com/telemetry-dev/telemetry/issues/184)) ([771a256](https://github.com/telemetry-dev/telemetry/commit/771a2566465ea868b21a48f8ae4e748f6742078f))
* **sdk-python:** report and flag output lost to a mapping failure ([#186](https://github.com/telemetry-dev/telemetry/issues/186)) ([f67b628](https://github.com/telemetry-dev/telemetry/commit/f67b6283af7e90b0c49fd144f1489fffa0b63abb))
* **sdk:** keep up to 16 MiB of each stream within a shared stream bound ([#172](https://github.com/telemetry-dev/telemetry/issues/172)) ([7f4f695](https://github.com/telemetry-dev/telemetry/commit/7f4f695edaee07503ca043ac49a6bbbc58784bfc))


### Documentation

* **sdk:** correct the READMEs that no longer match the SDKs ([#164](https://github.com/telemetry-dev/telemetry/issues/164)) ([acb45f5](https://github.com/telemetry-dev/telemetry/commit/acb45f501bf60dd5ecefaff6a8f5769bf0cd51fa))

## [0.2.2](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.1...python-litellm-v0.2.2) (2026-10-30)


### Features

* **sdk:** record the prompt of compiled messages outside withPrompt ([6435fb6](https://github.com/telemetry-dev/telemetry/commit/6435fb6d2d7488c968a6ce9f9c6437f2cf426456))

## [0.2.1](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.2.0...python-litellm-v0.2.1) (2026-10-30)


### Bug Fixes

* **sdk-python:** require telemetry-dev 0.3.0 in the python integrations ([#122](https://github.com/telemetry-dev/telemetry/issues/122)) ([fb6fe58](https://github.com/telemetry-dev/telemetry/commit/fb6fe58926c4078cc19af7b562dfefd833cdfed7))

## [0.2.0](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.7...python-litellm-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))

## [0.1.7](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.6...python-litellm-v0.1.7) (2026-10-27)


### Bug Fixes

* **sdk:** align captured JSON and provider usage ([#79](https://github.com/telemetry-dev/telemetry/issues/79)) ([1ec98d5](https://github.com/telemetry-dev/telemetry/commit/1ec98d5014ac810116402736cc7db420745eb9ef))

## [0.1.6](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.5...python-litellm-v0.1.6) (2026-10-19)


### Bug Fixes

* **sdk-litellm:** export only requester and routing metadata from proxy calls ([#72](https://github.com/telemetry-dev/telemetry/issues/72)) ([96af37a](https://github.com/telemetry-dev/telemetry/commit/96af37a0ac7e4e4678451931798009154a9f2303))
* **sdk-litellm:** keep proxy request and auth data out of span metadata ([#65](https://github.com/telemetry-dev/telemetry/issues/65)) ([d4d8c2d](https://github.com/telemetry-dev/telemetry/commit/d4d8c2d1377d5667317ab87f96cee88bbb66b9a3))
* **sdk:** cap the length of retained stream finish reasons ([#58](https://github.com/telemetry-dev/telemetry/issues/58)) ([f423cb4](https://github.com/telemetry-dev/telemetry/commit/f423cb4f602ff032128faf9fadff572d644458a7))


### Documentation

* link each package readme to its docs and fix stale setup ([#76](https://github.com/telemetry-dev/telemetry/issues/76)) ([dde0b0c](https://github.com/telemetry-dev/telemetry/commit/dde0b0cb0639b1e2dcde31a8a3098ad349f71d23))

## [0.1.5](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.4...python-litellm-v0.1.5) (2026-10-14)


### Bug Fixes

* **sdk-litellm:** don't report prefix usage for truncated streams ([#43](https://github.com/telemetry-dev/telemetry/issues/43)) ([fa03361](https://github.com/telemetry-dev/telemetry/commit/fa03361318289141d6db25bbf02bbe6cf6c9d28f)), closes [#37](https://github.com/telemetry-dev/telemetry/issues/37)
* **sdk-litellm:** omit zero usage from litellm streams with output ([#39](https://github.com/telemetry-dev/telemetry/issues/39)) ([c1933e9](https://github.com/telemetry-dev/telemetry/commit/c1933e9fae6c8e553d8a4fb5cf1636cec8cd9938))
* **sdk-python:** charge json escapes when CaptureBudget measures strings ([#48](https://github.com/telemetry-dev/telemetry/issues/48)) ([3d5daf5](https://github.com/telemetry-dev/telemetry/commit/3d5daf578bbcdfe4113bea62b55fceb88dd10418))
* **sdk:** bound per-index stream state and bedrock returnControl ([#55](https://github.com/telemetry-dev/telemetry/issues/55)) ([d4dd31d](https://github.com/telemetry-dev/telemetry/commit/d4dd31de6742173a2ac179e2bf8d18ce62d27ed8))
* **sdk:** keep stream retention independent of max_attribute_length ([#49](https://github.com/telemetry-dev/telemetry/issues/49)) ([e4f9dec](https://github.com/telemetry-dev/telemetry/commit/e4f9dec739832d35697f64ec705f5b51d02e0904))


### Documentation

* **sdk:** note that video generation isn't traced in openrouter and litellm ([#47](https://github.com/telemetry-dev/telemetry/issues/47)) ([d050cbd](https://github.com/telemetry-dev/telemetry/commit/d050cbd9d187709cfc8132fc744a8575865bcbba))

## [0.1.4](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.3...python-litellm-v0.1.4) (2026-09-30)


### Bug Fixes

* require OpenTelemetry 1.39 or newer to match telemetry-dev core ([#22](https://github.com/telemetry-dev/telemetry/issues/22)) ([cee7079](https://github.com/telemetry-dev/telemetry/commit/cee707948779667c3fc5f3709f752b7ee3d4ec9b))

## [0.1.3](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.2...python-litellm-v0.1.3) (2026-09-27)


### Features

* **sdk:** trace media, realtime, rerank, and modality token usage ([#17](https://github.com/telemetry-dev/telemetry/issues/17)) ([c489503](https://github.com/telemetry-dev/telemetry/commit/c4895031a27a30004e21dc58f678d0f1ce19c072))

## [0.1.2](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.1...python-litellm-v0.1.2) (2026-09-12)


### Bug Fixes

* correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

## [0.1.1](https://github.com/telemetry-dev/telemetry/compare/python-litellm-v0.1.0...python-litellm-v0.1.1) (2026-09-12)


### Features

* **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))
