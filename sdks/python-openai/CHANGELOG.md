# Changelog

## [0.2.10](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.9...python-openai-v0.2.10) (2026-12-20)


### Bug Fixes

* **sdk-openai:** label clients on anthropic.com as anthropic ([#267](https://github.com/telemetry-dev/telemetry/issues/267)) ([3717949](https://github.com/telemetry-dev/telemetry/commit/3717949c046b5f521503060cc2631f1d0aab04cf))

## [0.2.9](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.8...python-openai-v0.2.9) (2026-12-01)


### Features

* **sdk:** record which sandbox each span ran in ([#239](https://github.com/telemetry-dev/telemetry/issues/239)) ([91bdc4c](https://github.com/telemetry-dev/telemetry/commit/91bdc4c43276be6d68d29e26b5d4bae2be083ca9))

## [0.2.8](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.7...python-openai-v0.2.8) (2026-11-26)


### Bug Fixes

* **sdk-python:** require telemetry-dev 0.3.9 in the python integrations ([#237](https://github.com/telemetry-dev/telemetry/issues/237)) ([9b34d54](https://github.com/telemetry-dev/telemetry/commit/9b34d54dc36ecf38f36e2ce6259610bafb14377b))

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.6...python-openai-v0.2.7) (2026-11-26)


### Features

* **sdk:** record tool descriptions and schemas as captured input ([#235](https://github.com/telemetry-dev/telemetry/issues/235)) ([091692b](https://github.com/telemetry-dev/telemetry/commit/091692b3902adceaa88bd1291c6ad2be1cf5dcc2))

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.5...python-openai-v0.2.6) (2026-11-10)


### Features

* **sdk:** record the provider's error code in error.type ([#220](https://github.com/telemetry-dev/telemetry/issues/220)) ([853e4aa](https://github.com/telemetry-dev/telemetry/commit/853e4aad909609dafb6c9f7defc6aa869cf26ba1))

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.4...python-openai-v0.2.5) (2026-11-05)


### Documentation

* **sdk:** use current models in the READMEs and examples ([#210](https://github.com/telemetry-dev/telemetry/issues/210)) ([a3e9a59](https://github.com/telemetry-dev/telemetry/commit/a3e9a5936ba6eca37f440fdd0a755c340831fc2d))

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.3...python-openai-v0.2.4) (2026-11-03)


### Bug Fixes

* **sdk:** name why exports fail and stop experiments on a revoked key ([#193](https://github.com/telemetry-dev/telemetry/issues/193)) ([012b778](https://github.com/telemetry-dev/telemetry/commit/012b7785c347c35f39bc05a43ba20b3e189fa2be))

## [0.2.3](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.2...python-openai-v0.2.3) (2026-11-03)


### Bug Fixes

* **sdk-python:** batch streamed deltas before writing them to StringIO ([#185](https://github.com/telemetry-dev/telemetry/issues/185)) ([1d71068](https://github.com/telemetry-dev/telemetry/commit/1d7106869cbad45208a0b484392ad4a4cc692e70))
* **sdk-python:** keep module locks usable in a forked child ([#184](https://github.com/telemetry-dev/telemetry/issues/184)) ([771a256](https://github.com/telemetry-dev/telemetry/commit/771a2566465ea868b21a48f8ae4e748f6742078f))
* **sdk:** keep up to 16 MiB of each stream within a shared stream bound ([#172](https://github.com/telemetry-dev/telemetry/issues/172)) ([7f4f695](https://github.com/telemetry-dev/telemetry/commit/7f4f695edaee07503ca043ac49a6bbbc58784bfc))


### Documentation

* **sdk:** correct the README lines left stale after [#164](https://github.com/telemetry-dev/telemetry/issues/164) ([#183](https://github.com/telemetry-dev/telemetry/issues/183)) ([c5fb9d7](https://github.com/telemetry-dev/telemetry/commit/c5fb9d7ce2fbda59dd32e49bd86ac3dfed944eac)), closes [#166](https://github.com/telemetry-dev/telemetry/issues/166)

## [0.2.2](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.1...python-openai-v0.2.2) (2026-10-30)


### Features

* **sdk:** record the prompt of compiled messages outside withPrompt ([6435fb6](https://github.com/telemetry-dev/telemetry/commit/6435fb6d2d7488c968a6ce9f9c6437f2cf426456))

## [0.2.1](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.2.0...python-openai-v0.2.1) (2026-10-30)


### Bug Fixes

* **sdk-python:** require telemetry-dev 0.3.0 in the python integrations ([#122](https://github.com/telemetry-dev/telemetry/issues/122)) ([fb6fe58](https://github.com/telemetry-dev/telemetry/commit/fb6fe58926c4078cc19af7b562dfefd833cdfed7))

## [0.2.0](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.9...python-openai-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))

## [0.1.9](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.8...python-openai-v0.1.9) (2026-10-27)


### Bug Fixes

* **sdk:** align captured JSON and provider usage ([#79](https://github.com/telemetry-dev/telemetry/issues/79)) ([1ec98d5](https://github.com/telemetry-dev/telemetry/commit/1ec98d5014ac810116402736cc7db420745eb9ef))
* **sdk:** keep exception text behind capture flags ([#88](https://github.com/telemetry-dev/telemetry/issues/88)) ([e9e49c3](https://github.com/telemetry-dev/telemetry/commit/e9e49c33dfcff28c74f7a6e16126054dc32b0d90))

## [0.1.8](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.7...python-openai-v0.1.8) (2026-10-19)


### Documentation

* link each package readme to its docs and fix stale setup ([#76](https://github.com/telemetry-dev/telemetry/issues/76)) ([dde0b0c](https://github.com/telemetry-dev/telemetry/commit/dde0b0cb0639b1e2dcde31a8a3098ad349f71d23))

## [0.1.7](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.6...python-openai-v0.1.7) (2026-10-14)


### Bug Fixes

* **python-anthropic:** keep stream capture accounting consistent with serialization ([751e5df](https://github.com/telemetry-dev/telemetry/commit/751e5df16fa016e361f05e5e24dd61acb9be3351))
* **python-openai:** derive the remaining chat structure costs from the core ([a13a9d1](https://github.com/telemetry-dev/telemetry/commit/a13a9d19bcfa7b7cd1d9c2e0accacdd3a9b8c08e)), closes [#32](https://github.com/telemetry-dev/telemetry/issues/32)
* **python-openai:** measure captured strings one way ([6666f47](https://github.com/telemetry-dev/telemetry/commit/6666f472bcf988d4646ca4dbfc0eaed4e4c2c8e9)), closes [#32](https://github.com/telemetry-dev/telemetry/issues/32)
* **sdk-python:** charge json escapes when CaptureBudget measures strings ([#48](https://github.com/telemetry-dev/telemetry/issues/48)) ([3d5daf5](https://github.com/telemetry-dev/telemetry/commit/3d5daf578bbcdfe4113bea62b55fceb88dd10418))


### Documentation

* **sdk-openai:** note the openai videos api shutdown ([#44](https://github.com/telemetry-dev/telemetry/issues/44)) ([3df0536](https://github.com/telemetry-dev/telemetry/commit/3df0536c572a04566e22ee79e09075c6c768974b))

## [0.1.6](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.5...python-openai-v0.1.6) (2026-10-01)


### Bug Fixes

* **sdk:** flag incomplete stream capture and keep it from masks ([#33](https://github.com/telemetry-dev/telemetry/issues/33)) ([9454284](https://github.com/telemetry-dev/telemetry/commit/9454284555a2b704c2616620311d36d9db7a9d82))

## [0.1.5](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.4...python-openai-v0.1.5) (2026-09-30)


### Bug Fixes

* **sdk:** bound streamed capture and preserve provider compatibility ([#27](https://github.com/telemetry-dev/telemetry/issues/27)) ([2f490d4](https://github.com/telemetry-dev/telemetry/commit/2f490d43a5da48d3097af4116118f60625965530))
* **sdk:** support anthropic 1.x and openai 3.x in the Python integrations ([#22](https://github.com/telemetry-dev/telemetry/issues/22)) ([cee7079](https://github.com/telemetry-dev/telemetry/commit/cee707948779667c3fc5f3709f752b7ee3d4ec9b))

## [0.1.4](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.3...python-openai-v0.1.4) (2026-09-27)


### Features

* **sdk:** trace media, realtime, rerank, and modality token usage ([#17](https://github.com/telemetry-dev/telemetry/issues/17)) ([c489503](https://github.com/telemetry-dev/telemetry/commit/c4895031a27a30004e21dc58f678d0f1ce19c072))

## [0.1.3](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.2...python-openai-v0.1.3) (2026-09-12)


### Bug Fixes

* correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

## [0.1.2](https://github.com/telemetry-dev/telemetry/compare/python-openai-v0.1.1...python-openai-v0.1.2) (2026-09-12)


### Features

* **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))

## [0.1.1](https://github.com/telemetry-dev/sdks/compare/python-openai-v0.1.0...python-openai-v0.1.1) (2026-09-05)


### Features

* one trace per session, with turn-by-turn session replay ([#226](https://github.com/telemetry-dev/sdks/issues/226)) ([44e2e75](https://github.com/telemetry-dev/sdks/commit/44e2e7510bc5073df89a0135cac9e986aeade5c6))
