# Changelog

## [0.2.14](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.13...sdk-v0.2.14) (2026-12-29)


### Bug Fixes

* **sdk:** stop naming the agent after the flow id on InvokeFlow spans ([#313](https://github.com/telemetry-dev/telemetry/issues/313)) ([8af61a9](https://github.com/telemetry-dev/telemetry/commit/8af61a9b779264e3139c4e2f0ce878c9c010fa40))

## [0.2.13](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.12...sdk-v0.2.13) (2026-12-08)


### ⚠ BREAKING CHANGES

* **sdk-eve:** eve 0.x is no longer supported, and telemetryDevInstrumentation() is removed. For eve 0.x, use @telemetry-dev/eve 0.2. The README lists the upgrade steps.

### Features

* **sdk-eve:** support eve 1.x ([#259](https://github.com/telemetry-dev/telemetry/issues/259)) ([05217b3](https://github.com/telemetry-dev/telemetry/commit/05217b32ea146ef844a11dc798ae0e8f35fb2450))

## [0.2.12](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.11...sdk-v0.2.12) (2026-12-07)


### Bug Fixes

* **sdk:** keep experiment runs of a failed post and the user's cursor hooks ([#252](https://github.com/telemetry-dev/telemetry/issues/252)) ([5b7b49e](https://github.com/telemetry-dev/telemetry/commit/5b7b49eda07f38579a553cf696a82d711e6f94f5))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.7

## [0.2.11](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.10...sdk-v0.2.11) (2026-12-06)


### Features

* **sdk:** leave content out while the project's capture is off ([#247](https://github.com/telemetry-dev/telemetry/issues/247)) ([ac7e402](https://github.com/telemetry-dev/telemetry/commit/ac7e4020c82ae380f787b9e13b196307b7ae9f19))
* **sdk:** report delivery from flush and warn once without an api key ([#243](https://github.com/telemetry-dev/telemetry/issues/243)) ([d20d772](https://github.com/telemetry-dev/telemetry/commit/d20d77248efce3c2c3482889619b3d565eca3272))


### Bug Fixes

* **sdk:** keep experiment runs that bad text or a stopped run dropped ([#246](https://github.com/telemetry-dev/telemetry/issues/246)) ([c05bc29](https://github.com/telemetry-dev/telemetry/commit/c05bc2953af348227284b010ffdaee6e65c351fb))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.6

## [0.2.10](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.9...sdk-v0.2.10) (2026-12-01)


### Features

* **sdk:** record which sandbox each span ran in ([#239](https://github.com/telemetry-dev/telemetry/issues/239)) ([91bdc4c](https://github.com/telemetry-dev/telemetry/commit/91bdc4c43276be6d68d29e26b5d4bae2be083ca9))


### Bug Fixes

* **sdk:** keep a span's own sandbox inside a sandbox scope ([#242](https://github.com/telemetry-dev/telemetry/issues/242)) ([4783567](https://github.com/telemetry-dev/telemetry/commit/4783567ecb87b9f5ebc58533fc391125ff18e0f5))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.5

## [0.2.9](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.8...sdk-v0.2.9) (2026-11-26)


### Features

* **sdk:** record tool descriptions and schemas as captured input ([#235](https://github.com/telemetry-dev/telemetry/issues/235)) ([091692b](https://github.com/telemetry-dev/telemetry/commit/091692b3902adceaa88bd1291c6ad2be1cf5dcc2))

## [0.2.8](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.7...sdk-v0.2.8) (2026-11-21)


### Features

* **sdk-openai-agents:** add the openai agents sdk integration ([#205](https://github.com/telemetry-dev/telemetry/issues/205)) ([a52410a](https://github.com/telemetry-dev/telemetry/commit/a52410ae2eaecfc2d0d64d2a76815acac8a9b8fe))

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.6...sdk-v0.2.7) (2026-11-10)


### Features

* **sdk:** record the provider's error code in error.type ([#220](https://github.com/telemetry-dev/telemetry/issues/220)) ([853e4aa](https://github.com/telemetry-dev/telemetry/commit/853e4aad909609dafb6c9f7defc6aa869cf26ba1))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.4

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.5...sdk-v0.2.6) (2026-11-07)


### Bug Fixes

* **sdk:** do not retry a 429 quota_exceeded of the evals routes ([#213](https://github.com/telemetry-dev/telemetry/issues/213)) ([c2eddb5](https://github.com/telemetry-dev/telemetry/commit/c2eddb5bb8e81031cecb9760dcee08c2f8de5420))

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.4...sdk-v0.2.5) (2026-11-05)


### Bug Fixes

* **sdk:** give the check_failed error the numbers of the action annotation ([#207](https://github.com/telemetry-dev/telemetry/issues/207)) ([47e7669](https://github.com/telemetry-dev/telemetry/commit/47e76698fe59ece9b5915bf0964ef4d9d00bc954))
* **sdk:** name why the experiment check failed in the action annotation ([#203](https://github.com/telemetry-dev/telemetry/issues/203)) ([997aec9](https://github.com/telemetry-dev/telemetry/commit/997aec97b166321fdc88db079ee0cbf405a25b90))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.3

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.3...sdk-v0.2.4) (2026-11-03)


### Bug Fixes

* **sdk:** name why exports fail and stop experiments on a revoked key ([#193](https://github.com/telemetry-dev/telemetry/issues/193)) ([012b778](https://github.com/telemetry-dev/telemetry/commit/012b7785c347c35f39bc05a43ba20b3e189fa2be))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.2

## [0.2.3](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.2...sdk-v0.2.3) (2026-11-03)


### Bug Fixes

* **sdk-python:** match the split rules of the typescript exporter and skip the measuring encode ([#174](https://github.com/telemetry-dev/telemetry/issues/174)) ([b264694](https://github.com/telemetry-dev/telemetry/commit/b264694404f586afa6900a854dc118d0c565a7e2)), closes [#149](https://github.com/telemetry-dev/telemetry/issues/149) [#150](https://github.com/telemetry-dev/telemetry/issues/150) [#151](https://github.com/telemetry-dev/telemetry/issues/151)
* **sdk:** fail the job for each failed experiment and give each matrix leg its own comment ([#154](https://github.com/telemetry-dev/telemetry/issues/154)) ([8ef8563](https://github.com/telemetry-dev/telemetry/commit/8ef8563a0554a11382107d9d78b83c8f8c24d847))
* **sdk:** find the comment of the action on the old pages of a long pull request ([#157](https://github.com/telemetry-dev/telemetry/issues/157)) ([4791ba4](https://github.com/telemetry-dev/telemetry/commit/4791ba4e0779e8dcf826a43718e29a5937586095))
* **sdk:** keep every prompt variable when their JSON is too long ([#142](https://github.com/telemetry-dev/telemetry/issues/142)) ([ca0b86c](https://github.com/telemetry-dev/telemetry/commit/ca0b86c8592807071c7c97942a2b28f7e0a6ae8e))
* **sdk:** keep up to 16 MiB of each stream within a shared stream bound ([#172](https://github.com/telemetry-dev/telemetry/issues/172)) ([7f4f695](https://github.com/telemetry-dev/telemetry/commit/7f4f695edaee07503ca043ac49a6bbbc58784bfc))
* **sdk:** name failed runs in the experiment result and suggest spanId for feedback ([#163](https://github.com/telemetry-dev/telemetry/issues/163)) ([3046a72](https://github.com/telemetry-dev/telemetry/commit/3046a72db1a27461388f9c24e1ad269897c5cada))
* **sdk:** say runs, not items, in the failed count of an experiment with more runs per item ([b2dfaf7](https://github.com/telemetry-dev/telemetry/commit/b2dfaf7ddffcbdb861448dcccda4fcb773d550fe))
* **sdk:** say runs, not items, in the failed count of an experiment with more runs per item ([49f460a](https://github.com/telemetry-dev/telemetry/commit/49f460a89240365251ddc16e6e1d7e97f69c4ad8))
* **sdk:** send each captured value whole ([#148](https://github.com/telemetry-dev/telemetry/issues/148)) ([b9e689a](https://github.com/telemetry-dev/telemetry/commit/b9e689a438aecc72436495d4d5d75b9ac847f90e))
* **sdk:** write the CI mode and runs per item to the experiment results ([#168](https://github.com/telemetry-dev/telemetry/issues/168)) ([463f3a8](https://github.com/telemetry-dev/telemetry/commit/463f3a8f243374d82eab1ba1284aeee7e8a4debe)), closes [#161](https://github.com/telemetry-dev/telemetry/issues/161)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.1

## [0.2.2](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.1...sdk-v0.2.2) (2026-10-30)


### Features

* **sdk:** record the prompt of compiled messages outside withPrompt ([6435fb6](https://github.com/telemetry-dev/telemetry/commit/6435fb6d2d7488c968a6ce9f9c6437f2cf426456))
* **sdk:** record the prompt on model calls outside withPrompt ([339eb0c](https://github.com/telemetry-dev/telemetry/commit/339eb0c01c5754191eb7d1b5ec37db21ebd28855)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** run experiments on datasets and send scores ([fe00efa](https://github.com/telemetry-dev/telemetry/commit/fe00efa1326797f8fda647d665b388621a961d39))


### Bug Fixes

* **sdk:** find the prompt by message identity, not by text ([ae47605](https://github.com/telemetry-dev/telemetry/commit/ae47605555ef9f5dfed1d6f762ac56823e692edb))
* **sdk:** give the base url to getPrompt in the prompt tests ([abb8d10](https://github.com/telemetry-dev/telemetry/commit/abb8d10f680d1fa7ace6913a1d53b43a3e0db703)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** keep compiled variables for 5 minutes, not two turns ([1b09916](https://github.com/telemetry-dev/telemetry/commit/1b099167bbd8acaf5008848ad9ba2a2ab8e35b0d)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** keep the variables of recent compiles only ([3bc6f53](https://github.com/telemetry-dev/telemetry/commit/3bc6f53a0afb0ad8b9fe19f8eaf7e5d812a93b0a)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** keep the variables of the last two chat turns ([f6aa1c1](https://github.com/telemetry-dev/telemetry/commit/f6aa1c159742123600d6499653916c4dbf7b2ab7)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** measure the variables time of compiled messages in elapsed time ([b2a0e09](https://github.com/telemetry-dev/telemetry/commit/b2a0e09e3a2fee5aa8c5d6951a0bac9dac019cfa)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** name the newest compile, not the last tagged message ([a6b98fe](https://github.com/telemetry-dev/telemetry/commit/a6b98fe916d5ed4b37bddd7972b07507182f2d2d)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)

## [0.2.1](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.2.0...sdk-v0.2.1) (2026-10-30)


### Bug Fixes

* **sdk:** bound prompt fetches and time them by elapsed time ([#117](https://github.com/telemetry-dev/telemetry/issues/117)) ([0741322](https://github.com/telemetry-dev/telemetry/commit/0741322071d2648cbb771750763847e3483c8fa0))

## [0.2.0](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.12...sdk-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.0

## [0.1.12](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.11...sdk-v0.1.12) (2026-10-29)


### Bug Fixes

* **sdk:** honor retry-after for prompts and keep python task variables ([#102](https://github.com/telemetry-dev/telemetry/issues/102)) ([6ad4a0c](https://github.com/telemetry-dev/telemetry/commit/6ad4a0c1714d8849f9a5561016bd84f3959d534c))

## [0.1.11](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.10...sdk-v0.1.11) (2026-10-29)


### Features

* **sdk:** add getPrompt and withPrompt in TypeScript and Python ([#99](https://github.com/telemetry-dev/telemetry/issues/99)) ([b1a33e4](https://github.com/telemetry-dev/telemetry/commit/b1a33e446864f02c2fd050e754c81c875c7f9864))

## [0.1.10](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.9...sdk-v0.1.10) (2026-10-27)


### Bug Fixes

* **sdk:** keep exception text behind capture flags ([#88](https://github.com/telemetry-dev/telemetry/issues/88)) ([e9e49c3](https://github.com/telemetry-dev/telemetry/commit/e9e49c33dfcff28c74f7a6e16126054dc32b0d90))
* **sdk:** raise opentelemetry floor past baggage advisory ([#80](https://github.com/telemetry-dev/telemetry/issues/80)) ([29029fa](https://github.com/telemetry-dev/telemetry/commit/29029fa1050ee905306633c5d60d4bc75cf61074))
* **sdk:** report export outages once and keep errors off agent TUIs ([d52effd](https://github.com/telemetry-dev/telemetry/commit/d52effd6f28b532a30d1be85cc5d36059e254604))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.1.7

## [0.1.9](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.8...sdk-v0.1.9) (2026-10-19)


### Features

* **sdk:** run the configured mask on integration content and in the ai package ([#73](https://github.com/telemetry-dev/telemetry/issues/73)) ([365b6e7](https://github.com/telemetry-dev/telemetry/commit/365b6e76ebbccd3bb63803d0abb1757b7d16573d))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.1.6

## [0.1.8](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.7...sdk-v0.1.8) (2026-10-14)


### Bug Fixes

* **sdk-python:** charge json escapes when CaptureBudget measures strings ([#48](https://github.com/telemetry-dev/telemetry/issues/48)) ([3d5daf5](https://github.com/telemetry-dev/telemetry/commit/3d5daf578bbcdfe4113bea62b55fceb88dd10418))
* **sdk:** keep non-streamed captures cut to the retention bound from masks ([#53](https://github.com/telemetry-dev/telemetry/issues/53)) ([60fdeb3](https://github.com/telemetry-dev/telemetry/commit/60fdeb33c564f9f80435714e8dc9382a6dc20083))

## [0.1.7](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.6...sdk-v0.1.7) (2026-10-01)


### Bug Fixes

* **sdk:** flag incomplete stream capture and keep it from masks ([#33](https://github.com/telemetry-dev/telemetry/issues/33)) ([9454284](https://github.com/telemetry-dev/telemetry/commit/9454284555a2b704c2616620311d36d9db7a9d82))

## [0.1.6](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.5...sdk-v0.1.6) (2026-09-27)

### Features

- **sdk:** add evaluation telemetry ([#14](https://github.com/telemetry-dev/telemetry/issues/14)) ([b1b5218](https://github.com/telemetry-dev/telemetry/commit/b1b521866763b4f090b083530671714823a2384f))
- **sdk:** trace media, realtime, rerank, and modality token usage ([#17](https://github.com/telemetry-dev/telemetry/issues/17)) ([c489503](https://github.com/telemetry-dev/telemetry/commit/c4895031a27a30004e21dc58f678d0f1ce19c072))

## [0.1.5](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.4...sdk-v0.1.5) (2026-09-12)

### Bug Fixes

- correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.5

## [0.1.4](https://github.com/telemetry-dev/telemetry/compare/sdk-v0.1.3...sdk-v0.1.4) (2026-09-12)

### Features

- **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.4

## [0.1.3](https://github.com/telemetry-dev/sdks/compare/sdk-v0.1.2...sdk-v0.1.3) (2026-09-07)

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.3

## [0.1.2](https://github.com/telemetry-dev/sdks/compare/sdk-v0.1.1...sdk-v0.1.2) (2026-09-05)

### Features

- one trace per session, with turn-by-turn session replay ([#226](https://github.com/telemetry-dev/sdks/issues/226)) ([44e2e75](https://github.com/telemetry-dev/sdks/commit/44e2e7510bc5073df89a0135cac9e986aeade5c6))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.2

## [0.1.1](https://github.com/telemetry-dev/sdks/compare/sdk-v0.1.0...sdk-v0.1.1) (2026-09-02)

### Features

- **mcp:** add transport instrumentation ([#197](https://github.com/telemetry-dev/sdks/issues/197)) ([5ec7f51](https://github.com/telemetry-dev/sdks/commit/5ec7f51c85477fbc1c3359bd1296475c55b569ba))
- **sdk:** add telemetry.dev request header ([#181](https://github.com/telemetry-dev/sdks/issues/181)) ([23d5141](https://github.com/telemetry-dev/sdks/commit/23d5141764b9e7b1640f7ea6f836686146a24822))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.1
