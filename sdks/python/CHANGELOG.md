# Changelog

## [0.3.14](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.13...python-v0.3.14) (2026-12-29)


### Bug Fixes

* **sdk:** stop naming the agent after the flow id on InvokeFlow spans ([#313](https://github.com/telemetry-dev/telemetry/issues/313)) ([8af61a9](https://github.com/telemetry-dev/telemetry/commit/8af61a9b779264e3139c4e2f0ce878c9c010fa40))

## [0.3.13](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.12...python-v0.3.13) (2026-12-07)


### Bug Fixes

* **sdk:** keep experiment runs of a failed post and the user's cursor hooks ([#252](https://github.com/telemetry-dev/telemetry/issues/252)) ([5b7b49e](https://github.com/telemetry-dev/telemetry/commit/5b7b49eda07f38579a553cf696a82d711e6f94f5))
* **sdk:** leave coding-agent paths out while the project's capture is off ([#254](https://github.com/telemetry-dev/telemetry/issues/254)) ([1077ffe](https://github.com/telemetry-dev/telemetry/commit/1077ffefb7f91488fd84febf539a975fe02f9720))

## [0.3.12](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.11...python-v0.3.12) (2026-12-06)


### Features

* **sdk:** leave content out while the project's capture is off ([#247](https://github.com/telemetry-dev/telemetry/issues/247)) ([ac7e402](https://github.com/telemetry-dev/telemetry/commit/ac7e4020c82ae380f787b9e13b196307b7ae9f19))
* **sdk:** report delivery from flush and warn once without an api key ([#243](https://github.com/telemetry-dev/telemetry/issues/243)) ([d20d772](https://github.com/telemetry-dev/telemetry/commit/d20d77248efce3c2c3482889619b3d565eca3272))


### Bug Fixes

* **sdk-python:** report a log exporter override that returns the deprecated LogExportResult ([#245](https://github.com/telemetry-dev/telemetry/issues/245)) ([22bc91a](https://github.com/telemetry-dev/telemetry/commit/22bc91aea7d93c4b2b9ed6c42778ecd8c6824733))
* **sdk:** keep experiment runs that bad text or a stopped run dropped ([#246](https://github.com/telemetry-dev/telemetry/issues/246)) ([c05bc29](https://github.com/telemetry-dev/telemetry/commit/c05bc2953af348227284b010ffdaee6e65c351fb))
* **sdk:** keep the newest capture answer and the dropped counts of copies ([#249](https://github.com/telemetry-dev/telemetry/issues/249)) ([65204bb](https://github.com/telemetry-dev/telemetry/commit/65204bbd4edb3591b749fd6fbf3be224cd21aea9))

## [0.3.11](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.10...python-v0.3.11) (2026-12-01)


### Features

* **sdk:** record which sandbox each span ran in ([#239](https://github.com/telemetry-dev/telemetry/issues/239)) ([91bdc4c](https://github.com/telemetry-dev/telemetry/commit/91bdc4c43276be6d68d29e26b5d4bae2be083ca9))


### Bug Fixes

* **sdk:** keep a span's own sandbox inside a sandbox scope ([#242](https://github.com/telemetry-dev/telemetry/issues/242)) ([4783567](https://github.com/telemetry-dev/telemetry/commit/4783567ecb87b9f5ebc58533fc391125ff18e0f5))

## [0.3.10](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.9...python-v0.3.10) (2026-11-26)


### Bug Fixes

* **sdk-python:** require telemetry-dev 0.3.9 in the python integrations ([#237](https://github.com/telemetry-dev/telemetry/issues/237)) ([9b34d54](https://github.com/telemetry-dev/telemetry/commit/9b34d54dc36ecf38f36e2ce6259610bafb14377b))

## [0.3.9](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.8...python-v0.3.9) (2026-11-26)


### Features

* **sdk:** record tool descriptions and schemas as captured input ([#235](https://github.com/telemetry-dev/telemetry/issues/235)) ([091692b](https://github.com/telemetry-dev/telemetry/commit/091692b3902adceaa88bd1291c6ad2be1cf5dcc2))

## [0.3.8](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.7...python-v0.3.8) (2026-11-10)


### Features

* **sdk:** record the provider's error code in error.type ([#220](https://github.com/telemetry-dev/telemetry/issues/220)) ([853e4aa](https://github.com/telemetry-dev/telemetry/commit/853e4aad909609dafb6c9f7defc6aa869cf26ba1))

## [0.3.7](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.6...python-v0.3.7) (2026-11-07)


### Bug Fixes

* **sdk:** do not retry a 429 quota_exceeded of the evals routes ([#213](https://github.com/telemetry-dev/telemetry/issues/213)) ([c2eddb5](https://github.com/telemetry-dev/telemetry/commit/c2eddb5bb8e81031cecb9760dcee08c2f8de5420))

## [0.3.6](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.5...python-v0.3.6) (2026-11-05)


### Documentation

* **sdk:** use current models in the READMEs and examples ([#210](https://github.com/telemetry-dev/telemetry/issues/210)) ([a3e9a59](https://github.com/telemetry-dev/telemetry/commit/a3e9a5936ba6eca37f440fdd0a755c340831fc2d))

## [0.3.5](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.4...python-v0.3.5) (2026-11-05)


### Bug Fixes

* **sdk:** give the check_failed error the numbers of the action annotation ([#207](https://github.com/telemetry-dev/telemetry/issues/207)) ([47e7669](https://github.com/telemetry-dev/telemetry/commit/47e76698fe59ece9b5915bf0964ef4d9d00bc954))


### Documentation

* **sdk:** point the conformance docs at the Rust ingest drivers ([#200](https://github.com/telemetry-dev/telemetry/issues/200)) ([2740170](https://github.com/telemetry-dev/telemetry/commit/27401701208427fee224bf07ab2d3d8b0d1f20db))

## [0.3.4](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.3...python-v0.3.4) (2026-11-03)


### Bug Fixes

* **sdk:** name why exports fail and stop experiments on a revoked key ([#193](https://github.com/telemetry-dev/telemetry/issues/193)) ([012b778](https://github.com/telemetry-dev/telemetry/commit/012b7785c347c35f39bc05a43ba20b3e189fa2be))

## [0.3.3](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.2...python-v0.3.3) (2026-11-03)


### Bug Fixes

* **sdk-python:** batch streamed deltas before writing them to StringIO ([#185](https://github.com/telemetry-dev/telemetry/issues/185)) ([1d71068](https://github.com/telemetry-dev/telemetry/commit/1d7106869cbad45208a0b484392ad4a4cc692e70))
* **sdk-python:** keep module locks usable in a forked child ([#184](https://github.com/telemetry-dev/telemetry/issues/184)) ([771a256](https://github.com/telemetry-dev/telemetry/commit/771a2566465ea868b21a48f8ae4e748f6742078f))
* **sdk-python:** match the split rules of the typescript exporter and skip the measuring encode ([#174](https://github.com/telemetry-dev/telemetry/issues/174)) ([b264694](https://github.com/telemetry-dev/telemetry/commit/b264694404f586afa6900a854dc118d0c565a7e2)), closes [#149](https://github.com/telemetry-dev/telemetry/issues/149) [#150](https://github.com/telemetry-dev/telemetry/issues/150) [#151](https://github.com/telemetry-dev/telemetry/issues/151)
* **sdk-python:** recover prompt fetches and the cache lock in forked children ([#159](https://github.com/telemetry-dev/telemetry/issues/159)) ([1cfb936](https://github.com/telemetry-dev/telemetry/commit/1cfb936b24d8b38afe62b9699679bc600cb01069))
* **sdk-python:** run a flush or shutdown from on_error after the export ([#152](https://github.com/telemetry-dev/telemetry/issues/152)) ([19ee0b1](https://github.com/telemetry-dev/telemetry/commit/19ee0b1aa36973b30db652d8e98396f358a8611b))
* **sdk-python:** wait at exit for a shutdown deferred from on_error ([#165](https://github.com/telemetry-dev/telemetry/issues/165)) ([35ca801](https://github.com/telemetry-dev/telemetry/commit/35ca801a2b07c5ef1db6316064512bac90c9095d)), closes [#171](https://github.com/telemetry-dev/telemetry/issues/171)
* **sdk-python:** wait for prompt fetches on per-call locks so forks cannot hang ([#167](https://github.com/telemetry-dev/telemetry/issues/167)) ([9ec46de](https://github.com/telemetry-dev/telemetry/commit/9ec46ded237d982d6d5514180f4632faab979901)), closes [#158](https://github.com/telemetry-dev/telemetry/issues/158)
* **sdk:** find the comment of the action on the old pages of a long pull request ([#157](https://github.com/telemetry-dev/telemetry/issues/157)) ([4791ba4](https://github.com/telemetry-dev/telemetry/commit/4791ba4e0779e8dcf826a43718e29a5937586095))
* **sdk:** keep every prompt variable when their JSON is too long ([#142](https://github.com/telemetry-dev/telemetry/issues/142)) ([ca0b86c](https://github.com/telemetry-dev/telemetry/commit/ca0b86c8592807071c7c97942a2b28f7e0a6ae8e))
* **sdk:** keep up to 16 MiB of each stream within a shared stream bound ([#172](https://github.com/telemetry-dev/telemetry/issues/172)) ([7f4f695](https://github.com/telemetry-dev/telemetry/commit/7f4f695edaee07503ca043ac49a6bbbc58784bfc))
* **sdk:** name failed runs in the experiment result and suggest spanId for feedback ([#163](https://github.com/telemetry-dev/telemetry/issues/163)) ([3046a72](https://github.com/telemetry-dev/telemetry/commit/3046a72db1a27461388f9c24e1ad269897c5cada))
* **sdk:** say runs, not items, in the failed count of an experiment with more runs per item ([b2dfaf7](https://github.com/telemetry-dev/telemetry/commit/b2dfaf7ddffcbdb861448dcccda4fcb773d550fe))
* **sdk:** say runs, not items, in the failed count of an experiment with more runs per item ([49f460a](https://github.com/telemetry-dev/telemetry/commit/49f460a89240365251ddc16e6e1d7e97f69c4ad8))
* **sdk:** send each captured value whole ([#148](https://github.com/telemetry-dev/telemetry/issues/148)) ([b9e689a](https://github.com/telemetry-dev/telemetry/commit/b9e689a438aecc72436495d4d5d75b9ac847f90e))
* **sdk:** write the CI mode and runs per item to the experiment results ([#168](https://github.com/telemetry-dev/telemetry/issues/168)) ([463f3a8](https://github.com/telemetry-dev/telemetry/commit/463f3a8f243374d82eab1ba1284aeee7e8a4debe)), closes [#161](https://github.com/telemetry-dev/telemetry/issues/161)


### Documentation

* **sdk:** correct the README lines left stale after [#164](https://github.com/telemetry-dev/telemetry/issues/164) ([#183](https://github.com/telemetry-dev/telemetry/issues/183)) ([c5fb9d7](https://github.com/telemetry-dev/telemetry/commit/c5fb9d7ce2fbda59dd32e49bd86ac3dfed944eac)), closes [#166](https://github.com/telemetry-dev/telemetry/issues/166)
* **sdk:** correct the READMEs that no longer match the SDKs ([#164](https://github.com/telemetry-dev/telemetry/issues/164)) ([acb45f5](https://github.com/telemetry-dev/telemetry/commit/acb45f501bf60dd5ecefaff6a8f5769bf0cd51fa))

## [0.3.2](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.1...python-v0.3.2) (2026-10-30)


### Features

* **sdk:** record the prompt of compiled messages outside withPrompt ([6435fb6](https://github.com/telemetry-dev/telemetry/commit/6435fb6d2d7488c968a6ce9f9c6437f2cf426456))
* **sdk:** record the prompt on model calls outside withPrompt ([339eb0c](https://github.com/telemetry-dev/telemetry/commit/339eb0c01c5754191eb7d1b5ec37db21ebd28855)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** run experiments on datasets and send scores ([fe00efa](https://github.com/telemetry-dev/telemetry/commit/fe00efa1326797f8fda647d665b388621a961d39))


### Bug Fixes

* **sdk-python:** fetch prompts again in a forked process ([#105](https://github.com/telemetry-dev/telemetry/issues/105)) ([c6b599e](https://github.com/telemetry-dev/telemetry/commit/c6b599ed1d0311ff2c367c0e64e47bd7c2b3b402))
* **sdk:** find the prompt by message identity, not by text ([ae47605](https://github.com/telemetry-dev/telemetry/commit/ae47605555ef9f5dfed1d6f762ac56823e692edb))
* **sdk:** give the base url to getPrompt in the prompt tests ([abb8d10](https://github.com/telemetry-dev/telemetry/commit/abb8d10f680d1fa7ace6913a1d53b43a3e0db703)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** keep compiled variables for 5 minutes, not two turns ([1b09916](https://github.com/telemetry-dev/telemetry/commit/1b099167bbd8acaf5008848ad9ba2a2ab8e35b0d)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** keep the variables of recent compiles only ([3bc6f53](https://github.com/telemetry-dev/telemetry/commit/3bc6f53a0afb0ad8b9fe19f8eaf7e5d812a93b0a)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** keep the variables of the last two chat turns ([f6aa1c1](https://github.com/telemetry-dev/telemetry/commit/f6aa1c159742123600d6499653916c4dbf7b2ab7)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)
* **sdk:** name the newest compile, not the last tagged message ([a6b98fe](https://github.com/telemetry-dev/telemetry/commit/a6b98fe916d5ed4b37bddd7972b07507182f2d2d)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)


### Documentation

* **sdk:** name the read prompts access of the prompt api key ([#103](https://github.com/telemetry-dev/telemetry/issues/103)) ([1195b11](https://github.com/telemetry-dev/telemetry/commit/1195b11581dc729e346e888cf8406ab3dd917d96))
* **sdk:** tell that a call with no compiled message records its input ([0c2f2b6](https://github.com/telemetry-dev/telemetry/commit/0c2f2b6e17a534d403179dd277db9136ab17f815)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)

## [0.3.1](https://github.com/telemetry-dev/telemetry/compare/python-v0.3.0...python-v0.3.1) (2026-10-30)


### Bug Fixes

* **sdk:** bound prompt fetches and time them by elapsed time ([#117](https://github.com/telemetry-dev/telemetry/issues/117)) ([0741322](https://github.com/telemetry-dev/telemetry/commit/0741322071d2648cbb771750763847e3483c8fa0))

## [0.3.0](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.13...python-v0.3.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))


### Bug Fixes

* **sdk-python:** send a user agent with prompt fetches ([#108](https://github.com/telemetry-dev/telemetry/issues/108)) ([cbd7173](https://github.com/telemetry-dev/telemetry/commit/cbd7173db89f315ac48c8013df1d5f0a8059569c))

## [0.2.13](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.12...python-v0.2.13) (2026-10-29)


### Bug Fixes

* **sdk:** honor retry-after for prompts and keep python task variables ([#102](https://github.com/telemetry-dev/telemetry/issues/102)) ([6ad4a0c](https://github.com/telemetry-dev/telemetry/commit/6ad4a0c1714d8849f9a5561016bd84f3959d534c))

## [0.2.12](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.11...python-v0.2.12) (2026-10-29)


### Features

* **sdk:** add getPrompt and withPrompt in TypeScript and Python ([#99](https://github.com/telemetry-dev/telemetry/issues/99)) ([b1a33e4](https://github.com/telemetry-dev/telemetry/commit/b1a33e446864f02c2fd050e754c81c875c7f9864))

## [0.2.11](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.10...python-v0.2.11) (2026-10-27)


### Bug Fixes

* **sdk-python:** keep the end of truncated tracebacks ([#89](https://github.com/telemetry-dev/telemetry/issues/89)) ([2404ae4](https://github.com/telemetry-dev/telemetry/commit/2404ae49677a8de4c5c64ea99866167c5431b1e1))
* **sdk-python:** report a series of failed exports once ([#87](https://github.com/telemetry-dev/telemetry/issues/87)) ([06b75e9](https://github.com/telemetry-dev/telemetry/commit/06b75e905c640c2ca28b16ed16724f1457090eaf))
* **sdk:** align captured JSON and provider usage ([#79](https://github.com/telemetry-dev/telemetry/issues/79)) ([1ec98d5](https://github.com/telemetry-dev/telemetry/commit/1ec98d5014ac810116402736cc7db420745eb9ef))
* **sdk:** keep exception text behind capture flags ([#88](https://github.com/telemetry-dev/telemetry/issues/88)) ([e9e49c3](https://github.com/telemetry-dev/telemetry/commit/e9e49c33dfcff28c74f7a6e16126054dc32b0d90))

## [0.2.10](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.9...python-v0.2.10) (2026-10-19)


### Features

* **sdk:** run the configured mask on integration content and in the ai package ([#73](https://github.com/telemetry-dev/telemetry/issues/73)) ([365b6e7](https://github.com/telemetry-dev/telemetry/commit/365b6e76ebbccd3bb63803d0abb1757b7d16573d))


### Documentation

* document native claude sdk spans ([#61](https://github.com/telemetry-dev/telemetry/issues/61)) ([e280bcc](https://github.com/telemetry-dev/telemetry/commit/e280bccab3960f1e8388d6cddb5361b0f947e081))
* link each package readme to its docs and fix stale setup ([#76](https://github.com/telemetry-dev/telemetry/issues/76)) ([dde0b0c](https://github.com/telemetry-dev/telemetry/commit/dde0b0cb0639b1e2dcde31a8a3098ad349f71d23))

## [0.2.9](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.8...python-v0.2.9) (2026-10-14)


### Bug Fixes

* **sdk-python:** charge json escapes when CaptureBudget measures strings ([#48](https://github.com/telemetry-dev/telemetry/issues/48)) ([3d5daf5](https://github.com/telemetry-dev/telemetry/commit/3d5daf578bbcdfe4113bea62b55fceb88dd10418))

## [0.2.8](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.7...python-v0.2.8) (2026-10-01)


### Bug Fixes

* **sdk:** flag incomplete stream capture and keep it from masks ([#33](https://github.com/telemetry-dev/telemetry/issues/33)) ([9454284](https://github.com/telemetry-dev/telemetry/commit/9454284555a2b704c2616620311d36d9db7a9d82))

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.6...python-v0.2.7) (2026-09-30)


### Bug Fixes

* require OpenTelemetry 1.39 or newer and drop SDK-internal metric-reader telemetry ([#22](https://github.com/telemetry-dev/telemetry/issues/22)) ([cee7079](https://github.com/telemetry-dev/telemetry/commit/cee707948779667c3fc5f3709f752b7ee3d4ec9b))

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.5...python-v0.2.6) (2026-09-27)


### Features

* **sdk:** trace media, realtime, rerank, and modality token usage ([#17](https://github.com/telemetry-dev/telemetry/issues/17)) ([c489503](https://github.com/telemetry-dev/telemetry/commit/c4895031a27a30004e21dc58f678d0f1ce19c072))

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.4...python-v0.2.5) (2026-09-12)


### Bug Fixes

* correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/python-v0.2.3...python-v0.2.4) (2026-09-12)


### Features

* **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))

## [0.2.3](https://github.com/telemetry-dev/sdks/compare/python-v0.2.2...python-v0.2.3) (2026-09-07)


### Bug Fixes

* include shared instrumentation and capture refactors in published SDKs ([7c82386](https://github.com/telemetry-dev/sdks/commit/7c82386e139303a49f4cb3b6a39affac85763e88))

## [0.2.2](https://github.com/telemetry-dev/sdks/compare/python-v0.2.1...python-v0.2.2) (2026-09-05)


### Features

* one trace per session, with turn-by-turn session replay ([#226](https://github.com/telemetry-dev/sdks/issues/226)) ([44e2e75](https://github.com/telemetry-dev/sdks/commit/44e2e7510bc5073df89a0135cac9e986aeade5c6))

## [0.2.1](https://github.com/telemetry-dev/sdks/compare/python-v0.2.0...python-v0.2.1) (2026-09-02)


### Features

* **sdk:** add telemetry.dev request header ([#181](https://github.com/telemetry-dev/sdks/issues/181)) ([23d5141](https://github.com/telemetry-dev/sdks/commit/23d5141764b9e7b1640f7ea6f836686146a24822))
