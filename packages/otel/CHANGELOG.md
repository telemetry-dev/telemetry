# Changelog

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.6...otel-v0.2.7) (2026-12-07)


### Bug Fixes

* **sdk:** leave coding-agent paths out while the project's capture is off ([#254](https://github.com/telemetry-dev/telemetry/issues/254)) ([1077ffe](https://github.com/telemetry-dev/telemetry/commit/1077ffefb7f91488fd84febf539a975fe02f9720))

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.5...otel-v0.2.6) (2026-12-06)


### Features

* **sdk:** leave content out while the project's capture is off ([#247](https://github.com/telemetry-dev/telemetry/issues/247)) ([ac7e402](https://github.com/telemetry-dev/telemetry/commit/ac7e4020c82ae380f787b9e13b196307b7ae9f19))
* **sdk:** report delivery from flush and warn once without an api key ([#243](https://github.com/telemetry-dev/telemetry/issues/243)) ([d20d772](https://github.com/telemetry-dev/telemetry/commit/d20d77248efce3c2c3482889619b3d565eca3272))


### Bug Fixes

* **sdk:** keep experiment runs that bad text or a stopped run dropped ([#246](https://github.com/telemetry-dev/telemetry/issues/246)) ([c05bc29](https://github.com/telemetry-dev/telemetry/commit/c05bc2953af348227284b010ffdaee6e65c351fb))
* **sdk:** keep the newest capture answer and the dropped counts of copies ([#249](https://github.com/telemetry-dev/telemetry/issues/249)) ([65204bb](https://github.com/telemetry-dev/telemetry/commit/65204bbd4edb3591b749fd6fbf3be224cd21aea9))

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.4...otel-v0.2.5) (2026-12-01)


### Features

* **sdk:** record which sandbox each span ran in ([#239](https://github.com/telemetry-dev/telemetry/issues/239)) ([91bdc4c](https://github.com/telemetry-dev/telemetry/commit/91bdc4c43276be6d68d29e26b5d4bae2be083ca9))


### Bug Fixes

* **sdk:** keep a span's own sandbox inside a sandbox scope ([#242](https://github.com/telemetry-dev/telemetry/issues/242)) ([4783567](https://github.com/telemetry-dev/telemetry/commit/4783567ecb87b9f5ebc58533fc391125ff18e0f5))

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.3...otel-v0.2.4) (2026-11-10)


### Features

* **sdk:** record the provider's error code in error.type ([#220](https://github.com/telemetry-dev/telemetry/issues/220)) ([853e4aa](https://github.com/telemetry-dev/telemetry/commit/853e4aad909609dafb6c9f7defc6aa869cf26ba1))

## [0.2.3](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.2...otel-v0.2.3) (2026-11-05)


### Features

* **sdk:** deprecate the postOtlp and maybeGzip exports ([#199](https://github.com/telemetry-dev/telemetry/issues/199)) ([7df6d6a](https://github.com/telemetry-dev/telemetry/commit/7df6d6a5742c8ec9897c175feef18fa600152920))

## [0.2.2](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.1...otel-v0.2.2) (2026-11-03)


### Bug Fixes

* **sdk:** name why exports fail and stop experiments on a revoked key ([#193](https://github.com/telemetry-dev/telemetry/issues/193)) ([012b778](https://github.com/telemetry-dev/telemetry/commit/012b7785c347c35f39bc05a43ba20b3e189fa2be))

## [0.2.1](https://github.com/telemetry-dev/telemetry/compare/otel-v0.2.0...otel-v0.2.1) (2026-11-03)


### Bug Fixes

* **sdk-python:** match the split rules of the typescript exporter and skip the measuring encode ([#174](https://github.com/telemetry-dev/telemetry/issues/174)) ([b264694](https://github.com/telemetry-dev/telemetry/commit/b264694404f586afa6900a854dc118d0c565a7e2)), closes [#149](https://github.com/telemetry-dev/telemetry/issues/149) [#150](https://github.com/telemetry-dev/telemetry/issues/150) [#151](https://github.com/telemetry-dev/telemetry/issues/151)
* **sdk:** keep up to 16 MiB of each stream within a shared stream bound ([#172](https://github.com/telemetry-dev/telemetry/issues/172)) ([7f4f695](https://github.com/telemetry-dev/telemetry/commit/7f4f695edaee07503ca043ac49a6bbbc58784bfc))
* **sdk:** send each captured value whole ([#148](https://github.com/telemetry-dev/telemetry/issues/148)) ([b9e689a](https://github.com/telemetry-dev/telemetry/commit/b9e689a438aecc72436495d4d5d75b9ac847f90e))

## [0.2.0](https://github.com/telemetry-dev/telemetry/compare/otel-v0.1.7...otel-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))

## [0.1.7](https://github.com/telemetry-dev/telemetry/compare/otel-v0.1.6...otel-v0.1.7) (2026-10-27)


### Bug Fixes

* **sdk:** report export outages once and keep errors off agent TUIs ([d52effd](https://github.com/telemetry-dev/telemetry/commit/d52effd6f28b532a30d1be85cc5d36059e254604))

## [0.1.6](https://github.com/telemetry-dev/telemetry/compare/otel-v0.1.5...otel-v0.1.6) (2026-10-19)


### Features

* **sdk:** run the configured mask on integration content and in the ai package ([#73](https://github.com/telemetry-dev/telemetry/issues/73)) ([365b6e7](https://github.com/telemetry-dev/telemetry/commit/365b6e76ebbccd3bb63803d0abb1757b7d16573d))

## [0.1.5](https://github.com/telemetry-dev/telemetry/compare/otel-v0.1.4...otel-v0.1.5) (2026-09-12)

### Bug Fixes

- correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

## [0.1.4](https://github.com/telemetry-dev/telemetry/compare/otel-v0.1.3...otel-v0.1.4) (2026-09-12)

### Features

- **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))

## [0.1.3](https://github.com/telemetry-dev/sdks/compare/otel-v0.1.2...otel-v0.1.3) (2026-09-07)

### Bug Fixes

- include shared instrumentation and capture refactors in published SDKs ([7c82386](https://github.com/telemetry-dev/sdks/commit/7c82386e139303a49f4cb3b6a39affac85763e88))

## [0.1.2](https://github.com/telemetry-dev/sdks/compare/otel-v0.1.1...otel-v0.1.2) (2026-09-05)

### Features

- one trace per session, with turn-by-turn session replay ([#226](https://github.com/telemetry-dev/sdks/issues/226)) ([44e2e75](https://github.com/telemetry-dev/sdks/commit/44e2e7510bc5073df89a0135cac9e986aeade5c6))

### Bug Fixes

- **otel:** retry metric exports and honour retry-after ([#207](https://github.com/telemetry-dev/sdks/issues/207)) ([b2d68fc](https://github.com/telemetry-dev/sdks/commit/b2d68fc63e69ffe634237d331a437769f1e807af))

## [0.1.1](https://github.com/telemetry-dev/sdks/compare/otel-v0.1.0...otel-v0.1.1) (2026-09-02)

### Features

- **sdk:** add telemetry.dev request header ([#181](https://github.com/telemetry-dev/sdks/issues/181)) ([23d5141](https://github.com/telemetry-dev/sdks/commit/23d5141764b9e7b1640f7ea6f836686146a24822))
