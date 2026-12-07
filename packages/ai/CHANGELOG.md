# Changelog

## [0.2.9](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.8...ai-sdk-v0.2.9) (2026-12-07)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.7

## [0.2.8](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.7...ai-sdk-v0.2.8) (2026-12-06)


### Features

* **sdk:** leave content out while the project's capture is off ([#247](https://github.com/telemetry-dev/telemetry/issues/247)) ([ac7e402](https://github.com/telemetry-dev/telemetry/commit/ac7e4020c82ae380f787b9e13b196307b7ae9f19))
* **sdk:** report delivery from flush and warn once without an api key ([#243](https://github.com/telemetry-dev/telemetry/issues/243)) ([d20d772](https://github.com/telemetry-dev/telemetry/commit/d20d77248efce3c2c3482889619b3d565eca3272))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.6

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.6...ai-sdk-v0.2.7) (2026-12-01)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.5

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.5...ai-sdk-v0.2.6) (2026-11-26)


### Features

* **sdk:** record tool descriptions and schemas as captured input ([#235](https://github.com/telemetry-dev/telemetry/issues/235)) ([091692b](https://github.com/telemetry-dev/telemetry/commit/091692b3902adceaa88bd1291c6ad2be1cf5dcc2))

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.4...ai-sdk-v0.2.5) (2026-11-15)


### Features

* **sdk:** record system prompts on chat spans in more integrations ([#224](https://github.com/telemetry-dev/telemetry/issues/224)) ([4f282c6](https://github.com/telemetry-dev/telemetry/commit/4f282c6d4680926b2125ac2832d17095f9c8429a))

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.3...ai-sdk-v0.2.4) (2026-11-10)


### Features

* **sdk:** record the provider's error code in error.type ([#220](https://github.com/telemetry-dev/telemetry/issues/220)) ([853e4aa](https://github.com/telemetry-dev/telemetry/commit/853e4aad909609dafb6c9f7defc6aa869cf26ba1))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.4

## [0.2.3](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.2...ai-sdk-v0.2.3) (2026-11-05)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.3

## [0.2.2](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.1...ai-sdk-v0.2.2) (2026-11-03)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.2

## [0.2.1](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.2.0...ai-sdk-v0.2.1) (2026-11-03)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.1

## [0.2.0](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.10...ai-sdk-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.2.0

## [0.1.10](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.9...ai-sdk-v0.1.10) (2026-10-27)


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.1.7

## [0.1.9](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.8...ai-sdk-v0.1.9) (2026-10-19)


### Features

* **sdk:** run the configured mask on integration content and in the ai package ([#73](https://github.com/telemetry-dev/telemetry/issues/73)) ([365b6e7](https://github.com/telemetry-dev/telemetry/commit/365b6e76ebbccd3bb63803d0abb1757b7d16573d))


### Dependencies

* The following workspace dependencies were updated
  * dependencies
    * @telemetry-dev/otel bumped to 0.1.6

## [0.1.8](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.7...ai-sdk-v0.1.8) (2026-09-30)


### Documentation

* clarify that experimental realtime APIs are not instrumented ([#27](https://github.com/telemetry-dev/telemetry/issues/27)) ([2f490d4](https://github.com/telemetry-dev/telemetry/commit/2f490d43a5da48d3097af4116118f60625965530))

## [0.1.7](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.6...ai-sdk-v0.1.7) (2026-09-27)

### Features

- **sdk:** add evaluation telemetry ([#14](https://github.com/telemetry-dev/telemetry/issues/14)) ([b1b5218](https://github.com/telemetry-dev/telemetry/commit/b1b521866763b4f090b083530671714823a2384f))
- **sdk:** trace media, realtime, rerank, and modality token usage ([#17](https://github.com/telemetry-dev/telemetry/issues/17)) ([c489503](https://github.com/telemetry-dev/telemetry/commit/c4895031a27a30004e21dc58f678d0f1ce19c072))

## [0.1.6](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.5...ai-sdk-v0.1.6) (2026-09-20)

### Features

- **ai:** support current provider SDKs ([#10](https://github.com/telemetry-dev/telemetry/issues/10)) ([ed9e664](https://github.com/telemetry-dev/telemetry/commit/ed9e664aaf78d0725f3e86b11a1d818a0785bacb))

## [0.1.5](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.4...ai-sdk-v0.1.5) (2026-09-12)

### Bug Fixes

- correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.5

## [0.1.4](https://github.com/telemetry-dev/telemetry/compare/ai-sdk-v0.1.3...ai-sdk-v0.1.4) (2026-09-12)

### Features

- **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.4

## [0.1.3](https://github.com/telemetry-dev/sdks/compare/ai-sdk-v0.1.2...ai-sdk-v0.1.3) (2026-09-07)

### Bug Fixes

- include shared instrumentation and capture refactors in published SDKs ([7c82386](https://github.com/telemetry-dev/sdks/commit/7c82386e139303a49f4cb3b6a39affac85763e88))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.3

## [0.1.2](https://github.com/telemetry-dev/sdks/compare/ai-sdk-v0.1.1...ai-sdk-v0.1.2) (2026-09-05)

### Features

- one trace per session, with turn-by-turn session replay ([#226](https://github.com/telemetry-dev/sdks/issues/226)) ([44e2e75](https://github.com/telemetry-dev/sdks/commit/44e2e7510bc5073df89a0135cac9e986aeade5c6))

### Bug Fixes

- **sdk:** share the otel transport with the ai and tanstack packages ([#208](https://github.com/telemetry-dev/sdks/issues/208)) ([6611e79](https://github.com/telemetry-dev/sdks/commit/6611e79299d59b285ea0832757e11ad16abab2cf))

### Dependencies

- The following workspace dependencies were updated
  - dependencies
    - @telemetry-dev/otel bumped to 0.1.2

## [0.1.1](https://github.com/telemetry-dev/sdks/compare/ai-sdk-v0.1.0...ai-sdk-v0.1.1) (2026-09-02)

### Features

- **sdk:** add telemetry.dev request header ([#181](https://github.com/telemetry-dev/sdks/issues/181)) ([23d5141](https://github.com/telemetry-dev/sdks/commit/23d5141764b9e7b1640f7ea6f836686146a24822))
