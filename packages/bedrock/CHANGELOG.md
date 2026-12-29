# Changelog

## [0.3.7](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.6...bedrock-v0.3.7) (2026-12-29)


### Bug Fixes

* **sdk:** stop naming the agent after the flow id on InvokeFlow spans ([#313](https://github.com/telemetry-dev/telemetry/issues/313)) ([8af61a9](https://github.com/telemetry-dev/telemetry/commit/8af61a9b779264e3139c4e2f0ce878c9c010fa40))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.14
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.14

## [0.3.6](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.5...bedrock-v0.3.6) (2026-12-08)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.13
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.13

## [0.3.5](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.4...bedrock-v0.3.5) (2026-12-07)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.12
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.12

## [0.3.4](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.3...bedrock-v0.3.4) (2026-12-06)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.11
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.11

## [0.3.3](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.2...bedrock-v0.3.3) (2026-12-01)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.10
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.10

## [0.3.2](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.1...bedrock-v0.3.2) (2026-11-26)


### Features

* **sdk:** record tool descriptions and schemas as captured input ([#235](https://github.com/telemetry-dev/telemetry/issues/235)) ([091692b](https://github.com/telemetry-dev/telemetry/commit/091692b3902adceaa88bd1291c6ad2be1cf5dcc2))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.9
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.9

## [0.3.1](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.3.0...bedrock-v0.3.1) (2026-11-21)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.8
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.8

## [0.3.0](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.7...bedrock-v0.3.0) (2026-11-15)


### ⚠ BREAKING CHANGES

* **sdk-bedrock:** captureAgentTrace (TypeScript) and capture_agent_trace (Python) now default to true, so a call with enableTrace sends td.metadata.agent_trace. Pass captureAgentTrace: false or capture_agent_trace=False to keep only trace usage and counts.

### Features

* **sdk-bedrock:** capture agent instructions, tool results, and streamed tool calls ([#223](https://github.com/telemetry-dev/telemetry/issues/223)) ([7dd1252](https://github.com/telemetry-dev/telemetry/commit/7dd1252f142c282f0117979e8c65c1083ab4ecbc))


### Bug Fixes

* **sdk:** record the input bedrock agents and realtime responses really get ([#227](https://github.com/telemetry-dev/telemetry/issues/227)) ([81d1c63](https://github.com/telemetry-dev/telemetry/commit/81d1c63f28a8a228f81748b6422133852815efe6))

## [0.2.7](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.6...bedrock-v0.2.7) (2026-11-10)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.7
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.7

## [0.2.6](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.5...bedrock-v0.2.6) (2026-11-07)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.6
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.6

## [0.2.5](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.4...bedrock-v0.2.5) (2026-11-05)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.5
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.5

## [0.2.4](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.3...bedrock-v0.2.4) (2026-11-03)


### Bug Fixes

* **sdk-bedrock:** report a failure in stream chunk timing and the first-chunk update ([#190](https://github.com/telemetry-dev/telemetry/issues/190)) ([214999f](https://github.com/telemetry-dev/telemetry/commit/214999fe5bb8dfcb8cfee37a3503255fb45e3794))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.4
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.4

## [0.2.3](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.2...bedrock-v0.2.3) (2026-11-03)


### Bug Fixes

* **sdk:** keep up to 16 MiB of each stream within a shared stream bound ([#172](https://github.com/telemetry-dev/telemetry/issues/172)) ([7f4f695](https://github.com/telemetry-dev/telemetry/commit/7f4f695edaee07503ca043ac49a6bbbc58784bfc))
* **sdk:** report and flag typescript output lost to a mapping failure ([#188](https://github.com/telemetry-dev/telemetry/issues/188)) ([7f44f08](https://github.com/telemetry-dev/telemetry/commit/7f44f08781819bc093f07c618753e469cca307b8))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.3
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.3

## [0.2.2](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.1...bedrock-v0.2.2) (2026-10-30)


### Features

* **sdk:** record the prompt of compiled messages outside withPrompt ([6435fb6](https://github.com/telemetry-dev/telemetry/commit/6435fb6d2d7488c968a6ce9f9c6437f2cf426456))
* **sdk:** record the prompt on model calls outside withPrompt ([339eb0c](https://github.com/telemetry-dev/telemetry/commit/339eb0c01c5754191eb7d1b5ec37db21ebd28855)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)


### Bug Fixes

* **sdk:** find the prompt by message identity, not by text ([ae47605](https://github.com/telemetry-dev/telemetry/commit/ae47605555ef9f5dfed1d6f762ac56823e692edb))
* **sdk:** give the base url to getPrompt in the prompt tests ([abb8d10](https://github.com/telemetry-dev/telemetry/commit/abb8d10f680d1fa7ace6913a1d53b43a3e0db703)), closes [#97](https://github.com/telemetry-dev/telemetry/issues/97)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.2
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.2

## [0.2.1](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.2.0...bedrock-v0.2.1) (2026-10-30)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.1
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.1

## [0.2.0](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.14...bedrock-v0.2.0) (2026-10-29)


### ⚠ BREAKING CHANGES

* **sdk:** the default base URL for telemetry export and getPrompt/get_prompt is now https://api.telemetry.dev. https://ingest.telemetry.dev reaches the same service and stays supported; networks that allow only it should set TELEMETRY_DEV_BASE_URL to it.

### Features

* **sdk:** send to api.telemetry.dev by default ([#109](https://github.com/telemetry-dev/telemetry/issues/109)) ([ad8ccf3](https://github.com/telemetry-dev/telemetry/commit/ad8ccf3c41355683deb3b38dab4b604ecaa25a7a))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.2.0
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.2.0

## [0.1.14](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.13...bedrock-v0.1.14) (2026-10-29)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.1.12
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.1.12

## [0.1.13](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.12...bedrock-v0.1.13) (2026-10-29)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.1.11
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.1.11

## [0.1.12](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.11...bedrock-v0.1.12) (2026-10-27)


### Bug Fixes

* **bedrock:** count compaction usage on invoke model spans ([#77](https://github.com/telemetry-dev/telemetry/issues/77)) ([895456c](https://github.com/telemetry-dev/telemetry/commit/895456cab14e8f9fa1cf7fe26c36403cfbd91ae5))
* **sdk:** align captured JSON and provider usage ([#79](https://github.com/telemetry-dev/telemetry/issues/79)) ([1ec98d5](https://github.com/telemetry-dev/telemetry/commit/1ec98d5014ac810116402736cc7db420745eb9ef))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.1.10
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.1.10

## [0.1.11](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.10...bedrock-v0.1.11) (2026-10-19)


### Bug Fixes

* **sdk-bedrock:** keep agent trace content out of spans when it is not captured ([#68](https://github.com/telemetry-dev/telemetry/issues/68)) ([0bc2adf](https://github.com/telemetry-dev/telemetry/commit/0bc2adf2ef43a0b195982e41a3ca7927880ed208))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.1.9
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.1.9

## [0.1.10](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.9...bedrock-v0.1.10) (2026-10-14)


### Bug Fixes

* **sdk:** bound per-index stream state and bedrock returnControl ([#55](https://github.com/telemetry-dev/telemetry/issues/55)) ([d4dd31d](https://github.com/telemetry-dev/telemetry/commit/d4dd31de6742173a2ac179e2bf8d18ce62d27ed8))
* **sdk:** keep non-streamed captures cut to the retention bound from masks ([#53](https://github.com/telemetry-dev/telemetry/issues/53)) ([60fdeb3](https://github.com/telemetry-dev/telemetry/commit/60fdeb33c564f9f80435714e8dc9382a6dc20083))
* **sdk:** keep stream retention independent of max_attribute_length ([#49](https://github.com/telemetry-dev/telemetry/issues/49)) ([e4f9dec](https://github.com/telemetry-dev/telemetry/commit/e4f9dec739832d35697f64ec705f5b51d02e0904))


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.1.8
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.1.8

## [0.1.9](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.8...bedrock-v0.1.9) (2026-10-01)


### Dependencies

* The following workspace dependencies were updated
  * devDependencies
    * @telemetry-dev/sdk bumped to 0.1.7
  * peerDependencies
    * @telemetry-dev/sdk bumped to 0.1.7

## [0.1.8](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.7...bedrock-v0.1.8) (2026-09-30)


### Bug Fixes

* **sdk:** include cache tokens in input totals ([#26](https://github.com/telemetry-dev/telemetry/issues/26)) ([fa2e833](https://github.com/telemetry-dev/telemetry/commit/fa2e83309e5e67d36abfeaa047c8a5e62da3befe))

## [0.1.7](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.6...bedrock-v0.1.7) (2026-09-27)

### Features

- **sdk:** trace media, realtime, rerank, and modality token usage ([#17](https://github.com/telemetry-dev/telemetry/issues/17)) ([c489503](https://github.com/telemetry-dev/telemetry/commit/c4895031a27a30004e21dc58f678d0f1ce19c072))

### Dependencies

- The following workspace dependencies were updated
  - devDependencies
    - @telemetry-dev/sdk bumped to 0.1.6
  - peerDependencies
    - @telemetry-dev/sdk bumped to 0.1.6

## [0.1.6](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.5...bedrock-v0.1.6) (2026-09-20)

### Features

- **ai:** support current provider SDKs ([#10](https://github.com/telemetry-dev/telemetry/issues/10)) ([ed9e664](https://github.com/telemetry-dev/telemetry/commit/ed9e664aaf78d0725f3e86b11a1d818a0785bacb))

## [0.1.5](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.4...bedrock-v0.1.5) (2026-09-12)

### Bug Fixes

- correct package repository metadata ([#7](https://github.com/telemetry-dev/telemetry/issues/7)) ([23f74ea](https://github.com/telemetry-dev/telemetry/commit/23f74ea1480d02f4d3e34380dfb61ce149f12c86))

### Dependencies

- The following workspace dependencies were updated
  - devDependencies
    - @telemetry-dev/sdk bumped to 0.1.5
  - peerDependencies
    - @telemetry-dev/sdk bumped to 0.1.5

## [0.1.4](https://github.com/telemetry-dev/telemetry/compare/bedrock-v0.1.3...bedrock-v0.1.4) (2026-09-12)

### Features

- **sdk:** add streaming latency metrics ([#5](https://github.com/telemetry-dev/telemetry/issues/5)) ([f1a7261](https://github.com/telemetry-dev/telemetry/commit/f1a72617ed1f802d68ee71baf767cec934827f98))

### Dependencies

- The following workspace dependencies were updated
  - devDependencies
    - @telemetry-dev/sdk bumped to 0.1.4
  - peerDependencies
    - @telemetry-dev/sdk bumped to 0.1.4

## [0.1.3](https://github.com/telemetry-dev/sdks/compare/bedrock-v0.1.2...bedrock-v0.1.3) (2026-09-07)

### Dependencies

- The following workspace dependencies were updated
  - devDependencies
    - @telemetry-dev/sdk bumped to 0.1.3
  - peerDependencies
    - @telemetry-dev/sdk bumped to 0.1.3

## [0.1.2](https://github.com/telemetry-dev/sdks/compare/bedrock-v0.1.1...bedrock-v0.1.2) (2026-09-05)

### Dependencies

- The following workspace dependencies were updated
  - devDependencies
    - @telemetry-dev/sdk bumped to 0.1.2
  - peerDependencies
    - @telemetry-dev/sdk bumped to 0.1.2

## [0.1.1](https://github.com/telemetry-dev/sdks/compare/bedrock-v0.1.0...bedrock-v0.1.1) (2026-09-02)

### Dependencies

- The following workspace dependencies were updated
  - devDependencies
    - @telemetry-dev/sdk bumped to 0.1.1
  - peerDependencies
    - @telemetry-dev/sdk bumped to 0.1.1
