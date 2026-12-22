# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.23.0] - 2026-12-22

### Added

- All 84 built-in tasks now support request replay with `--resume`. The
  remaining 25 include Multi-IF, SysBench, SciCode and Spider. Correcting
  a grading reference reuses the response when the model request is unchanged.
  If a reference feeds later turns, replay keeps the matching prefix. (#348)
- Tasks can retain original responses alongside derived results or restore
  them from a lossless representation. AGIEval can reuse the candidate reply
  when only the extractor changes. (#348)

### Fixed

- Replay checks the extractor's full model name, protocol and weights in
  both planning and execution. Changes to demonstrations and database
  examples trigger a new request when they alter the prompt. (#348)
- Audited chat tasks can recover a matching request from a bare message
  list in a 0.21.1 record. Missing evidence still requires fresh inference
  after an input change. Result schema 2 remains compatible. (#348)

### Docs

- Correct the ARC call counts, HLE model requirements and MMLU aggregation
  notes. Clarify the model settings for HumanEval and MBPP base tasks. (#349)

## [0.22.0] - 2026-12-22

### Added

- Resume can reuse matching model requests after a reference or prompt edit
  on supported tasks. It refreshes the affected records and can reuse a
  matching judge response or a matching prefix of a multi-turn exchange.
  A change confined to aggregation can now recompute just the report. (#345)
- Another 30 built-in tasks support request replay, including ARC, GPQA,
  RULER and WikiSQL. (#346)

### Fixed

- Resume checks task-level request overrides and revalidates changes to the
  code in `infer`. Incompatible inference settings require a fresh run.
  If a response cannot be verified, resume requests a new one. (#345)
- RULER sends the prompt messages to chat models. GPQA rechecks the
  shuffled choices when the seed changes. (#346)

### Compatibility

- Result schema 2 is unchanged. Supported tasks can replay verifiable
  chat responses from 0.21.1. Other older results may require inference
  once to record the request and response. (#345)

## [0.21.1] - 2026-12-14

### Fixed

- Auto admission for parallel samples on local SGLang can now account for
  prefix pages shared within one request. It requires explicit evidence
  of a single data-parallel rank, enabled radix caching and a page size.
  Each continuation retains its full output reservation. Missing evidence
  keeps the previous estimate. Request limits and scoring are unchanged. (#343)
- Auto avoids repeated budget cuts while earlier requests drain after a
  reduction. A growing KV pool with a queue leaves a margin during prefill.
  A queue at 95% KV usage still halves the budget immediately. (#343)

## [0.21.0] - 2026-12-14

### Added

- The v2 plan reader reports active scoring targets and required launch
  parameters for local launches, managed Services and fixed endpoints.
  A shared Service keeps one target for generation and scoring. Fully
  reused inference does not require a scoring engine (#341).
- Candidate GPU images can check prompt coverage with a warm cache and
  top-logprob breadth using paired engine launches (#340).

### Changed

- Managed scoring requires explicit launch evidence for every replica.
  SGLang requires its native frontend and disabled radix caching for input
  scoring. vLLM requires disabled prefix caching for input scoring and a
  sufficient logprob limit when requested. Conflicting or missing flags
  stop placement. The CPU plan stays at v2 and the result schema at 2
  (#341).

## [0.20.0] - 2026-12-14

### Changed

- Both forms of Auto on SGLang now distinguish high KV usage from queued work.
  A single high reading with no queue leaves the budget unchanged.
  Sustained high usage alone reserves a 10% margin. Recovery takes two
  healthy readings per step. Both use the rendered prompt and final output
  limit for each sequence, or reserve the whole context when unavailable.
  Use `{auto: 64}` to add a request ceiling. Fixed limits are unchanged
  (#337, #338).
- Auto reuses counts from output sizing. When a request has only a raw
  generation limit, Auto may call the local engine's `/tokenize` endpoint
  before admission. A missing count can reduce throughput for long contexts.
  These estimates do not change generation parameters (#338).
- CPU plan v2 binds remaining work and local launches to the plan digest.
  Schedulers can read placement and validate a managed scoring engine with
  `sieval.cli.cpu_plan.scheduling_facts`. Readers of plan v1 must upgrade
  before selecting this image. The result schema remains 2 (#336).

### Docs

- The release checklist now covers publishing GitHub Releases and verifying
  the Latest tag (#335).

## [0.19.1] - 2026-12-13

### Fixed

- Local SGLang and vLLM launches now apply the declared native window when
  the engine recipe omits it. Previously a different checkpoint default could
  cause a verified CPU plan to fail at startup before the first request (#333).

## [0.19.0] - 2026-12-13

### Added

- Request diagnostics separate HTTP phases and event-loop delay (#322).
  Capped auto admission samples engine load independently (#324, #329).
- Responses requests can require evidence of the selected reasoning effort
  in the terminal reply (#325).

- `sieval run --plan-digest` checks the selected dry run before launch
  and verifies group membership and live model bindings before evaluation (#330).

- Capped auto admission uses the rendered prompt count and effective output
  limit. It reserves a full window for unknown lengths and treats incomplete
  rank readings as missing.

- Input scoring gets an isolated cache-off launch when needed. vLLM plans
  respect declared logprob breadth. Runtime readiness checks can send small
  scoring probes before evaluation when instance facts are missing (#328).

- Successful `sieval run --dry-run` reports a versioned CPU plan for external
  schedulers. It includes the runner's actual stage identities, remaining work,
  root bindings, context decisions and outstanding runtime checks (#327).

- Tasks can declare a candidate `token_budget` with `max_new_tokens`,
  `max_total_tokens` or both. The total counts the rendered prompt once per
  candidate and requires a reliable engine count. Use `reasoning.effort` or
  `reasoning.budget_tokens` independently. Explicit request limits remain
  exact. Existing `OutputBudget` declarations retain their inference identity (#326).

### Fixed

- Buffered streams yield to other requests. Pending inference awaiting
  feedback is bounded, limiting client-side stalls (#323).

- Explicit `json_object` requests on endpoints without a model profile now
  validate every returned choice as a strict JSON object. Unverified
  `json_schema` requests are refused before sending. This does not enable
  JSON mode by default (#321).
- **Provider responses accept additive metadata (#319, #320).** OpenAI Responses, Anthropic Messages, Google GenAI and Google Interactions validate the fields they consume without rejecting unrelated response fields. Native continuation payloads retain provider metadata. Anthropic and Interactions streams ignore unknown event types while still requiring valid terminal events and rejecting malformed known events. Unknown content types and invalid known field values remain errors.
- **Responses assistant phases select the final answer (#319, #320).** `commentary` stays in native conversation history but is excluded from answer text, citations and logprobs; `final_answer`, an absent phase and `null` retain ordinary answer semantics. Both phases are replayed on continuation, including responses without reasoning. Invalid phases and phases on non-assistant history are rejected.

- Unscaled SGLang recipe defaults respect the native window before tasks
  are grouped. Explicit overrides and scaled recipes remain distinct (#331).

### Changed

- **`RESULT_SCHEMA_VERSION` is now 2.** Phase-aware answer extraction can change grading results, and core dialect code is outside stage identity walks. Resuming a schema-1 result directory is refused rather than silently keeping results produced under the old semantics. Start a fresh directory or use the SiEval build that wrote it. `IDENTITY_SCHEMA` stays 5.

## [0.18.0] - 2026-12-11

A minor bump with no change to stored results: `RESULT_SCHEMA_VERSION` stays 1
and `identity` stays schema 5. A task can now size its output budget against
the window the model is served at, and a refusal of a prompt that fit fails as
`budget_overflow` instead of scoring blank (#308). Three changes can refuse a
resume, each naming the stage: a task that newly declares a budget
(`inference`), an endpoint whose dialect now resolves from its `engine`
(`inference`), and a checkpoint that now matches a different recipe (launch).
`match_recipe` takes the checkpoint's kind.

### Added

- **`report.json` says why samples failed (#305).** The `sieval` block gains `failed_by`: the `failed` samples counted by stage, then recorded `error_reason` (`{"feedback": {"exception::UngradedSample": 3}}`). Counts sum to `failed`; `iteration_limit` / `retry_limit` are under `runner`, and `retry_limit` does not record what the retries failed with (the rollback clears it). Additive: `RESULT_SCHEMA_VERSION` stays 1, no resume reads it, older reports lack the key. See `docs/guide/metrics.md`.
- **A task's output budget is sized against the served window (#308).** A task that keeps its `max_tokens` in its own `args` declares it with `output_budget_for(context) -> OutputBudget(max_tokens, reserve)`. Each request of the model under test then asks for `min(max_tokens, window - prompt_tokens - reserve)`, with the window the model is served at and the prompt counted by the engine's `/tokenize` (SGLang 0.5.17+, vLLM; an endpoint states `engine`). A request the window cut is counted in `report.json` `sieval.budget_clamped` and flagged by the new `budget_truncated` anomaly rule where it stopped at the cut budget; each sized model call records `budget`. A prompt that leaves no room is `context_overflow` by arithmetic, never sent; a refusal of a prompt that fit fails the sample as `budget_overflow` (retried on resume) instead of being scored blank. The fit check refuses an `OutputBudget.window` larger than the served one, never lowers a task's `min_context`, and accepts a ceiling at or above the window on a counting engine; the dry-run reports each budget and the largest a request can get. The budget joins the inference identity and `request_key`, so declaring one refuses a resume at `inference`. A task that declares none is unchanged (`RESULT_SCHEMA_VERSION` stays 1, `identity` stays schema 5), but the anomaly `rules_hash` changes with the new rule.
- **`EvalSubject` for tasks that evaluate a system outside `Model` (#299).** A plugin declares `requires_model = False`, provides its subject's identity and serving facts, and records external calls with `subject_call()` and `RecordingAsyncClient`. No placeholder model is needed. A helper `Model` bound beside the subject is part of the inference identity. Existing `Model` task identities are unchanged. See `docs/guide/eval-subjects.md`.
- **`api_base_env` for inline judge endpoints (#298).** An inline `grader` / `extractor` may name the variable holding its URL, top level or in `args`. Conflicts and an unset or empty variable are refused at plan time. The resolved URL is the binding identity, so a literal `api_base` with the same URL resumes the same outputs; call records add `api_base_env`.

### Changed

- **A filtered reply is its own request outcome (#305).** In `requests.jsonl` and every request summary, a 2xx response whose every choice the provider's filter withheld (`content_filter`, Anthropic's `refusal`, a Gemini policy stop such as `SAFETY`, or a blocked prompt) counts under `content_filtered` instead of `2xx`. Status and usage stay recorded. To count every 2xx, add the two. `subject_call()` attempts are not classified. `RESULT_SCHEMA_VERSION` stays 1: no resume reads these counts.
- **`match_recipe` takes the checkpoint's kind.** `is_moe` is required and `active_billions` optional; callers go through `match_identity(identity)` (`sieval.infer.topology.resolver`).

### Fixed

- **Typer is capped below 0.26 (#303).** Typer 0.26 vendors Click, and the CLI still relies on external Click types: a bare `--resume` was refused and a failed `eval --dry-run -o json` wrote two JSON documents. Installs outside the PDM lock now resolve a compatible Typer.
- **A failure's traceback reaches the log again (#304).** The log sink dropped every exception logged with a traceback, so a failed sample's line said only `Stage feedback failed for 8`. The traceback now follows the line, and the line names the reason and the first line of the message the shard records (`Stage feedback failed for 8: exception::UngradedSample: …`). The traceback renders no frame locals, so a log that travels does not carry sample data. The same fix restores the tracebacks of `Task '…' failed` and the loader's hydration errors.
- **`request_key` sees what a task applies from its own `args` (#309).** A task that sets a request argument per call from its own arguments—a `max_tokens` it sizes per prompt—reports it through `Task.applied_request_args()`; the default reports a `self._max_tokens` the task holds. It reaches `identity.inference.request_key` only, so tasks with different budgets no longer share a key, while the `inference` digest is unchanged and no resume is refused. Report only an argument `preprocess` also reads: nothing else compares one, so a resumed directory would keep its samples and record the new key.
- **An endpoint's `engine` selects its default dialect (#306).** A `type: gen` root the run does not launch (no `infer` plan) may state `engine: sglang` and omit `dialect`: it resolves to `sglang_native` when a task scores input, else `openai_completions`. It used to be refused unless a task scored input; a root the run launches is still refused. A config that could run before resolves as it did, and a directory whose recorded dialect now differs is refused on resume at `inference`, since the dialect is part of the model identity. `--dry-run -o json` names each binding's dialect under `capability_reconcile`.
- **Recipe auto-selection keeps MoE and dense checkpoints apart (#307).** A checkpoint is MoE when its `config.json` names routed experts (`num_experts`, `num_local_experts` or `n_routed_experts`), top-level or under `text_config`; a multimodal MoE used to read as dense with no size. A MoE matches only `moe: true` recipes, and the Qwen3 MoE recipes match on active parameters (`active_range`), so a 160-expert Qwen3-MoE (37B total, 3B active) gets `qwen3-30b-a3b` instead of the dense `qwen3-32b`. A checkpoint heavier than the one a recipe's memory settings were measured on (`measured_weight_gb`) logs a warning. A resumed run whose checkpoint now matches a different recipe is refused at launch.

## [0.17.0] - 2026-11-14

A minor bump with a breaking change for readers of request summaries: an
error status is recorded as its exact code and the provider's error code is
kept beside it (#293, #294). `4xx` and `5xx` no longer appear in new
directories; readers group the codes themselves. Older directories keep
their keys and resume as before: `RESULT_SCHEMA_VERSION` stays 1 and
`identity` stays schema 5.

### Changed

- **Request outcomes name the exact HTTP status (#293).** In `requests.jsonl` and the request summaries (`profile.json`, `report.json` `sieval.requests`, `meta.json` `runs[].requests`), an error status is its own key (`"401"`, `"402"`, `"503"`, …); `4xx` and `5xx` are gone. Readers matching them must group the codes themselves (`400 <= int(k) < 500`); the non-`2xx` total is unchanged. Older directories keep their keys and resume as before (`RESULT_SCHEMA_VERSION` stays 1: no resume reads these counts).

### Added

- **The provider's error code, per attempt and summed (#293).** Each `requests.jsonl` line gains `error_code` (`insufficient_quota`, `authentication_error`, `PERMISSION_DENIED`, vLLM's `BadRequestError`), and the request summaries gain `error_codes` beside `outcomes`. Free text, HTTP-status numbers and non-JSON bodies record `null`; the message is never kept. The recording client reads the error body once and the SDK and dialects reuse it.

## [0.16.0] - 2026-11-10

A minor bump with a breaking change: one rule now decides whether a context
window serves a task, whether SiEval picked the window or an endpoint states
it (#289, #290). An endpoint or model Service whose `context_limit` leaves a
task any room for its prompt runs the task, as a launched engine already did,
and a served window is always a declared one (`native` or `context.max`),
never sized to the tasks of one run. On disk nothing changes: `meta.json`
`identity` stays schema 5 and `RESULT_SCHEMA_VERSION` stays 1. A directory
recorded at a need-sized window is refused resume on `inference`.

### Changed

- **One rule decides whether a context window serves a task, whoever picked it (#289).** `min_context` and a declared need count the prompt (window ≥ need); `max_tokens` counts the output only (window > `max_tokens`). An endpoint with `context_limit: 40960` now runs `max_tokens: 38000`, as a launched engine already did, instead of refusing it as needing 42096. Under 4096 tokens of prompt room is a warning (`task 't' leaves 2960 tokens for the prompt at window 40960; ...`), on `--dry-run` and at run time.
- **A served window is a declared one, never sized to a need.** A scaled group serves and is keyed by `context.max` (`<model>@<max>`) for every task subset. A need between the recipe window and `native`, including a `max_tokens` left under 4096 tokens of prompt room by the recipe window, raises the default group to `native`. A pinned window is never raised. A scaled engine keeps the recipe's tp; `--dry-run` warns on low KV room at `context.max`.
- **Resume:** a directory recorded at a need-sized window (a scaled group, or a default group raised to a `min_context` below `native`) is refused on `inference`: start fresh, or pin the recorded window with `infer.overrides`. `IDENTITY_SCHEMA` and `RESULT_SCHEMA_VERSION` are unchanged; the window is already in `identity.inference`.
- `sieval.cli.serving`: new `fits(need, window)` and `prompt_room_warnings(...)`; `check_context_fits` returns the warnings; a `max_tokens` need is the raw `max_tokens`.

## [0.15.7] - 2026-11-08

A patch release: KV admission now needs `concurrency_limit: auto` (#286).
0.15.6 admitted every root on an SGLang engine `sieval run` launched by KV
cache when it set no `concurrency_limit`, and on mixed workloads that gate
held the engine well below what it could serve: on a mixed arck-general-1k
slice on 4×H100, 0.15.6's default reached about 2470 useful tokens/s, a fixed
cap of 64 about 3600 and a cap of 256 about 4370. For mixed workloads on a
self-hosted SGLang engine, set a high fixed `concurrency_limit`. `auto` stays
opt-in while it is reworked (#287). No on-disk format changes: `meta.json`
`identity` stays schema 5, `RESULT_SCHEMA_VERSION` stays 1, and 0.15.6 result
directories resume.

### Changed

- **KV admission now needs `concurrency_limit: auto`.** Since 0.15.5 (#277) a root with no `concurrency_limit` on an SGLang engine `sieval run` launched was admitted by KV cache; it is now bounded only by its task and stage limits, as before 0.15.5 (no `KV:` line, no `kv_tokens`). Set `concurrency_limit: auto` to keep KV admission. Throughput only: identity schema and `RESULT_SCHEMA_VERSION` are unchanged, and 0.15.6 result directories resume.

## [0.15.6] - 2026-11-08

A patch release: `concurrency_limit: auto` (#278) works again. 0.15.5's
`--dry-run` refused it on every SGLang engine `sieval run` launches, so a
config check that runs the dry-run could not use it, and a run refused it on a
model started at a barrier. Such a root now reads the engine's KV pool at its
first request (#284). A model started at a barrier also gets the KV admission
one started up front has. Nothing is breaking. No on-disk format changes:
`meta.json` `identity` stays schema 5, `RESULT_SCHEMA_VERSION` stays 1, and
0.15.5 result directories resume.

Upgrading from 0.15.4 straight to 0.15.6 also brings every 0.15.5 change
below (#276–#282), including its one resume refusal: a directory resumed under
a different `reasoning_parser` or `tool_call_parser` is refused.

### Fixed

- **`concurrency_limit: auto` is accepted before its engine is up.** 0.15.5 refused it in `--dry-run` on every SGLang engine `sieval run` launches, and at run time on a model started at a barrier. Such a root now reads the engine's KV pool at its first request; if the engine reports none, `auto` fails those requests naming the root (read once, not per request).
- **A model started at a barrier with no `concurrency_limit` gets KV admission**, as one started up front has since 0.15.5. It ran without it before.

## [0.15.5] - 2026-11-07

A patch release: a request's `timeout` bounds the client again, so a
configured `timeout: 5400` no longer ends at the 600 s `read` default
(#276). An SGLang engine `sieval run` launches admits requests by the KV cache
they may hold, and `concurrency_limit: auto` also holds requests back while
the engine reports itself congested (#277, #278). `context.extrapolate`
serves a window past native unscaled, and each task records the window it was
served at (#279). `identity.inference.request_key` records what a task asks,
the same on every model (#280). A lifecycle that leaves a model down when it
is called, `from: feedback` included, is refused before launch (#281).
`identity.inference.parsers` records the engine's reasoning and tool-call
parsers beside `numerics`, and a resume under different ones is refused (#282).

One change can refuse a resume that 0.15.4 allowed: a directory written before
this release has its parsers read from its recorded plan, so resuming it under
a different `reasoning_parser` or `tool_call_parser` is refused; one served by
an endpoint records none and resumes. No on-disk format changes otherwise:
`meta.json` `identity` stays schema 5, `RESULT_SCHEMA_VERSION` stays 1, and
0.15.4 result directories resume under the same serving. A launched SGLang
engine without a `concurrency_limit` now admits by KV room, which changes its
throughput, not its answers.

### Added

- **How the engine parses its output is compared on resume.** A reasoning or tool-call parser changes the text a task grades: a Qwen3-MoE served without `reasoning_parser: qwen3` left `</think>` in every answer. `identity.inference.parsers` records both beside `numerics`, from the plan or an endpoint's `serving.parsers`, and a resume under a different one is refused. A directory written before this release has them read from its recorded plan, so it is refused too; one served by an endpoint stays unknown and resumes. Names are compared as written: a vLLM ↔ SGLang move of one model (`hermes` vs `qwen`) is refused.
- **An SGLang engine `sieval run` launches admits requests by the KV cache they may hold.** Each request reserves `n × min(context, max_tokens + 4096)` tokens of the pool the engine reports once ready (`max_total_num_tokens` per data-parallel rank) and waits, before it is sent, until that fits, first come first served. Per-task `concurrency_limits` had no engine-wide bound: on the 9-task board in the `timeout` fix below, 124–148 requests and 640 sequences went to a cache that holds 72 full-context ones. A root `concurrency_limit` keeps its fixed cap instead; vLLM and external endpoints are unchanged. Throughput only; no stage identity changes.

- **`concurrency_limit: auto` for a launched SGLang engine.** On top of KV admission, waiting requests are held back while the engine's `/v1/loads` (read once a second while requests wait) reports waiting requests or a KV pool 95% full. `auto` anywhere else is refused before a request is sent.
- **`context.extrapolate` serves past native unscaled.** With `context: {native, max, extrapolate: true}`, a task needing more than `native` and at most `max` runs in its own `<model>@<window>` group with no scaling parameters (SGLang, `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`) instead of being refused. vLLM, and `extrapolate` with `scaling`, are refused.
- **Each task records the window it was served at.** `meta.json` `runs[].serving.context` (and `--dry-run` `serving.<key>.contexts`) holds `window`, `method` (`native`, `scaling` or `extrapolate`) and the model's `native` / `max`. A window above native counts as non-native however it was reached, `infer.overrides` included. It is not compared; 0.15.4 directories resume.
- **`identity.inference.request_key`: what a task asks, the same on every model.** Digests the request arguments, the plan's request defaults and dialect, and the task's `n`, `stop` and `logprobs`; leaves out the model's `extra`, the window, numerics and transport keys (`timeout`, `stream`). For readers comparing across models; no resume compares it, so 0.15.4 directories resume and gain it. `TaskRunner.request_identity()` computes it without an engine.

### Fixed

- **A lifecycle that leaves a model down when it is called is refused before launch.** A barrier opens once every sample has finished its stage, so a judge `from: feedback` started only after every sample had graded: each grading call failed with a connection error, one per sample, and the engine then started for nothing. `from: feedback` (like `from: report`) is now refused, and so is any lifecycle that leaves the model under test down in `inference` or a `grader` down in `feedback`, naming the task, role and lifecycle; a task without `model:` in a one-model config is checked against that model. `--dry-run` reports it under `lifecycle`.
- **A request's `timeout` bounds the client.** `timeout` in a model's `args` or a task's `infer_args` now overrides the client's `read`, `write` and `pool` phases (`connect` stays), every retry included, and is no longer sent. The OpenAI SDK dialects used to send it in the body, so the 600 s `read` default still ended longer requests (51 queued samples lost on one SGLang engine at `timeout: 5400`); `sglang_native`, `vllm_native` and `anthropic_messages` refused it as an unknown option and now accept it. A non-positive or non-numeric `timeout` fails before any engine starts. The inference identity is unchanged and the request digest ignores the copy older runs sent, so an OpenAI SDK directory from 0.15.4 resumes under the same `timeout`.

## [0.15.4] - 2026-11-06

A patch release: a PPL task and a CLP task can share one model again, since
the plan's `top_logprobs` minimum is a serving floor, not a per-request one
(#273). The light dry-run skips work its plan does not use: `map` and
`filter` run in process, a complete Arrow cache is read rather than streamed
again, and no download-count request goes to the Hub; a 22-dataset board
plans in 61 s cold and 22 s warm instead of 8.5 min (#274). Nothing is
breaking. No on-disk format changes: `meta.json` `identity` stays schema 5,
`RESULT_SCHEMA_VERSION` stays 1, and 0.15.3 result directories resume.

### Fixed

- **A PPL task and a CLP task can share one model.** Since 0.15.0 (`sglang_native`), a binding with a CLP task (top-100) refused every smaller request with `top_logprobs=1 weakens required minimum 100`, so a PPL task on the same SGLang engine failed every sample. The plan's `top_logprobs` minimum is now a serving floor only: requests below it pass, and an `infer_args` breadth below another task's floor joins it by max instead of failing setup with `request_capability_minimum_weakened`. A declared `capabilities.top_logprobs.minimum` below a task's need is still refused.
- **The light dry-run skips work its plan does not use.** On a 22-dataset board it took as long as `--mode full` (8.5 min on a fresh cache); it now takes 61 s cold and 22 s warm. Inside the light read:
    - `map` and `filter` on rows held in memory run in process whatever their `num_proc`. `num_proc=os.cpu_count()` forked one worker per CPU on the node, not per CPU in the job's quota, and pickled the table to each: 250 rows took 18-49 s. `num_proc` is not in the fingerprint, so rows and fingerprints are unchanged.
    - A source whose Arrow cache is complete is read from it (`cache_reasons`: `already cached`) instead of streamed again. Its `arrow_cache_write` is `unverified`: nothing was written.
    - No download-count HEAD request goes to the Hub. Each module factory sent one (3 s timeout), local directories included.
    - The memoized module is no longer deep-copied whole per load; each config's info is copied as it is read.
- The 12 competition-math loaders (`aime_2024`, `math_500`, `hmmt_feb_2025` and the rest) no longer pass `num_proc=os.cpu_count()` to `map`: each maps a few hundred rows once, and the pool cost more than the map.

## [0.15.3] - 2026-11-06

A patch release: the light dry-run from 0.15.2 works on `datasets` 5, where a
split it read through the cache failed with `unexpected keyword argument
'run_post_process'`. Nothing is breaking. No on-disk format changes:
`meta.json` `identity` stays schema 5, `RESULT_SCHEMA_VERSION` stays 1, and
0.15.2 result directories resume (#271).

### Fixed

- **The light dry-run works on `datasets` 5.** 5.0 dropped `run_post_process` and `verification_mode` from `DatasetBuilder.as_dataset`, so a split the dry-run read through the cache failed with `unexpected keyword argument 'run_post_process'`. The cached path now passes on only the caller's arguments, and `verification_mode="no_checks"` is honoured on 5 as on 4.

## [0.15.2] - 2026-11-06

A patch release: `sieval run --dry-run` is light by default, with
`--mode light|full`, and its report gains `mode`, `datasets` and `services`.
A busy engine stays alive while it answers its liveness probe (`/ping` for
SGLang) or logs progress. The `--full-datasets` flag from #267 was never
released; `--mode` replaces it. Nothing is breaking. No on-disk format
changes: `meta.json` `identity` stays schema 5, `RESULT_SCHEMA_VERSION` stays
1, and 0.15.1 result directories resume (#267, #268, #269).

### Changed

- **`sieval run --dry-run` is light by default; `--mode light|full` chooses.** Planning used to load every dataset through the Arrow cache under `HF_DATASETS_CACHE` and start each vendored service (code-eval), which a job with a fresh cache paid for in full.
    - `light` reads datasets in memory, writing no cache, and checks each vendored service without starting it (sources, interpreter, command, a free port). A task `setup()` that cannot connect to the unstarted service is listed under `setup_unreached`; any other `setup()` failure fails the plan. Splits the in-memory read cannot handle (a loading script, a sliced split, over 2 GiB, not local, not streamable, empty) still use the cache.
    - `full` does both as the run does. An unknown mode, or `--mode` without `--dry-run`, exits 2.
    - The report keeps every field and gains `mode`, `datasets` and `services`, each item saying what it `verified` and left `unverified`.
    - On local fixtures: 5 datasets plan in 2.8–3.3 s instead of 6.7–6.9 s and write 0 MB instead of 142 MB; a code-eval task plans in 1.1 s instead of 2.4–2.5 s.
    - The run itself and `sieval eval --dry-run` are unchanged.

### Fixed

- **A busy SGLang engine is no longer declared lost.** `sieval run` probed a launched engine's `/health` every 10 s and declared it lost after 180 s of failures. SGLang's `/health` runs a one-token generation on the event loop that also renders and tokenizes requests, and under load it misses its 2 s timeout for minutes (sgl-project/sglang#30770, #35884, #22511): an SGLang 0.5.13 engine at tp 4 / dp 2 was stopped while decoding about 2400 tok/s per DP rank, and 581 samples failed. An engine is now lost only when, for 180 s in a row, it both fails a liveness probe and logs no progress. SGLang is probed at `/ping` (falling back to `/health`), and a `Prefill batch` or `Decode batch` line in its log counts as progress. vLLM keeps `/health`, which is not starved, and a nonzero `Avg prompt/generation throughput` line counts as progress. A process exit is still caught within a second; readiness at startup still uses `/health`. SGLang 0.5.13's `/ping` always answers 200, so a scheduler that hangs behind a live HTTP server is now caught when SGLang's `--watchdog-timeout` (300 s by default) crashes it; a run that sets that timeout to 0 or above 180 s loses the 180 s bound. The `unhealthy_for` summary now reads "failed its health check and logged no progress for N s".

## [0.15.1] - 2026-10-28

A patch release: two native dialects, `vllm_native` and `google_interactions`,
and a scaled SGLang group that starts where 0.15.0 refused it. Nothing is
breaking. No on-disk format changes: `meta.json` `identity` stays schema 5,
`RESULT_SCHEMA_VERSION` stays 1, and 0.15.0 result directories resume.

### Added

- **`vllm_native` dialect** for vLLM's `/v1/completions` extension fields, posted as first-class wire over `async_http_json`: native prompt scoring through `prompt_logprobs` (no `echo`, checked against `prompt_token_ids` and `usage.prompt_tokens`), token ids via `return_token_ids`, `structured_output` lowered to `structured_outputs`, and sampled top-k refused when short of `k`. A request seed is supported. Every request leaf is decided before I/O; only `min_p`, `repetition_penalty` and `stop_token_ids` pass through as options, and any other option is refused because vLLM silently ignores unknown fields. No default dialect moves: a vLLM `gen` model keeps `openai_completions` unless it sets `dialect: vllm_native` (#261, closes #256).
- **`google_interactions` dialect** for Google's native Interactions API (`POST /v1beta/interactions`), beside `google_genai`: text, images, function tools, structured JSON output, Google Search, URL context, citations and streaming. Every request sends `store: false`; continuation is stateless, replaying signed native-step history. Provider text and thought summaries are kept verbatim, and a malformed usage counter is refused rather than read as missing. `incomplete` counts as a truncation finish reason. A request digest reads an HTTP envelope's `body.stream`, so a streamed and a non-streamed Interactions request differ; GenerateContent still derives streaming from its path and query, and its digests are unchanged (#263, closes #152).

### Fixed

- **A scaled SGLang group starts.** A `<model>@<window>` group whose `context.scaling` YaRN block names `original_max_position_embeddings` made SGLang derive the unscaled window and refuse the planned `--context-length` at startup, after `--dry-run` had passed and the GPUs were held. A scaled group's SGLang engines now launch with `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`, shown in the dry-run's `launch[].env`; the model's `infer.env` wins. The variable turns off SGLang's derived-window check for every scaling block, so `context.max` is now the only bound on a scaled window. The default group and vLLM are unchanged, and the variable reaches neither `infer_plans*.yaml` nor the inference identity (#265, closes #264).
- The 0.15.0 migration note no longer names a private loader as the replacement for `sieval.cli.validation.load_yaml_with_duplicate_check`: there is none, because `sieval run`, `sieval eval` and `EvalSession` refuse repeated keys themselves (#262).

## [0.15.0] - 2026-10-28

A minor bump with breaking changes: `dialect: sglang_legacy` is replaced by
`sglang_native`, a repeated key in the eval config is refused, tp is sized from
the declared memory fraction and context, and several Python symbols are
removed. On disk, the `meta.json` `identity` moves from schema 4 to schema 5:
the `inference` identity now records the served model's numerics (`dtype`,
`quantization`, `kv_cache_dtype`, model overrides), and a resume that changes
them is refused. `RESULT_SCHEMA_VERSION` stays 1. Schema-4 result directories
still read and resume, with their numerics taken from the plan recorded in
`runs[].serving`.

### Migrating from 0.14.x

- **`dialect: sglang_legacy` is refused** (#250). Use `dialect: sglang_native`; the `/generate` request body is byte-identical. A result directory recorded under `sglang_legacy` cannot be resumed, because the inference identity now records a dialect where the legacy path recorded none: start it fresh.
- **An explicit `seed` on `sglang_native` is refused** before any request (#250). `/generate` has no per-request seed, and the legacy path dropped it silently. Remove `seed` and pin the seed on the engine (`--random-seed`); an engine `sieval run` starts deterministically already does.
- **No `OPENAI_API_KEY` fallback for SGLang** (#250). An external SGLang server started with `--api-key` needs `api_key` or `api_key_env: OPENAI_API_KEY` on the model. Engines started by `sieval run` are unaffected.
- **SGLang HTTP errors are `httpx.HTTPStatusError`** (#250), not `openai.APIStatusError`; a caller catching the latter must catch the former. A malformed token count in `meta_info` now fails the sample with `OutputContractError`.
- **A repeated key in the eval config is refused** (#257) by `sieval run`, `sieval eval`, both `--dry-run`s and `EvalSession(...)`, with the line of each repeat. Delete the repeat and keep the last value, which is the one 0.14 used. Under `-o json` `--dry-run`, a repeat is a failed `yaml_syntax` check (exit 1) and `yaml_syntax.warnings` is always empty.
- **A resume that changes the served model's numerics is refused** (#259): effective `dtype`, runtime `quantization`, `kv_cache_dtype`, or `json_model_override_args` / `hf_overrides`. Start fresh, or match the recorded values. Stating a default (`dtype: auto`, `kv_cache_dtype: auto`) is no change; tp, dp, memory fraction and other serving params are still never compared. An `api_base` model may state `serving.numerics`; a key it does not state is unknown and never refuses.
- **tp may change for a fresh run** (#252). Without a stated `tensor_parallel_size`, tp is the smallest power of two whose GPU share of the weights plus one full-context sequence of KV fits the memory fraction. A model that was refused for too few GPUs may now fit, and some large models size smaller. A resume reuses its recorded plan and is unaffected. To keep the old tp, state it.
- **Removed Python symbols:** `sieval.infer.compute_tp` (#252; state tp, or use `sieval.infer.topology.memory.size_tp`), `sieval.core.models.transports` and `EvalSession._apply_request_seed_decision_to_args` (#250), and `sieval.cli.validation.load_yaml_with_duplicate_check` (#257; no replacement: `sieval run`, `sieval eval` and `EvalSession` refuse repeated keys themselves).

### Added

- **`sglang_native` dialect** for SGLang's native `POST /generate`, with input scoring, sampled logprobs and top logprobs. Every request field is sent, treated as a no-op, or refused before I/O; only `min_p` and `repetition_penalty` pass through as native extras. Token ids are kept, byte-level tokens are normalized, and the radix-cache guard still fails loud on truncated echoed logprobs. `DialectSpec.engine_level_seed` records that its seed is engine-level only (#250, closes #25).
- **Numerics in the inference identity.** `IDENTITY_SCHEMA` 5 records the effective `dtype`, `quantization`, `kv_cache_dtype` and model overrides, resolving unset values against the checkpoint's `config.json` and normalizing aliases. Roles that disagree record each value. A refusal names each key that changed, e.g. `kv_cache_dtype: 'auto' -> 'fp8_e5m2'`. `sieval.core.tasks.run_meta.NUMERICS_PARAMS` maps each key to the engine params that set it, and `numerics_key(param)` tells an orchestrator whether an override changes the identity (#259, closes #258).
- **`--dry-run` reports memory fit.** Each `serving.<group>.engines.<engine>` entry gains `memory`: per role, `tp` and `tp_source` (`stated` / `sized`), `fraction`, `context`, `kv_capacity_tokens`, `full_context_sequences`, `fits`, `low_room` and `detail`, computed from the params the engine launches with; `null` when the GPUs or `config.json` are unknown. A role with room for fewer than 8 full-context sequences adds a `serving` warning, counted in `n_warnings` (#254, closes #253).

### Fixed

- **tp is sized from the declared memory, not a fixed ratio.** Sizing used to budget the weights at 65% of one GPU and ignore the memory fraction and context, so a model whose declared fraction held its weights on one GPU was refused for needing two. Sizing now counts the weights from the checkpoint, the KV per token (GQA sharded across tp, MLA replicated, fp8 KV at one byte) at the resolved context, and the resolved `mem_fraction_static` / `gpu_memory_utilization` or the engine's default. A stated tp is kept and refused when it does not fit; a plan with room for fewer than 8 full-context sequences warns (#252, closes #251).
- **A repeated eval-config key no longer loses a value silently.** `run`, `eval` and `EvalSession` kept the last value without a word, and only `--dry-run` warned. All entry points now share one loader that refuses repeats; keys a YAML merge (`<<: *anchor`) brings in may still be overridden (#257, closes #255).
- **A seed sent to SGLang `/generate` is no longer dropped silently** (#250).
- **A resume no longer mixes numerics.** A run of the same weights at another dtype, quantization or KV dtype used to resume into the old directory and compare equal to it (#259).

### Changed

- An SGLang `gen` model with no `dialect` whose tasks score input now defaults to `sglang_native` (was `sglang_legacy`); the wire is unchanged (#250).
- `SglangGenModel` is a thin wrapper over the shared HTTP client and requires `api_base`. Without a key, its connection identity records `no-credential` (#250).
- The `ppl` tasks (`arc_easy_kshot_ppl`, `arc_challenge_kshot_ppl`, `hellaswag_kshot_ppl`) document `dialect: sglang_native` (#250).

## [0.14.0] - 2026-10-27

A minor bump: new config keys `runner_config.stop_after` and a model's
`lifecycle`, a task's `grader` / `extractor` may name a `models:` entry that
`sieval run` launches, `sieval run` gains exit code 6 for an engine lost
mid-run, and `--dry-run` reports new `barriers`, `phases` and `launches`
fields. No identity or on-disk format changes: `meta.json` `identity` stays
schema 4, `RESULT_SCHEMA_VERSION` stays 1, and 0.13.x result directories
resume.

### Migrating from 0.13.x

- **Exit code 6** (#246): `sieval run` exits 6 when an engine it launched exits or fails its health check for 180 s in a row mid-run. It is not a refusal and writes no `SIEVAL_REFUSAL` line; under `-o json`, `data.outcome` is `engine_died`. A scheduler that treated every non-zero exit alike now sees this code; `--resume` retries the failed samples.
- **New `error_reason` values** (#246): `engine_died` (in flight when the engine was lost; a resume retries it and spends a retry) and `engine_died_unsent` (never sent; retried without spending one). An older SiEval reads both as ordinary retriable failures.
- **`stop_after` goes in the top-level `runner_config`** (#247). It is session-wide: a task's own `runner_config.stop_after` is refused, and it needs `record_each_stage: true` (the default). The stopped run writes no `report.json` unless it stopped after `report`, and records `runs[].stopped_after`.
- **New `error_reason` value `barrier_iteration`** (#247): with `max_iterations` unset, a sample asking to iterate past a barrier on `inference` or `postprocess` fails with it; a resume without that barrier can retry it. A task with `max_iterations` above 1 under such a barrier is refused before the run.
- **`--dry-run` `needs_inference` vs `launches`** (#247): the top-level `needs_inference` says whether a model under test starts; a launched judge or extractor does not set it. The new `launches` lists every engine the run starts, judges included: a caller that read `needs_inference` to decide whether the run needs GPUs should read `launches`.
- Barriers and lifecycles are scheduling only: they enter no identity and never refuse a resume. `runs[]` gains `stopped_after` and `serving.lifecycles`, both additive.

### Added

- **Stage barriers and `stop_after`.** `runner_config.stop_after: <stage>` (`preprocess`, `inference`, `postprocess`, `feedback` or `report`) ends the run once every sample of every task has finished that stage or failed; `--resume` continues from the next stage with the same identities as an uninterrupted run. The barriers are `stop_after` plus every lifecycle boundary, with no key of their own; at each, no sample starts the next stage until all have finished this one. `--dry-run` lists them under `barriers`, with what implied each. From Python: `MultiTaskRunner(stop_after=, barriers=, on_barrier=)` (#247, closes #245).
- **Model lifecycles and launched judges.** A model `sieval run` launches may set `lifecycle: {from: S, until: T}` (either bound optional) to run its engine only between those barriers and then free its GPUs. A task's `grader` or `extractor` may name a `models:` entry, which `sieval run` launches like the subject; a launched judge that states `weights` is compared by them instead of its name in the `feedback` identity. With the subject `until: inference` and the judge `from: inference`, the judge takes the subject's GPUs within one run. Models alive at the same time get disjoint GPU blocks (indices into an inherited `CUDA_VISIBLE_DEVICES`) and their own ports, and a phase that does not fit is refused before any engine starts. A model starts only when some sample still needs it, so a resume with inference complete starts only the judge. `--dry-run` reports `phases` and `launches`; `runs[].serving.lifecycles` records the lifecycles (#247, closes #245).

### Fixed

- **A run fails fast when an engine it launched dies.** An engine lost mid-run (an SGLang out-of-memory exit) used to fail every later request one by one through its client retries until no sample was left. `sieval run` now polls each launched engine's process every second and its health every 10 s; on a loss, every stage still needing that engine fails at once and stages on other engines carry on. Each task still writes `report.json`, the engine is stopped (its leftover process group killed so no worker keeps the GPUs), no later serving group starts, and the run exits 6 naming the engine, its exit code or failing health check, the failures per task and its last log lines. An engine stopped on purpose, lost after its last sample, or not launched by SiEval (`api_base`, `sieval infer start`) is not a loss (#246, follow-up to #243).

## [0.13.2] - 2026-10-26

A patch release: a model that serves input-scoring tasks on SGLang reserves
memory for their logits, so the engine no longer runs out of memory under full
load. The plan lowers `mem_fraction_static` and sets a `chunked_prefill_size`,
reported in `--dry-run` under `serving.<group>.engines.<model>.headroom`;
`infer.overrides` wins. No identity or on-disk format changes: `meta.json`
`identity` stays schema 4 and 0.13.1 result directories resume.

### Fixed

- **An engine that serves input scoring reserves logit headroom.** A task that scores its input (`TaskRequirements.input_scoring`: the PPL and CLP tasks) makes SGLang compute full-vocabulary logits for every prompt token of a prefill batch, and a recipe sized for generation left too little memory for them: under full load the engine died and every later request failed. An SGLang plan serving such a task now caps `chunked_prefill_size` at `min(10% of GPU memory ÷ row, longest scored prompt, 8192)`, rounded to 1024, where `row = vocab_size × (dtype bytes + 12)`, and lowers `mem_fraction_static` by that reserve's share of GPU memory (Qwen3-30B-A3B-Base on H100 80GB: 3072 tokens, 0.87 becomes 0.79). `vocab_size` and `torch_dtype` come from `config.json`, GPU memory from `SIEVAL_TARGET_GPU` or `nvidia-smi`; when either is unknown, or on a vLLM plan, the plan is unchanged and the reason says why. A pinned `infer.overrides` value is kept, but a pinned `chunked_prefill_size` whose reserve exceeds the 10% budget is refused unless `mem_fraction_static` is pinned too. The reserve changes the launch only, so it is recorded in `infer_plans.yaml` and `runs[].serving`, never in the inference identity, and a resume does not take it twice (#243, closes #242).

## [0.13.1] - 2026-10-25

A patch release: a `max_tokens`-derived context need reserves room for the
prompt, without moving a task that fits under the native window into a scaled
group. No on-disk format changes: `meta.json` `identity` stays schema 4 and
0.13.0 result directories resume, except where the served window changed
(below).

### Migrating from 0.13.0

- **A task's served window changes when its need comes from `max_tokens`, so its resume is refused.** The window is part of the inference identity, and a resume never reruns inference. On a model `sieval run` launches with a known native window, a `max_tokens` below `native` that 0.13.0 served at exactly `max_tokens`, or at the recipe window with fewer than 4096 tokens to spare, is now served at `native`. The other tasks on that model's default plan share the window, so theirs changes too. A `max_tokens` at or above `native` is served in scaled group `<model>@<max_tokens + 4096>`, where 0.13.0 served it at `max_tokens` (in `<model>@<max_tokens>`, or unscaled when the recipe window held it). Start such a run fresh, or pin the recorded window with `infer.overrides` (`context_length` / `max_model_len`). A model whose tasks all fit the recipe window with 4096 to spare, or all set `min_context` or declare `TaskRequirements.min_context`, keeps its window (#239, #240).
- **Where 4096 more no longer fits, the task is refused before launch**: a `max_tokens` above `context_limit - 4096` on an endpoint, above the plan's window minus 4096 when the native window is unknown, or above `context.max - 4096` when scaled. Set the task's `min_context` if its prompts are known to be shorter (#239).

### Fixed

- **A raised serving window leaves room for the prompt.** 0.13.0 raised a plan's window to exactly a task's `max_tokens`, so every request with a non-empty prompt was refused as longer than the context. A need derived from `max_tokens` now adds 4096 tokens for the prompt; `min_context` and a task's declared need already count it and are unchanged. A task with longer prompts sets `min_context` (#239, closes #238).
- **A `max_tokens` below the native window is served at that window, never scaled.** With the 4096 added, a task such as `max_tokens: 38000` on a model with `native: 40960` would move into a scaled (YaRN) group, and scaling changes outputs. Such a task now raises the window to `native`; its prompt gets `native - max_tokens` tokens, and a longer prompt is that sample's context overflow, as before. A `max_tokens` at or above `native` still gets `max_tokens + 4096`, in a scaled group when `context.max` and `scaling` allow (#240, refs #238).

## [0.13.0] - 2026-10-25

A minor bump: `meta.json` `identity` moves to schema 4, where `inference`
digests what the model is asked, including its context limit, and no longer
how it is served; `inference_identity` takes `context_limit` instead of
`recipe`. `RESULT_SCHEMA_VERSION` stays 1, so 0.12.x result directories
resume, but a run recorded at a context window that `sieval run` now raises is
refused on resume. Refusals get their own exit codes and a machine-readable
stderr line, and a task can declare the Python packages it needs.

### Migrating from 0.12.x

- **`meta.json` `identity` is schema 4** (#233). **A reader of `meta.json` must accept schemas 1 to 4.** `inference` drops the engine and serving recipe and adds the context limit; each `runs[]` entry records `serving` instead, never compared. A schema 1 to 3 directory resumes once by the digest it was written with, so its engine and recipe must still match, then is rewritten as schema 4.
- **`inference_identity` takes `context_limit` instead of `recipe`**; `TaskRunner`, `MultiTaskRunner.add_task` and `task_resume_plan` take `context_limit` (#233).
- **New root-model keys:** `context_limit` (an endpoint's window), `weights` (compared on resume instead of the name when both runs state it), `serving` (an endpoint's stated `engine_version`/`topology`/`hardware`; refused on a model `sieval run` launches) (#233), and `context` (`native`/`max`/`scaling`) (#236).
- **Serving groups** (#236): a task needing more than the recipe window raises it up to `native`, or, up to `max`, runs on its own scaled engine in serving group `<model>@<window>`. Groups run one after another; `--dry-run` lists them under `serving`, and `--serving-group KEY` runs one.
- **Breaking for resume:** a run recorded at a window `sieval run` now raises is refused, since the window is part of the inference identity and a resume never reruns inference. Start it fresh, or pin the recorded window with `infer.overrides` (`context_length` / `max_model_len`) (#236).
- **Refusals exit 3 (resume), 4 (hardware) or 5 (environment)**, not 1, and write one `SIEVAL_REFUSAL {json}` line per refusal to stderr (#230, #235). A scheduler that treated every non-zero exit alike now sees these codes; the line's `v` is 2.
- **`extra` at both placements is refused** (`models.<m>.extra` and `models.<m>.args.extra`, or both in an inline `grader`/`extractor` config). Keep one (#228). A 0.12.0 result directory written from a top-level `extra` ran without it, so its resume is refused; start it fresh.

### Added

- **Refusals exit with their own code.** `sieval run`, `eval` and `infer start` exit 3 on a refused resume and 4 on refused hardware (no GPU for an engine, or not the declared GPUs), and print one `SIEVAL_REFUSAL {json}` line to stderr; both used to exit 1 like a crash. `--dry-run`, and a batch failing in more than one way, still exit 1. An `nvidia-smi` timeout now fails instead of reading as "no GPU". `StageResumeError` and `ResumeVersionError` gain `task`; GPU refusals raise `LaunchGpuError` (a `RuntimeError`). See [Exit codes](docs/guide/configuration.md#exit-codes) (#230, closes #229).
- **A task declares the Python packages it needs, and a run without them is refused.** `Task.python_requires = {import name: PEP 508 requirement}` on the class, or a `python_requires_for(context)` classmethod when the need depends on the task's `args`. `sieval run` and `sieval eval` check it before any engine starts or dataset loads: a package is met when its import name is found (not imported) and, if pinned, the installed distribution satisfies the pin; extras are rejected. A missing package is an `environment` refusal: exit 5, one `SIEVAL_REFUSAL` line per task with `kind: "environment"`, `reason: "python_requires"`. `--dry-run` reports it as a new `dependencies` check, `task list`/`show` as a `python-requires` entry under `missing`, and `TaskMeta.python_requires` is in `meta/index.json`. `sieval infer start` does not check it. The `SIEVAL_REFUSAL` line's `v` moves to 2; the `resume` and `hardware` lines are otherwise unchanged. It is outside every identity, so resumes are unaffected. No built-in task declares one yet (#235, closes #234).
- **How the model is served no longer refuses a resume.** `meta.json` `identity` moves to schema 4: `inference` digests what the model is asked, now including the context limit, and drops the engine and serving recipe. Each `runs[]` entry records `serving` instead, never compared, so a run on 1 GPU resumes on 8 and a launched engine's run resumes on an equivalent endpoint. New root-model keys: `context_limit` (an endpoint's window; a launched engine's comes from its plan), `weights` (compared on resume instead of the name when both runs state it) and `serving` (`engine_version`/`topology`/`hardware` of an endpoint, recorded in `runs[].serving.stated`). **Readers of `meta.json` must accept schemas 1 to 4.** A schema 1 to 3 directory resumes once by the digest it was written with, so its engine and recipe must still match, then is rewritten as schema 4. `inference_identity` takes `context_limit` instead of `recipe`; `TaskRunner`, `MultiTaskRunner.add_task` and `task_resume_plan` take `context_limit` (#233, closes #232).
- **`sieval run` sizes serving to what the tasks need.** A task's need is `TaskRequirements.min_context` (RULER declares one) or its effective `max_tokens`, overridable with a task's `min_context`; a root model's new `context:` block states `native` / `max` / `scaling`. The recipe window is raised up to `native`; a need up to `max` gets its own scaled engine in serving group `<model>@<window>`, run after the default group; anything else, or a need beyond a window pinned by `infer.overrides` or `context_limit`, is refused before launch. `--dry-run` lists groups under `serving`, `--serving-group KEY` runs one, and `runs[].serving.group` records it. `sieval infer start <yaml>` serves the same raised window. **Breaking for resume:** a run recorded at a window now raised is refused (inference is never rerun); start fresh or pin it with `infer.overrides`. An SGLang `gen` model with no `dialect:` now defaults to `sglang_legacy` when a task scores input, instead of refusing (#236, closes #231).

### Fixed

- **A model's top-level `extra` reaches the model.** `models.<m>.extra` passed `--dry-run` and was then dropped at binding, so `Model.extra` was `{}` and the inference identity omitted it. It now binds like `args.extra` on every dialect and on derived models; `args.extra` identities are unchanged. A 0.12.0 result directory written from a top-level `extra` ran without it, so its resume is refused as an inference change; start it fresh (#228, closes #227).
- **Breaking: `extra` at both placements is refused** before any engine starts, on named models and inline `grader`/`extractor` configs. Inline configs used to accept both and silently use `args.extra`. Keep one (#228).

## [0.12.0] - 2026-10-23

A minor bump: `meta.json` `identity` moves to schema 3, with one identity per
stage, and the 0.10/0.11 deprecations are removed. `RESULT_SCHEMA_VERSION`
stays 1, so 0.10.x and 0.11.0 result directories resume, and an unchanged task
upgrades in place to schema 3 without regrading. `sieval run` now starts an
engine only for samples left to infer, and `sieval run --dry-run` reports what
the run would do, per model and per task.

### Migrating from 0.11.x

- **`meta.json` `identity` is schema 3** (#211, #218): one identity per stage, `data`, `preprocess` (was `prompt`), `inference`, `postprocess`, `feedback`, `report`. The combined `grader` is gone; judges and services move to `feedback`. `preprocess` is `{digest, modules, args, splits?, fallback?}`, the code and arguments that render a prompt, instead of a digest of the rendered prompts. Each `preprocess` record is stamped `{data, preprocess}` instead of `{data, prompt}`. **A reader of `meta.json` must accept schemas 1 to 3**: 1 from 0.10.x and 0.11.0, 2 from unreleased `main` builds only, 3 from now on. `RESULT_SCHEMA_VERSION` stays 1, so 0.10.x and 0.11.0 directories resume: an unchanged task's directory upgrades in place without regrading, after one local `preprocess` call per recorded sample. A `preprocess` change now restarts every sample of the task.
- `TaskSaver.begin_run(identity={...})` and `set_identity(**stages)` replace the per-stage keyword arguments.
- **Removed (#222):**
    - `sieval.cli.leaderboard.session`, deprecated in 0.11.0. Import from `sieval.cli.session`, and resolvers from `sieval.cli.resolution`.
    - `--resume-from DIR` is an unknown option. Use `--resume DIR`.
    - **`runner_config.auto_resume` and `runner_config.resume_from`**, top-level or per task, are refused before anything runs, naming the `resume` form to use. In 0.11.0 they warned and still worked. Write `resume: true` or `resume: <dir>`.
    - The Transport aliases (`sieval.core.models.Transport`, `OpenAIChatTransport`, `OpenAICompletionsTransport`); use the Dialect names. `SglangTransport` stays. `sieval.infer.InferConfig` is gone.
- **`SIEVAL_TARGET_GPU`** (`<name>:<count>:<memory MiB>`, as `nvidia-smi` reports, e.g. `NVIDIA H100 80GB HBM3:8:81559`) declares the GPUs a serving plan is resolved for, so a CPU node resolves the plan, and the inference identity, a GPU node would. Unset, nothing changes. Set, an engine launches only on a node with exactly those GPUs (#215).
- **`sieval run` launches engines lazily on a resume** (#216): a run that may resume plans each task first and starts only the engines some task still has samples to infer with. A resume that reruns only grading stages starts no engine and runs without GPUs. A fresh run launches as before.
- **`sieval run --dry-run` now loads every dataset** and starts each vendored service a task declares, as the run does, in order to plan each task (#217). **A dry-run on a node without the data fails the `resume_plan` check**, where 0.11.0's passed; stage the data, or mount it, before the dry-run. It still launches no engine and writes no result directory.
- **`Model.extra` carries capabilities a task may ask for**, starting with `sequence_wrappers` (#218, #221). A malformed `sequence_wrappers` template is refused when the model is built and by `--dry-run`.
- **A plugin task declares its report metric names** with `report_metrics = report_metrics(...)` (`sieval.core.tasks.report_metrics`) on its class (#225). Undeclared, `tasks.<task>.metrics` in the dry-run is `null`; a malformed declaration fails the `report_metrics` check.

### Changed

- **`preprocess` is identified by code, not by the prompts it renders** (#218): the static walk the grading stages use, the `grader_args()` it reads, and for few-shot a digest of the split it draws from. A model's `extra` reaches the request, which `inference` digests, so a wrapping and a plain model share `preprocess` and differ in `inference`. A run-time name or a file opened at run time falls back to the task's whole code and the data files beside the reader. **A preprocess change now restarts every sample of the task**, where before only the samples whose prompt changed restarted.
- **A resume reruns from the earliest stage that changed** (#210). An extraction change reruns from `postprocess`, a scoring change (judge, prompt, sampling, service, `feedback` code) from `feedback`, and a `report`-only change recomputes `report.json` from the records with no engine or judge call. Before, each of these regraded every sample. Code is attributed to stages by a static walk; a run-time lookup (`getattr(self, <expr>)`, `eval`, `importlib`) falls back to all grading code. No built-in task falls back.
- `runs[].resume` counts what a resume did with each recorded sample.
- **`sieval run` starts an engine only for a model with samples to infer** (closes #213). A run that may resume (`--resume`, or `resume` in a `runner_config`) first plans each task's resume, read-only, through the runner's own resume planning (`TaskRunner.plan_run`), and launches only the engines whose models some task still has samples to infer with. A resume that reruns only grading stages, or re-reports, starts no engine and runs on a node without GPUs; when some sample needs inference and `nvidia-smi` finds no GPU, the run is refused before anything starts. The plans, `infer_plans.yaml`, the inference identity and its request digest are what an eager launch records. A fresh run is not planned and launches as before. A sample that `feedback` sends to another iteration after a rerun from `feedback` fails at `infer` when its engine was not started, and a resume that starts it retries it.

### Added

- **`Model.extra` is the capability contract between tasks and models, starting with `sequence_wrappers`** (#218). A task asks for a capability by key and does nothing different when it is absent. `sequence_wrappers: {<seq_type>: "<format with {seq}>"}` (types `dna`, `rna`, `protein`, `mol`) gives the special tokens a model was trained with around biological sequences; a task reads it with `sequence_wrapper(self.model.extra, <type>)` in `preprocess`. A malformed template is refused when the model is built and by `--dry-run`. No built-in task injects such sequences yet.
- **`SIEVAL_TARGET_GPU` declares the GPUs a serving plan is resolved for**, as `<name>:<count>:<memory MiB>` with the name and memory `nvidia-smi` reports, e.g. `NVIDIA H100 80GB HBM3:8:81559`. Recipe resolution reads it instead of `nvidia-smi`, on any node, so a CPU node resolves the plan, and the inference identity, a node with those GPUs would. Unset, nothing changes. Declared, an engine launches only on a node with exactly those GPUs. `infer_plans.yaml` gains `gpu`, the GPUs its plans were resolved for, outside every identity; a `sieval run --resume` declaring the same GPUs reuses the recorded plan of each served model whose `path`, `infer`, capability layer and `deterministic` are unchanged, unless the plan held an engine secret, which `infer_plans.yaml` records redacted (#215, closes #212).
- `sieval.core.runners.task_resume_plan` / `plan_resume`: the per-stage resume plan, without running anything.
- `TaskRunner.plan_run` / `MultiTaskRunner.plan_run` (`RunPlan`): the runner's per-sample plan of a run, `to_infer` included, read-only; the one `sieval run` launches by.
- **`sieval run --dry-run` reports what the run would do** (closes #214). `-o json` adds `gpu`, `models` (each served model's plan as `infer_plans.yaml` would record it, each process its launch starts, and `needs_inference`, whether this run starts it), `tasks` (each task's `start`, `resume_plan` with the counts `runs[].resume` will record, `null` for a fresh start, `new`, `to_infer` and `to_grade`) and `needs_inference`, whether any engine starts. The plans come from the call `sieval run` launches by. A resume that would be refused, or planning that raises, fails the new `resume_plan` check; when the dry-run stops before planning, `tasks` and `needs_inference` are `null`. It launches no engine, writes no result directory, reads `--resume` directories in place, and runs on a node without GPUs given `SIEVAL_TARGET_GPU`. Planning loads the datasets and starts each vendored service a task declares, as the run does, so a dry-run that passes its checks costs a session setup. The existing checks are unchanged.
- `sieval run --dry-run` reports each task's `stages` (per-stage `same`/`differs`/`unknown`, and `rerun_from`, the stage a resume reruns from), its own `needs_inference`, and its `metrics` (below); `RunPlan` gains `stages` (closes #219).
- **A task's report metric names are known before it runs** (closes #223): `tasks.<task>.metrics` in the dry-run is `{names, patterns}`, or `null` when unknown, and a malformed declaration fails a new `report_metrics` check. Built-in tasks are declared in `sieval/meta/report_metrics.py`, outside every stage identity; a plugin task declares `report_metrics = report_metrics(...)` (`sieval.core.tasks.report_metrics`) on its class. Every task test checks its report against the declaration.

### Removed

- **`sieval.cli.leaderboard.session`**, deprecated in 0.11.0. Import from `sieval.cli.session` (resolvers from `sieval.cli.resolution`).
- **The resume aliases deprecated in 0.10.0.** `--resume-from DIR` is now an unknown option (use `--resume DIR`). A config setting `runner_config.auto_resume` or `runner_config.resume_from`, top-level or per task, is refused before anything runs, naming the `resume` form to use, rather than ignored, so a resume never silently becomes a fresh run. `TaskRunnerConfig(auto_resume=, resume_from=)`, `EvalSession(resume_from=)`, `arun_session(resume_from=)` / `run_session(resume_from=)` and `sieval.core.runners.fold_resume_aliases` are gone; pass `resume=True` or `resume=<dir>`.
- The transport import aliases: `sieval.core.models.Transport` (use `sieval.core.models.dialect.Dialect`), and `OpenAIChatTransport` / `OpenAICompletionsTransport` from `sieval.core.models.transports` (use `OpenAIChatDialect` / `OpenAICompletionsDialect` from `sieval.core.models.dialects`). `SglangTransport` stays.
- `sieval.infer.InferConfig`, unused since `DeploymentPlan` replaced it.

### Fixed

- **A concurrency limit admits no extra task.** `anyio` before 4.15 let a task scheduled ahead of a woken waiter take the slot too, so `concurrency_limit`, `concurrency_limits` and a model's `concurrency_limit` could run one request over their bound. SiEval now requires `anyio>=4.15` (#224).

## [0.11.0] - 2026-10-23

A minor bump: `sieval leaderboard` is removed and SiEval is scoped to an
evaluation engine, and a resume is now admitted by the result schema version
instead of the package version. No stage identity changes: `IDENTITY_SCHEMA`
and `RESULT_SCHEMA_VERSION` are both 1, every built-in task's grader digest is
the one 0.10.2 computes, and 0.10.0, 0.10.1 and 0.10.2 result directories,
local builds included, resume. `anomalies.json`'s `rules_hash` changes, since
the rule set gained `context_overflow`.

### Migrating from 0.10.x

- **`sieval leaderboard run` is now `sieval eval`**, with the same options. `sieval leaderboard report` / `list`, alignment cards and the shipped leaderboard specs are gone; compare runs from their result files and `meta.json`. A config's `alignment:` block loads with a warning and is ignored.
- **Import the engine from `sieval.cli.session`.** `sieval.cli.leaderboard.session` still works for this release, with a `DeprecationWarning`, and forwards every name.
- **Each task directory gains `requests.jsonl`**, one line per model request attempt. Set `runner_config.record_requests: false` to turn it off.
- **A prompt longer than the context window scores as wrong** and is flagged by the `context_overflow` anomaly, instead of failing the sample; it counts under `report.json` `sieval.context_overflow` and `anomalies`, not `failed`. A task declares `context_overflow = "fail"` to keep the failure.
- **The resume gate reads `meta.json` `result_schema_version`.** A directory without it maps from its `version` (0.10.0 or later is schema 1), so 0.10.x directories resume as they are. Replace `resume_version_verdict` with `resume_schema_verdict`.

### Added

- **`requests.jsonl`: every model request attempt is recorded.** One line per attempt beside a task's shards: phase, role, model, sample, attempt number, timings (`connect_s` is the wait for a pooled connection), HTTP status or exception class, provider request id, retry wait, usage, and the occupancy of every limiter it ran under. Judges and extractors are covered without task code. `profile.json` gains a per-phase, per-model `requests` summary, `report.json`'s `sieval` block its counts and limiter peaks, and each `meta.json` `runs[]` entry the run's own counts. The file is append-only, rotated (`request_log_max_bytes`, `request_log_max_files`), and read by nothing: no identity, digest or score depends on it. `record_requests: false` turns it off (#197, #201).
- **`sieval run --checkpoint <path>` and `sieval run|eval --api-base <url> --model <name>`** add the one `models:` entry a config with only `datasets:` and `tasks:` lacks, and `effective_config.yaml` records it, so a rerun or resume needs no flags. Both flags together, `--api-base` without `--model`, or either on a config that defines models is refused before anything launches; `--dry-run` reports it as the `cli_model` check (#195, #198).
- **`result_schema_version` in `meta.json`** (`RESULT_SCHEMA_VERSION`, starting at 1) versions the result directory a resume reads, separately from `identity.schema`. The package version stays in `version` and `runs[].sieval` as provenance (#202, #203).
- **`context_overflow` anomaly rule** (gen tasks), and `Model.context_overflow_output` for a task that measures its own prompt and records the overflow without sending it (#206, #207).

### Changed

- **BREAKING — SiEval is an evaluation engine.** The `leaderboard` command group is removed with `run`, `report` and `list`; `sieval eval` (`cli/eval.py`) replaces `sieval leaderboard run` and always reports `command="eval"` / `eval.dry_run`. The engine moves to `sieval.cli.session`. `card.py`, `catalog.py`, `scanner.py`, `annotation.py`, the leaderboard renderers and `leaderboards/` are deleted; `examples/leaderboard-math-sft.yaml` is now `examples/math-suite.yaml` (#194, #199).
- **BREAKING — resume compatibility is keyed on the result schema version, not the package version.** A resume refuses another schema version, naming both schema versions and both SiEval versions. A directory without the field maps from its `version`: 0.10.0 and later, local builds included, is 1; older, unparseable or `0.0.0` ones are refused as before. Dev and local builds (`0.10.2+gc18745b`) now resume across builds when the schema matches. `resume_version_verdict` is replaced by `resume_schema_verdict` (#202, #203).
- **A prompt longer than the model's context window is scored as wrong, not failed.** When the server refuses the model under test's prompt as too long (SGLang's "is longer than the model's context length" or "Requested token count exceeds the model's maximum context length", vLLM's and OpenAI's "maximum context length", a 400 or 413), the call inside `infer` returns one empty text per rollout with finish reason `context_overflow`. The task grades it like any blank answer, the `context_overflow` rule flags it, and `report.json`'s `sieval` block counts it under `anomalies` and the new `context_overflow` key, not under `failed`. It used to fail the sample on every resume, so a run with one never completed. A task declares `context_overflow = "fail"` to keep the failure, now recorded with reason `context_overflow` and never retried. Timeouts, connection errors, 5xx and a judge's own overflow still fail; a logprob call fails as `context_overflow`. A task that catches the refusal itself (Multi-IF's and SysBench's walks) is unchanged. `extraction_failure` and `empty_postprocess` leave such rollouts to the new rule. In `requests.jsonl` and the request summaries the refused attempt keeps its status and is counted under outcome `context_overflow` instead of `4xx` (#206, #207).
- **A resume scores a recorded overflow without asking again.** A directory whose samples failed with a context-overflow refusal at `infer` (as 0.10.x recorded them) resumes them from the recorded refusal when the inference identity matches: no request is sent, no retry is spent, and the sample is graded and counted as above. The recorded message must name a 400 or 413 (or no status, as a stream error does), as live: a 429 or 5xx quoting the words stays a retriable failure. A task whose `infer` calls the model under test more than once, in turn or concurrently, is inferred again instead, since the record cannot say which call was refused. Because a refusal that escapes `infer` makes the runner call `infer` once more with refusals converted, an `infer` should have no side effects beyond its model calls (#206, #207).
- **`max_retries` means the same on every connection family.** The Anthropic and Google clients used to retry only connect failures, so a 429 or 503 from such a judge failed its sample at once. They now retry as the OpenAI SDK does: 408/409/429/5xx and transport errors, `x-should-retry`, `retry-after(-ms)` within 60 s, 0.5 s doubling to 8 s with the SDK's jitter. Both families get the SDK's connection limits (1000/100; httpx's default of 100 queued requests past a higher concurrency limit) and follow redirects, and Anthropic's HTTP errors name the provider's reason, as Google's do. The retry policy is renamed `sieval-http:max-retries=`, so a binding plan made under the old meaning is refused rather than reread (#201).
- `progress.json` is written off the event loop, as `report.json` and `meta.json` are; on a network filesystem its fsync used to stall every task in a session (#196, #200).

### Fixed

- The deprecated `sieval.cli.leaderboard.session` alias forwards every global of `sieval.cli.session` and `sieval.cli.resolution`, not only its ten `__all__` names; `getattr(alias, "DETERMINISTIC_DEFAULT_SEED", None)` returned `None` and silently dropped `seed` in deterministic runs (#204, #205).

### Deprecated

- `sieval.cli.leaderboard.session`, kept for one release (#199). The resume aliases deprecated in 0.10.0 (`--resume-from`, `auto_resume`, `resume_from`) are still accepted and still warn.

### Identity

`RESULT_SCHEMA_VERSION` stays 1 although scoring an overflow is a core change that alters results: 0.10.x never finalized an overflowed sample, so a resume reuses no result the change would have made differently, and it builds that sample as a fresh run would. A reused 0.10.x `report.json` gains `context_overflow` in its `sieval` block. Every built-in task's grader digest is 0.10.2's, and inference digests are unchanged.

## [0.10.2] - 2026-10-22

No on-disk format or stage identity changes: `IDENTITY_SCHEMA` stays 1, every
built-in task's grader digest is the one 0.10.1 computes, and 0.10.0 and 0.10.1
result directories resume. Two configurations that used to run are now refused:
an evaluation that loads a staged dataset holding bytes other than its pinned
revision, and an `args.api_base` on a model `sieval run` launches.

### Added

- **Input-side top-k logprobs.** A request that scores its input with `top_logprobs > 0`, such as `alogprobs(echo=True, logprobs=N)`, returns the top-N alternatives at every echoed input position in `ModelOutput.input_top_logprobs` (IR: `InputScoringResult.top_logprobs`, aligned with `token_logprobs`). Supported on `sglang_legacy` and `openai_completions`; a missing or misaligned input top-k is refused. `top_logprobs` still holds only the generated tokens'. `alogprobs`' `logprobs` defaults to 0 with `echo` (what was sent before) and 5 without; an explicit value is now sent with `echo` too, so only a caller passing `echo=True, logprobs=N>0` sends a different request than in 0.10.1. No built-in task does (#178).
- **`gated` in the dataset registry.** `DatasetMeta.gated` (frozen wire field; absent reads as `false`, so older `index.json` files load). `hle` is gated. `sieval dataset list` gains a GATED column, `dataset show` a `Gated:` line, and `dataset download` refuses a gated source without a Hugging Face token, or the Hub's refusal, with a message naming the gate and what to set (#181, #182).
- **`bbh`, `mgsm`, `mmlu_redux` and `trivia_qa` are registered**, each revision-pinned, so `sieval dataset download` fetches them and tasks name them by bare repo id. MGSM points at `juletxara/mgsm`, since `ljvmiranda921/mgsm` is gone from the Hub. An `hf:` source may end in `#<glob>`, forwarded as `snapshot_download(allow_patterns=...)`; `trivia_qa` stages only `rc.nocontext/*` (about 60 MB of a 35 GB repo) and evaluates `validation`, because upstream `test` is unlabeled (#180, #184).

### Fixed

- **Staged datasets are checked against their pin.** `hf:` sources must carry the download record `snapshot_download` writes naming the pinned commit for every file; `url:` sources must match their declared checksum. `sieval dataset download` records each checksum it verified in `<dataset>/.sieval/download/`, and probes read that record while size and mtime match, else hash once per process. Probes never write into the data dir, so a read-only or shared `SIEVAL_DATA_DIR` works (#179, #183, #187, #190).
- A `sglang_legacy` model with an `infer:` block reaches the engine `sieval run` launched; it used to fall back to the OpenAI SDK default base and fail every request with HTTP 404 (#185, #186).
- An engine `sieval run` launched gets the placeholder key `local` when the config names none, instead of failing at client creation without `OPENAI_API_KEY` or sending whatever that variable held. An explicit key still wins, and an endpoint the run did not launch still reads the SDK's env var (#188, #191).

### Changed

- **BREAKING — a stale staged dataset is refused.** `sieval dataset download` refuses a source whose staged directory holds other bytes, with the reason and a `--force` hint, and deletes nothing. `--force` on an `hf:` source clears the repo directory before fetching, since `snapshot_download` keeps files it did not write. Readiness reports such a source as missing data (`missing[].stale` in JSON, `[stale: …]` in text). `sieval run` / `sieval eval` refuse a dataset `path:` that resolves to a registered source's staging directory holding other bytes; a `path:` outside staging loads as given. A data dir filled by hand now reads `ready: no`: re-run `sieval dataset download <name> --force` (#179, #183).
- **BREAKING — `args.api_base` next to `path` or `infer.checkpoint` is refused** before any engine starts, by `sieval run` and `--dry-run` alike. It used to be ignored by canonical dialects and to bypass the launched engine on `sglang_legacy`. Remove it to evaluate the launched engine (the #185 workaround is no longer needed), or remove `infer`/`path` to evaluate the endpoint. A top-level `api_base` still turns auto-serve off. `EvalSession` also refuses a configured `api_base` that differs from a realized deployment's (#189, #192).

## [0.10.1] - 2026-10-22

A patch release despite two breaking changes, because neither touches an
on-disk format: `meta.json`, `report.json` and the shard records read as
before, `IDENTITY_SCHEMA` stays 1, and a 0.10.0 result directory still resumes
(one retuned serving plan aside, below). What breaks is configuration (the
embedding endpoint must now be set) and the grader digest; a resume that sees a
changed grader digest regrades on the recorded inference, so no sample is
inferred again.

### Added

- **Per-rollout generation logprobs at `n > 1`.** `infer_args: {return_logprobs: true, top_logprobs: N}` used to be refused above `n: 1`; now every rollout's logprobs land in `ModelOutput.choice_logprobs`, one `RolloutLogprobs` per rollout in `texts` order, and the single-sequence fields stay `None`. Supported on `sglang_legacy` (each sample's own `meta_info`, and a reply with a sample count other than `n` is refused), `openai_completions` and `openai_chat` (streaming included). `google_genai` and `openai_responses` refuse it before any I/O. Old records decode with `choice_logprobs=None`. For dialect authors: an `OutputContract` defined outside SiEval needs a `choice_logprobs` rule, or building it raises (#171, #175).
- **`client_timeout: {connect, read, write, pool}`**, in seconds, wherever `max_retries` is accepted (a root model, top level or `args`, and an inline `grader` / `extractor`; a derived model is refused). It is a client setting: never sent in the request body and in no stage identity, so changing it resumes without a rerun or regrade. Defaults are 5 s connect and 600 s for the rest; an engine `sieval run` launched defaults to a 30 s connect. A model's `args.timeout` is still a request argument, not the client timeout (#169, #174).

### Fixed

- `qwen3-30b-a3b` SGLang `mem_fraction_static` drops from 0.90 to 0.87 on A100-80G bf16 and H100-80G bf16/fp8. At tp2×dp4, 0.90 left DP0 too little memory for SGLang's piecewise CUDA graph capture and the server OOMed at startup; that H100 configuration never came up at 0.90. The serving plan is part of the inference identity, so an earlier result for this model on these GPUs that used the recipe default (no hand-pinned value) now reads as a different inference: `--resume` refuses it, and a leaderboard shows it Pending (#168, #172).
- A request timeout's `error_msg` names the phase that timed out, e.g. `Request timed out. (timeout phase: connect)`; `error_reason` is unchanged (#169, #174).

### Changed

- **BREAKING — NL2SH-ALFA and T-Eval no longer default to an internal embedding endpoint.** NL2SH-ALFA (both readings) and T-Eval with `eval_thought=True` need both `SIEVAL_EMBED_API` and `SIEVAL_EMBED_API_KEY` set, and the task fails at construction if either is unset. T-Eval without `eval_thought` needs neither (#167).
- **BREAKING — the grader identity is keyed by file path within its code root, not by import name.** `identity.grader.modules` keys become file paths (`sieval/tasks/gsm8k_0shot_gen.py`, or `./…` for the task's own plugin package), and `identity.grader.task` becomes `<file key>:<qualname>`. Every plugin package the walk reaches is digested whole, whatever its name, namespace packages included. Within the task's own plugin package, absolute self-imports are normalised before hashing and a directory without `__init__.py` digests as having an empty one, so a renamed copy (such as sieval-plugins' `sieval_plugins__<task>__<variant>`) digests the same as the original. Grader digests rotate fleet-wide, built-in tasks included; `IDENTITY_SCHEMA` stays 1, and a resume of a 0.10.0 directory regrades on the recorded inference (#170, #173, #176).
- CI's change detection compares a push to `main` against the previous commit, so a re-run no longer fails on a stale default-branch name (#166).

## [0.10.0] - 2026-10-21

A minor bump for four breaking changes, all in on-disk or CLI-report contracts:
`manifest.json` is gone, every exit path finalizes `report.json` and
`anomalies.json` the same way, a resume compares stage identities instead of
config text, and `sieval infer` reports `engine_pid` instead of `handle_id`. The
theme is RFC #148: `meta.json` now records where a result directory came from,
and a resume reruns, regrades or refuses by which stage changed. Two native
provider dialects (Anthropic Messages, Google GenAI) and auto-started vendored
services land alongside.

### Added

- **`api_key_env: <VAR>`** reads a model's key from an environment variable, wherever `api_key` is accepted (root models and inline `grader` / `extractor`), on every dialect. Setting both is refused; an unset variable fails before any engine starts. Neither the value nor the name is in any identity, so rotating a key or switching forms resumes without a rerun (#148, #163).
- **Per-stage resume.** `--resume` (in place) and `--resume DIR` / `runner_config.resume` (start from another, possibly read-only, run of another task) compare the four stage identities: changed data or prompt reruns those samples, a changed grader regrades on the recorded inference, a changed inference or an unknown stage it would reuse is refused (#157).
- `Task.grader_args()`: task arguments folded into the grader identity, read after `setup()`; a task excludes arguments that cannot change a verdict via `GRADER_ARGS_EXCLUDED` (#157, #158).
- **Stage identities and run history in `meta.json`.** `identity` (schema 1) holds `data`, `prompt`, `inference` and `grader` digests — the inference digest folds in what each sample was actually sent, the grader digest walks the task's MRO, its static imports and plugin packages, and records each judge's model, version, sampling and prompt (never its `api_base`). `runs[]` is append-only, and `meta.json` is rewritten atomically on every run (#150, #154).
- **`dialect: anthropic_messages`** — native Anthropic Messages JSON and SSE, with explicit capability admission, request auditing, replay-safe extended-thinking continuations, and refusals lifted as scoreable terminal outcomes. `max_tokens` is required (#145).
- **`dialect: google_genai`** — native Gemini `generateContent` (`v1` / `v1beta`): streaming, function and hosted tools, thinking, logprobs, seeds, opaque continuation. Google enforces model limits itself, so a provider 400 is the error and a gateway alias skips nothing; a YAML-bound model takes reasoning and logprobs as supported, while tools, structured output, images and continuation still fail reconciliation with `model_outcome_missing` until Google model profiles exist (#147, #153, #156).
- **SiEval starts the services it vendors.** A task declares them in `Task.services`; the ten families that post to `SIEVAL_CODE_EVAL_API` declare `code-eval`. `sieval run`, `sieval eval` and `sieval leaderboard run` start each declared service whose endpoint variable is unset — once per run, on a free port, stopped when the run ends. The started evaluator grades **without a sandbox** and warns so; point the variable at a containerized endpoint to avoid it. Running it with SiEval's own interpreter needs the new `code-eval` dependency group. `identity.grader.services` records each service as `vendored` (commit, code digest, interpreter runtime) or `external` (#155).
- SIGTERM stops `sieval run` and `sieval eval` as Ctrl+C does; exit 143 (#158).
- Google `request_params` record `no_effect` for a thinking budget or summary the reply shows no sign of (#158).

### Fixed

- `effective_config.yaml` and `infer_plans.yaml` write every `api_key` / `authorization` value as `<redacted>`; rerunning such a file is refused until the key is supplied again (#163).
- A resume's `runs[].config` in `meta.json` showed a changed `api_key` by value; it now shows `<redacted>` (#163).
- A `--resume DIR` run killed before `meta.json` recorded it now resumes on the same command, instead of being refused as a run of unknown version. The copy writes `.copying` first and removes it once the run is recorded; the same `--resume DIR` copies again, and `--resume` alone refuses it (`UnfinishedCopyError`) (#162).
- An `.idx` outside a `<iteration>/<stage>/` directory named for a `TaskStage` is neither loaded nor counts as a started run (#162).
- A directory holding shards counts as started whatever `meta.json` says: a fresh run refuses it instead of adopting its samples, and a resume without a usable `meta.json` (a killed v0.6 run, including the latest `outputs/<task>/<timestamp>`, no longer skipped) is refused by the version gate (#160).
- A run stopped mid-way keeps every finished sample: the saver flushes on every exit, samples still in the storage stream are drained to disk, and a failed or cancelled flush re-queues its batch instead of dropping it (#154, #158).
- A run interrupted before every sample passed `preprocess` resumes instead of refusing on `data`; a refused resume appends no `runs[]` entry (#158).
- A fast resume that finds `report.json` from a run that never ended finalizes again instead of reusing it; refinalizing a run whose `end_run` failed writes `anomalies.json` (#154, #158).
- Atomic writes use a unique temp file with fsync, and create `report.json` and `meta.json` as `0o666 & ~umask`, not `0600` (#154, #158).
- The grader identity covers patch packages and whole plugin packages, including modules loaded with `importlib` (#154, #158).
- A resume with another model regrades the recorded inference, and is refused if it would infer any sample (#158).
- The inference requests digest keeps only the request body and a normalized stream flag, so Google's model path or a gateway prefix no longer moves it (#154).
- Google usage: `output_tokens` includes thoughts and `input_tokens` the tool-use prompt, so `reasoning_tokens` is a breakdown of its parent; Google's `error.message` is appended to the HTTP error, so a failed sample's `error_msg` names the reason (#147, #156).
- Google's request envelope is marked explicitly, not detected by a `path` key (#158).
- A bad code-eval copy or interpreter fails before any engine starts; service logs move to `logs/services/<name>/` (#158). LiveOIBench refuses an evaluator whose `/languages` lacks `cpp`, and fails a rollout that could not compile for want of `g++` instead of scoring it 0 (#155).
- `SIEVAL_JUDGE_MODEL_REF` is validated when a runner is built and unmatched roles are warned about; `tunedModels/` is stripped like `models/` (#154, #158).
- `sieval run` no longer collides with an `infer start` of the same model; every handle write goes through one locked transition, and a pending handle stays held while any of its engines is alive (#149, #155).
- The resume benchmarks seed their result directory with a real run, so the `benchmark` gate and `tests/performance/test_resume_speed.py` pass again after per-stage resume; each resume test now asserts it re-infers only the missing samples (#161).

### Changed

- **One resume option, `--resume [DIR]`**, on `sieval run`, `sieval eval` and `sieval leaderboard run`. `--resume` resumes each task in place; `--resume DIR` starts each task from `DIR/<task>`, as `--resume-from DIR` did. A `DIR` that is the run's own directory resumes in place instead of being refused. YAML: `runner_config.resume` (`true` or a task directory). Python: `TaskRunnerConfig.resume` and `resume=` on `EvalSession` / `arun_session` / `run_session`. `resume` never enters `runs[].config` (#164).
- **BREAKING — `manifest.json` is removed.** A sample's state is its latest shard record, found through `.idx`; read per-sample status from the `.idx` columns or the record's `error_*` fields (#159).
- **BREAKING — every exit path finalizes the same way.** `report.json` gains a `sieval` block (`total`, `final`, `failed`, `anomalies`) that decides a fast resume; `anomalies.json` covers every iteration and loses `summary` and its timestamped backups; `runs[].rules_hash` names the rules applied (#159).
- **BREAKING — a resume compares stage identities, not config text.** `effective_config.yaml` and `infer_plans.yaml` no longer refuse a resume and are audit records; `gate_resume_identity` and `_append_resume_note` are removed, and YAML headers keep only the first run's provenance. The version-series gate stays (#150, #157).
- **BREAKING — `sieval infer start/list/show/stop` JSON reports `engine_pid` instead of `handle_id`.** Handle files use `owner_pid`/`engine_pid` (old `pid`/`handle_id` files still load and are rewritten on the next transition). `sieval run` keeps its handles under `~/.sieval/handles/run-<pid>/`. Engine logs move to `<result_dir>/logs/<model>/<role>.log` for `sieval run` with a result_dir, else `~/.sieval/logs/<model>/<role>-<deployment_id>.log`, pruned at launch to the last N per model and role (`--keep-logs` → `SIEVAL_KEEP_LOGS` → 3; 0 deletes on stop; negative keeps all) (#149).
- **Behavior change — `n_truncated` counts every interrupted output**, not just budget stops: Google `MAX_TOKENS`/`CONTINUATION` and candidate policy stops (`SAFETY`, `RECITATION`, …), and Anthropic `refusal` and context-window stops. A new per-choice `finish_reason_sources` records which. Anthropic runs that refuse show higher `n_truncated` than before — not a regression. The rule prose changed, so `rules_hash` rotates fleet-wide to `2c440347324b1edb` (#145, #147).
- `meta.json` records `config` (the session's `effective_config.yaml`) and `runs[].id`, a run ID sortable by start time; the leaderboard scanner reads them instead of walking up the filesystem (#159).
- A failed write of `meta.json` or `report.json` now fails the task (#150). A task named `logs` is refused: `<result_dir>/logs/` is reserved (#155).
- `google_genai` no longer validates Gemini limits by model name: unsupported thinking levels and budgets get Google's own 400, Gemini 3 `candidateCount > 1` is allowed, and Gemini 3 `temperature`/`top_p`/`top_k` are forwarded and recorded (#153, #156).
- User-visible dialect and capability errors describe current behavior instead of citing PR numbers (#146).
- Agent configuration is harness-neutral: `AGENTS.md` is the instruction source of truth with a generated rule map, and skills live under `.agents/skills/` (#144).

### Deprecated

- `--resume-from`, `runner_config.auto_resume` / `resume_from`, the matching `TaskRunnerConfig` fields and the `resume_from=` argument map to `resume` and warn once. An alias that disagrees with `resume` is refused. Removed next release (#164).

### Docs

- Contributor docs say bare `ty check`, which also checks `tests/`, as CI does (#149).

## [0.9.0] - 2026-09-11

A minor bump for four breaking changes, none of which raise on an old input: a
`report.json` key unification, a config-format change where a dialect must now
be named rather than inferred, a request-audit contract that only an out-of-tree
dialect can notice, and two new `ci95_units` rules. The largest theme is
**execution-graded evaluation** — text-to-SQL, shell, C++ and multi-language
code now run and are judged by what they produce, which is what most of the new
infrastructure exists to support.

### Added

- New benchmark tasks & datasets:
    - BFCL v3 (single-turn) — `bfcl_v3_{non_live,live}_0shot_gen` and their `_fc` twins over 3,641 rows, sieval's first native-function-calling protocol. `_fc` is a new variant word: it changes which model capability is exercised, so Prompt and FC are separate tasks the way BFCL's own leaderboard reports them side by side. Multi-turn is not implemented (#143).
    - LiveOIBench — 380 of 403 informatics-olympiad problems graded in C++ with IOI-style subtask partial credit and ranked against the contests' real human contestants. The 23 interactive problems are excluded rather than scored zero, so numbers are **not** comparable to the paper's 403-problem table (#121).
    - Ag-LiveCodeBench-X — LiveCodeBench v5's stdin/stdout subset made language-agnostic, with `language` a required task argument because the benchmark measures a different thing per language (#123).
    - QuoteBench — 56 Bash tasks graded by exact final program state, shipped as **two tasks** because `raw` and `nested_shell` are two command-path contracts, and the paper's finding is that they reverse the order of 5 of 26 model pairs (#140).
    - NL2SH-ALFA — natural language to Bash, execution-graded, as an unqualified task and a `_parse` twin; the gap between the two readings reaches 32% on small models (#139).
    - MultiPL-E — HumanEval in 24 languages and MBPP in 23, with the chat task grading the model's own copy of the prefix, as upstream does deliberately (#138).
    - Spider 1.0 — sieval's first in-process SQL execution substrate, with the hardened reading carried by the unqualified task and the delta measured at 99.903% verdict parity against upstream (#124).
    - Spider 2.0-lite — all 547 questions over three engines; a credential-less run caps near 24.7%, so a per-backend breakdown always ships beside the headline (#125).
    - WikiSQL — upstream's own logical-form protocol, so no model-authored SQL is executed; the grader is anchored on upstream's shipped example predictions (#122).
    - MATH-Perturb — 279 Level-5 problems each under simple and hard perturbation, promoted to `stable` on a measured deepseek-math-7b-rl alignment run (#130).
    - SysBench — 500 Chinese 5-turn sessions, LLM-judged (#103).
    - SciTaRC — composite QA over raw LaTeX tables (#119).
- **Every metric that can carry an interval now carries its own** — `<metric>_ci95`, with a new nested `ci95_units` object saying which population each is clustered on. A headline interval now reaches 52 of 58 reports, and five new population keys ship (`n_versions`, `n_problems_wo_critical_thinking`, `n_subjects`, `n_subsets`, and `n_problems` on SimpleQA-Verified). Purely additive: `score_ci95` and `n_problems` keep their spelling and their values, verified over 3,216 paired emitter comparisons (#126).
- `ifeval` / `multi_if` / `ifbench` `_fixed` variants — seven repaired constraint checkers across the family, each with a quantified score delta (#104, #105).
- `report.json` gains `n_truncated` + `n_scored_rollouts` on every `gen` task, injected by the **runner** so a task cannot report zero by having forgotten to look. Reported as a pair, because the count alone is unreadable (#113).
- `filter` gains composite keys, derived (`callable`) keys, a `values_file`, and a `require_all` flag — each pinned into `effective_config.yaml` by a provenance digest that participates in the strict `--resume` comparison (#106).
- OpenAI Responses API dialect (#141).
- `TaskRequirements.function_tools`, so a task can demand the tools API and be rejected at construction; `ModelOutput.tool_calls` now forwards through the legacy bridge, which is what makes the declaration satisfiable (#143).
- `DEFAULT_REQUEST_TIMEOUT` is declared instead of inherited — openai's SDK and `httpx` disagree by 120x on the default, so a dialect's connection family used to decide how long a generation could take. No behavioural change today; a trap defused ahead of the first native transport (#112).
- Repeated rows record which copy they are, both in the dataset and per sample (#114).
- `iheval` records carry a per-row `key`; `extra` previously named only a cell, so two rows of one cell produced byte-identical records (#111).
- `sysbench` reports every breakdown rate's denominator, and counts what it used to drop (#110).
- `sieval infer start` exposes the readiness budget on `run` (#135).

### Fixed

- **IFBench stopped scoring a biased subset when its NLTK corpora are missing.** `nltk.download` defaults to `raise_on_error=False`, so offline the import completed as if the data were there and the absence surfaced one `LookupError` at a time — landing those samples in `fails` while `denominator_policy: judged` scored the remainder. The published number was computed over the subset whose constraints never touched NLTK (#109).
- A broken grader no longer reads as a wrong answer (#131).
- One task's crash no longer cancels the rest of the batch — a single task raising used to take every sibling runner down with it, losing even tasks that had already finished computing their reports (#117).
- `t_eval_before_calling_0shot_gen` omits an axis with no samples behind it instead of writing `null`, and reports `n_graded` / `n_parsed` so an absent axis can be read (#116).
- A missing split is reported from every dataset transform, not just `filter` (#108).
- A `--resume` no longer aborts on a field explicitly declared non-matching (#137).
- A deploy that never becomes ready says why (#134); a hardware key matches when the GPU reports no memory size (#133).
- Deterministic request seeds are dialect-aware (#118); legacy model provenance is stable (#132).
- A timeout is read off the message prefix rather than by substring match (#142).

### Changed

- **BREAKING — the LLM-judged family's grader-parse metric is unified to `n_grader_unparsed`**, replacing four spellings across five tasks. A consumer reading an old name gets a **missing key**, which reads as "not reported" rather than erroring. `judge` is now confined to upstream contract names and prose, never a record field or metric key (#103).
- **BREAKING — SysBench `ssr` changes meaning under an unchanged key.** It is now the paper's mean normalised count of *consecutive* fully-satisfied turns from a session's start; the old reading reported only the final term and ran ~20 points low. **Same key, different number** — a consumer diffing an old `report.json` against a new one sees a silent 20-point jump, not a missing key. SysBench never shipped a run, so no published sieval number is invalidated (#103).
- **BREAKING (config format) — engine identity no longer selects the request dialect.** `infer.backend: sglang` no longer activates the native `/generate` bypass. A `type: gen` config that relied on the implicit native path must declare `dialect: sglang_legacy` explicitly. Migration is guarded, not silent: the omitted-dialect case raises pre-I/O and names both options (#120).
- **BREAKING — the dialect request-audit contract is source-bound.** `consumed(path, *wire_evidence)` now **requires** evidence, `PreparedRequest.consumed_paths` / `.passthrough` are gone, and `body` is recursively frozen. Both shipped dialects were migrated; a third-party dialect implementing `prepare()` will not load unmigrated (#129).
- **BREAKING for a strict consumer of `ci95_units`** — two rules are now enforced at report-write time: every entry's value must be a population count (`n_…`), and two metrics sharing one interval must publish the same number within 0.005 points. `metric_interval` also raises on a non-count `unit` before it estimates anything, because the corrupted rate would otherwise reach disk presented as a percentage (#126).
- `vendor/code-evaluator` gains four execution sources — C++ (`liveoibench`), `agnostics`, `quotebench`, and a declarative language table backing `cpp` / `bash` / `perl` for MultiPL-E — plus its first stateful route (`POST /shell-evaluations`) and a new `GET /languages` probe, called at `setup()` before any inference so an unsupported language cannot burn a full generation budget and report `pass@1 = 0`. The three existing executors are untouched, so no existing task's grading moves.
- CI's test step cut from 4m41 to 2m07 (#107).

### Docs

- Recipe comments trimmed to what they have to carry (#136).

## [0.8.0] - 2026-08-14

A minor bump, and a wide one: the on-disk record shape, several `report.json`
keys and the infer recipe schema all changed, so **a run started under 0.7.x
cannot be resumed under 0.8.0** — start those fresh. Reported scores are
unchanged everywhere except the two places called out below.

### Added

- New benchmark tasks & datasets:
    - AGIEval v1.1 — all 21 human-exam subsets (19 MCQ + 2 math cloze, 7,272 problems), upstream's two-stage 0-shot protocol, with subset selection via `group` / `subsets` (#67).
    - IHEval — instruction-hierarchy benchmark (18,998 rows, 9 subtasks × 3 settings); headline is the *conflict* aggregate, with reference/aligned and the signed + absolute diffs reported beside it (#92).
    - Multi-IF — sieval's first multi-turn task: 4,501 three-turn conversations across 8 languages, graded by upstream's own multilingual IFEval fork (#80).
    - Inverse IFEval — 1,012 counter-intuitive instruction-following prompts across 8 challenge types, zh/en, LLM-judged (#91).
    - AdvancedIF — 1,645 expert-written prompts with human-curated rubrics. Needs an operator-staged upstream checkout (`SIEVAL_ADVANCED_IF_SRC`); the judge prompts are not redistributable here (#79).
    - ComplexConstraints — rubric-judged complex constraint following (#78).
    - GSM-Plus — every GSM8K test problem rewritten under 8 adversarial perturbations, 10,552 rows (#69).
    - GSM1k — Scale's held-out GSM8K replication, 1,205 rows, as a prompt-exact base/chat pair (#76).
    - UGMathBench — 5,061 problems × 3 randomized versions, EAcc headline, shipped as `ugmathbench_0shot_gen_fixed` (#68).
    - PlatinumBench — 5 math 0-shot tasks over the cleaned subsets; all 120 published math cells of the paper's Table 3 reproduce (#65).
    - MathArena BRUMO / SMT / CMIMC / Apex / Apex Shortlist 2025 — five more final-answer competitions, validated against upstream's published outputs (#73).
    - SciCode — research-coding, 65 problems / 288 tested sub-steps, scored through the code-eval service (#42).
- Uniform stage-output protocol — `preprocess` / `postprocess` / `feedback` return `PromptRecord` / `PredictionRecord` / `JudgementRecord` across **40 of 40** registered tasks, so any sample's prompt, prediction, ground truth and verdict read the same way without a per-task branch. `report.json` metrics verified unchanged by 8,400+ randomized differential trials (#60, #62).
- Shared sampling metrics — `pass@k`, `pass^k`, `avg@n`, `maj@k` (math only), `self_consistency`, `n_unextracted` and `n_short`, rolled out to every sampling task; `pass@k` and `pass^k` are meant to be read as a pair (#88, #89).
- `score_key` + `denominator_policy` on every task report, with a preflight gate — 21 of 49 report-bearing modules had never declared them (#93).
- `TaskMeta.reference_kind` (`value` / `procedure`) plus a `missing_reference` anomaly rule, so a judgement carrying no reference says *why* (#95).
- Run directories record which task produced them — `meta.json` gains an optional `task` block (name, dataset, eval mode, shot count, tags, status), and a new `gate_resume_identity` refuses to resume into a directory another task wrote (#57).
- Rebuilt provider-neutral model binding plane (RFC #25) — capability-based model IR, dialect and transport seams under `sieval/core/models/` (#45), with follow-ups splitting `model.py` by lifetime (#99), giving duplicated private primitives one owner (#98) and sharing auxiliary model-role resolution on `Task` (#97).
- Per-call token breakdown on disk and in `profile.json` — `reasoning_tokens`, `cached_tokens`, `accepted`/`rejected_prediction_tokens` and `reported_total_tokens`, each `int | None` so an absent key means unreported and a present `0` is a real measurement (#101).
- Infer recipes split into hardware and capability layers, so a base checkpoint no longer inherits instruct-only serving params; `sieval infer start` gains `--model-type chat|gen` (#59).
- Task names accept an optional trailing variant segment (`<task>_<N>shot_<mode>[_<variant>]`), so an upstream-faithful port and a corrected one can coexist. The unqualified name always means "what upstream measures"; `_fixed` requires a quantified score delta (#68).
- `pdm.lock` version drift is enforced, not just documented — `check_deps` fails on a version change no requirement change asked for, with a `lock-drift` pre-commit hook (#64).
- The grader's reply is persisted on every LLM-judged attempt, so `judge_unparsed` counts have an artifact behind them (#51).
- Grader spend now appears in `profile.json`; the runner recovers grader calls from the judgement record (#60).

### Fixed

- Resuming no longer raises `KeyError: 'prediction'` on samples whose extraction failed — 39 call sites across 38 tasks, plus a `check_record_key_access` preflight gate. The failure was invisible until the one moment it cost a whole run (#70).
- `theoremqa_kshot_base_gen` no longer executes model output: upstream's bare `eval()` is replaced with a bounded AST allowlist walk. Score impact measured at zero over 706 expressions (#83).
- `gsm8k_0shot_gen` / `hendrycks_math_kshot_base_gen` no longer execute model output — both of DeepSeek-Math's reachable execution paths are closed, guards shared with the UGMathBench grader. Score impact zero across 12,638 gradings (#84).
- A failing CLI command prints a result under `--output json|yaml` instead of nothing; all 15 registered commands now funnel errors through `render()`, and `sieval dataset download` gains `-o/--output` and a result payload (#85).
- `--resume` strict-match aborts say what actually differs, instead of reporting "whitespace / formatting only" while aborting; a cross-version resume now names the version (#87).
- `mmlu_kshot_clp` / `cmmlu_kshot_clp` / `drop_kshot_gen` / `openbookqa_kshot_gen` abort when the few-shot split cannot supply `n_shot` exemplars, before any inference spend, instead of silently rendering fewer (#57).
- `ugmathbench_0shot_gen_fixed` reads predictions with a case-preserving LaTeX parser — **scores move +0.2 pp**; 20 problems fixed, 0 verdicts moved right-to-wrong over 11,424 regraded rows (#90).
- LiveCodeBench uses upstream's per-case timeout rule rather than a whole-suite timeout (#66).
- Usage totals are computed as prompt + completion, and bad builder defaults are rejected at bind time rather than on first `meta()` (#100).
- `get_task_class()` resolves subpackage-hosted tasks, which previously raised `KeyError` from `sieval task show` (#57).
- Two perf gates no longer flake on a gen2 pause or the cyclic collector (#96, #102).

### Changed

- **BREAKING — infer recipe schema.** The flat `profiles[hardware][precision][framework]` bag is split into `hardware[...]` and `capabilities[instruct|base][...]`; the loader **rejects** a `profiles` key with a migration error. `resolve_profile` is replaced by `resolve_hardware_profile` + `resolve_capability_profile`. Resolved gpt-oss params keep identical content but change key **order**, and `infer_plans.yaml` is compared byte-for-byte under `--resume` — which is what makes this a minor bump (#59).
- **BREAKING — the few-shot knob is renamed `k` → `n_shot` on 13 tasks.** `k` meant both a few-shot exemplar count and a pass@k rollout count. Any YAML with `args: {k: N}` on a `*_kshot_*` task must become `args: {n_shot: N}`; the constructor raises rather than silently ignoring the old spelling. Enforced by a new `check_task_shot_knobs` preflight check (#57).
- **BREAKING — `pass@<k>` report column renamed `pass@k`, and `avg@k` renamed `avg@n`.** A run at `k=4` used to emit a `pass@4` key; the budget is now reported once as the `n` / `k` fields. `score` and `pass@1` are unchanged in name and value; a stored leaderboard row keyed on `pass@4` no longer matches (#89).
- **BREAKING — `ChatModel.as_type()` / `GenModel.as_type()` are removed.** Reconcile a target `RuntimeBindingPlan` and use `Model.with_dialect()` for cross-dialect rebinding (#45).
- **BREAKING — `sample_fraction` / `sample_seed` / `sample_by` are removed from `mmmlu_kshot_clp`.** The task's private stratified sampler is replaced by `Dataset.stratified_sample`, which gains a `fraction` budget. Migrate as a dataset `operations:` entry, not task `args:`. **The sampled rows change** — the two samplers seed independently, so only ~10% of rows overlap at `fraction=0.1` (#75).
- **BREAKING — resuming into a result directory produced by a *different* task now aborts** with `ResumeIdentityError`, where it previously handed the second task the first task's report, having evaluated nothing (#57).
- **BREAKING (on-disk records)** — result directories written by 0.7.x hold the old feedback shape and cannot be re-reported by the new `report()`. The resume version gate rejects a 0.7.x → 0.8.x resume with a version message (#60, #62).
- `anomalies.json` is backed up and regenerated on the next run of every task: the rule set grew with `extraction_failure` and `missing_reference`, which rotates `rules_hash` fleet-wide. Visible, harmless (#60, #95).
- Class resolution and model-type derivation move to a new canonical `sieval.cli.resolution`, so the infer CLI no longer imports the eval session sideways (#86).
- The unrequested `pdm.lock` drift from `d805418a` is reverted — 71 packages back on their exact pre-RULER versions, including the CUDA 12 torch tree (#63).
- `sieval/core` is over the 70% mutation bar module-wide (#81); CI now runs integration + acceptance tests (#56).

### Docs

- New `docs/guide/metrics.md` — `report.json` had no documentation at all before this. Covers every key, when each appears, the pairs that must be read together, and the `pass@<k>` → `pass@k` migration (#89).
- The record protocol is scoped to both sides of the contract (#82).

## [0.7.0] - 2026-07-30

### Added

- New benchmark tasks & datasets:
    - RULER — NVIDIA long-context benchmark: datasets + 0-shot generative tasks, with upstream-aligned `string_match_all` / `string_match_part` scoring (#11).
    - Humanity's Last Exam (HLE) — dataset + 0-shot LLM-judge task (#43).
    - BrowseComp — dataset + 0-shot LLM-autorater-graded task (#40).
    - SimpleQA Verified — dataset + 0-shot LLM-autorater-graded task; sieval's first autorater-graded benchmark, headline metric F1 (#38).
    - AA-LCR — dataset + 0-shot LLM-equality-checker-graded task (#44).
    - HMMT Nov 2025 — MathArena-aligned, validated against MathArena's published outputs (#50).
    - MATH (Hendrycks) — full dataset + DeepSeek-Math-aligned base-model task (#31).
    - C-Eval — dataset + few-shot base-model task (#15).
    - ARC-Easy / ARC-Challenge — datasets + PPL and CLP tasks (#36).
    - HellaSwag — dataset + few-shot PPL task (#34).
    - MMMLU — dataset + k-shot CLP base-model task (#30).
    - MMLU — few-shot base-model CLP task, alongside the existing 0-shot generative one (#33).
- Per-record sieval version provenance — every stage record is stamped with the producing version, and `report.json` gains a distinct, semver-sorted `sieval_versions[]` so single-version vs blended runs are visible at a glance; an unstamped scored record surfaces as the `"unknown"` sentinel (#37).

### Changed

- **`--resume` version-compatibility gate** — `--resume` now refuses to resume across an incompatible sieval version series (major post-1.0, minor under 1.0) or a dev/local-build mismatch, and is fail-closed on a missing or unreadable `meta.json`. Exact-match is checked first, so resuming your own build (including dev builds) is never blocked; within a compatible series resume stays allowed and is made auditable via the per-record provenance above — **functional** compatibility is guaranteed, not bit-identical numbers. `meta.json` is now written at run start (create-if-absent), recording the run's originating version. **Breaking (one-time transition):** a run interrupted under a pre-gate version never wrote `meta.json` and so cannot be resumed under the gate — start it fresh (#37).
- CMMLU reclassified from PPL to CLP eval mode, with the task, class, and file renamed to match; the scoring pipeline is byte-identical and scores are unchanged (#32).
- The code-evaluator is now vendored in-tree under `vendor/code-evaluator` instead of a git submodule, so a plain clone of sieval is self-contained. Adds clearer checker mismatch messages, opt-in float tolerance, and SciCode support (#41).

### Fixed

- `sieval[hle]` was uninstallable — `pyproject.toml` declared the `hle` extra but `pdm.lock` never locked the group, so installing it failed with `Requested groups not in lockfile: hle` (#55).
- Dataset subpackage exports are now attributed per module in the generated stub, matching `tasks/`; a stub that attributed an export to the wrong module previously shipped unnoticed, since the existing guards compared only export names (#54).
- SimpleQA Verified now counts pipeline failures as `NOT_ATTEMPTED` in the F1 aggregation rather than silently skewing the score (#39).
- `check_layer_imports` now enforces the cross-package half of the import policy: a relative import that escapes its own package (level ≥ 2) is flagged with the resolved absolute module offered as the fix, and the private-access carve-out is narrowed from `level > 0` to `level == 1` (#46).
- Test isolation fixtures now move a registry and its module cache as a unit behind one shared helper — clearing only one half made registration silently no-op or tripped the duplicate-name guard (#53).
- The T-Eval before-calling task now declares `deps_group="t-eval"`, so `sieval task list` reports it and the pre-run readiness check warns when the extra is missing, instead of failing later with a raw `ImportError` (#35).
- Resume test fixtures now stamp `meta.json` as a real run does, and a dataset perf test that still called the pre-#7 `Dataset.select()` was updated to `slice()` (#55).

### Docs

- README and CLAUDE.md synced with the current task/dataset registry (#35).

## [0.6.0] - 2026-07-06

### Added

- New benchmark tasks & datasets:
    - GSM8K — 8-shot base-model task (#1) and DeepSeek-Math-aligned 0-shot chat-model task (#29).
    - TheoremQA — k-shot base-model task (#3).
    - HumanEval — 0-shot base-model task (#6).
    - CMMLU — few-shot base-model task (#10).
    - MBPP — few-shot base-model task (#12).
    - IFBench — few-shot base-model task (#13).
    - LiveCodeBench — few-shot base-model code-generation task (#14).
    - OpenBookQA — k-shot generative task (#19).
    - AIME 2026 and HMMT Feb 2026 — MathArena-aligned (#16); HMMT Feb 2025 and IMO-AnswerBench (#22).
    - CLP — eval mode and naming category (#23).
- `SglangGenModel` — echoed-input logprobs via the SGLang `/generate` endpoint (#21).
- `stratified_sample` dataset op (#7).
- Dataset source integrity: pinned HF revisions and checksummed URL datasets, enforced in preflight (#8).
- `--resume` now tolerates throughput-only (scheduling) config diffs (#4).
- GitHub Actions CI pipeline and import-time dependency hardening (#2).

### Fixed

- IMO-AnswerBench: normalize during answer extraction, verbatim grader; promoted to stable (#28).
- Pass the gold answer first to `math_verify.verify` (#18, #20).
- Dataset integrity check compares on-the-wire bytes so gzipped responses are not falsely flagged (#17).

### Changed

- Renamed the `select` dataset op to `slice` (#7).
- Sanitize CI check now detects hardcoded absolute paths and scans only tracked files (#5).

## [0.5.0] - 2026-05-06

Initial public release.

### Tasks (11)

Mainstream benchmarks registered in `sieval/meta/index.json`:

- AIME 2024 / 2025 (math competitions)
- DROP (reading comprehension)
- GPQA-Diamond (graduate-level science MCQ)
- HumanEval (Python function synthesis)
- IFEval (instruction following)
- LiveCodeBench code generation (contamination-free coding)
- MATH-500 (advanced math)
- MMLU (multi-domain knowledge MCQ)
- MMLU-Pro (harder MMLU variant)
- T-Eval before-calling (tool-use planning)

### CLI

- `sieval run` / `sieval eval` — run a leaderboard YAML or single-task eval.
- `sieval infer` — start / stop / inspect local inference services (vLLM, SGLang).
- `sieval leaderboard report` — cross-run model × task score matrix.
- `sieval leaderboard list` / `run` — enumerate and execute leaderboard YAMLs.
- `sieval task list|show` / `sieval dataset list|show` — registry discovery.
- `sieval dataset download` — fetch datasets to local cache.

### Eval engine

- Async staged execution engine with sharded persistence.
- Multi-task runner for batch evaluation.
- Strict `--resume` matching (start-fresh or match-invocation, no force-overwrite).
- Bounded retries on failed samples, auto-resume across iterations.
- I/O & stage profiler; iteration / rollout level anomaly detection.
- `pass@k` for code benchmarks.
- Per-result `effective_config.yaml` and `infer_plans.yaml` for reproducibility.

### Determinism

- `deterministic: true` YAML flag + `--deterministic` CLI on `sieval run`, `sieval eval`, `sieval leaderboard run`, `sieval infer start`.
- Pins engine-level batch-invariant kernels (vLLM `VLLM_BATCH_INVARIANT=1`, SGLang `--enable-deterministic-inference`) and injects `seed=0`.
- `meta.json` records the deterministic state.

### Inference

- Local backends (vLLM, SGLang) with recipe-driven auto-resolve.
- Auto DP, unified resolve, fp8 profiles.
- Recipes: Qwen2.5 / Qwen3 / gpt-oss families with H100 / H200 profiles.
- Graceful shutdown (process-group kill prevents orphan GPU processes); STOPPING phase prevents Ready→NotReady regression during stop.

### Leaderboard

- YAML schema supports a top-level `alignment: {card: <path>}` block for user-authored TR-aligned reference cards.
- `sieval leaderboard report` auto-annotates cells with `(Δ<signed> <glyph>)` when a run's `effective_config.yaml` cites an alignment card; tolerance + IEEE-754 slack.

### Registries

- `sieval/meta/index.json` (schema v1) — task / dataset registry, auto-generated via `scripts/sync_meta_index.py`.
- `@sieval_task` / `@sieval_dataset` decorators with `TaskMeta` / `DatasetMeta` schemas.
- AST-based lazy discovery in `sieval.tasks` / `sieval.datasets`.

### Quality

- Layer-boundary import enforcement (pre-commit + preflight).
- Project-wide preflight (`scripts/check_preflight.py`): links, deps, tasks, datasets, imports, examples, meta-index sync, version.
- Tooling: `ruff`, `ty`, `mypy strict`, `pytest`.

[0.23.0]: https://github.com/scitix/sieval/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/scitix/sieval/compare/v0.21.1...v0.22.0
[0.21.1]: https://github.com/scitix/sieval/compare/v0.21.0...v0.21.1
[0.21.0]: https://github.com/scitix/sieval/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/scitix/sieval/compare/v0.19.1...v0.20.0
[0.19.1]: https://github.com/scitix/sieval/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/scitix/sieval/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/scitix/sieval/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/scitix/sieval/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/scitix/sieval/compare/v0.15.7...v0.16.0
[0.15.7]: https://github.com/scitix/sieval/compare/v0.15.6...v0.15.7
[0.15.6]: https://github.com/scitix/sieval/compare/v0.15.5...v0.15.6
[0.15.5]: https://github.com/scitix/sieval/compare/v0.15.4...v0.15.5
[0.15.4]: https://github.com/scitix/sieval/compare/v0.15.3...v0.15.4
[0.15.3]: https://github.com/scitix/sieval/compare/v0.15.2...v0.15.3
[0.15.2]: https://github.com/scitix/sieval/compare/v0.15.1...v0.15.2
[0.15.1]: https://github.com/scitix/sieval/compare/v0.15.0...v0.15.1
[0.15.0]: https://github.com/scitix/sieval/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/scitix/sieval/compare/v0.13.2...v0.14.0
[0.13.2]: https://github.com/scitix/sieval/compare/v0.13.1...v0.13.2
[0.13.1]: https://github.com/scitix/sieval/compare/v0.13.0...v0.13.1
[0.13.0]: https://github.com/scitix/sieval/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/scitix/sieval/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/scitix/sieval/compare/v0.10.2...v0.11.0
[0.10.2]: https://github.com/scitix/sieval/compare/v0.10.1...v0.10.2
[0.10.1]: https://github.com/scitix/sieval/compare/v0.10.0...v0.10.1
[0.10.0]: https://github.com/scitix/sieval/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/scitix/sieval/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/scitix/sieval/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/scitix/sieval/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/scitix/sieval/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/scitix/sieval/releases/tag/v0.5.0
