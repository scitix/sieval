# Configuration

## YAML Format

SiEval uses YAML files for batch evaluation. A config defines models, datasets, tasks, and runner options.

A key repeated within one mapping is an error on every entry point, before
anything starts. Keys a merge (`<<: *anchor`) brings in may still be overridden.

```yaml
result_dir: "./outputs/my-eval"

runner_config:
    concurrency_limits:
        infer: 128
    max_iterations: 3
    resume: false

models:
    base_model:
        name: "gpt-3.5-turbo-instruct"
        type: "gen"
        args:
            max_retries: 3
            concurrency_limit: 128
            temperature: 0.0

    # Derived model — inherits base and adds a local cap under base's 128
    math_model:
        base: base_model
        args:
            concurrency_limit: 64

datasets:
    gsm8k:
        class: GSM8KDataset
        path: "openai/gsm8k"

tasks:
    gsm8k_kshot_base_gen:
        class: GSM8KFewShotBaseGenTask
        dataset: gsm8k
        model: math_model
        args:
            n_shot: 8
        # infer_args:                  # per-task inference parameter overrides
        #     max_tokens: 512
```

### Key Concepts

- **Model derivation**: `base: parent_model` inherits request defaults and
  shares the root deployment, connection pool, and limiter hierarchy
- **Model kind**: normalized task input requirements determine one legacy kind
  per deployment root; YAML `type: "chat"` / `type: "gen"` is a checked
  compatibility assertion, and every config sharing that root must agree
- **Dialect rebinding**: the composition layer reconciles a target runtime plan
  and uses `with_dialect()` to reuse a compatible root pool; a model never
  invents or converts that plan locally
- **Quota allocation**: `concurrency_limit` in `args` adds a local cap while
  retaining the root's shared cap. A root on a launched SGLang engine may set
  `auto` instead (see [concurrency](concurrency.md#concurrency_limit-auto))
- **Reserved task name**: `logs` (`<result_dir>/logs/` holds engine and service logs)
- **Services**: code tasks start the vendored evaluator unless
  `SIEVAL_CODE_EVAL_API` is set; see [Services a task needs](infer.md#services-a-task-needs)
- **Class resolution**: built-in classes (exported by `sieval.tasks` / `sieval.datasets`) use short names; custom classes must use full module paths (`my_pkg.my_module.MyTask`)

## Model on the Command Line

A config without `models:` can name its model at run time:

```bash
sieval run benchmark.yaml --checkpoint /models/my-sft          # launch, then evaluate
sieval eval benchmark.yaml --api-base http://localhost:8000/v1 --model my-sft
```

The flag becomes the config's one `models:` entry, `{path: <absolute
checkpoint>}` or `{api_base: <url>}`, plus `name: <--model>`. It is keyed by
the last path segment of `--model`, else of the checkpoint, and recorded in
`effective_config.yaml`, so that file reruns and resumes with no flags.

- `--checkpoint` launches with the default infer plan; anything more needs
  `models:`. `sieval eval` has no `--checkpoint`.
- `--api-base` needs `--model` and turns auto-serve off. Its key comes from
  `OPENAI_API_KEY`.
- Both flags, or either on a config that defines `models:`, is refused. A task
  naming another model (a judge) still needs `models:`.

## Credentials

Write a key as `api_key`, or name the environment variable holding it with
`api_key_env` (the loader does not expand `${VAR}`). Either is accepted on a
root model (top level or `args`) and on an inline `grader` / `extractor`, on
every dialect. A derived model (`base:`) uses its root's key.

With neither, the `openai_*` dialects read `OPENAI_API_KEY`; the others send
no key, so an external SGLang or vLLM server started with `--api-key` needs
one here.

```yaml
models:
    candidate:
        name: org/candidate
        api_base: https://gateway.example/v1
        api_key_env: CANDIDATE_API_KEY

tasks:
    simpleqa_verified_0shot_gen:
        class: SimpleQAVerifiedZeroShotGenTask
        dataset: simpleqa
        model: candidate
        args:
            grader:
                model: gemini-3.8-flash
                dialect: google_genai
                api_base: https://generativelanguage.googleapis.com
                api_key_env: SIEVAL_JUDGE_API_KEY
```

- Setting both is refused. An unset or empty variable fails before any engine
  starts, `--dry-run` included.
- `effective_config.yaml` and `infer_plans.yaml` keep the variable name but
  write every `api_key` / `authorization` value as `<redacted>`; rerunning such
  a file is refused until the key is supplied again.
- Credentials are in no identity: rotating a key, renaming its variable or
  switching forms resumes without a rerun or regrade. `runs[].config` records
  a switch of form, not a rotated value.

With neither set, `openai_chat` / `openai_completions` fall back to
`OPENAI_API_KEY`, as the OpenAI client does.

### Judge endpoint from the environment

An inline `grader` / `extractor` may read its endpoint from a variable with
`api_base_env` (top level or in `args`), the counterpart of `api_key_env`:

```yaml
grader:
    model: gemini-3-flash-preview
    api_base_env: SIEVAL_JUDGE_GENAI_API
    api_key_env: SIEVAL_JUDGE_API_KEY
```

- Refused before any engine starts: `api_base` beside it, the key on both
  surfaces, or an unset or empty variable.
- The URL, not the variable, is the binding's identity: a literal `api_base`
  with the same URL on the same surface resumes the same outputs. Call records
  keep the URL as `api_base` and the variable as `api_base_env`.
- `models:` entries do not take it, and `${VAR}` in `api_base` is not expanded.

## Client Timeout

`client_timeout` sets the HTTP client's timeout per phase, in seconds. It is
accepted where `max_retries` is (a root model, top level or `args`; an inline
`grader` / `extractor`) and is never sent to the model; a derived model
(`base:`) uses its root's.

`timeout` (a model's `args` or a task's `infer_args`; a task's wins) is a
per-request override of the `read`, `write` and `pool` phases below, for
every retry. It bounds each wait inside an HTTP try, not the request's wall
clock, and is never sent to the model. Unlike `client_timeout` it is in the
inference identity, so a resume under another `timeout` is refused.

```yaml
models:
    candidate:
        name: org/candidate
        api_base: https://gateway.example/v1
        client_timeout:
            connect: 30
            read: 1800
```

| Phase | Default | Bounds |
| --- | --- | --- |
| `connect` | 5 (30 for an engine `sieval run` launched) | opening a connection |
| `read` | 600 | a gap between stream chunks; the whole response when not streamed |
| `write` | 600 | sending the request |
| `pool` | 600 | waiting for a free connection |

- An omitted phase keeps its default; an unknown phase or non-positive value,
  in `client_timeout` or `timeout`, fails before any engine starts.
- A timed-out sample's `error_msg` names the phase, e.g.
  `Request timed out. (timeout phase: connect)`.
- `client_timeout` is in no stage identity, so changing it resumes without a
  rerun.

## Generation Logprobs

Ask for per-token logprobs of sampled text in a task's `infer_args`:

```yaml
tasks:
    human_eval_0shot_base_gen:
        class: HumanEvalZeroShotBaseGenTask
        dataset: human_eval
        model: base_model
        args:
            n: 8
            k: 1
        infer_args:
            return_logprobs: true   # sampled tokens and their logprobs
            top_logprobs: 20        # plus the top-20 alternatives per position
```

Each `infer` record's `ModelOutput` carries them as `logprobs_tokens`,
`logprobs` and `top_logprobs` at `n: 1`, and at `n > 1` as `choice_logprobs`:
one entry per rollout, in `texts` order, with the same three fields.

| Dialect | `n: 1` | `n > 1` |
| --- | --- | --- |
| `sglang_native`, `vllm_native`, `openai_completions`, `openai_chat` | yes | yes |
| `google_genai` | yes | refused |
| `google_interactions` | refused (no logprobs) | refused (no `n`) |
| `openai_responses` | yes | refused (no `n`) |
| `anthropic_messages` | refused | refused |

A refused request fails before any network I/O; a reply missing a rollout's
logprobs fails that sample. `infer_args` are part of the inference identity,
so changing them on a resume reruns inference.

With `echo` (`alogprobs(text, echo=True, logprobs=N)` or `infer_args: {echo:
true, top_logprobs: N}`), each input token's top-N lands in
`ModelOutput.input_top_logprobs` (`{}` for the first); `top_logprobs` keeps
the generated tokens'. Served by `sglang_native`, `vllm_native` and
`openai_completions`. The reply grows by N entries per input token.

`sglang_native` and `vllm_native` also fill token ids.

## Model Capabilities (`extra`)

`extra` is a dict on a model that tasks read and the API never sees: a task
asks for a capability by key and does nothing different when it is absent.
SiEval records it in the inference identity and checks the shape of the keys
below, so a typo fails before the run. Set it on a model (top level or
`args`, not both) or per task in `infer_args`. A derived model inherits its
base's `extra` unless it sets its own, and `infer_args.extra` replaces the
model's; keys never merge.

```yaml
models:
    naturelm:
        name: org/naturelm
        api_base: http://127.0.0.1:30000/v1
        extra:
            sequence_wrappers:
                dna: "<dna>{seq}</dna>"
                rna: "<rna>{seq}</rna>"
```

| Key | Value | Read by |
| --- | --- | --- |
| `sequence_wrappers` | `{<seq_type>: "<format with {seq}>"}`; types `dna`, `rna`, `protein`, `mol` (SMILES) | Tasks that put a biological sequence in a prompt |

`sequence_wrappers` is for models trained with special tokens around
biological sequences (NatureLM, domain-tokenizer models); without them the
score degrades silently. Each value is a format string whose only field is
`{seq}` (literal braces as `{{` and `}}`).

A task wraps each sequence it injects in `preprocess`:

```python
from sieval.core.models import sequence_wrapper

async def preprocess(self, raw, ctx):
    wrap = sequence_wrapper(self.model.extra, "dna")
    seq = wrap.format(seq=raw["sequence"]) if wrap else raw["sequence"]
    return build_prompt_record([{"role": "user", "content": PROMPT.format(seq=seq)}])
```

With no wrapper the prompt is unchanged. A wrapping model and a plain one
share `data` and `preprocess` and differ in `inference` (see [Resume](#resume)).

## Provider Response Compatibility

Dialects validate known fields needed for text, tools, usage and terminal state.
Unconsumed response metadata is accepted, and native continuation histories retain
provider fields. Unsupported request settings, unknown content kinds and malformed
known values remain errors. Anthropic Messages and Google Interactions streams
ignore unknown diagnostic event types; valid completion events are still required.

In OpenAI Responses, assistant `phase: commentary` is retained in native history
but excluded from answer text, citations and logprobs. `phase: final_answer`, an
absent phase and `null` use ordinary answer semantics. Native continuation retains
both commentary and final-answer messages, including when there is no reasoning
item. See the [Responses API reference](https://developers.openai.com/api/reference/resources/responses/methods/create).

## Task Pipeline

Each task implements a typed 5-stage pipeline:

```text
preprocess -> infer -> postprocess -> feedback -> report
                            ^            |
                            +-- iterate -+  (bounded by max_iterations)
```

| Stage | Role |
| ------- | ------ |
| **Preprocess** | raw sample -> model input |
| **Infer** | model API call (generation or perplexity) |
| **Postprocess** | extract answer from model output |
| **Feedback** | check correctness; return `(finalize, feedback)` — `False` to iterate |
| **Report** | aggregate results into final metrics |

### Stage barriers and `stop_after`

Samples stream through the stages independently. A **barrier** on a stage
holds every sample of every task until all have finished that stage or failed.
There is no barrier key: the barriers are `stop_after` plus every model
lifecycle boundary ([Model lifecycles](infer.md#model-lifecycles)), and
`--dry-run` lists them under `barriers`.

```yaml
runner_config:
  stop_after: inference   # preprocess, inference, postprocess, feedback or report
```

- `stop_after: S` ends the run after `S`: no later stage runs, no
  `report.json` (unless `S` is `report`), and `runs[]` records
  `stopped_after: S`. `--resume` continues from the next stage, with the same
  identities as an uninterrupted run. Needs `record_each_stage: true`.
- One `stop_after` per run, session-wide. Several stops are several runs.
- Barriers are scheduling only: in no identity, never refuse a resume.
- A barrier on `inference` or `postprocess` is refused for a task with
  `max_iterations` above 1. With it unset, a sample asking to iterate past
  one fails `barrier_iteration`, retriable without the barrier.

From Python: `MultiTaskRunner(stop_after=..., barriers=[...], on_barrier=hook)`.
The async `hook(stage)` runs once per barrier before any sample crosses it; if
it raises, every task stops.

### Python packages a task needs

A task whose grader imports a third-party package declares it on the class,
as import name → PEP 508 requirement:

```python
class MyTask(Task[...]):
    python_requires = {"rdkit": "rdkit>=2023.9", "sklearn": "scikit-learn"}
```

`sieval run` and `sieval eval` refuse a run missing one before any engine
starts, with exit code 5 ([Exit codes](#exit-codes)); `--dry-run` reports it as
the `dependencies` check, and `task list`/`show` as a `python-requires` entry
under `missing`. `sieval infer start` only serves a model and does not check it.

A package is met when its import name is found (not imported) and, for a
pinned requirement, the installed distribution satisfies the pin. Extras are
rejected, since they cannot be checked. Override the
`python_requires_for(context)` classmethod when the need depends on the task's
`args`; discovery reads only the class attribute.

Never raise `NonRetriableSampleError` for a missing package: a resume would
never regrade the sample once it is installed.

## Model Resource Pool

Hierarchical concurrency control — derive child models from a base and allocate API quotas:

```python
from sieval.core.models import ChatModel

base = ChatModel("gpt-4o", concurrency_limit=128)

math_model = base.with_args(concurrency_limit=64)  # local cap under shared 128
code_model = base.with_args(concurrency_limit=32)  # local cap under shared 128
```

The compatibility wrappers do not expose `as_type()`. A dialect change is
composition-mediated: configuration/session code first reconciles a target
`RuntimeBindingPlan`, then calls `with_dialect()` with that plan. If the target
uses the same deployment and connection family, the rebound model retains the
same client, pool, and limiter hierarchy. An incompatible target fails before
allocation or I/O and requires a separately constructed deployment and pool.

`with_dialect()` is therefore a low-level binding operation, not a shortcut
that derives a plan from a wrapper class. `as_compat_type()` remains an internal
legacy shape adapter for an already-bound model and never changes its dialect.

## Anomaly Detection

Built-in anomaly detection runs automatically after each task and saves per-sample detail to `anomalies.json`; the count is in `report.json`'s `sieval` block. Rules are filtered by task tags — custom rules can be added via `@sieval_detection_rule` (see `sieval/core/tasks/anomaly.py`).

`context_overflow` flags a rollout whose prompt the model under test refused as longer than its context window; the sample is scored as an empty answer instead of failing. See [metrics](metrics.md) for the rule, the `sieval.context_overflow` count and how a task opts back into a failure. In `requests.jsonl` the refused attempt keeps its HTTP status and its outcome is `context_overflow` rather than the status (`400`, `413`). Likewise a 2xx reply whose every choice the provider's filter withheld (finish reason `content_filter`, Anthropic's `refusal`, a Gemini policy stop such as `SAFETY`, or a blocked prompt) is counted under outcome `content_filtered`, not `2xx`; it keeps its status and usage.

## Sharded Persistence

Append-only sharded storage provides crash recovery via `resume`, stream processing (low memory), and parallel shard writes. Custom dataclass types in `TaskContext` fields must use `@sieval_record` for proper deserialization.

A task directory holds:

| File | Answers |
| --- | --- |
| `meta.json` | Version, `model`, `config` (relative path to the session's `effective_config.yaml`), stage identities, `runs[]` |
| `report.json` | The result, with the run's counts in `sieval` |
| `<iteration>/<stage>/<shard>.jsonl`, `.idx` | Each sample's records and their index — the only per-sample state |
| `progress.json`, `profile.json`, `anomalies.json` | Views, rewritten on every exit |

A run killed between appending a record and indexing it reruns that stage.

## Resume

A resume first requires `meta.json`'s `result_schema_version` to match the
running build. The current result schema is 2: schema-1 result directories are
refused because phase-aware answer extraction can change previously scored
results. Use the build that wrote the directory, or start fresh in another one.

Within a compatible result schema, a resume compares each task's recorded stage
identities (`meta.json`) with this run's, and reruns each sample from the earliest
stage that changed:

| Differs | Resume |
| --- | --- |
| `data` (the selected samples) | Recheck affected samples. Keep the rest. |
| `preprocess` (request construction in `preprocess` and `infer`) | Recheck every sample |
| `inference` (what the model is asked: request arguments, dialect, the task's inference arguments, `deterministic`, `max_iterations`, `max_retries`, context limit; and what the served model computes with: `dtype`, `quantization`, `kv_cache_dtype`, model overrides) | Refused, naming the stage |
| `postprocess` (answer extraction) | `postprocess`, `feedback` and `report` rerun on the recorded inference |
| `feedback` (scoring: judges, their prompts and sampling, services) | `feedback` and `report` rerun on the recorded `postprocess` |
| `report` (metric aggregation) | `report.json` is recomputed from the recorded samples: no engine starts, no judge is called |

For example, correct a reference answer and run with `--resume`. Each built-in task
renders the new input and compares the prepared request,
including messages, sampling options and the effective output budget. If it
matches, the task keeps the response, grades against the new reference and
updates the report. Extraction runs again unless the task declares it depends
only on the response and tracked settings. A reference included in a prompt
can change the request and trigger inference.

Replay stays within the recorded sample, repeat, turn and call position.
Stage metadata pairs each `identity.request.<index>` with a
matching `identity.response.<index>` digest. A changed
request ends reuse of that sequence. Later iterations restart from the first
turn and can replay a matching prefix as feedback is recomputed. Planning
reserves inference when the remaining turns cannot be checked offline.
Feedback can reuse a judge's recorded text output when the judge role, model
settings and actual request still match. The judge may still need to start.

Task authors can set `replay_infer = True` only for deterministic, offline
`preprocess` and `infer` methods. Planning runs both with model sends disabled.
Track external prompt inputs such as demonstration files in `grader_args()`.
Call the candidate directly through `agenerate` or `alogprobs`. Declare any
additional inference model in `judge_models()` and name its role in
`replay_infer_roles`. For example, changing the AGIEval extractor can reuse
the candidate reply and run just the extraction call.

Return the original model output or an ordered list of outputs. For a derived
value, include the original outputs in `TaskStageOutput.responses` or restore
them losslessly in `inference_outputs(result)`. A score alone cannot verify
a response. Propagate `ReplayMiss` from `sieval.core.models.replay` so a change
to a later turn keeps verified earlier calls. In SysBench with
`history: ground_truth`, a revised reference affects later requests.

Set `postprocess_from_inference = True` only when extraction never reads the
sample, reference or prompt. Reconfirm these declarations when overriding the
methods. Tasks with external side effects should leave replay off.

Missing request evidence, remote media or an incomplete response requires
fresh inference after an input change. For audited single-call tasks declaring
`legacy_chat_prompt`, a 0.21.1 OpenAI chat record can supply the original
messages from `pre["prompt"]` or a bare message list and other fields from the
recorded call and response.

How the model is served is not part of `inference`, so it never refuses a
resume: a run on 1 GPU resumes on 8, and one served by an engine `sieval run`
launched resumes against an endpoint serving the same weights. Each `runs[]`
entry records its own `serving` (`engine`, `engine_version`, `launch`:
`in_run` or `external`, and `recipe`: the plan without checkpoint or host), so
a reader sees what changed.

What the served model computes with does count: these engine parameters
change the logits, so they are compared as `identity.inference.numerics`.

| `numerics` key | Engine parameters | Unset means |
| --- | --- | --- |
| `dtype` | `dtype` | The checkpoint's `torch_dtype`; unknown for float32, which engines downcast |
| `quantization` | `quantization` | The checkpoint's `quantization_config.quant_method`, else none |
| `kv_cache_dtype` | `kv_cache_dtype` | `auto` |
| `model_overrides` | `json_model_override_args` (SGLang), `hf_overrides` (vLLM) | None |

Values are compared as the engine uses them, so stating a default (`dtype:
auto`, `bf16`) is no change. A key unknown on either side is no difference:
an endpoint's numerics are only what its root model states under
`serving.numerics`. A schema-4 `meta.json` has its numerics read from its
latest run's plan.

`identity.inference.parsers` is compared the same way: a reasoning parser
moves `<think>` out of the text a task grades, a tool-call parser moves calls
out of it. Keys are `reasoning_parser` and `tool_call_parser`; unset is
`null`, no parser.

A launched engine's come from its plan, recipe capabilities included; a
`meta.json` from before 0.15.5 has them read from its latest run's plan. An
endpoint's are what its root model states under `serving.parsers`. Names are
compared as written, so moving a model between vLLM and SGLang (`hermes` vs
`qwen`) is refused, and so is a tool-call parser change on a task that sends
no tools: whether a task sends any is not known before it runs.

The context limit does count, since it decides which prompts overflow. A
launched engine's is the plan's `max_model_len` (vLLM) or `context_length`
(SGLang), the smallest across roles; a plan with a role that pins neither
records it as unknown, with a warning. An endpoint states it on its root
model, along with two optional keys:

```yaml
models:
  subject:
    api_base: http://gpu-node:30000/v1
    name: qwen3-8b
    context_limit: 32768   # refused unless a launched engine's plan pins the same
    weights: sha256:3f…    # compared on resume instead of the name
    serving:               # recorded as given in runs[].serving.stated
      engine_version: 0.5.4
      topology: {prefill: 1, decode: 3}
      hardware: 4x H200
      numerics: {dtype: bfloat16, kv_cache_dtype: fp8_e4m3}   # compared
      parsers: {reasoning_parser: qwen3}                       # compared
```

- `weights`: a resume compares the model under test by it when both runs
  state one, else by name. Recorded next to `model` in `meta.json`, and kept
  by a resume that does not state it.
- `serving`: `engine_version`, `topology` and `hardware`, any value; never
  compared. Refused on a model `sieval run` launches, which records its own.
  So a single-node run can resume on a prefill/decode deployment of the same
  weights. `numerics` and `parsers` take the keys above and are compared.

None of the three is allowed on a derived model.

`identity.inference.request_key` digests what the task asks: the model's
request arguments (with the task's `infer_args`), the plan's request defaults
and dialect, the task's `n`, `stop` and `logprobs`, and what it applies from
its own `args` (`Task.applied_request_args()`: by default a `max_tokens` it
holds as `self._max_tokens`). It leaves out the model's `extra`, the window,
numerics, parsers, runner keys and transport keys (`timeout`, `stream`), so
results of one task on different models under the same dialect share it. Resume
checks this key as well as the inference digest. When a task applies overrides,
missing request keys also prevent reuse.

Each grading stage's identity holds the code its Task method reaches, the task
class and the arguments it can read. A directly stored argument used only
in `report`, such as a metric's `k`, can change without regrading. Uncertain
dependencies keep their arguments. Judge and service dependencies also count.
`grader_args()` starts with every constructor argument, read after `setup()`, except
those in `GRADER_ARGS_EXCLUDED`; a task extends it with arguments that cannot
change a verdict: `Task.GRADER_ARGS_EXCLUDED | {"grade_timeout"}`.

The `preprocess` identity covers the code `preprocess` and `infer` reach, the
`grader_args()` it reads (all of them when the task overrides `grader_args`)
and, for few-shot, a digest of the `fewshot_split` it draws from (every split
but `test` when it names none). It is computed from code at setup, not from
the prompts: the model's `extra` reaches the request, which `inference`
digests. A change triggers per-sample checks.

The walk is static. A prompt that reads an environment variable, or a file
through a reader it cannot see (`pd.read_csv`), is covered only through the
argument naming it: keep such inputs in task arguments.

Code is attributed to stages by a static walk from each stage method; code two
stages reach counts in both. A stage that reaches code by a name only known at
run time (`getattr(self, name)`, `eval`, `importlib`) counts all grading code,
and so does every stage after it; `stage_code()` names the construct.
`preprocess` falls back alone, and also when its code opens a file at run time
(`open`, `read_text`, `importlib.resources`, a directory listing, a database
connection): it then counts the task's whole code and the data files beside
the module that reads one.

A schema-1 `meta.json` (0.10.0 to 0.11.x) folds the grading stages into one
`grader`. If it still matches the task's code, every verdict is kept and the
block is upgraded in place; otherwise every sample regrades.

Schemas 1 and 2 recorded `preprocess` as rendered-prompt digests. A resume
renders each recorded sample once: if all match, the block is upgraded to
the current schema in place; otherwise every sample reruns.

Schemas 1 to 3 digested `inference` with the engine and serving recipe. A
resume of such a directory compares that digest as it was written, so the
engine and recipe must still match once; the block is then rewritten without
them, and later resumes compare only what the model is asked.

A same-directory resume reruns a sample with no recorded identity, such as one
interrupted before `preprocess`. Under `record_meta: false` no sample has one,
so every recorded sample reruns, with a warning.

`runs[].resume` counts what a resume did with each recorded sample.
`sieval.core.runners.task_resume_plan()` returns the same plan without running
anything.

A resume with another model regrades and reports on the recorded inference:
`model` stays the recorded one, the invoking model goes in `runs[].model`, and
`identity.inference.requests` is unknown. If any sample would be inferred, the
resume is refused. A refused resume leaves `meta.json` as it was.

How a run starts:

| Form | Means |
| --- | --- |
| `--resume` / `runner_config.resume: true` | Resume in place |
| `--resume DIR` | Start each task from `DIR/<task>`; with one task, `DIR` may be the task directory |
| `runner_config.resume: <dir>` | Start this task from that task directory |

`--resume` takes `DIR` only from its next token, never one starting with `-`,
so `--resume -v` and `--resume cfg.yaml` resume in place. Starting from `DIR`
copies its shards into the empty `result_dir` (`DIR` is never written; a task
missing there runs fresh); a `DIR` that is the run's own directory resumes in
place. `runs[].start` records `from` or `resume`. A YAML directory beats
`--resume`, which beats `resume: false`; `resume` stays out of `runs[].config`.

Rerunning the same command after an interruption resumes the copy, or copies
again if the run never began (`.copying` in the task directory); `--resume`
alone refuses such a directory.

A directory recorded before stage identities is compared through the session's
`effective_config.yaml`. Without one, `--resume DIR` is refused and an in-place
`--resume` trusts it.

### What a run would do

`sieval run --dry-run [--resume [DIR]] -o json` reports what the run would do,
without launching an engine or writing a result directory. It reads the
`--resume` directories in place. On a node without GPUs, declare the target ones
in `SIEVAL_TARGET_GPU` ([Resolving for declared GPUs](infer.md#resolving-for-declared-gpus)).

`--mode` sets how planning does its heavy setup. Both modes read every dataset
row the run reads; their reports differ only in `mode`, `datasets` and
`services`.

| `--mode` | Datasets | Vendored services |
| --- | --- | --- |
| `light` (default) | in memory, no Arrow cache under `HF_DATASETS_CACHE` | checked, not started |
| `full` | through the Arrow cache, as the run does | started, as the run does |

An unknown mode, or `--mode` without `--dry-run`, exits 2.

```json
{
  "checks": [{"name": "resume_plan", "ok": true, "detail": "1 task(s): 1 sample(s) to infer, 1 to grade"}],
  "n_errors": 0,
  "n_warnings": 0,
  "gpu": "NVIDIA H100 80GB HBM3:8:81559",
  "models": {
    "subject": {
      "plan": {"checkpoint": "/models/Qwen3-4B", "backend": "sglang", "assignments": []},
      "launch": [{"role": "full", "argv": ["sglang", "serve", "--model-path", "/models/Qwen3-4B"]}],
      "needs_inference": true
    }
  },
  "serving": {
    "default": {"tasks": ["echo"], "windows": {"echo": 32768}, "engines": {"subject": {"model": "subject", "window": 32768, "launch": []}}, "needs_inference": true}
  },
  "tasks": {
    "echo": {
      "model": "subject",
      "start": "resume",
      "recorded": "outputs/run/echo",
      "samples": 3,
      "resume_plan": {"kept": 2, "rereported": 0, "regraded": 0, "repostprocessed": 0, "restarted": 0, "dropped": 0},
      "stages": {
        "identity_schema": 5,
        "stages": {"data": "differs", "preprocess": "same", "inference": "same", "postprocess": "same", "feedback": "same", "report": "same"},
        "rerun_from": null,
        "refused": null,
        "legacy_grader": null,
        "legacy_preprocess": false
      },
      "new": 1,
      "to_infer": 1,
      "to_grade": 1,
      "needs_inference": true,
      "metrics": {"names": ["correct", "score", "total"], "patterns": ["score_{category}"]}
    }
  },
  "needs_inference": true,
  "mode": "light",
  "datasets": {"ds": {"read": "memory", "verified": ["present", "rows", "count", "schema"], "unverified": ["arrow_cache_write"]}},
  "services": {}
}
```

- `checks` are the config checks (`dependencies` lists each task's declared and
  unmet `python_requires`), then `resume_plan`, which fails when a task's
  resume would be refused; that task's entry then holds `error` instead.
- `models` has one entry per model `sieval run` serves: the plan as
  `infer_plans.yaml` would record it, each process the launch starts (`argv`,
  and `env` and `cwd` when set), and `needs_inference`, whether this run starts
  its engine. `gpu` is what the plans were resolved for.
- `plan` appears after a successful dry run. Version 1 includes the engine
  roots for each task, context choices, declared bounds, launch constraints,
  remaining inference and grading counts, stage identities, diagnostics and
  checks that need a running instance. A missing identity is unknown. Only
  the runner decides whether to reuse samples.
- `serving` has one entry per serving group. A group can be `default`,
  `<model>@<max>`, or a separate input-scoring group.
  Each lists its `tasks`, their served windows, the `engines` it launches and whether any
  start. The `serving` check fails on a window shortfall and warns on a
  `max_tokens` task left under 4096 tokens of prompt room (an endpoint's
  warning goes to `capability_reconcile`). A task that declares an output
  budget gets no such warning; its group's `budgets` (an endpoint's: the
  `capability_reconcile` check's) holds the `max_tokens`, `reserve`, served
  `window` and `largest` budget a request can get
  ([Output budget](metrics.md)). See
  [Serving plans](infer.md#serving-plans-context-window-and-dialect). An
  engine serving input scoring has `headroom`
  ([Input-scoring headroom](infer.md#input-scoring-headroom)).
- Each engine's `memory` is, per role, how it fits one GPU with the params it
  launches with: `tp` and its `tp_source` (`stated` in `infer.overrides`, else
  `sized`), the memory `fraction` (`fraction_declared` is `false` for the
  engine's default), the `context`, the `kv_capacity_tokens` beside the
  weights, the `full_context_sequences` they hold, `fits`, `low_room` and the
  `detail` text. It is `null` when the GPUs or the checkpoint's `config.json`
  are unknown. A role holding fewer than 8 full-context sequences adds the
  warning `sieval run` logs to the `serving` check's `warnings`, as
  `engine <name>: ...`.
- `tasks.<task>.start` is `fresh`, `resume` (stage by stage) or `reuse` (the
  recorded `report.json` stands, recomputed when only `report` changed).
  `resume_plan` counts the recorded samples as `runs[].resume` will, and is
  `null` for a fresh start; `new` counts samples with no record. `to_infer`
  counts the samples sent to the model under test, `to_grade` those run through
  a grading stage; `needs_inference` is whether `to_infer` is above zero.
- `tasks.<task>.stages` compares each stage's recorded identity with this
  run's: `same`, `differs` or `unknown`. `rerun_from` is the stage the resume
  rechecks from, or `null` if unchanged. See `resume_plan` for the per-sample
  outcomes and `to_infer` for planned candidate work.
  `legacy_grader` is `kept` or `regrade` for a schema-1 directory;
  `legacy_preprocess` is `true` for a schema-1 or schema-2 directory, compared
  by rendering its recorded samples once. `stages` is `null` for a fresh start.
- `tasks.<task>.metrics` is the numeric keys the task's `report.json` may
  write: `names` as spelled, `patterns` such as `score_{category}` for keys
  built from the data. `null` when unknown. A malformed declaration fails the
  `report_metrics` check. See [Report metric names](metrics.md#report-metric-names).
- `needs_inference` is whether the run starts any engine. A task that infers
  through an `api_base` model counts in its `to_infer` but starts none.
- `mode` is the `--mode` that ran.
- `datasets` has one entry per dataset built, by its `datasets:` key
  (`<task>.dataset` for an inline one). `read` is `memory`, `cache`, `mixed`,
  or `none` for a loader that calls no `load_dataset`. In `light`, a call
  reads a complete Arrow cache (`already cached`), and writes one for a
  loading script, a sliced split (`test[:10]`), a split over 2 GiB or not on
  local disk, a split that does not stream, or an empty requested split;
  `cache_reasons` names each. `map` and `filter` on rows held in memory ignore
  `num_proc`.
  `verified` is `present`, `rows`, `count`, `schema`, plus `arrow_cache_write`
  (disk space, permissions) when every read wrote the cache; `unverified` is
  what the run checks that planning did not.
- `services` has one entry per vendored service the run would start (none
  when its endpoint variable is set). `verified` is `resolves` (sources,
  commit, digest), `command`, `interpreter` and `port`, plus `starts`,
  `health` and `task_setup` when `started`; unstarted, those three are
  `unverified`. `setup_unreached` names each task whose `setup()` could not
  connect to the unstarted service; its plan is still made, and any other
  `setup()` failure fails it. Grading identities match the started run's.

`gpu`, `models`, `serving`, `tasks`, `needs_inference`, `mode`, `datasets` and
`services` are always present. When the config checks fail, or planning raises
(the `resume_plan` check then names why), `tasks`, `datasets`, `services` and
every `needs_inference` are `null`: unknown, not false.

Otherwise planning sets the session up as the run does: it builds every model
client and calls each task's `setup()`, writing nothing under the result
directory. A sample that `feedback` sends to another iteration after a rerun
from `feedback` is not counted, since the plan cannot know it.

#### Binding a CPU plan

For the CLI, save `plan.input_digest` from a successful dry run. Add
`--plan-digest SHA256` to the execution command, with the full `sha256:…`
value and the same inputs, resume state and group selection. The CLI rebuilds
the plan before launching engines and rejects a mismatch. Before the first
sample it checks each active group against the bound deployments. An engine
that has no remaining work needs no probe. A total token limit still requires
a successful count on every request.

Plan version 2 includes each group's launches and each task's remaining work.
A scheduler in the same image calls
`sieval.cli.cpu_plan.scheduling_facts(plan)` on a successful dry run. It
reads the verified plan alone. Use `launches` for local device placement and
each task's `needs_inference` for remote model demand. A remote request can
need a Service even with no local launch. A local judge may still launch after
the candidate responses have been restored.

For a separately managed model, pass its root names as `service_roots`,
backend as `engine` and replica argument lists as `commands`. The check
rejects incompatible input scoring before reserving the replicas. Consumers
of version 1 must keep their matching image until they support version 2.
The result schema and sample identities are unchanged.

For a programmatic check, keep the expected digest outside the artifact and call
`sieval.cli.cpu_plan.verify_plan(plan, facts, expected_digest=expected)`
before scheduling work against the prepared engines. Key facts by group
and model root. Supply measured values for every required field listed in
`pending_checks`. Missing facts, contradictory facts, unsupported versions
and modified plans fail verification. A measured logprob ceiling may exceed
the requested minimum. A cache hit must also match the immutable image,
bundle and checkpoint revisions. Programmatic callers can include those
digests in the `artifacts` argument to `cpu_plan`.

A task can specify `token_budget` next to `model`. For example, combining
`max_new_tokens: 8192` and `max_total_tokens: 32768` leaves 2768 tokens when the
rendered prompt uses 30000 and the served window is at least 32768.
Limits apply independently to each candidate. The total requires a reliable
count. Raw request limits are exact and conflict with this policy. Reasoning
effort has no numeric conversion. An explicit thinking budget must leave room
for generation.

#### Scoring readiness

On SGLang and vLLM, input scoring requires complete prompt positions. Managed
launches isolate scoring in `<model>@input-scoring` when another task needs
the original cache policy. A scaled group uses `<model>@<max>@input-scoring`.
A compatible cache-off plan stays shared. A pinned conflict fails planning.
For vLLM, the requested logprob breadth comes from the tasks. A larger explicit
limit is preserved.

A dry run sends no scoring requests. Execution checks the bound instance
before samples. When instance facts are missing, input scoring can send two
identical one-token requests. A vLLM breadth check can send one additional
one-token request. These calls may be billed on remote endpoints. Unlaunched
roots receive none. The dialect still validates each returned span. SiEval
retains its prelaunch refusal for SGLang input scoring over OpenAI Completions.
Use the native dialect for that engine.

The probes in `sieval.cli.scoring` can also be run directly on a bound model.
Compare `sglang_radix_truncation` on fresh engines with and without caching.
Repeat `vllm_max_logprobs_default` at the requested width on the original and
explicitly sized instance. A successful call demonstrates a lower bound.
Record `scoring_evidence` with `probe_record` and supply the immutable image
digest and actual launch parameters. Evidence includes engine version and
deployment identity. Rerun probes when any of these change.

For candidate image acceptance, run `python scripts/probe_scoring.py ENGINE MODEL IMAGE`
inside each disposable GPU image. Use `sglang` or `vllm`, a local model directory
and the exact image reference including its digest. Reserve port 18982 on
loopback. The script launches a baseline and a scoring configuration in
sequence. Retain both `SCORING` records alongside the model revision. Review
the baseline for changes to cache and breadth behavior. A nonzero exit blocks
promotion. The tuned instance must return complete prompt positions twice
and vLLM must return at least 100 alternatives. The OpenAI echo observation
on SGLang is diagnostic. Keep the native route for scoring there.

### Exit codes

`sieval run`, `sieval eval` and `sieval infer start` exit with a fixed code
when they refuse a run on purpose. Retrying the same command on the same node
refuses again.

| Exit | Means |
| --- | --- |
| 0 | Success |
| 1 | Any other failure, including a crash, any failed `--dry-run`, and a batch whose tasks fail in more than one way |
| 2 | Usage error |
| 3 | Resume refused: start fresh, or match the stage the refusal names |
| 4 | Hardware refused: an engine is needed and `nvidia-smi` finds no GPU (and none is declared), or the GPUs differ from `SIEVAL_TARGET_GPU` |
| 5 | Environment refused (`run`/`eval`): a task's `python_requires` is not installed ([Python packages a task needs](#python-packages-a-task-needs)) |
| 6 | Engine lost (`run`): a launched engine exited or stopped answering mid-run; `--resume` retries the failed samples ([Losing an engine mid-run](infer.md#losing-an-engine-mid-run)) |
| 130 / 143 | Interrupted by Ctrl+C / SIGTERM |

Exit 6 is not a refusal and writes no `SIEVAL_REFUSAL` line; under `-o json`,
`data.outcome` is `engine_died`.

Each refusal, except under `--dry-run`, also writes one stderr line:

```text
SIEVAL_REFUSAL {"v": 2, "kind": "resume", "reason": "inference", "task": "echo", "message": "Resume refused: stage `inference` differs (recorded 3f…, now 9a…)."}
```

`kind` is `resume` (`reason`: `schema`, `data`, `inference`), `hardware`
(`no_gpu`, `mismatch`) or `environment` (`python_requires`, one line per task
lacking a package). `task` is present for a per-task refusal; `message`
is the error's first line, at most 200 characters. `v` is bumped when any of
these change.

Removed in 0.12: `--resume-from DIR` (use `--resume DIR`), and
`runner_config.auto_resume` / `runner_config.resume_from` (use
`runner_config.resume: true` / `resume: <dir>`). A config that still sets
either key is refused, naming the `resume` form to use.
