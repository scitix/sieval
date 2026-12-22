"""Unit tests for the HellaSwag k-shot log-likelihood (PPL) task.

AI-Generated Code - Claude Opus 4.8 (Anthropic)
"""

import pytest
from datasets import Dataset as HFDataset
from datasets import DatasetDict as HFDatasetDict

from sieval.core.models import (
    CompletionInput,
    InputScoringResult,
    Request,
    Response,
    TokenLogprob,
)
from sieval.core.models.gen_model import GenModel
from sieval.core.runners import TaskRunner
from sieval.core.tasks import (
    PromptRecord,
    TaskContext,
    build_judgement_record,
    build_prompt_record,
    build_rollout_judgement,
)
from sieval.core.tasks.metrics import interval_declaration_problems
from sieval.datasets.hellaswag import HellaSwagDataset
from sieval.tasks.hellaswag_kshot_ppl import (
    HellaSwagFewShotPPLTask,
    _argmax,
    _continuation_logprob,
)
from tests.conftest import HandlerTransport, make_config

QUERY = "Activity label: a person"
# Chosen so raw-LL argmax (acc) and length-normalized argmax (acc_norm) DIVERGE.
CHOICES = ["ab", "cdcde", "x" * 30, "y" * 10]  # char lengths 2, 5, 30, 10
LLS = [-1.0, -5.0, -3.0, -4.0]  # norms: -0.50, -1.00, -0.10, -0.40
# acc -> argmax(LL) = 0 ; acc_norm -> argmax(LL / len) = 2
GOLD = 2


def _doc(activity: str, ctx_a: str, ctx_b: str, endings: list[str], label: str) -> dict:
    return {
        "ind": 0,
        "activity_label": activity,
        "ctx_a": ctx_a,
        "ctx_b": ctx_b,
        "ctx": f"{ctx_a} {ctx_b}",
        "endings": endings,
        "source_id": "s",
        "split": "train",
        "split_type": "t",
        "label": label,
    }


TRAIN_A = _doc(
    "Cooking", "She cracks an egg.", "the woman", ["pours it in.", "x", "y", "z"], "0"
)
TRAIN_B = _doc(
    "Driving", "He starts the car.", "the man", ["drives away.", "x", "y", "z"], "0"
)
RENDERED_A = "Cooking: She cracks an egg. The woman pours it in."
RENDERED_B = "Driving: He starts the car. The man drives away."


def _crafted_response(prompt: str, choice: str, ll: float) -> Response:
    """Echoed logprobs for *prompt* (= context + ' ' + choice) summing to *ll*.

    Layout stresses the helper: a non-empty leading BOS token, the (arbitrary,
    possibly few-shot-prefixed) context as one token, the continuation split
    across two tokens, and a trailing generated token (``max_tokens=1``).
    """
    context = prompt[: len(prompt) - len(choice) - 1]  # strip trailing " " + choice
    cont = " " + choice
    mid = max(1, len(cont) // 2)
    part1, part2 = cont[:mid], cont[mid:]
    tokens = ["<s>", context, part1, part2, "<gen>"]
    logprobs = [None, -42.0, ll / 2, ll / 2, -99.0]
    return Response(
        texts=("<gen>",),
        input_scoring=InputScoringResult(
            token_logprobs=tuple(
                TokenLogprob(token=t, logprob=lp)
                for t, lp in zip(tokens[:-1], logprobs[:-1], strict=True)
            )
        ),
        logprobs=(TokenLogprob(token=tokens[-1], logprob=logprobs[-1]),),
    )


class _PPLMockModel(GenModel):
    def __init__(self, choices: list[str], lls: list[float]):
        self._ll_by_choice: dict[str, float] = dict(zip(choices, lls, strict=True))
        self.calls: list[str] = []
        self.echos: list[bool] = []
        self.logprobs_args: list[int] = []
        super().__init__(model="mock-gen", api_key="fake")

    def _build_default_transport(self) -> HandlerTransport:
        return HandlerTransport(self._stub_arun, "openai_completions")

    async def _stub_arun(self, req: Request) -> Response:
        if not (req.scoring.sampled_logprobs or req.scoring.input_scoring):
            return Response(texts=("",))
        assert isinstance(req.input, CompletionInput)
        prompt = req.input.text
        self.calls.append(prompt)
        self.echos.append(req.scoring.input_scoring)
        self.logprobs_args.append(req.scoring.top_logprobs)
        # CHOICES are mutually non-suffix, so exactly one endswith-matches.
        choice = next(c for c in self._ll_by_choice if prompt.endswith(c))
        return _crafted_response(prompt, choice, self._ll_by_choice[choice])


def _make_task(
    n_shot: int = 0, train_docs: list[dict] | None = None
) -> tuple[HellaSwagFewShotPPLTask, _PPLMockModel]:
    splits = {
        "test": HFDataset.from_list([_doc("T", "A.", "he", ["a", "b", "c", "d"], "0")])
    }
    if train_docs is not None:
        splits["train"] = HFDataset.from_list(train_docs)
    dataset = HellaSwagDataset(_hf_dict=HFDatasetDict(splits))
    model = _PPLMockModel(CHOICES, LLS)
    return HellaSwagFewShotPPLTask(dataset, model, n_shot=n_shot), model


def _pre(context: str = QUERY) -> PromptRecord:
    return build_prompt_record(context, reference=GOLD, extra={"choices": CHOICES})


# ---------------------------------------------------------------- helper units


def test_continuation_logprob_isolates_continuation_with_bos_and_gen_tail():
    prompt = f"{QUERY} {CHOICES[0]}"
    tokens = ["<s>", QUERY, " ", CHOICES[0], "<gen>"]
    logprobs = [None, -42.0, -0.4, -0.6, -99.0]
    ll = _continuation_logprob(
        tokens, logprobs, prompt=prompt, context_char_len=len(QUERY)
    )
    assert ll == pytest.approx(-1.0)


def test_continuation_logprob_clean_stream_no_bos():
    prompt = "abc de"
    tokens = ["abc", " de", "Z"]
    logprobs = [-1.0, -2.0, -7.0]
    ll = _continuation_logprob(tokens, logprobs, prompt=prompt, context_char_len=3)
    assert ll == pytest.approx(-2.0)


def test_continuation_logprob_empty_raises():
    # empty echoed logprobs → loud fail, never a silent -inf that mis-scores
    with pytest.raises(RuntimeError):
        _continuation_logprob(None, None, prompt="x", context_char_len=0)


def test_continuation_logprob_raises_when_prompt_not_located():
    # tokens don't reconstruct the prompt → cannot isolate continuation → raise
    with pytest.raises(RuntimeError):
        _continuation_logprob(
            ["foo", "bar"], [-1.0, -2.0], prompt="unrelated text", context_char_len=3
        )


def test_argmax_returns_first_index_on_ties():
    assert _argmax([-1.0, -1.0, -2.0]) == 0
    assert _argmax([-3.0, -0.5, -0.5]) == 1


# ----------------------------------------------------------- few-shot prefix


def test_k_negative_rejected():
    dataset = HellaSwagDataset(
        _hf_dict=HFDatasetDict(
            {
                "test": HFDataset.from_list(
                    [_doc("T", "A.", "h", ["a", "b", "c", "d"], "0")]
                )
            }
        )
    )
    with pytest.raises(ValueError, match="n_shot must be >= 0"):
        HellaSwagFewShotPPLTask(dataset, _PPLMockModel(CHOICES, LLS), n_shot=-1)


@pytest.mark.anyio
async def test_k0_context_is_just_the_query():
    task, _ = _make_task(n_shot=0)
    await task.setup()
    raw = _doc("X", "A.", "he", ["one", "two", "three", "four"], "2")
    pre = await task.preprocess(raw, TaskContext(sample_id=0, raw_sample=raw))
    assert pre["prompt"] == "X: A. He"  # no prefix
    assert pre["reference"] == 2
    assert pre["extra"]["choices"] == ["one", "two", "three", "four"]


@pytest.mark.anyio
async def test_k1_fewshot_prefix_rendered_query_space_gold_ending():
    task, _ = _make_task(n_shot=1, train_docs=[TRAIN_A])
    await task.setup()
    assert task._fewshot_prefix == f"{RENDERED_A}\n\n"

    raw = _doc("X", "A.", "he", ["one", "two", "three", "four"], "2")
    pre = await task.preprocess(raw, TaskContext(sample_id=0, raw_sample=raw))
    # byte-identical to lm-eval's few-shot assembly: `query + " " + gold_ending`,
    # "\n\n"-joined with trailing "\n\n", then the target query (no description).
    assert pre["prompt"] == f"{RENDERED_A}\n\nX: A. He"


@pytest.mark.anyio
async def test_k2_prefix_joins_two_exemplars_with_blank_lines():
    task, _ = _make_task(n_shot=2, train_docs=[TRAIN_A, TRAIN_B])
    await task.setup()
    prefix = task._fewshot_prefix
    parts = prefix.split("\n\n")
    assert prefix.endswith("\n\n")
    assert parts[-1] == ""  # trailing delimiter
    assert set(parts[:-1]) == {RENDERED_A, RENDERED_B}  # order-independent


def test_build_fewshot_prefix_raises_when_train_too_small():
    task, _ = _make_task(n_shot=3, train_docs=[TRAIN_A])  # only 1 < 3
    with pytest.raises(ValueError, match="at least 3 examples"):
        task._build_fewshot_prefix()


# ----------------------------------------------------------------- pipeline


@pytest.mark.anyio
async def test_infer_prepends_prefix_and_issues_one_echo_call_per_choice():
    task, model = _make_task(n_shot=1, train_docs=[TRAIN_A])
    await task.setup()
    prefix = task._fewshot_prefix
    pre = _pre(context=f"{prefix}{QUERY}")
    out = await task.infer(pre, TaskContext(sample_id=0, preprocess_result=pre))
    assert len(out) == len(CHOICES)
    assert all(call.startswith(prefix) for call in model.calls)
    assert model.calls == [f"{prefix}{QUERY} {c}" for c in CHOICES]
    assert model.echos == [True] * len(CHOICES)
    # top-k logprobs are never read → not requested (cheaper over a long prompt)
    assert model.logprobs_args == [0] * len(CHOICES)


@pytest.mark.anyio
async def test_acc_and_acc_norm_diverge_and_score_is_acc_norm():
    task, _ = _make_task(n_shot=0)
    pre = _pre()
    inf = await task.infer(pre, TaskContext(sample_id=0, preprocess_result=pre))
    ctx = TaskContext(sample_id=0, preprocess_result=pre, infer_result=inf)

    post = await task.postprocess(inf, ctx)
    # The headline prediction is the acc_norm argmax; the raw-logprob argmax is
    # the other decision rule's answer, recorded alongside it.
    assert post["rollouts"][0]["prediction"] == 2  # argmax length-normalized
    assert post["extra"]["prediction_acc"] == 0  # argmax raw log-likelihood

    finalize, fb = await task.feedback(post, ctx)
    assert finalize is True
    # Co-equal metrics: both readings are named, and `correct` is the acc_norm one.
    assert fb["metrics"] == {"acc": False, "acc_norm": True}
    assert fb["rollouts"][0]["correct"] is True
    assert fb["reference"] == 2

    report = await task.report(
        [TaskContext(sample_id=0, preprocess_result=pre, feedback_result=fb)], []
    )
    assert report["acc"] == 0.0
    assert report["acc_norm"] == 100.0
    assert report["score"] == report["acc_norm"]  # headline metric is acc_norm
    assert report["fails"] == 0


@pytest.mark.anyio
async def test_fewshot_scoring_unaffected_by_prefix():
    # With a n_shot=1 prefix, continuation isolation still scores only the ending,
    # so the acc/acc_norm predictions match the n_shot=0 case.
    task, _ = _make_task(n_shot=1, train_docs=[TRAIN_A])
    await task.setup()
    prefix = task._fewshot_prefix
    pre = _pre(context=f"{prefix}{QUERY}")
    inf = await task.infer(pre, TaskContext(sample_id=0, preprocess_result=pre))
    post = await task.postprocess(
        inf, TaskContext(sample_id=0, preprocess_result=pre, infer_result=inf)
    )
    assert post["extra"]["prediction_acc"] == 0
    assert post["rollouts"][0]["prediction"] == 2


@pytest.mark.anyio
async def test_report_handles_empty_finals():
    task, _ = _make_task(n_shot=0)
    report = await task.report([], [TaskContext(sample_id=0)])
    # The declarations are on the empty path too: which column the headline would
    # have come from and which population it is over are properties of the task,
    # not of whether this run scored anything.
    assert report == {
        "score": 0.0,
        "acc": 0.0,
        "acc_norm": 0.0,
        "fails": 1,
        "score_key": "acc_norm",
        "denominator_policy": "requested",
    }


@pytest.mark.anyio
async def test_report_counts_fails_in_denominator():
    # 1 correct final + 1 pipeline fail → 50% (fails in denominator), not 100%.
    # Locks against reverting to the old len(finals)-only denominator.
    task, _ = _make_task(n_shot=0)
    metrics: dict[str, bool | float] = {"acc": True, "acc_norm": True}
    fb = build_judgement_record(
        0, [build_rollout_judgement(0, True, metrics=metrics)], metrics=metrics
    )
    finals = [TaskContext(sample_id=0, feedback_result=fb)]
    fails = [TaskContext(sample_id=1)]
    report = await task.report(finals, fails)
    assert report["acc"] == 50.0
    assert report["acc_norm"] == 50.0
    assert report["score"] == 50.0
    assert report["fails"] == 1


@pytest.mark.anyio
async def test_report_interval_rides_acc_norm_not_acc():
    """The interval must be on the LENGTH-NORMALISED axis -- the headline.

    `acc` and `acc_norm` are co-equal published columns, so they are built to
    disagree here: every sample is `acc`-correct and half are `acc_norm`-correct.
    An interval read off `acc` would sit at 100.0, bracketing a number this
    report does not headline; the assertion that it stays strictly below `acc`
    is what fails if the wrong metric is read.
    """
    task, _ = _make_task(n_shot=0)

    def _final(sample_id: int, *, norm: bool) -> TaskContext:
        metrics: dict[str, bool | float] = {"acc": True, "acc_norm": norm}
        return TaskContext(
            sample_id=sample_id,
            feedback_result=build_judgement_record(
                0,
                [build_rollout_judgement(0, norm, metrics=metrics)],
                metrics=metrics,
            ),
        )

    finals = [
        _final(0, norm=True),
        _final(1, norm=True),
        _final(2, norm=False),
        _final(3, norm=False),
    ]
    report = await task.report(finals, [])

    assert report["acc"] == 100.0
    assert report["score"] == report["acc_norm"] == 50.0
    assert report["n_problems"] == 4
    interval = report["score_ci95"]
    assert isinstance(interval, list)
    lo, hi = interval
    assert lo < report["score"] < hi
    # Strictly below `acc`: on the `acc` axis every value is 1.0, which would
    # push the interval to the top of the range instead.
    assert hi < report["acc"]
    # `acc_norm` is `score` under its own name, so it repeats the headline bounds;
    # `acc` is the co-equal column and gets its OWN, estimated over its own
    # values. Which is exactly the saturated interval the headline must not be:
    # the two being different is what fails if `acc` borrowed the headline's.
    assert report["acc_norm_ci95"] == [lo, hi]
    acc_interval = report["acc_ci95"]
    assert isinstance(acc_interval, list)
    assert acc_interval != interval
    assert acc_interval[1] == 100.0
    assert acc_interval[0] < report["acc"]
    assert report["ci95_units"] == {
        "score": "n_problems",
        "acc_norm": "n_problems",
        "acc": "n_problems",
    }
    # The task tests call report() directly, so the runner's finalizer never sees
    # this dict -- run the validator here or a missing declaration ships.
    assert interval_declaration_problems(report) == []


@pytest.mark.anyio
async def test_replay_echoed_logprobs_for_all_endings(tmp_path):
    async def score(label, endings, **config):
        row = _doc("Test", "A.", "he", endings, label)
        ds = HellaSwagDataset(
            _hf_dict=HFDatasetDict({"test": HFDataset.from_list([row])})
        )
        model = _PPLMockModel(CHOICES, LLS)
        task = HellaSwagFewShotPPLTask(ds, model, n_shot=0)
        report = await TaskRunner(task, make_config(tmp_path, **config)).arun()
        return report["score"], len(model.calls)

    assert await score("2", CHOICES) == (100, 4)
    assert await score("0", CHOICES, resume=True) == (0, 0)
    swapped = [*CHOICES[:2], CHOICES[3], CHOICES[2]]
    assert await score("3", swapped, resume=True) == (100, 2)
