"""Unit tests for sieval.cli.dataset commands (list + show).

AI-Generated Code - Claude Sonnet 4.6 (Anthropic)
"""

import hashlib
import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from sieval.cli.dataset.commands import dataset_app
from sieval.core.datasets.meta import Category, DatasetMeta, Level1Category
from sieval.datasets.aime_2024 import AIME_2024_REVISION
from sieval.datasets.downloaders.local import LocalSourceUnavailable
from tests.unit.cli.conftest import stage_hf_snapshot

AIME_2024_SOURCE = f"hf:HuggingFaceH4/aime_2024@{AIME_2024_REVISION}"

runner = CliRunner()


def _pins_match():
    """Treat every resident source as the pinned bytes. For tests that stub
    `is_downloaded` with nothing on disk: the pin comparison is covered by
    `tests/unit/datasets/downloaders/test_staged.py`."""
    return patch(
        "sieval.datasets.downloaders.staged._pin_mismatch_reason", return_value=None
    )


def test_dataset_list_shows_pilot_rows():
    result = runner.invoke(dataset_app, ["list"])
    assert result.exit_code == 0, result.output
    assert "aime_2024" in result.output


def test_dataset_list_domain_filter():
    result = runner.invoke(
        dataset_app, ["list", "--domain", "Mathematics", "-o", "json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)["data"]
    assert payload and all("Mathematics" in row["domain"].split("/") for row in payload)


def test_dataset_list_json_output():
    result = runner.invoke(dataset_app, ["list", "-o", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["ok"] is True
    assert payload["command"] == "dataset.list"
    data = payload["data"]
    assert isinstance(data, list) and len(data) >= 11
    # Every row has expected keys
    assert {"name", "domain", "license", "deps_group", "gated", "ready"} <= set(data[0])
    assert all(isinstance(row["gated"], bool) for row in data)


def test_dataset_show_known():
    result = runner.invoke(dataset_app, ["show", "aime_2024", "-o", "json"])
    assert result.exit_code == 0
    data = json.loads(result.output)["data"]
    assert data["name"] == "aime_2024"
    assert "tasks" in data
    # New contract: ready + missing are first-class wire fields.
    assert data["ready"] in {"yes", "no", "unknown"}
    assert isinstance(data["missing"], list)


def test_dataset_show_unknown():
    result = runner.invoke(dataset_app, ["show", "nonexistent_zzz"])
    assert result.exit_code != 0


# ---------------------------------------------------------------------------
# download tests
# ---------------------------------------------------------------------------


def test_dataset_download_unknown_name():
    result = runner.invoke(dataset_app, ["download", "nonexistent_zzz"])
    assert result.exit_code != 0


def test_dataset_download_requires_exactly_one_target():
    # neither name nor domain nor --all
    result = runner.invoke(dataset_app, ["download"])
    assert result.exit_code != 0
    # name + --all both given
    result = runner.invoke(dataset_app, ["download", "aime_2024", "--all"])
    assert result.exit_code != 0


def test_dataset_download_by_name_invokes_handler(tmp_path):
    with (
        patch("sieval.datasets.downloaders.url.URLHandler.download") as mock_url_dl,
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=False,
        ),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        mock_url_dl.return_value = tmp_path
        result = runner.invoke(
            dataset_app,
            ["download", "drop", "--data-dir", str(tmp_path)],
        )
        assert result.exit_code == 0, result.output
        # DROP has 2 URL sources — handler called twice
        assert mock_url_dl.call_count == 2


def test_dataset_download_skips_when_already_present(tmp_path):
    with (
        _pins_match(),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=True,
        ),
        patch("sieval.datasets.downloaders.url.URLHandler.download") as mock_url_dl,
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=True
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download") as mock_hf_dl,
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "drop", "--data-dir", str(tmp_path)],
        )
        assert result.exit_code == 0
        mock_url_dl.assert_not_called()
        mock_hf_dl.assert_not_called()


def test_dataset_download_force_redownloads(tmp_path):
    with (
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=True,
        ),
        patch("sieval.datasets.downloaders.url.URLHandler.download") as mock_url_dl,
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        mock_url_dl.return_value = tmp_path
        result = runner.invoke(
            dataset_app,
            ["download", "drop", "--data-dir", str(tmp_path), "--force"],
        )
        assert result.exit_code == 0
        assert mock_url_dl.call_count == 2  # 2 sources for DROP


def test_dataset_download_all_iterates_all_pilots(tmp_path):
    """`--all` must iterate every registered dataset. A no-op loop would also
    pass an `assert_not_called()` check on `download()`, so discriminating
    power comes from counting `is_downloaded` probes: one per source across
    the pilot set."""
    from sieval.meta import load_index

    datasets, _ = load_index()
    expected_hf_sources = sum(
        1 for m in datasets for s in m.source if s.startswith("hf:")
    )
    expected_url_sources = sum(
        1 for m in datasets for s in m.source if s.startswith("url:")
    )
    expected_local_sources = sum(
        1 for m in datasets for s in m.source if s.startswith("local:")
    )

    with (
        _pins_match(),
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=True
        ) as mock_hf_probe,
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=True,
        ) as mock_url_probe,
        patch(
            "sieval.datasets.downloaders.local.LocalHandler.is_downloaded",
            return_value=True,
        ) as mock_local_probe,
        patch("sieval.datasets.downloaders.hf.HFHandler.download") as mock_hf,
        patch("sieval.datasets.downloaders.url.URLHandler.download") as mock_url,
        patch("sieval.datasets.downloaders.local.LocalHandler.download") as mock_local,
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "--all", "--data-dir", str(tmp_path)],
        )
        assert result.exit_code == 0
        # Iteration proof: every registered source was probed exactly once.
        assert mock_hf_probe.call_count == expected_hf_sources
        assert mock_url_probe.call_count == expected_url_sources
        assert mock_local_probe.call_count == expected_local_sources
        # Already-downloaded short-circuit means download() itself stays cold.
        mock_hf.assert_not_called()
        mock_url.assert_not_called()
        mock_local.assert_not_called()


def test_dataset_download_all_aggregates_failures(tmp_path):
    """Batch mode (`--all`/`--domain`) must not abort on first failure — it
    collects errors, continues, and reports a summary at the end with exit=1.

    Regression: early `--all` implementation propagated the first exception,
    leaving the rest of the batch unattempted and the user without a full
    failure list to act on.
    """

    def fail_hf(_source, _dest_root, dataset_name, _force):
        raise RuntimeError(f"boom: {dataset_name}")

    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded",
            return_value=False,
        ),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=False,
        ),
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.download",
            side_effect=fail_hf,
        ) as mock_hf,
        patch(
            "sieval.datasets.downloaders.url.URLHandler.download",
            return_value=tmp_path,
        ) as mock_url,
    ):
        result = runner.invoke(
            dataset_app, ["download", "--all", "--data-dir", str(tmp_path)]
        )
    assert result.exit_code == 1, result.output
    # Every HF-sourced dataset was attempted despite failures.
    assert mock_hf.call_count >= 2
    # Non-HF (url:) datasets still got processed — pipeline didn't short-circuit.
    assert mock_url.call_count >= 1
    # Aggregate summary present.
    assert "failed" in result.output.lower()


def test_dataset_download_single_name_fails_fast(tmp_path):
    """Single-name invocation preserves fail-fast; the user asked for exactly
    one dataset, so the first exception propagates as-is."""
    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded",
            return_value=False,
        ),
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.download",
            side_effect=RuntimeError("boom"),
        ),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(tmp_path)],
        )
    assert result.exit_code != 0


def test_dataset_download_warns_when_data_dir_differs_from_default(
    tmp_path, monkeypatch
):
    """`--data-dir X` with $SIEVAL_DATA_DIR pointing elsewhere must warn so
    the user isn't confused when `sieval task list` / `sieval eval` later
    reports ready=no on the just-downloaded data."""
    env_root = tmp_path / "env"
    env_root.mkdir()
    override = tmp_path / "override"
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(env_root))

    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=True
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download"),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(override)],
        )
    assert result.exit_code == 0, result.output
    # Warning must name both paths + the env var to be actionable.
    assert "SIEVAL_DATA_DIR" in result.output
    assert str(override) in result.output
    assert str(env_root) in result.output


def test_dataset_download_no_warning_when_data_dir_matches_env(tmp_path, monkeypatch):
    """If --data-dir agrees with $SIEVAL_DATA_DIR, no mismatch warning."""
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=True
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download"),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(tmp_path)],
        )
    assert result.exit_code == 0
    assert "SIEVAL_DATA_DIR" not in result.output


def test_dataset_download_no_warning_without_data_dir_flag(tmp_path, monkeypatch):
    """No --data-dir → env / default governs; no mismatch to warn about."""
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=True
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download"),
    ):
        result = runner.invoke(dataset_app, ["download", "aime_2024"])
    assert result.exit_code == 0
    assert "SIEVAL_DATA_DIR" not in result.output


def test_dataset_download_domain_filter(tmp_path):
    # Mathematics now includes URL datasets. No domain filter test should
    # depend on the reachability of a dataset host.
    with (
        _pins_match(),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=True,
        ) as mock_url,
        patch("sieval.datasets.downloaders.url.URLHandler.download") as fetch_url,
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=False
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download") as mock_hf,
    ):
        mock_hf.return_value = tmp_path
        result = runner.invoke(
            dataset_app,
            ["download", "--domain", "Mathematics", "--data-dir", str(tmp_path)],
        )
        assert result.exit_code == 0
        assert mock_url.called
        fetch_url.assert_not_called()
        assert mock_hf.call_count >= 1


# ── download: unified output contract ──────────────────────────────────────


def test_dataset_download_json_stdout_is_pure_json_while_progress_streams(tmp_path):
    """The whole point of giving `download` an `--output` flag.

    Progress is emitted *while* the download runs, so it can only coexist with
    `--output json` if it lands on stderr. Asserting the payload parses is not
    enough — a single stray `print` upstream of it would break a real caller's
    `| jq` — so this also pins that the progress text is on stderr and absent
    from stdout.
    """
    with (
        patch("sieval.datasets.downloaders.url.URLHandler.download"),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=False,
        ),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app, ["download", "drop", "--data-dir", str(tmp_path), "-o", "json"]
        )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)  # would raise if progress leaked to stdout
    assert payload["command"] == "dataset.download"
    assert payload["ok"] is True
    assert "fetching" in result.stderr
    assert "fetching" not in result.stdout


def test_dataset_download_json_success_payload_reports_per_dataset_counts(tmp_path):
    with (
        patch("sieval.datasets.downloaders.url.URLHandler.download"),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=False,
        ),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app, ["download", "drop", "--data-dir", str(tmp_path), "-o", "json"]
        )

    data = json.loads(result.stdout)["data"]
    assert data["data_dir"] == str(tmp_path)
    assert (data["requested"], data["succeeded"], data["failed"]) == (1, 1, 0)
    # DROP has 2 URL sources, neither already present.
    assert data["datasets"] == [
        {
            "name": "drop",
            "ok": True,
            "fetched": 2,
            "already_present": 0,
            "error": None,
            "warnings": [],
        }
    ]


def test_dataset_download_json_unknown_name_is_structured(tmp_path, monkeypatch):
    # --data-dir agreeing with the env keeps the mismatch warning out, so the
    # payload can be asserted whole.
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    result = runner.invoke(
        dataset_app,
        ["download", "nonexistent_zzz", "--data-dir", str(tmp_path), "-o", "json"],
    )

    assert result.exit_code == 1
    # `data` is present here too, so `data.failed` / `data.datasets` are
    # unconditional reads across every download outcome. One dataset was
    # requested and it failed — not `requested: 0`.
    assert json.loads(result.stdout) == {
        "command": "dataset.download",
        "ok": False,
        "data": {
            "data_dir": str(tmp_path),
            "requested": 1,
            "succeeded": 0,
            "failed": 1,
            "datasets": [
                {
                    "name": "nonexistent_zzz",
                    "ok": False,
                    "fetched": 0,
                    "already_present": 0,
                    "error": "Dataset 'nonexistent_zzz' is not registered.",
                    "warnings": [],
                }
            ],
        },
        "error": "Dataset 'nonexistent_zzz' is not registered.",
    }


def test_dataset_download_json_batch_failures_are_itemised(tmp_path):
    """Batch failure must be machine-readable per dataset, not just a count."""

    def fail_hf(_source, _dest_root, dataset_name, **_kwargs):
        raise RuntimeError(f"boom: {dataset_name}")

    with (
        _pins_match(),
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=False
        ),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=True,
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download", side_effect=fail_hf),
        patch(
            "sieval.datasets.downloaders.local.LocalHandler.is_downloaded",
            return_value=True,
        ),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
        # Gated datasets are refused before `download` without a token.
        patch("sieval.cli.dataset.commands.get_token", return_value="hf_x"),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "--all", "--data-dir", str(tmp_path), "-o", "json"],
        )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    data = payload["data"]
    assert data["failed"] > 0
    assert data["requested"] == data["succeeded"] + data["failed"]
    assert payload["error"] == (
        f"{data['failed']} of {data['requested']} dataset(s) failed."
    )
    failed = [r for r in data["datasets"] if not r["ok"]]
    assert len(failed) == data["failed"]
    assert all(r["error"].startswith("boom: ") for r in failed)


def test_dataset_download_records_have_one_shape_regardless_of_outcome(tmp_path):
    """Every record carries every key, so a caller never has to branch on `ok`
    before reading `fetched`. Mixed batch: `--all` with one source class
    failing leaves both kinds in the same list.
    """

    def fail_hf(_source, _dest_root, dataset_name, **_kwargs):
        raise RuntimeError(f"boom: {dataset_name}")

    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=False
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download", side_effect=fail_hf),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=True,
        ),
        patch(
            "sieval.datasets.downloaders.local.LocalHandler.is_downloaded",
            return_value=True,
        ),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
        patch("sieval.cli.dataset.commands.extras_unsatisfied", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "--all", "--data-dir", str(tmp_path), "-o", "json"],
        )

    records = json.loads(result.stdout)["data"]["datasets"]
    expected_keys = {"name", "ok", "fetched", "already_present", "error", "warnings"}
    assert {r["ok"] for r in records} == {True, False}  # both kinds present
    assert all(set(r) == expected_keys for r in records)
    # The aggregate a caller actually writes, over the whole list — it used to
    # KeyError on the failure records, which are the ones worth inspecting.
    failed = [r for r in records if not r["ok"]]
    assert failed and all(r["fetched"] == r["already_present"] == 0 for r in failed)
    assert sum(r["fetched"] + r["already_present"] for r in records) == sum(
        r["already_present"] for r in records if r["ok"]
    )  # every url/local source was already present; the hf ones all failed


def test_dataset_download_attributes_warnings_to_their_dataset(tmp_path, monkeypatch):
    """Per-dataset warnings ride on the record, not a flat command-level list.

    With `--all` a flat list leaves 40-odd unattributed strings — the
    human-only-text problem this payload exists to avoid.
    """
    # --data-dir agreeing with the env keeps the mismatch warning (which *is*
    # command-scoped) out, so the command-level absence below is meaningful.
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    meta = DatasetMeta(
        name="ds",
        display_name="ds",
        description="d",
        source=("url:https://example.com/f.csv",),
        categories=(Category(Level1Category.CODE, "CodeGeneration"),),
        deps_group="math",
    )
    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = True

    with (
        patch("sieval.cli.dataset.commands.load_index", return_value=([meta], [])),
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
        patch(
            "sieval.cli.dataset.commands.extras_unsatisfied",
            return_value=["sympy>=1.13"],
        ),
    ):
        result = runner.invoke(
            dataset_app, ["download", "ds", "--data-dir", str(tmp_path), "-o", "json"]
        )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    (record,) = payload["data"]["datasets"]
    assert any("requires extras group 'math'" in w for w in record["warnings"])
    # Not duplicated into the command-level list, which stays command-scoped.
    assert "warnings" not in payload


def test_dataset_download_keeps_warnings_raised_past_on_the_record(tmp_path):
    """A BYO corpus emits its per-file instructions and *then* raises. Those
    instructions are the actionable half, so they must survive onto the failed
    record rather than being lost with the return value.
    """
    metas = [
        DatasetMeta(
            name=n,
            display_name=n,
            description="d",
            source=("local:corpus.jsonl",),
            categories=(Category(Level1Category.CODE, "CodeGeneration"),),
        )
        for n in ("byo_a", "byo_b")  # 2 metas ⇒ batch mode, so failures itemise
    ]
    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    fake_handler.download.side_effect = LocalSourceUnavailable("place it at <path>")

    with (
        patch("sieval.cli.dataset.commands.load_index", return_value=(metas, [])),
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "--all", "--data-dir", str(tmp_path), "-o", "json"],
        )

    assert result.exit_code == 1
    records = json.loads(result.stdout)["data"]["datasets"]
    assert [r["ok"] for r in records] == [False, False]
    assert all("place it at <path>" in " ".join(r["warnings"]) for r in records)
    assert all("bring-your-own" in r["error"] for r in records)


def test_dataset_download_usage_error_is_structured_in_json():
    """Exactly-one-target is a usage error: exit 2, and still parseable.

    Invoked through the real `sieval` app, not `dataset_app`, because the
    command name on this path is derived from Click's context rather than
    hardcoded — the sub-app alone would report a truncated `"download"`.
    """
    from sieval.cli.main import app

    result = runner.invoke(app, ["dataset", "download", "-o", "json"], prog_name="siev")

    assert result.exit_code == 2
    assert json.loads(result.stdout) == {
        "command": "dataset.download",
        "ok": False,
        "error": "Exactly one of <name>, --domain, or --all must be provided.",
    }


def test_dataset_download_data_dir_warning_ships_in_the_json_payload(
    tmp_path, monkeypatch
):
    """The warning must reach a machine caller too, not only the stderr stream."""
    env_root = tmp_path / "env"
    env_root.mkdir()
    override = tmp_path / "override"
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(env_root))

    with (
        patch(
            "sieval.datasets.downloaders.hf.HFHandler.is_downloaded", return_value=True
        ),
        patch("sieval.datasets.downloaders.hf.HFHandler.download"),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(override), "-o", "json"],
        )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert any(
        str(override) in w and "SIEVAL_DATA_DIR" in w for w in payload["warnings"]
    )
    # Still emitted live as well — a download can be Ctrl-C'd long before the
    # final payload is rendered.
    assert "SIEVAL_DATA_DIR" in result.stderr


def test_dataset_download_domain_matching_nothing_is_success_with_zero_requested():
    """Matching no datasets is a no-op, not a failure: exit 0, requested=0."""
    with patch("sieval.cli.dataset.commands.load_index", return_value=([], [])):
        result = runner.invoke(
            dataset_app, ["download", "--domain", "Mathematics", "-o", "json"]
        )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["data"]["requested"] == 0
    assert payload["data"]["datasets"] == []
    assert any("No datasets matched" in w for w in payload["warnings"])


def test_dataset_download_text_mode_summarises_outcome(tmp_path):
    with (
        patch("sieval.datasets.downloaders.url.URLHandler.download"),
        patch(
            "sieval.datasets.downloaders.url.URLHandler.is_downloaded",
            return_value=False,
        ),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        result = runner.invoke(
            dataset_app, ["download", "drop", "--data-dir", str(tmp_path)]
        )

    assert result.exit_code == 0, result.output
    assert f"1 dataset(s) ready in {tmp_path}" in result.output


# ── readiness correctness (regression tests for C1 bug, migrated from downloaded) ──


def test_dataset_list_ready_no_when_cache_empty(tmp_path, monkeypatch):
    """Empty data dir → all rows report ready=no."""
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    result = runner.invoke(dataset_app, ["list", "-o", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)["data"]
    assert payload and all(row["ready"] == "no" for row in payload)


def test_dataset_list_ready_yes_only_for_present_dataset(tmp_path, monkeypatch):
    """Marking one dataset as present must not flag others under the same scheme.

    Regression: before the C1 fix, _downloaded_status checked whether the
    hf-cache directory existed at all (wrong path AND not dataset-specific),
    so downloading any HF dataset falsely flagged every HF-sourced dataset.
    Under the new `ready` field the per-source granularity is explicit.
    """
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    stage_hf_snapshot(tmp_path, AIME_2024_SOURCE, "train.parquet")

    result = runner.invoke(dataset_app, ["list", "-o", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)["data"]
    row_by_name = {row["name"]: row for row in payload}
    # aime_2024 has no deps_group today → with the snapshot staged, ready=yes.
    # If a future index revision adds deps_group, adjust this test and the
    # adjacent load-index check.
    assert row_by_name["aime_2024"]["ready"] == "yes"
    assert row_by_name["aime_2025"]["ready"] == "no"
    assert row_by_name["mmlu"]["ready"] == "no"


def test_dataset_list_ready_all_sources_required_for_multi_source(
    tmp_path, monkeypatch
):
    """DROP has 2 URL sources; both must exist for ready=yes."""
    from sieval.datasets.downloaders.url import _basename

    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    # Presence only: checksum agreement is covered by the staged-probe tests.
    monkeypatch.setattr(
        "sieval.datasets.downloaders.staged._pin_mismatch_reason",
        lambda *_: None,
    )
    train_url = (
        "https://openaipublic.blob.core.windows.net/simple-evals/drop_v0_train.jsonl.gz"
    )
    dev_url = (
        "https://openaipublic.blob.core.windows.net/simple-evals/drop_v0_dev.jsonl.gz"
    )
    drop_dir = tmp_path / "drop"
    drop_dir.mkdir(parents=True)
    (drop_dir / _basename(train_url)).touch()

    result = runner.invoke(dataset_app, ["list", "-o", "json"])
    payload = json.loads(result.output)["data"]
    # drop has deps_group=None today → single file present = "no" (missing data).
    assert {r["name"]: r["ready"] for r in payload}["drop"] == "no"

    (drop_dir / _basename(dev_url)).touch()
    result = runner.invoke(dataset_app, ["list", "-o", "json"])
    payload = json.loads(result.output)["data"]
    # Both files present + deps_group=None → ready=yes.
    assert {r["name"]: r["ready"] for r in payload}["drop"] == "yes"


def test_dataset_show_suggested_path_for_hf_source():
    """HF dataset → suggested_path is the repo id."""
    result = runner.invoke(dataset_app, ["show", "aime_2024", "-o", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)["data"]
    assert data["suggested_path"] == "HuggingFaceH4/aime_2024"


def test_dataset_show_suggested_path_strips_hf_revision_pin():
    """Pinned HF dataset source still suggests the bare repo id for YAML path."""
    result = runner.invoke(dataset_app, ["show", "theoremqa", "-o", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)["data"]
    assert data["suggested_path"] == "TIGER-Lab/TheoremQA"
    assert data["source"] == [
        "hf:TIGER-Lab/TheoremQA@a340b1782960a712843aae3ed25f1e013cc008a5"
    ]


def test_dataset_show_suggested_path_for_url_source():
    """URL dataset → suggested_path is ${SIEVAL_DATA_DIR}/<name> (literal)."""
    result = runner.invoke(dataset_app, ["show", "drop", "-o", "json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)["data"]
    assert data["suggested_path"] == "${SIEVAL_DATA_DIR}/drop"


def test_dataset_list_text_shows_ready_and_drops_downloaded(tmp_path, monkeypatch):
    """READY column always visible; DOWNLOADED column gone (wire-contract change).

    Collapse mechanism itself is covered by `TestCollapseConstantColumns`;
    asserting a specific pilot column (e.g. DEPS_GROUP) would bind this
    test to current pilot value distribution.
    """
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    result = runner.invoke(dataset_app, ["list"])
    assert result.exit_code == 0
    assert "READY" in result.output
    assert "DOWNLOADED" not in result.output


def test_download_one_deletes_and_raises_on_checksum_mismatch(tmp_path):
    import pytest

    from sieval.cli.dataset.commands import _download_one
    from sieval.core.datasets.meta import Category, DatasetMeta, Level1Category

    meta = DatasetMeta(
        name="ds",
        display_name="ds",
        description="d",
        source=("url:https://example.com/f.csv",),
        categories=(Category(Level1Category.CODE, "CodeGeneration"),),
        checksums=(("f.csv", "sha256:" + "a" * 64),),
    )

    def fake_download(_source, dest_root, dataset_name, **_kwargs):  # noqa: ARG001
        (dest_root / dataset_name).mkdir(parents=True, exist_ok=True)
        (dest_root / dataset_name / "f.csv").write_bytes(b"wrong-bytes")

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    fake_handler.download.side_effect = fake_download

    with (
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        pytest.raises(RuntimeError, match="checksum verification failed"),
    ):
        _download_one(meta, tmp_path, False, [])

    assert not (tmp_path / "ds" / "f.csv").exists()  # bad file deleted


def test_download_one_refuses_present_file_that_fails_its_checksum(tmp_path):
    """A resident file with other bytes is refused, not skipped as present and
    not deleted: in a shared data dir it may be someone's own copy."""
    import pytest

    from sieval.cli.dataset.commands import _download_one
    from sieval.core.datasets.meta import Category, DatasetMeta, Level1Category

    meta = DatasetMeta(
        name="ds",
        display_name="ds",
        description="d",
        source=("url:https://example.com/f.csv",),
        categories=(Category(Level1Category.CODE, "CodeGeneration"),),
        checksums=(("f.csv", "sha256:" + "a" * 64),),
    )
    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "f.csv").write_bytes(b"other-bytes")

    with (
        patch("sieval.datasets.downloaders.url.URLHandler.download") as mock_dl,
        pytest.raises(RuntimeError, match=r"not the pinned data: f\.csv has sha256:"),
    ):
        _download_one(meta, tmp_path, False, [])

    mock_dl.assert_not_called()
    assert (tmp_path / "ds" / "f.csv").read_bytes() == b"other-bytes"


def test_dataset_show_text_renders_ready_and_missing(tmp_path, monkeypatch):
    """ready=no path renders the Missing: block + suppresses downloaded."""
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    result = runner.invoke(dataset_app, ["show", "drop"])
    assert result.exit_code == 0
    assert "Ready:" in result.output
    assert "Downloaded:" not in result.output
    # drop has 2 URL sources in empty tmp → data axis missing. Match the
    # indented `  data  ` kind label specifically (not as a substring of
    # "dataset-deps", which also contains "data").
    assert "Missing:" in result.output
    import re

    # _render_missing_entry emits "  data         <src>" — match the label
    # as a whole word preceded by two-space indent and followed by whitespace.
    assert re.search(r"^  data\s", result.output, re.MULTILINE), (
        f"expected an indented 'data' kind line in Missing block; got:\n{result.output}"
    )


def _gated_meta(
    *, gated: bool = True, source: tuple[str, ...] = ("hf:org/gds@abc123",)
) -> DatasetMeta:
    return DatasetMeta(
        name="gds",
        display_name="gds",
        description="d",
        source=source,
        categories=(Category(Level1Category.KNOWLEDGE, "Multi-domain"),),
        gated=gated,
    )


def test_dataset_show_reports_gated():
    result = runner.invoke(dataset_app, ["show", "hle", "-o", "json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["data"]["gated"] is True

    result = runner.invoke(dataset_app, ["show", "hle"])
    assert result.exit_code == 0, result.output
    assert "Gated:         yes" in result.output


def test_download_one_refuses_gated_source_without_token(tmp_path):
    from sieval.cli.dataset.commands import _download_one

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    with (
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.get_token", return_value=None),
        patch("sieval.cli.dataset.commands.log_user") as log_user,
        pytest.raises(RuntimeError, match="no Hugging Face token") as exc_info,
    ):
        _download_one(_gated_meta(), tmp_path, False, [])

    message = str(exc_info.value)
    assert "'gds' is a gated Hugging Face dataset" in message
    assert "https://huggingface.co/datasets/org/gds" in message
    fake_handler.download.assert_not_called()
    log_user.assert_not_called()  # no "fetching" line for a fetch never made


def test_download_one_proceeds_on_gated_source_with_token(tmp_path):
    from sieval.cli.dataset.commands import _download_one

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    with (
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.get_token", return_value="hf_x"),
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        record = _download_one(_gated_meta(), tmp_path, False, [])

    assert record["ok"] is True
    assert fake_handler.download.call_count == 1


def test_download_one_skips_token_check_for_ungated_source(tmp_path):
    from sieval.cli.dataset.commands import _download_one

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    with (
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.get_token", return_value=None) as token,
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        record = _download_one(_gated_meta(gated=False), tmp_path, False, [])

    assert record["ok"] is True
    token.assert_not_called()


def test_download_one_checks_token_only_for_hf_source_of_gated_dataset(tmp_path):
    from sieval.cli.dataset.commands import _download_one

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    meta = _gated_meta(source=("hf:org/gds@abc123", "url:https://example.com/x.csv"))
    with (
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.get_token", return_value="hf_x") as token,
        patch("sieval.cli.dataset.commands.verify_checksums", return_value=[]),
    ):
        record = _download_one(meta, tmp_path, False, [])

    assert record["ok"] is True
    assert fake_handler.download.call_count == 2
    token.assert_called_once()


@pytest.mark.parametrize(
    ("gated", "expected"),
    [
        (True, "'gds' is a gated Hugging Face dataset and the Hub refused access"),
        (False, "not registered gated=True"),
    ],
)
def test_download_one_rewraps_gated_repo_error(tmp_path, gated, expected):
    from huggingface_hub.errors import GatedRepoError

    from sieval.cli.dataset.commands import _download_one

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    fake_handler.download.side_effect = GatedRepoError("401 Client Error")
    with (
        patch("sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler),
        patch("sieval.cli.dataset.commands.get_token", return_value="hf_x"),
        pytest.raises(RuntimeError) as exc_info,
    ):
        _download_one(_gated_meta(gated=gated), tmp_path, False, [])

    assert expected in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, GatedRepoError)


def _hand_place_aime_2024(dest_root):
    """Issue #179: the repo dir holds a `train.jsonl` no download wrote."""
    local_dir = dest_root / "HuggingFaceH4" / "aime_2024"
    local_dir.mkdir(parents=True)
    (local_dir / "train.jsonl").write_text("{}\n")
    return local_dir


def test_dataset_download_refuses_a_hand_placed_copy(tmp_path):
    """Neither skipped as present nor deleted: the user is told to `--force`."""
    local_dir = _hand_place_aime_2024(tmp_path)
    with patch("sieval.datasets.downloaders.hf.HFHandler.download") as mock_dl:
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(tmp_path), "-o", "json"],
        )
    assert result.exit_code == 1
    error = json.loads(result.stdout)["error"]
    assert "train.jsonl has no download record" in error
    assert "sieval dataset download aime_2024 --force" in error
    mock_dl.assert_not_called()
    assert (local_dir / "train.jsonl").exists()


def test_dataset_download_refuses_a_dir_holding_only_non_data_files(tmp_path):
    """`snapshot_download` would keep the stray file, so a plain download that
    proceeded would report success and leave the source stale."""
    local_dir = tmp_path / "HuggingFaceH4" / "aime_2024"
    local_dir.mkdir(parents=True)
    (local_dir / "old_copy.jsonl.gz").write_bytes(b"x")
    with patch("sieval.datasets.downloaders.hf.HFHandler.download") as mock_dl:
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(tmp_path), "-o", "json"],
        )
    assert result.exit_code == 1
    assert (
        "old_copy.jsonl.gz has no download record" in json.loads(result.stdout)["error"]
    )
    mock_dl.assert_not_called()


def test_dataset_download_skips_the_pinned_snapshot(tmp_path):
    stage_hf_snapshot(tmp_path, AIME_2024_SOURCE, "train.parquet")
    with patch("sieval.datasets.downloaders.hf.HFHandler.download") as mock_dl:
        result = runner.invoke(
            dataset_app,
            ["download", "aime_2024", "--data-dir", str(tmp_path), "-o", "json"],
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["data"]["datasets"][0]["already_present"] == 1
    mock_dl.assert_not_called()


def test_dataset_show_reports_a_hand_placed_copy_as_stale(tmp_path, monkeypatch):
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    _hand_place_aime_2024(tmp_path)
    reason = "train.jsonl has no download record, so its revision is unknown"

    result = runner.invoke(dataset_app, ["show", "aime_2024", "-o", "json"])
    data = json.loads(result.output)["data"]
    assert data["ready"] == "no"
    assert data["missing"] == [
        {
            "kind": "data",
            "sources": [AIME_2024_SOURCE],
            "stale": {AIME_2024_SOURCE: reason},
        }
    ]

    text = runner.invoke(dataset_app, ["show", "aime_2024"]).output
    assert f"{AIME_2024_SOURCE}   [stale: {reason}]" in text


# ── a read-only or shared data dir (#187) ──


def _no_writes(path):
    def refuse(*_args, **_kwargs):
        raise AssertionError(f"wrote under {path}")

    return (
        patch("pathlib.Path.write_text", side_effect=refuse),
        patch("pathlib.Path.write_bytes", side_effect=refuse),
        patch("pathlib.Path.mkdir", side_effect=refuse),
        patch("pathlib.Path.replace", side_effect=refuse),
    )


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (["show", "gpqa_diamond"], "gpqa_diamond.csv has sha256:"),
        (["list"], '"name": "gpqa_diamond"'),
    ],
)
def test_dataset_reads_a_staged_url_dir_without_writing(
    tmp_path, monkeypatch, command, expected
):
    monkeypatch.setenv("SIEVAL_DATA_DIR", str(tmp_path))
    staged = tmp_path / "gpqa_diamond"
    staged.mkdir()
    (staged / "gpqa_diamond.csv").write_bytes(b"hand-placed")
    a, b, c, d = _no_writes(tmp_path)
    with a, b, c, d:
        result = runner.invoke(dataset_app, [*command, "-o", "json"])
    assert result.exit_code == 0, result.output
    assert expected in result.output
    assert sorted(p.name for p in staged.iterdir()) == ["gpqa_diamond.csv"]


def test_download_records_the_verified_checksum_for_later_reads(tmp_path):
    from sieval.cli.dataset.commands import _download_one
    from sieval.datasets.downloaders.staged import probe_source

    meta = DatasetMeta(
        name="ds",
        display_name="ds",
        description="d",
        source=("url:https://example.com/f.csv",),
        categories=(Category(Level1Category.CODE, "CodeGeneration"),),
        checksums=(("f.csv", "sha256:" + hashlib.sha256(b"ok").hexdigest()),),
    )

    def fake_download(_source, dest_root, dataset_name, **_kwargs):  # noqa: ARG001
        (dest_root / dataset_name).mkdir(parents=True, exist_ok=True)
        (dest_root / dataset_name / "f.csv").write_bytes(b"ok")

    fake_handler = MagicMock()
    fake_handler.is_downloaded.return_value = False
    fake_handler.download.side_effect = fake_download
    with patch(
        "sieval.cli.dataset.commands.resolve_handler", return_value=fake_handler
    ):
        _download_one(meta, tmp_path, False, [])

    assert (tmp_path / "ds/.sieval/download/f.csv.sha256").is_file()
    with patch("sieval.datasets.downloaders.staged.compute_sha256") as mock_hash:
        assert probe_source(meta, meta.source[0], tmp_path).status == "pinned"
    mock_hash.assert_not_called()
