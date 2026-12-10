"""Tests for sieval.infer.recipes.registry — recipe loading and layer resolution.

AI-Generated Code - Claude Opus 4.6 (Anthropic)
"""

import io
import itertools
import os
import re

import pytest
import yaml
from loguru import logger

from sieval.infer.introspect import _estimate_params_billions, extract_moe_info
from sieval.infer.recipes import (
    Recipe,
    capability_model_type,
    check_tested_versions,
    heavier_weights_warning,
    list_recipes,
    load_family_recipes,
    load_recipe,
    match_recipe,
    registry,
    resolve_capability_profile,
    resolve_hardware_profile,
)
from sieval.infer.recipes.registry import _parse_recipe


class TestListRecipes:
    def test_list_recipes(self) -> None:
        """Verify qwen3 recipes show up in the recipe list."""
        recipes = list_recipes()
        assert "qwen3-0.6b" in recipes
        assert "qwen3-8b" in recipes


class TestLoadRecipe:
    def test_load_recipe(self) -> None:
        """Verify loading qwen3-8b returns the expected two-layer structure."""
        recipe = load_recipe("qwen3-8b")
        assert isinstance(recipe, Recipe)
        assert recipe.known_issues == []

        # Hardware tiers present
        assert "H100-80G" in recipe.hardware
        assert "H200-141G" in recipe.hardware

        # H100-80G / bf16 / vllm has correct params
        h100_bf16_vllm = recipe.hardware["H100-80G"]["bf16"]["vllm"]
        assert h100_bf16_vllm["dtype"] == "bfloat16"
        assert h100_bf16_vllm["gpu_memory_utilization"] == 0.95
        assert h100_bf16_vllm["max_model_len"] == 32768

    def test_load_recipe_qwen3_06b(self) -> None:
        """Verify loading qwen3-0.6b returns expected structure."""
        recipe = load_recipe("qwen3-0.6b")
        assert isinstance(recipe, Recipe)
        assert recipe.size_range == (0.3, 1.0)
        assert "H100-80G" in recipe.hardware
        assert "H200-141G" in recipe.hardware

    def test_load_recipe_not_found(self) -> None:
        """Verify LookupError for nonexistent recipe."""
        with pytest.raises(LookupError, match="nonexistent-model"):
            load_recipe("nonexistent-model")

    def test_load_recipe_not_found_is_not_a_key_error(self) -> None:
        """The message is a sentence for the user, and `KeyError.__str__` is
        `repr(args[0])` — raising one here would reach the CLI double-quoted.
        `KeyError` subclasses `LookupError`, so the assertion above alone
        would not catch a regression to `KeyError`.
        """
        with pytest.raises(LookupError) as exc_info:
            load_recipe("nonexistent-model")

        assert not isinstance(exc_info.value, KeyError)
        assert str(exc_info.value).startswith("Recipe 'nonexistent-model' not found")

    def test_load_recipe_underscore_prefix_rejected(self) -> None:
        """Verify ValueError for underscore-prefixed recipe names (metadata keys).

        A reserved name is malformed input, not a lookup miss.
        """
        with pytest.raises(ValueError, match="must not start with '_'"):
            load_recipe("_metadata")

    def test_load_recipe_qwen3_235b_a22b_has_fp8_profile(self) -> None:
        """Verify qwen3-235b-a22b H100 has fp8 with correct max_model_len."""
        recipe = load_recipe("qwen3-235b-a22b")
        fp8_vllm = recipe.hardware["H100-80G"]["fp8"]["vllm"]
        assert fp8_vllm["max_model_len"] == 32768

    def test_hardware_overrides_removed(self) -> None:
        """Verify old fields don't exist on loaded recipe objects."""
        recipe = load_recipe("qwen3-8b")
        assert not hasattr(recipe, "frameworks")
        assert not hasattr(recipe, "hardware_overrides")
        assert not hasattr(recipe, "precision_overrides")


class TestParseRecipeLayers:
    """Tests for _parse_recipe with the hardware + capabilities structure."""

    def test_parse_hardware_structure(self) -> None:
        """Verify 4-level nested dict parsed correctly."""
        raw = {
            "hardware": {
                "H100-80G": {
                    "bf16": {
                        "vllm": {
                            "dtype": "bfloat16",
                            "gpu_memory_utilization": 0.95,
                            "max_model_len": 32768,
                        },
                        "sglang": {
                            "mem_fraction_static": 0.9,
                        },
                    },
                },
                "A100-80G": {
                    "bf16": {
                        "vllm": {
                            "dtype": "bfloat16",
                            "gpu_memory_utilization": 0.9,
                        },
                    },
                    "fp8": {
                        "vllm": {
                            "dtype": "fp8",
                            "max_model_len": 65536,
                        },
                    },
                },
            },
        }
        recipe = _parse_recipe("test-model", raw)
        assert "H100-80G" in recipe.hardware
        assert "A100-80G" in recipe.hardware
        assert "bf16" in recipe.hardware["H100-80G"]
        assert "vllm" in recipe.hardware["H100-80G"]["bf16"]
        assert recipe.hardware["H100-80G"]["bf16"]["vllm"]["dtype"] == "bfloat16"
        assert (
            recipe.hardware["H100-80G"]["bf16"]["vllm"]["gpu_memory_utilization"]
            == 0.95
        )
        assert recipe.hardware["A100-80G"]["fp8"]["vllm"]["dtype"] == "fp8"

    def test_parse_hardware_empty(self) -> None:
        """No hardware layer → empty dict."""
        raw: dict[str, object] = {"size_range": [6, 12]}
        recipe = _parse_recipe("test-8b", raw)
        assert recipe.hardware == {}

    def test_parse_preserves_other_fields(self) -> None:
        """known_issues and tested_versions survive alongside hardware."""
        raw = {
            "hardware": {
                "H100-80G": {
                    "bf16": {"vllm": {"dtype": "bfloat16"}},
                },
            },
            "known_issues": ["Some known issue"],
            "tested_versions": {"vllm": [">=0.8.0"]},
            "size_range": [6, 12],
        }
        recipe = _parse_recipe("test-8b", raw)
        assert recipe.known_issues == ["Some known issue"]
        assert recipe.tested_versions == {"vllm": [">=0.8.0"]}
        assert recipe.size_range == (6.0, 12.0)
        assert "H100-80G" in recipe.hardware

    def test_old_fields_ignored(self) -> None:
        """Old frameworks/hw_overrides/precision_overrides silently ignored."""
        raw = {
            "frameworks": {"vllm": {"dtype": "bfloat16"}},
            "hardware_overrides": {
                "A100-80G": {"vllm": {"gpu_memory_utilization": 0.9}},
            },
            "precision_overrides": {
                "fp8": {"A100-80G": {"vllm": {"max_model_len": 65536}}},
            },
            "hardware": {
                "H100-80G": {
                    "bf16": {"vllm": {"dtype": "bfloat16"}},
                },
            },
        }
        recipe = _parse_recipe("test-old", raw)
        # Old fields should not appear on Recipe
        assert not hasattr(recipe, "frameworks")
        assert not hasattr(recipe, "hardware_overrides")
        assert not hasattr(recipe, "precision_overrides")
        # The hardware layer should be parsed normally
        assert "H100-80G" in recipe.hardware


class TestResolveHardwareProfile:
    """Tests for resolve_hardware_profile."""

    @pytest.fixture
    def sample_recipe(self) -> Recipe:
        return Recipe(
            name="test-model",
            hardware={
                "H100-80G": {
                    "bf16": {
                        "vllm": {
                            "dtype": "bfloat16",
                            "gpu_memory_utilization": 0.95,
                            "max_model_len": 32768,
                        },
                        "sglang": {
                            "mem_fraction_static": 0.9,
                        },
                    },
                },
                "A100-80G": {
                    "bf16": {
                        "vllm": {
                            "dtype": "bfloat16",
                            "gpu_memory_utilization": 0.9,
                        },
                    },
                },
            },
        )

    def test_exact_match(self, sample_recipe: Recipe) -> None:
        """hw+prec+fw all match → correct params."""
        result = resolve_hardware_profile(
            sample_recipe, "NVIDIA H100-SXM5-80GB", "bf16", "vllm"
        )
        assert result is not None
        assert result["dtype"] == "bfloat16"
        assert result["gpu_memory_utilization"] == 0.95
        assert result["max_model_len"] == 32768

    def test_fuzzy_gpu_match(self, sample_recipe: Recipe) -> None:
        """'NVIDIA H100-SXM5-80GB' matches profile key 'H100-80G'."""
        result = resolve_hardware_profile(
            sample_recipe, "NVIDIA H100-SXM5-80GB", "bf16", "sglang"
        )
        assert result is not None
        assert result["mem_fraction_static"] == 0.9

    def test_precision_not_found_returns_none(self, sample_recipe: Recipe) -> None:
        """fp8 on H100 (only bf16 defined) → None."""
        result = resolve_hardware_profile(
            sample_recipe, "NVIDIA H100-SXM5-80GB", "fp8", "vllm"
        )
        assert result is None

    def test_gpu_not_found_returns_none(self, sample_recipe: Recipe) -> None:
        """Unknown GPU → None."""
        result = resolve_hardware_profile(
            sample_recipe, "NVIDIA V100-SXM2-32GB", "bf16", "vllm"
        )
        assert result is None

    def test_gpu_none_returns_none(self, sample_recipe: Recipe) -> None:
        """gpu_model=None → None."""
        result = resolve_hardware_profile(sample_recipe, None, "bf16", "vllm")
        assert result is None

    def test_precision_none_defaults_to_bf16(self, sample_recipe: Recipe) -> None:
        """precision=None → uses 'bf16'."""
        result = resolve_hardware_profile(
            sample_recipe, "NVIDIA H100-SXM5-80GB", None, "vllm"
        )
        assert result is not None
        assert result["dtype"] == "bfloat16"

    def test_framework_not_in_profile_returns_none(self, sample_recipe: Recipe) -> None:
        """'tensorrt' not in any profile → None."""
        result = resolve_hardware_profile(
            sample_recipe, "NVIDIA H100-SXM5-80GB", "bf16", "tensorrt"
        )
        assert result is None

    def test_empty_hardware_returns_none(self) -> None:
        """Empty hardware layer → None."""
        recipe = Recipe(name="empty", hardware={})
        result = resolve_hardware_profile(
            recipe, "NVIDIA H100-SXM5-80GB", "bf16", "vllm"
        )
        assert result is None

    def test_bare_product_name_matches_on_model_token(
        self, sample_recipe: Recipe
    ) -> None:
        """'NVIDIA H100' (no capacity reported) still matches 'H100-80G'.

        A product name can never contain the key's memory token; refusing to
        match silently drops every profile param from the launch command.
        """
        result = resolve_hardware_profile(sample_recipe, "NVIDIA H100", "bf16", "vllm")
        assert result is not None
        assert result["max_model_len"] == 32768

    def test_bare_product_name_h200_matches_shipped_recipe(self) -> None:
        """The reported case: nvidia-smi says 'NVIDIA H200', key is 'H200-141G'.

        Compared against the recipe's own entry so retuning the YAML cannot
        fail a matching-logic test; the bare assert keeps that non-vacuous.
        """
        recipe = load_recipe("qwen3-30b-a3b")
        result = resolve_hardware_profile(recipe, "NVIDIA H200", "bf16", "sglang")
        assert result == recipe.hardware["H200-141G"]["bf16"]["sglang"]
        assert result

    def test_stated_capacity_must_still_agree(self) -> None:
        """A 40G card must not inherit the 80G profile — the context won't fit."""
        recipe = Recipe(
            name="only-80g",
            hardware={"A100-80G": {"bf16": {"vllm": {"max_model_len": 32768}}}},
        )
        assert (
            resolve_hardware_profile(recipe, "NVIDIA A100-SXM4-40GB", "bf16", "vllm")
            is None
        )

    def test_ambiguous_memory_tier_refuses_to_guess(self) -> None:
        """A bare name matching two memory tiers resolves to None, not a coin flip."""
        recipe = Recipe(
            name="two-tiers",
            hardware={
                "A100-40G": {"bf16": {"vllm": {"max_model_len": 16384}}},
                "A100-80G": {"bf16": {"vllm": {"max_model_len": 32768}}},
            },
        )
        assert resolve_hardware_profile(recipe, "NVIDIA A100", "bf16", "vllm") is None

    def test_exact_match_still_wins_over_model_only(self) -> None:
        """An exact key is preferred even when a looser one is declared first."""
        recipe = Recipe(
            name="mixed",
            hardware={
                "H100-141G": {"bf16": {"vllm": {"max_model_len": 65536}}},
                "H100-80G": {"bf16": {"vllm": {"max_model_len": 32768}}},
            },
        )
        result = resolve_hardware_profile(
            recipe, "NVIDIA H100-SXM5-80GB", "bf16", "vllm"
        )
        assert result is not None
        assert result["max_model_len"] == 32768

    def test_product_name_digits_are_not_a_reported_capacity(self) -> None:
        """'NVIDIA A10G' states no capacity — its "10G" names the model.

        Read as a size, the card takes the "stated a capacity" branch and is
        refused the model-name fallback it needs.
        """
        recipe = Recipe(
            name="a10g",
            hardware={"A10G-24G": {"bf16": {"vllm": {"max_model_len": 8192}}}},
        )
        result = resolve_hardware_profile(recipe, "NVIDIA A10G", "bf16", "vllm")
        assert result is not None
        assert result["max_model_len"] == 8192

    def test_model_token_does_not_match_a_longer_product_name(self) -> None:
        """'H20-96G' must not claim an 'NVIDIA H200' — "h20" sits inside "h200"."""
        recipe = Recipe(
            name="only-h20",
            hardware={"H20-96G": {"bf16": {"vllm": {"max_model_len": 8192}}}},
        )
        assert resolve_hardware_profile(recipe, "NVIDIA H200", "bf16", "vllm") is None

    def test_model_token_does_not_match_a_prefixed_product_name(self) -> None:
        """'H200-141G' must not claim an 'NVIDIA GH200' — a different part."""
        recipe = Recipe(
            name="only-h200",
            hardware={"H200-141G": {"bf16": {"vllm": {"max_model_len": 32768}}}},
        )
        assert resolve_hardware_profile(recipe, "NVIDIA GH200", "bf16", "vllm") is None

    def test_key_naming_no_model_never_matches(self) -> None:
        """A key that is only a memory token describes no card at all."""
        recipe = Recipe(
            name="mem-only",
            hardware={"80G": {"bf16": {"vllm": {"max_model_len": 32768}}}},
        )
        assert resolve_hardware_profile(recipe, "NVIDIA H100", "bf16", "vllm") is None


class TestTestedVersions:
    def test_recipe_has_tested_versions(self) -> None:
        """Verify qwen3-4b has tested_versions for both frameworks."""
        recipe = load_recipe("qwen3-4b")
        assert "vllm" in recipe.tested_versions
        assert isinstance(recipe.tested_versions["vllm"], list)
        assert "sglang" in recipe.tested_versions
        assert isinstance(recipe.tested_versions["sglang"], list)

    def test_recipe_tested_versions_are_specifiers(self) -> None:
        """Verify tested_versions values are valid PEP 440 specifiers."""
        recipe = load_recipe("qwen3-4b")
        for fw, specs in recipe.tested_versions.items():
            for spec in specs:
                assert spec.startswith((">=", "<=", "==", "!=", "~=", ">", "<")), (
                    f"Expected PEP 440 specifier for {fw}, got {spec!r}"
                )

    def test_all_recipes_have_tested_versions(self) -> None:
        """Verify all qwen3 recipes have tested_versions."""
        for name in [
            "qwen3-0.6b",
            "qwen3-1.7b",
            "qwen3-4b",
            "qwen3-8b",
            "qwen3-14b",
            "qwen3-30b-a3b",
            "qwen3-32b",
            "qwen3-72b",
            "qwen3-235b-a22b",
        ]:
            recipe = load_recipe(name)
            assert recipe.tested_versions, f"Recipe {name} has no tested_versions"

    def test_tested_versions_not_in_profiles(self) -> None:
        """tested_versions must NOT leak into profile params.

        _coerce_param would mangle lists into strings.
        """
        recipe = load_recipe("qwen3-4b")
        for _hw_key, prec_map in recipe.hardware.items():
            for _prec_key, fw_map in prec_map.items():
                for fw_params in fw_map.values():
                    assert "tested_versions" not in fw_params


class TestCheckTestedVersions:
    def test_version_satisfies(self) -> None:
        """Version within the tested range returns True."""
        assert check_tested_versions("vllm", "0.8.3", [">=0.8.0"]) is True

    def test_version_does_not_satisfy(self) -> None:
        """Version below the tested range returns False."""
        result = check_tested_versions("vllm", "0.1.0", [">=0.8.0"])
        assert result is False

    def test_single_item_with_and_specifiers(self) -> None:
        """A single item with comma-separated specifiers uses AND semantics."""
        assert check_tested_versions("sglang", "0.5.0", [">=0.4.0,<1.0"]) is True
        assert check_tested_versions("sglang", "1.0.0", [">=0.4.0,<1.0"]) is False

    def test_multiple_items_use_or_semantics(self) -> None:
        """Multiple list items use OR semantics — matching any one is enough."""
        # Official release matches first item
        assert (
            check_tested_versions("sglang", "0.5.0", [">=0.4.6.post1", "==0.0.0.dev1"])
            is True
        )
        # Dev build matches second item
        specs = [">=0.4.6.post1", "==0.0.0.dev1"]
        assert check_tested_versions("sglang", "0.0.0.dev1", specs) is True
        # Neither matches
        assert (
            check_tested_versions("sglang", "0.3.0", [">=0.4.6.post1", "==0.0.0.dev1"])
            is False
        )

    def test_dev_version_with_local_segment(self) -> None:
        """PEP 440 local segments are ignored by ==, so dev+local matches ==dev."""
        assert (
            check_tested_versions(
                "sglang",
                "0.0.0.dev1+gdce8b0606.d20260307",
                [">=0.4.6.post1", "==0.0.0.dev1"],
            )
            is True
        )

    def test_invalid_version_string(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Unparseable version string returns False and logs warning."""
        result = check_tested_versions("vllm", "not-a-version", [">=0.8.0"])
        assert result is False

    def test_invalid_specifier(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Invalid specifier returns False and logs warning."""
        result = check_tested_versions("vllm", "0.8.0", [">>>invalid"])
        assert result is False

    def test_invalid_specifier_skipped_others_still_match(self) -> None:
        """An invalid specifier is skipped; remaining specifiers are still checked."""
        assert check_tested_versions("vllm", "0.8.3", [">>>invalid", ">=0.8.0"]) is True


def _capture_logs(fn) -> str:
    """Capture loguru output during a call."""
    sink = io.StringIO()
    logger_id = logger.add(sink, format="{message}", level="WARNING")
    try:
        fn()
    finally:
        logger.remove(logger_id)
    return sink.getvalue()


_MARKER = "TEST-ISSUE-MARKER-1"


@pytest.fixture
def registry_with_issue(tmp_path, monkeypatch):
    """Patch _RECIPE_DIR to a tmp dir containing one recipe with known_issues."""
    import yaml as _yaml

    from sieval.infer.recipes import registry as reg_mod

    (tmp_path / "zz_test.yaml").write_text(
        _yaml.safe_dump(
            {
                "_family": "zz-test",
                "zz-test-1b": {
                    "size_range": [1.0, 2.0],
                    "known_issues": [_MARKER],
                    "hardware": {
                        "H100-80G": {
                            "bf16": {
                                "vllm": {"dtype": "bfloat16", "max_model_len": 4096},
                            },
                        },
                    },
                },
            }
        )
    )
    monkeypatch.setattr(reg_mod, "_RECIPE_DIR", tmp_path)
    return reg_mod


class TestKnownIssuesEmission:
    """Recipe.known_issues surfaces as logger.warning on lookup, not on iteration."""

    def test_match_recipe_emits(self, registry_with_issue) -> None:
        output = _capture_logs(
            lambda: registry_with_issue.match_recipe("zz-test", 1.5, is_moe=False)
        )
        assert _MARKER in output
        assert "known issue" in output.lower()

    def test_load_recipe_emits(self, registry_with_issue) -> None:
        output = _capture_logs(lambda: registry_with_issue.load_recipe("zz-test-1b"))
        assert _MARKER in output

    def test_match_recipe_miss_does_not_emit(self, registry_with_issue) -> None:
        # 99B is outside [1.0, 2.0) → no match
        reg = registry_with_issue
        output = _capture_logs(lambda: reg.match_recipe("zz-test", 99.0, is_moe=False))
        assert _MARKER not in output

    def test_load_family_recipes_does_not_emit(self, registry_with_issue) -> None:
        reg = registry_with_issue
        output = _capture_logs(lambda: reg.load_family_recipes("zz-test"))
        assert _MARKER not in output

    def test_list_recipes_does_not_emit(self, registry_with_issue) -> None:
        output = _capture_logs(lambda: registry_with_issue.list_recipes())
        assert _MARKER not in output


class TestLegacyProfilesRejected:
    """The pre-split ``profiles`` key must fail loudly, not be read silently."""

    def test_profiles_key_rejected(self) -> None:
        raw = {
            "size_range": [6, 12],
            "profiles": {"H100-80G": {"bf16": {"vllm": {"dtype": "bfloat16"}}}},
        }
        with pytest.raises(ValueError, match="removed 'profiles' key"):
            _parse_recipe("test-8b", raw)

    def test_error_names_both_replacement_layers(self) -> None:
        """The migration hint must say where the two halves go."""
        with pytest.raises(ValueError) as exc:
            _parse_recipe("test-8b", {"profiles": {}})
        assert "hardware" in str(exc.value)
        assert "capabilities" in str(exc.value)

    def test_unknown_capability_model_type_rejected(self) -> None:
        raw = {"capabilities": {"chat": {"vllm": {"tool_call_parser": "hermes"}}}}
        with pytest.raises(ValueError, match="unknown capability model type"):
            _parse_recipe("test-8b", raw)


class TestCapabilityModelType:
    """Eval-config ``type`` → recipe capability key."""

    def test_gen_maps_to_base(self) -> None:
        assert capability_model_type("gen") == "base"

    def test_chat_maps_to_instruct(self) -> None:
        assert capability_model_type("chat") == "instruct"

    def test_none_defaults_to_instruct(self) -> None:
        """Matches the eval config's own default for an undeclared type."""
        assert capability_model_type(None) == "instruct"

    def test_recipe_vocabulary_is_rejected(self) -> None:
        """`type: base` must not silently select the *instruct* layer.

        The config vocabulary is chat/gen and the recipe's is instruct/base, so
        writing the recipe's word into a model config is the likely mistake —
        and defaulting it would pick the opposite layer of the one intended.
        """
        for bad in ("base", "instruct"):
            with pytest.raises(ValueError, match="expected 'chat' or 'gen'"):
                capability_model_type(bad)

    def test_unknown_type_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown model type"):
            capability_model_type("cht")


class TestResolveCapabilityProfile:
    @pytest.fixture
    def sample_recipe(self) -> Recipe:
        return _parse_recipe(
            "test-model",
            {
                "hardware": {"H100-80G": {"bf16": {"vllm": {"dtype": "bfloat16"}}}},
                "capabilities": {
                    "instruct": {
                        "vllm": {
                            "enable_auto_tool_choice": True,
                            "tool_call_parser": "hermes",
                        },
                        "sglang": {"tool_call_parser": "qwen"},
                    },
                    "base": {"vllm": {}, "sglang": {}},
                },
            },
        )

    def test_instruct_returns_parsers(self, sample_recipe: Recipe) -> None:
        assert resolve_capability_profile(sample_recipe, "instruct", "vllm") == {
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
        }

    def test_base_returns_empty(self, sample_recipe: Recipe) -> None:
        assert resolve_capability_profile(sample_recipe, "base", "vllm") == {}

    def test_unknown_framework_returns_empty(self, sample_recipe: Recipe) -> None:
        assert resolve_capability_profile(sample_recipe, "instruct", "tensorrt") == {}

    def test_valid_but_undeclared_capability_returns_empty(
        self, sample_recipe: Recipe
    ) -> None:
        """A recipe may omit a layer entirely; that is not a caller error."""
        recipe = _parse_recipe(
            "instruct-only",
            {"capabilities": {"instruct": {"vllm": {"tool_call_parser": "hermes"}}}},
        )
        assert resolve_capability_profile(recipe, "base", "vllm") == {}

    def test_unknown_capability_rejected(self, sample_recipe: Recipe) -> None:
        """A key outside CAPABILITY_MODEL_TYPES is a caller bug, not a base model.

        Returning ``{}`` would make every typo — and every config-vocabulary
        word reaching the recipe layer by mistake — resolve to *no* capability
        params, i.e. silently to base-like serving. `auto_resolve_plan` takes
        this key as a public kwarg, so the mistake is reachable from outside.
        """
        for bad in ("nonexistent", "chat", "gen", ""):
            with pytest.raises(ValueError, match="Unknown recipe capability"):
                resolve_capability_profile(sample_recipe, bad, "vllm")

    def test_returns_a_copy(self, sample_recipe: Recipe) -> None:
        """Mutating the result must not corrupt the loaded recipe."""
        result = resolve_capability_profile(sample_recipe, "instruct", "vllm")
        result["tool_call_parser"] = "mutated"
        assert sample_recipe.capabilities["instruct"]["vllm"]["tool_call_parser"] == (
            "hermes"
        )


class TestShippedRecipeCapabilities:
    """The split must actually withhold instruct behavior from base models."""

    def test_instruct_gets_tool_call_parser(self) -> None:
        recipe = load_recipe("qwen2.5-72b")
        assert resolve_capability_profile(recipe, "instruct", "vllm") == {
            "enable_auto_tool_choice": True,
            "tool_call_parser": "hermes",
        }

    def test_base_gets_nothing(self) -> None:
        """Qwen2.5-72B-Base is the ARC / HellaSwag ppl comparison target."""
        recipe = load_recipe("qwen2.5-72b")
        assert resolve_capability_profile(recipe, "base", "vllm") == {}
        assert resolve_capability_profile(recipe, "base", "sglang") == {}

    def test_hardware_layer_carries_no_capability_params(self) -> None:
        """Parsers must not be left behind in any shipped hardware leaf."""
        capability_keys = {
            "tool_call_parser",
            "enable_auto_tool_choice",
            "reasoning_parser",
        }
        for name in list_recipes():
            recipe = load_recipe(name)
            for hw_key, prec_map in recipe.hardware.items():
                for precision, fw_map in prec_map.items():
                    for framework, params in fw_map.items():
                        leaked = capability_keys & set(params)
                        assert not leaked, (
                            f"{name} {hw_key}/{precision}/{framework} "
                            f"still carries {leaked}"
                        )

    def test_every_shipped_recipe_declares_both_model_types(self) -> None:
        """A missing `base` key would silently fall back to no capabilities,
        making an authoring omission indistinguishable from an intentional one."""
        for name in list_recipes():
            recipe = load_recipe(name)
            assert set(recipe.capabilities) == {"instruct", "base"}, name


class TestRecipeFileCache:
    """Parsed YAML is cached — but never past the file it was parsed from."""

    @pytest.fixture
    def recipe_dir(self, tmp_path, monkeypatch):
        """Point the registry at a recipe dir this test owns outright."""
        from sieval.infer.recipes import registry as reg_mod

        monkeypatch.setattr(reg_mod, "_RECIPE_DIR", tmp_path)
        return tmp_path

    @staticmethod
    def _write(path, lo: str, hi: str) -> None:
        """Write the probe recipe. *lo* / *hi* are fixed-width, so an edit that
        only swaps them leaves the file's byte count untouched."""
        path.write_text(
            "_family: zz-cache\n"
            "zz-cache-1b:\n"
            f"  size_range: [{lo}, {hi}]\n"
            "  hardware:\n"
            "    H100-80G:\n"
            "      bf16:\n"
            "        vllm: {dtype: bfloat16}\n"
        )

    def test_repeated_lookups_parse_the_file_once(self, recipe_dir, monkeypatch):
        """`yaml.safe_load` is ~99% of a lookup's cost, and losing the cache is
        invisible to every other test here.

        This counts parses rather than cache hits on purpose: a cache bypassed
        at the *call site* leaves `cache_info()` untouched, so counting hits
        would pass vacuously. Expecting exactly one — not zero — also proves the
        stand-in is on the path the registry really takes.
        """
        self._write(recipe_dir / "zz_cache.yaml", "1.0", "2.0")
        parses = 0
        real_safe_load = yaml.safe_load

        def counting_safe_load(stream):
            nonlocal parses
            parses += 1
            return real_safe_load(stream)

        monkeypatch.setattr(yaml, "safe_load", counting_safe_load)
        for _ in range(5):
            load_recipe("zz-cache-1b")

        assert parses == 1, f"one recipe file, 5 lookups, {parses} parses"

    def test_an_edited_file_is_re_parsed(self, recipe_dir) -> None:
        """A same-size rewrite must still miss: the key carries mtime as well."""
        path = recipe_dir / "zz_cache.yaml"
        self._write(path, "1.0", "2.0")
        assert load_recipe("zz-cache-1b").size_range == (1.0, 2.0)

        size_before = path.stat().st_size
        self._write(path, "3.0", "4.0")
        assert path.stat().st_size == size_before, (
            "rewrite changed the byte count, so this asserts nothing about mtime"
        )
        # Explicit, so a filesystem with a coarse mtime clock cannot mask the edit.
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))

        assert load_recipe("zz-cache-1b").size_range == (3.0, 4.0)


# Qwen/Qwen3-30B-A3B's config.json: 128 experts, 8 per token.
_QWEN3_MOE_CONFIG: dict[str, object] = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "vocab_size": 151936,
    "hidden_size": 2048,
    "num_hidden_layers": 48,
    "num_attention_heads": 32,
    "num_key_value_heads": 4,
    "intermediate_size": 6144,
    "moe_intermediate_size": 768,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
}

# A 160-expert A3B variant (scitix/sieval#307): the same dimensions
# with 160 experts, 37.3B total, 75.6 GB of bf16 weights.
_QWEN3_MOE_160E_CONFIG: dict[str, object] = {
    **_QWEN3_MOE_CONFIG,
    "architectures": ["CustomQwen3MoeForCausalLM"],
    "num_experts": 160,
}

# Qwen3.6-35B-A3B's shape: a multimodal wrapper whose language model, experts
# included, sits under ``text_config``; the top level names no dimensions.
_TEXT_CONFIG_MOE_CONFIG: dict[str, object] = {
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "model_type": "qwen3_5_moe",
    "text_config": {
        "vocab_size": 248320,
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_experts": 256,
        "num_experts_per_tok": 8,
    },
}

# GLM-5's shape: DeepSeek-style ``n_routed_experts`` with leading dense layers.
_ROUTED_EXPERTS_CONFIG: dict[str, object] = {
    "architectures": ["Glm5NextForConditionalGeneration"],
    "text_config": {
        "vocab_size": 154880,
        "hidden_size": 4096,
        "num_hidden_layers": 45,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "intermediate_size": 12288,
        "moe_intermediate_size": 2048,
        "n_routed_experts": 288,
        "n_shared_experts": 1,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
    },
}

# Qwen3-32B's: head_dim 128 exceeds hidden_size / num_attention_heads (80),
# so the estimate reads it as ~30.5B.
_QWEN3_32B_CONFIG: dict[str, object] = {
    "vocab_size": 151936,
    "hidden_size": 5120,
    "num_hidden_layers": 64,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 25600,
}


def _match(config: dict[str, object], family: str = "qwen3") -> Recipe | None:
    is_moe = extract_moe_info(config)[0]
    active = _estimate_params_billions(config, active=True) if is_moe else None
    return match_recipe(
        family,
        _estimate_params_billions(config),
        is_moe=is_moe,
        active_billions=active or None,
    )


class TestMoeShape:
    """What config.json says makes a checkpoint MoE, wherever it says it."""

    @pytest.mark.parametrize(
        ("config", "experts"),
        [
            (_QWEN3_MOE_CONFIG, 128),
            (_QWEN3_MOE_160E_CONFIG, 160),
            (_TEXT_CONFIG_MOE_CONFIG, 256),
            (_ROUTED_EXPERTS_CONFIG, 288),
        ],
    )
    def test_experts_are_found(self, config: dict[str, object], experts: int) -> None:
        is_moe, num_experts, num_layers = extract_moe_info(config)
        assert (is_moe, num_experts) == (True, experts)
        assert num_layers > 0

    def test_dense_is_not_moe(self) -> None:
        assert extract_moe_info(_QWEN3_32B_CONFIG) == (False, None, 64)

    @pytest.mark.parametrize(
        ("config", "total", "active"),
        [
            # Real totals: 30.5B / 3.3B, 37.8B / 3.4B, 35B / 3B, ~330B / ~15B.
            (_QWEN3_MOE_CONFIG, (29, 32), (2, 4)),
            (_QWEN3_MOE_160E_CONFIG, (36, 39), (2, 4)),
            (_TEXT_CONFIG_MOE_CONFIG, (30, 37), (2, 4)),
            (_ROUTED_EXPERTS_CONFIG, (280, 340), (12, 18)),
        ],
    )
    def test_total_and_active_estimates(
        self,
        config: dict[str, object],
        total: tuple[float, float],
        active: tuple[float, float],
    ) -> None:
        assert total[0] < _estimate_params_billions(config) < total[1]
        assert active[0] < _estimate_params_billions(config, active=True) < active[1]

    def test_active_is_unknown_without_experts_per_token(self) -> None:
        config = {**_QWEN3_MOE_CONFIG}
        del config["num_experts_per_tok"]
        assert _estimate_params_billions(config, active=True) == 0.0


class TestMatchRecipeKind:
    """A MoE matches MoE recipes only, a dense one dense only (#307): a MoE's
    total counts every expert, so the kinds share a size axis, not a need."""

    def test_160_expert_variant_gets_the_a3b_recipe_not_dense_32b(self) -> None:
        """The reported case: a 37.3B Qwen3-MoE took the dense qwen3-32b recipe
        and its 0.90 mem_fraction_static, then OOMed."""
        recipe = _match(_QWEN3_MOE_160E_CONFIG)
        assert recipe is not None
        assert recipe.name == "qwen3-30b-a3b"

    def test_official_a3b_still_matches(self) -> None:
        recipe = _match(_QWEN3_MOE_CONFIG)
        assert recipe is not None
        assert recipe.name == "qwen3-30b-a3b"

    def test_text_config_moe_is_not_read_as_dense(self) -> None:
        """Qwen3.6-35B-A3B used to read as a 0B dense checkpoint."""
        recipe = _match(_TEXT_CONFIG_MOE_CONFIG)
        assert recipe is not None
        assert recipe.moe

    def test_dense_still_matches_the_dense_bucket(self) -> None:
        recipe = match_recipe("qwen3", 37.3, is_moe=False)
        assert recipe is not None
        assert recipe.name == "qwen3-32b"

    def test_unlabeled_qwen3_32b_matches_dense_not_moe(self) -> None:
        """The reverse case: its estimate falls in qwen3-30b-a3b's old range."""
        size = _estimate_params_billions(_QWEN3_32B_CONFIG)
        assert 20.0 <= size < 32.0

        recipe = _match(_QWEN3_32B_CONFIG)
        assert recipe is not None
        assert recipe.name == "qwen3-32b"

    @pytest.mark.parametrize(
        ("family", "size", "active", "expected"),
        [
            ("qwen3", 30.5, 3.3, "qwen3-30b-a3b"),
            ("qwen3", 235.0, 22.0, "qwen3-235b-a22b"),
            ("gpt-oss", 20.7, 3.6, "gpt-oss-20b"),
            ("gpt-oss", 116.5, 5.1, "gpt-oss-120b"),
        ],
    )
    def test_moe_matches_its_moe_recipe(
        self, family: str, size: float, active: float, expected: str
    ) -> None:
        recipe = match_recipe(family, size, is_moe=True, active_billions=active)
        assert recipe is not None
        assert recipe.name == expected

    def test_active_between_buckets_is_refused(self) -> None:
        assert match_recipe("qwen3", 80.0, is_moe=True, active_billions=10.0) is None

    def test_a_far_heavier_moe_stays_off_the_a22b_recipe(self) -> None:
        """qwen3-235b-a22b states no measured weight size, so its total bound
        keeps a far heavier MoE with the same active count away."""
        assert match_recipe("qwen3", 891.9, is_moe=True, active_billions=19.0) is None

    def test_miss_names_the_candidates_skipped_without_an_active_count(self) -> None:
        output = _capture_logs(lambda: match_recipe("qwen3", 30.5, is_moe=True))
        assert "skipped, active count unknown: qwen3-30b-a3b" in output

    def test_unknown_active_cannot_match_an_active_range(self) -> None:
        assert match_recipe("qwen3", 30.5, is_moe=True) is None

    @pytest.mark.parametrize(
        ("family", "size"),
        [("gpt-oss", 20.7), ("qwen3", 235.0)],
    )
    def test_dense_does_not_match_a_moe_recipe(self, family: str, size: float) -> None:
        assert match_recipe(family, size, is_moe=False) is None

    def test_family_without_moe_recipes_refuses_moe(self) -> None:
        """qwen2.5 has a dense 32B bucket and no MoE recipe."""
        assert match_recipe("qwen2.5", 32.0, is_moe=False) is not None
        assert match_recipe("qwen2.5", 32.0, is_moe=True) is None

    def test_miss_names_the_kind_and_active_count(self) -> None:
        output = _capture_logs(
            lambda: match_recipe("qwen3", 80.0, is_moe=True, active_billions=10.0)
        )
        assert "No size match for 80.0B MoE params (10.0B active)" in output

    def test_moe_must_be_a_bool(self) -> None:
        """A quoted or misspelt value must not silently read as dense."""
        with pytest.raises(ValueError, match="moe"):
            _parse_recipe("test-30b-a3b", {"moe": "true"})

    def test_moe_defaults_to_dense(self) -> None:
        assert _parse_recipe("test-8b", {}).moe is False
        assert _parse_recipe("test-30b-a3b", {"moe": True}).moe is True

    def test_active_range_needs_moe(self) -> None:
        with pytest.raises(ValueError, match="active_range but not moe"):
            _parse_recipe("test-8b", {"active_range": [2, 5]})

    def test_active_range_must_be_a_pair(self) -> None:
        with pytest.raises(ValueError, match="active_range"):
            _parse_recipe("test-a3b", {"moe": True, "active_range": "2-5"})

    def test_active_range_must_be_ordered(self) -> None:
        """An inverted pair would match nothing and fail silently."""
        with pytest.raises(ValueError, match="low < high"):
            _parse_recipe("test-a3b", {"moe": True, "active_range": [5, 2]})

    def test_active_range_rejects_bools(self) -> None:
        with pytest.raises(ValueError, match="active_range"):
            _parse_recipe("test-a3b", {"moe": True, "active_range": [True, 5]})


class TestHeavierWeightsWarning:
    """Memory settings are measured on one checkpoint; a heavier one is served
    with them and warned about, since only a launch shows whether they fit."""

    def test_heavier_checkpoint_warns_with_both_sizes(self) -> None:
        recipe = load_recipe("qwen3-30b-a3b")
        warning = heavier_weights_warning(recipe, 75_566_051_328)
        assert warning is not None
        assert "61.1 GB" in warning
        assert "75.6 GB" in warning
        assert "overrides" in warning

    @pytest.mark.parametrize("weight_bytes", [61_064_000_000, 63_000_000_000, None])
    def test_measured_size_or_unknown_is_quiet(self, weight_bytes: int | None) -> None:
        recipe = load_recipe("qwen3-30b-a3b")
        assert heavier_weights_warning(recipe, weight_bytes) is None

    def test_recipe_without_a_measurement_is_quiet(self) -> None:
        recipe = load_recipe("qwen3-32b")
        assert heavier_weights_warning(recipe, 10**12) is None

    def test_measured_weight_must_be_a_number(self) -> None:
        with pytest.raises(ValueError, match="measured_weight_gb"):
            _parse_recipe("test-8b", {"measured_weight_gb": "61"})


class TestShippedRecipeKinds:
    """Sweeps over every shipped recipe file."""

    @staticmethod
    def _families() -> dict[str, list[Recipe]]:
        families: dict[str, list[Recipe]] = {}
        for path in sorted(registry._RECIPE_DIR.glob("*.yaml")):
            family = yaml.safe_load(path.read_text()).get("_family")
            families[family] = load_family_recipes(family)
        return families

    def test_same_kind_buckets_do_not_overlap(self) -> None:
        """Only MoE and dense buckets may overlap; within a kind, two recipes
        whose total and active ranges both overlap would make the match
        depend on file order."""

        def overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
            return a[0] < b[1] and b[0] < a[1]

        anything = (0.0, float("inf"))
        for family, recipes in self._families().items():
            for moe in (False, True):
                kind = [r for r in recipes if r.moe == moe]
                for a, b in itertools.combinations(kind, 2):
                    assert not (
                        overlap(a.size_range, b.size_range)
                        and overlap(
                            a.active_range or anything, b.active_range or anything
                        )
                    ), f"{family}: {a.name} and {b.name} overlap"

    def test_active_size_label_means_moe(self) -> None:
        """A name with an active-parameter label (``-a3b``) serves MoE."""
        for recipes in self._families().values():
            for recipe in recipes:
                if re.search(r"-a\d+(?:\.\d+)?b$", recipe.name):
                    assert recipe.moe, recipe.name

    def test_moe_recipes(self) -> None:
        moe = {r.name for rs in self._families().values() for r in rs if r.moe}
        assert moe == {
            "qwen3-30b-a3b",
            "qwen3-235b-a22b",
            "gpt-oss-20b",
            "gpt-oss-120b",
        }
