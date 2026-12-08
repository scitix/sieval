"""
Tests for sieval.cli.validation — config pre-validation and dry-run.

AI-Generated Code - Claude Opus 4.6 (Anthropic)
"""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from sieval.cli.main import app
from sieval.cli.validation import (
    ValidationResult,
    _is_builtin_class_spec,
    validate_eval_config,
    validate_eval_config_imports,
)

cli_runner = CliRunner()


# ---------------------------------------------------------------------------
# ValidationResult
# ---------------------------------------------------------------------------


class TestValidationResult:
    def test_ok_true_when_no_errors(self):
        result = ValidationResult(warnings=["some warning"])
        assert result.ok is True

    def test_ok_false_when_errors_exist(self):
        result = ValidationResult(errors=["something broke"])
        assert result.ok is False

    def test_merge_combines_errors_and_warnings(self):
        a = ValidationResult(errors=["e1"], warnings=["w1"])
        b = ValidationResult(errors=["e2"], warnings=["w2"])
        a.merge(b)
        assert a.errors == ["e1", "e2"]
        assert a.warnings == ["w1", "w2"]


# ---------------------------------------------------------------------------
# Schema validation — structure
# ---------------------------------------------------------------------------


class TestDeterministicValidation:
    def test_deterministic_key_accepted(self, tmp_path):
        """deterministic: true should not generate an unrecognized-key warning."""
        from sieval.cli.validation import validate_eval_config

        config = {
            "deterministic": True,
            "result_dir": "./out",
            "models": {"base": {"name": "m"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(config)
        assert not any("deterministic" in w for w in result.warnings)


class TestValidateStructure:
    def test_valid_minimal_config(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "MyDataset"}},
            "tasks": {"t": {"class": "MyTask", "dataset": "d", "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert result.ok
        assert result.warnings == []

    def test_models_not_dict(self):
        cfg = {"models": ["a", "b"], "datasets": {}, "tasks": {}}
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("models" in e and "dict" in e.lower() for e in result.errors)

    def test_datasets_not_dict(self):
        cfg = {"models": {}, "datasets": "bad", "tasks": {}}
        result = validate_eval_config(cfg)
        assert not result.ok

    def test_tasks_not_dict(self):
        cfg = {"models": {}, "datasets": {}, "tasks": 42}
        result = validate_eval_config(cfg)
        assert not result.ok

    def test_unrecognized_top_level_key(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {},
            "unknown_key": "value",
        }
        result = validate_eval_config(cfg)
        assert result.ok  # warnings don't cause failure
        assert any("unknown_key" in w for w in result.warnings)

    def test_removed_alignment_block_warns_instead_of_failing(self):
        """``alignment:`` left the schema in #194; a config that still has it
        keeps validating and is told the key is unrecognized."""
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {},
            "alignment": {"card": "card.md"},
        }
        result = validate_eval_config(cfg)
        assert result.ok
        assert "Unrecognized top-level key 'alignment'" in result.warnings

    def test_empty_models_warning(self):
        cfg = {"models": {}, "datasets": {}, "tasks": {}}
        result = validate_eval_config(cfg)
        assert result.ok
        assert any(
            "models" in w.lower() and "empty" in w.lower() for w in result.warnings
        )

    def test_empty_tasks_warning(self):
        cfg = {"models": {"m": {"name": "gpt-4"}}, "datasets": {}, "tasks": {}}
        result = validate_eval_config(cfg)
        assert result.ok
        assert any(
            "tasks" in w.lower() and "empty" in w.lower() for w in result.warnings
        )

    def test_non_dict_item_in_section_does_not_crash(self):
        cfg = {"models": {"m": "just a string"}, "datasets": {}, "tasks": {}}
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("models.m" in e for e in result.errors)


# ---------------------------------------------------------------------------
# Schema validation — models
# ---------------------------------------------------------------------------


class TestValidateModels:
    def test_base_model_missing_name(self):
        cfg = {
            "models": {"m": {"type": "chat"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("name" in e for e in result.errors)

    def test_base_model_name_derivable_from_checkpoint(self):
        """No error when name is absent but infer.checkpoint can derive it."""
        cfg = {
            "models": {
                "m": {
                    "infer": {
                        "backend": "sglang",
                        "checkpoint": "/models/Qwen2.5-1.5B",
                    },
                }
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok, result.errors

    def test_base_model_name_derivable_from_path(self):
        """No error when name is absent but path can derive it."""
        cfg = {
            "models": {"m": {"path": "/models/Qwen2.5-1.5B"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok, result.errors

    def test_invalid_model_type(self):
        cfg = {
            "models": {"m": {"name": "gpt-4", "type": "invalid"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("type" in e for e in result.errors)

    def test_context_block_is_validated_and_root_only(self):
        cfg = {
            "models": {
                "m": {"name": "x", "context": {"native": 0}},
                "child": {"base": "m", "context": {"native": 4096}},
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert any("context.native must be a positive" in e for e in result.errors)
        assert any("derived models cannot set 'context'" in e for e in result.errors)

    def test_context_block_is_refused_on_an_endpoint(self):
        cfg = {
            "models": {
                "m": {
                    "name": "x",
                    "api_base": "http://x/v1",
                    "context": {"native": 32768},
                }
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert any(
            "state an endpoint's window as 'context_limit'" in e for e in result.errors
        )

    @pytest.mark.parametrize("value", [0, True, "4096"])
    def test_invalid_task_min_context(self, value):
        cfg = {
            "models": {"m": {"name": "x"}},
            "datasets": {"d": {"class": "GSM8KDataset"}},
            "tasks": {
                "t": {
                    "class": "GSM8KZeroShotGenTask",
                    "dataset": "d",
                    "min_context": value,
                }
            },
        }
        result = validate_eval_config(cfg)
        assert "Task 't': 'min_context' must be a positive integer" in result.errors

    @pytest.mark.parametrize("engine", [None, "", 7, ["vllm"]])
    def test_invalid_engine_value(self, engine):
        cfg = {
            "models": {"m": {"name": "x", "type": "gen", "engine": engine}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("'engine' must be a non-empty string" in e for e in result.errors)

    def test_internal_unknown_engine_value_is_rejected(self):
        cfg = {
            "models": {
                "m": {
                    "name": "x",
                    "type": "gen",
                    "engine": "unknown",
                }
            },
            "datasets": {},
            "tasks": {},
        }

        result = validate_eval_config(cfg)

        assert not result.ok
        assert any("'unknown' is reserved" in error for error in result.errors)

    def test_engine_identity_is_independent_of_chat_model_type(self):
        cfg = {
            "models": {"m": {"name": "claude", "type": "chat", "engine": "anthropic"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok, result.errors

    @pytest.mark.parametrize(
        ("key", "good", "bad"),
        [
            ("context_limit", 32768, 0),
            ("weights", "sha256:w", ""),
            ("serving", {"hardware": "H100"}, "H100"),
        ],
    )
    def test_what_a_root_serves(self, key, good, bad):
        def check(models):
            return validate_eval_config({"models": models, "datasets": {}, "tasks": {}})

        assert check({"m": {"name": "x", key: good}}).ok
        result = check({"m": {"name": "x", key: bad}})
        assert any(f"'{key}' must be" in e for e in result.errors)
        result = check({"m": {"name": "x", key: True}})
        assert any(f"'{key}' must be" in e for e in result.errors)
        result = check({"b": {"name": "x"}, "d": {"base": "b", key: good}})
        assert any(f"cannot set '{key}'" in e for e in result.errors)

    def test_stated_serving_describes_an_endpoint(self):
        def errors(model):
            cfg = {"models": {"m": model}, "datasets": {}, "tasks": {}}
            return validate_eval_config(cfg).errors

        pd = {"engine_version": "0.5.4", "topology": {"prefill": 1, "decode": 3}}
        assert errors({"api_base": "http://x/v1", "name": "x", "serving": pd}) == []
        assert any(
            "unknown key(s) gpus" in e
            for e in errors({"name": "x", "serving": {"gpus": 8}})
        )
        assert any(
            "engine_version must be" in e
            for e in errors({"name": "x", "serving": {"engine_version": 5}})
        )
        numerics = {"dtype": "bfloat16", "kv_cache_dtype": "fp8_e5m2"}
        assert errors({"name": "x", "serving": {"numerics": numerics}}) == []
        assert any(
            "numerics must be a mapping" in e
            for e in errors({"name": "x", "serving": {"numerics": "bf16"}})
        )
        assert any(
            "numerics has unknown key(s) tp" in e
            for e in errors({"name": "x", "serving": {"numerics": {"tp": 2}}})
        )
        parsers = {"reasoning_parser": "qwen3", "tool_call_parser": None}
        assert errors({"name": "x", "serving": {"parsers": parsers}}) == []
        assert any(
            "parsers has unknown key(s) chat_template" in e
            for e in errors(
                {"name": "x", "serving": {"parsers": {"chat_template": "x"}}}
            )
        )
        assert any(
            "parsers.reasoning_parser must be a parser name or null" in e
            for e in errors(
                {"name": "x", "serving": {"parsers": {"reasoning_parser": 1}}}
            )
        )
        # An engine the run launches records its own serving.
        assert any(
            "describes an external endpoint" in e
            for e in errors({"path": "/ckpt", "serving": {"hardware": "H100"}})
        )

    def test_engine_on_derived_model(self):
        cfg = {
            "models": {
                "base": {"name": "x", "type": "gen", "engine": "sglang"},
                "d": {"base": "base", "engine": "sglang"},
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("cannot set 'engine'" in e for e in result.errors)

    def test_valid_engine_sglang(self):
        cfg = {
            "models": {"m": {"name": "x", "type": "gen", "engine": "sglang"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok, result.errors

    def test_valid_engine_vllm(self):
        cfg = {
            "models": {"m": {"name": "x", "type": "gen", "engine": "vllm"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok, result.errors

    def test_service_role_accepts_explicit_nonempty_route(self):
        cfg = {
            "models": {"m": {"name": "x", "service_role": "decode"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok, result.errors

    @pytest.mark.parametrize("service_role", [None, "", 7, ["decode"]])
    def test_service_role_rejects_malformed_route(self, service_role):
        cfg = {
            "models": {"m": {"name": "x", "service_role": service_role}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("service_role" in error for error in result.errors)

    def test_name_and_base_coexist(self):
        cfg = {
            "models": {"m": {"name": "gpt-4", "base": "other"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("name" in e and "base" in e for e in result.errors)

    def test_derived_model_base_not_found(self):
        cfg = {
            "models": {"m": {"base": "nonexistent"}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("nonexistent" in e for e in result.errors)

    def test_derived_model_cycle(self):
        cfg = {
            "models": {
                "a": {"base": "b"},
                "b": {"base": "a"},
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("cycl" in e.lower() for e in result.errors)

    def test_derived_model_base_not_string(self):
        cfg = {
            "models": {"m": {"base": 123}},
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("non-empty string" in e for e in result.errors)

    def test_valid_derived_model(self):
        cfg = {
            "models": {
                "base": {"name": "gpt-4"},
                "derived": {"base": "base", "type": "gen"},
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok

    def test_infer_section_without_checkpoint_warns(self):
        """`infer:` section with no checkpoint/path and no api_base warns —
        `sieval run` silently skips auto-serve in this case, and schema
        validation is the cross-entrypoint place to surface it."""
        cfg = {
            "models": {
                "m": {
                    "name": "foo",
                    "infer": {"backend": "vllm"},
                }
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert result.ok  # warning, not error
        assert any("skip auto-serve" in w and "'m'" in w for w in result.warnings)

    def test_infer_section_with_api_base_no_warning(self):
        """api_base present → serving is not needed, no warning."""
        cfg = {
            "models": {
                "m": {
                    "name": "foo",
                    "api_base": "http://localhost:8000/v1",
                    "infer": {"backend": "vllm"},
                }
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not any("auto-serve" in w for w in result.warnings)

    def test_infer_section_with_args_api_base_no_warning(self):
        """args.api_base also names the endpoint, so there is nothing to warn."""
        cfg = {
            "models": {
                "m": {
                    "name": "foo",
                    "args": {"api_base": "http://localhost:8000/v1"},
                    "infer": {"backend": "vllm"},
                }
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not any("auto-serve" in w for w in result.warnings)

    def test_infer_section_with_checkpoint_no_warning(self):
        """checkpoint present → we know what to serve, no warning."""
        cfg = {
            "models": {
                "m": {
                    "name": "foo",
                    "infer": {"backend": "vllm", "checkpoint": "/models/foo"},
                }
            },
            "datasets": {},
            "tasks": {},
        }
        result = validate_eval_config(cfg)
        assert not any("auto-serve" in w for w in result.warnings)


class TestValidateModelCapabilities:
    @staticmethod
    def _config(**model_config):
        return {
            "models": {"m": {"name": "model", **model_config}},
            "datasets": {},
            "tasks": {},
        }

    def test_active_canonical_dialects_and_typed_options_are_accepted(self):
        chat = validate_eval_config(
            self._config(
                dialect="openai_chat",
                capabilities={
                    "reasoning": {"effort": "high", "summary": "none"},
                    "structured_output": {"formats": ["json_schema"]},
                    "input_scoring": False,
                },
            )
        )
        completions = validate_eval_config(
            self._config(
                dialect="openai_completions",
                capabilities={"input_scoring": True, "fim": {}},
            )
        )
        responses = validate_eval_config(
            self._config(
                dialect="openai_responses",
                capabilities={
                    "reasoning": {"effort": "high", "summary": "detailed"},
                    "hosted_tools": {"kinds": ["web_search"]},
                    "stateful_session": True,
                    "input_scoring": False,
                },
            )
        )
        anthropic = validate_eval_config(
            self._config(
                dialect="anthropic_messages",
                capabilities={
                    "reasoning": {
                        "budget_tokens": 2048,
                        "summary": "auto",
                    },
                    "structured_output": {"formats": ["json_schema"]},
                    "multimodal_input": {"modalities": ["image"]},
                    "input_scoring": False,
                },
            )
        )
        google = validate_eval_config(
            self._config(
                dialect="google_genai",
                capabilities={
                    "reasoning": {"effort": "high", "summary": "auto"},
                    "hosted_tools": {"kinds": ["google_search"]},
                    "top_logprobs": {"minimum": 20},
                    "input_scoring": False,
                },
            )
        )

        assert chat.ok, chat.errors
        assert completions.ok, completions.errors
        assert responses.ok, responses.errors
        assert anthropic.ok, anthropic.errors
        assert google.ok, google.errors

    @pytest.mark.parametrize("dialect", [None, "", 7, ["openai_chat"]])
    def test_explicit_malformed_dialect_is_rejected(self, dialect):
        result = validate_eval_config(self._config(dialect=dialect))

        assert not result.ok
        assert any(
            "dialect" in error and "non-empty string" in error
            for error in result.errors
        )

    def test_unknown_dialect_is_rejected_without_guessing(self):
        result = validate_eval_config(self._config(dialect="chat"))

        assert not result.ok
        assert any("unknown dialect 'chat'" in error for error in result.errors)

    def test_explicit_sglang_native_is_accepted(self):
        result = validate_eval_config(
            self._config(type="gen", engine="sglang", dialect="sglang_native")
        )

        assert result.ok, result.errors

    def test_sglang_native_accepts_its_scoring_declarations(self):
        result = validate_eval_config(
            self._config(
                type="gen",
                engine="sglang",
                dialect="sglang_native",
                capabilities={"input_scoring": True, "top_logprobs": {}},
            )
        )

        assert result.ok, result.errors

    def test_sglang_native_rejects_an_unsupported_declaration(self):
        result = validate_eval_config(
            self._config(dialect="sglang_native", capabilities={"prefill": True})
        )

        assert not result.ok
        assert any("prefill" in error for error in result.errors)

    def test_retired_sglang_legacy_names_its_replacement(self):
        result = validate_eval_config(self._config(dialect="sglang_legacy"))

        assert not result.ok
        assert any(
            "'sglang_legacy' was replaced by 'sglang_native'" in error
            for error in result.errors
        )

    def test_registered_but_inactive_dialect_is_rejected(self, monkeypatch):
        # Every stable id is active now; a binder removed stands in for one
        # that is reserved.
        import sieval.core.models.dialect_registry as registry

        binders = dict(registry.DIALECT_BINDERS)
        del binders["vllm_native"]
        monkeypatch.setattr(registry, "DIALECT_BINDERS", binders)

        result = validate_eval_config(self._config(dialect="vllm_native"))

        assert not result.ok
        assert any("no executable binder" in error for error in result.errors)

    @pytest.mark.parametrize(
        ("capabilities", "message"),
        [
            (None, "capabilities must be a mapping"),
            (["reasoning"], "capabilities must be a mapping"),
            ({"not_a_capability": True}, "unknown capability key"),
            ({"reasoning": None}, "cannot be null"),
            ({"reasoning": {"unknown": True}}, "unknown option"),
            ({"top_logprobs": {"minimum": 0}}, "minimum must be >= 1"),
        ],
    )
    def test_malformed_capability_subtree_is_rejected(self, capabilities, message):
        result = validate_eval_config(
            self._config(dialect="openai_chat", capabilities=capabilities)
        )

        assert not result.ok
        assert any(message in error for error in result.errors)

    def test_dialect_unsupported_capability_can_only_be_explicitly_disabled(self):
        enabled = validate_eval_config(
            self._config(
                dialect="openai_chat",
                capabilities={"input_scoring": True},
            )
        )
        disabled = validate_eval_config(
            self._config(
                dialect="openai_chat",
                capabilities={"input_scoring": False},
            )
        )

        assert not enabled.ok
        assert any("does not support" in error for error in enabled.errors)
        assert disabled.ok, disabled.errors

    def test_dialect_specific_option_validator_is_used(self):
        result = validate_eval_config(
            self._config(
                dialect="openai_chat",
                capabilities={"reasoning": {"budget_tokens": 512}},
            )
        )

        assert not result.ok
        assert any(
            "does not support reasoning budget_tokens" in e for e in result.errors
        )

    def test_google_capability_domain_is_rejected_during_static_validation(self):
        result = validate_eval_config(
            self._config(
                dialect="google_genai",
                capabilities={"top_logprobs": {"minimum": 21}},
            )
        )

        assert not result.ok
        assert any("at most 20 top logprobs" in error for error in result.errors)

    def test_legacy_type_is_not_a_second_default_dialect_resolver(self):
        result = validate_eval_config(
            self._config(
                type="gen",
                capabilities={"reasoning": True},
            )
        )

        assert result.ok, result.errors

    def test_task_derived_default_still_gets_provider_neutral_schema_validation(self):
        valid = validate_eval_config(
            self._config(capabilities={"top_logprobs": {"minimum": 8}})
        )
        invalid = validate_eval_config(
            self._config(capabilities={"top_logprobs": {"minimum": "many"}})
        )

        assert valid.ok, valid.errors
        assert not invalid.ok
        assert any("minimum must be an integer" in error for error in invalid.errors)

    def test_static_validation_does_not_guess_the_legacy_sglang_dialect(self):
        result = validate_eval_config(
            self._config(
                type="gen",
                engine="sglang",
                capabilities={"input_scoring": True},
            )
        )

        assert result.ok, result.errors


# ---------------------------------------------------------------------------
# Schema validation — datasets
# ---------------------------------------------------------------------------


class TestValidateDatasets:
    def test_non_dict_dataset_item_skipped(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": "not_a_dict"},
        }
        result = validate_eval_config(cfg)
        assert not result.ok  # caught by _validate_structure

    def test_operations_not_list(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"class": "X", "operations": "bad"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("list" in e for e in result.errors)

    def test_operation_args_not_dict(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"class": "X", "operations": [{"slice": "bad"}]}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("dict or null" in e for e in result.errors)

    def test_dataset_missing_class(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"path": "/data"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("class" in e for e in result.errors)

    def test_operations_invalid_format(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"class": "X", "operations": ["bad"]}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("operation" in e.lower() for e in result.errors)

    def test_operations_multi_key_dict(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {
                "d": {
                    "class": "X",
                    "operations": [{"slice": {"num": 10}, "shuffle": {}}],
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok

    def test_operations_unknown_op(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"class": "X", "operations": [{"sort": {}}]}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("sort" in e for e in result.errors)

    def test_operations_filter_is_a_known_op(self):
        # `filter` is validated in two places — the name whitelist here and the
        # dispatch in session.py. Adding it to only one makes `--dry-run` reject
        # a config the run would happily execute.
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {
                "d": {
                    "class": "X",
                    "operations": [{"filter": {"by": "subset", "value": "gsm8k"}}],
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not any("operation" in e.lower() for e in result.errors)

    def test_operations_renamed_op_gives_migration_hint(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"class": "X", "operations": [{"select": {"num": 5}}]}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("'select' was renamed to 'slice'" in e for e in result.errors)

    def test_operations_never_shipped_name_is_unknown_not_renamed(self):
        # 'stratified_select' never shipped (introduced and renamed within the
        # same unreleased change), so it must read as an unknown op, not carry a
        # migration hint for a name users never saw.
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {
                "d": {"class": "X", "operations": [{"stratified_select": {"num": 5}}]}
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("unknown operation 'stratified_select'" in e for e in result.errors)
        assert not any("was renamed" in e for e in result.errors)

    def test_valid_operations(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {
                "d": {
                    "class": "X",
                    "operations": [
                        {"shuffle": {"seed": 42}},
                        {"slice": {"num": 100}},
                    ],
                }
            },
        }
        result = validate_eval_config(cfg)
        assert result.ok

    def test_valid_stratified_sample_operation(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {
                "d": {
                    "class": "X",
                    "operations": [
                        {
                            "stratified_sample": {
                                "by": "Subject",
                                "num": 800,
                                "min_per_group": 5,
                                "seed": 42,
                            }
                        }
                    ],
                }
            },
        }
        result = validate_eval_config(cfg)
        assert result.ok

    def test_valid_stratified_sample_equal_composite_operation(self):
        cfg = {
            "models": {},
            "tasks": {},
            "datasets": {
                "d": {
                    "class": "X",
                    "operations": [
                        {
                            "stratified_sample": {
                                "by": ["locale", "subject"],
                                "per_group": 20,
                                "seed": 42,
                            }
                        }
                    ],
                }
            },
        }
        result = validate_eval_config(cfg)
        assert result.ok

    # -- filter -----------------------------------------------------------
    # Shape only. Whether a column exists, a file is readable, or a dotted
    # path imports are the session's questions — it has the dataset and the
    # config's directory; the validator has neither.

    @staticmethod
    def _filter_cfg(args):
        return {
            "models": {},
            "tasks": {},
            "datasets": {"d": {"class": "X", "operations": [{"filter": args}]}},
        }

    @pytest.mark.parametrize(
        "args",
        [
            {"by": "subset", "value": "gsm8k"},
            {"by": "subset", "value": ["gsm8k", "svamp"]},
            {"by": ["subset", "key"], "value": [["a", "b"]]},
            {"by": {"callable": "pkg.module.my_key"}, "value": "k"},
            {"by": "id", "values_file": "picked.json"},
            {"by": "id", "value": ["a"], "require_all": True},
            {"by": "id", "value": ["a"], "split": "validation"},
            # Falsy but present: a value the validator must not read as absent.
            {"by": "n", "value": 0},
            {"by": "flag", "value": False},
        ],
    )
    def test_valid_filter_operations(self, args):
        assert validate_eval_config(self._filter_cfg(args)).ok

    @pytest.mark.parametrize(
        "args,error_match",
        [
            ({"value": "a"}, "requires 'by'"),
            ({"by": "id"}, "exactly one of 'value' or 'values_file'"),
            (
                {"by": "id", "value": "a", "values_file": "k.json"},
                "exactly one of 'value' or 'values_file'",
            ),
            ({"by": [], "value": "a"}, "must name one or more columns"),
            ({"by": ["a", 2], "value": "a"}, "must name one or more columns"),
            ({"by": {"fn": "pkg.m.f"}, "value": "a"}, "exactly one key, 'callable'"),
            ({"by": {"callable": 7}, "value": "a"}, "exactly one key, 'callable'"),
            ({"by": 42, "value": "a"}, "must be a column name"),
            ({"by": "id", "values_file": 7}, "'values_file' must be a path"),
            ({"by": "id", "value": "a", "require_all": "yes"}, "must be a boolean"),
            # A typo in an optional key would otherwise read as that key left
            # unset, so the config validates and the run quietly drops it.
            (
                {"by": "id", "value": "a", "require_all_keys": True},
                r"unknown key(s) ['require_all_keys']",
            ),
            ({"by": "id", "value": "a", "split": 3}, "'split' must be a split name"),
        ],
    )
    def test_invalid_filter_operations(self, args, error_match):
        result = validate_eval_config(self._filter_cfg(args))
        assert not result.ok
        assert any(error_match in e for e in result.errors), result.errors


# ---------------------------------------------------------------------------
# Schema validation — tasks
# ---------------------------------------------------------------------------


class TestValidateTasks:
    def test_non_dict_task_item_skipped(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {"t": "not_a_dict"},
        }
        result = validate_eval_config(cfg)
        assert not result.ok

    def test_task_inline_dataset_operations_not_list(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {},
            "tasks": {
                "t": {
                    "class": "X",
                    "dataset": {"class": "DS", "operations": "bad"},
                    "model": "m",
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("list" in e for e in result.errors)

    def test_task_dataset_wrong_type(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {},
            "tasks": {"t": {"class": "X", "dataset": 42, "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("string or dict" in e for e in result.errors)

    def test_task_model_not_string(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d", "model": 123}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("'model' must be a string" in e for e in result.errors)

    @pytest.mark.parametrize("field", ["args", "infer_args"])
    def test_task_argument_container_must_be_dictionary(self, field):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {
                "t": {
                    "class": "X",
                    "dataset": "d",
                    "model": "m",
                    field: [],
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any(f"'{field}' must be a dictionary" in e for e in result.errors)

    @pytest.mark.parametrize("key", ["name", "dataset", "model", "models_by_role"])
    def test_composition_owned_task_arg_is_rejected_by_presence(self, key):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {
                "t": {
                    "class": "X",
                    "dataset": "d",
                    "model": "m",
                    "args": {key: None},
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("composition-owned" in e and key in e for e in result.errors)

    def test_task_infer_args_cannot_contain_binding_resource(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {
                "t": {
                    "class": "X",
                    "dataset": "d",
                    "model": "m",
                    "infer_args": {"api_key": "secret"},
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("binding resources" in e and "api_key" in e for e in result.errors)

    @pytest.mark.parametrize(
        ("model", "infer_args", "where"),
        [
            (
                {"name": "m", "extra": {"sequence_wrappers": {"dna": "<dna>"}}},
                None,
                "Model 'm' extra.sequence_wrappers.dna",
            ),
            (
                {"name": "m", "args": {"extra": {"sequence_wrappers": {"x": "{seq}"}}}},
                None,
                "Model 'm' args.extra.sequence_wrappers.x",
            ),
            (
                {"name": "m"},
                {"extra": {"sequence_wrappers": {"rna": 1}}},
                "Task 't' infer_args.extra.sequence_wrappers.rna",
            ),
        ],
    )
    def test_malformed_sequence_wrappers_are_rejected(self, model, infer_args, where):
        task: dict = {"class": "X", "dataset": "d", "model": "m"}
        if infer_args is not None:
            task["infer_args"] = infer_args
        cfg = {
            "models": {"m": model},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": task},
        }
        result = validate_eval_config(cfg)
        assert any(e.startswith(where) for e in result.errors), result.errors

    @pytest.mark.parametrize("value", [0, -1, True, "5400", float("inf")])
    @pytest.mark.parametrize(
        ("placement", "where"),
        [("model", "Model 'm' args.timeout"), ("task", "Task 't' infer_args.timeout")],
    )
    def test_a_bad_request_timeout_is_refused(self, value, placement, where):
        model: dict = {"name": "m"}
        task: dict = {"class": "X", "dataset": "d", "model": "m"}
        if placement == "model":
            model["args"] = {"timeout": value}
        else:
            task["infer_args"] = {"timeout": value}
        cfg = {
            "models": {"m": model},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": task},
        }
        result = validate_eval_config(cfg)
        assert any(
            e.startswith(where) and "positive number of seconds" in e
            for e in result.errors
        ), result.errors

    def test_a_positive_request_timeout_passes(self):
        cfg = {
            "models": {"m": {"name": "m", "args": {"timeout": 1800}}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {
                "t": {
                    "class": "X",
                    "dataset": "d",
                    "model": "m",
                    "infer_args": {"timeout": 5400.5},
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not any("timeout" in e for e in result.errors), result.errors

    def test_well_formed_sequence_wrappers_pass(self):
        cfg = {
            "models": {
                "m": {
                    "name": "m",
                    "extra": {"sequence_wrappers": {"dna": "<dna>{seq}</dna>"}},
                }
            },
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d", "model": "m"}},
        }
        assert not any(
            "sequence_wrappers" in e for e in validate_eval_config(cfg).errors
        )

    def test_extra_both_top_level_and_in_args_is_rejected(self):
        extra = {"sequence_wrappers": {"dna": "<dna>{seq}</dna>"}}
        cfg = {
            "models": {"m": {"name": "m", "extra": extra, "args": {"extra": extra}}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d", "model": "m"}},
        }
        errors = validate_eval_config(cfg).errors
        assert any(
            e.startswith("Model 'm' sets 'extra' both at its top level and in 'args'")
            for e in errors
        ), errors

    def test_model_role_unsupported_by_task_constructor_is_rejected(self):
        # `sieval eval` must reject the same role config `sieval run --dry-run`
        # rejects; the two entry points disagreeing is what let the missing
        # `extractor` role ship.
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "GSM8KDataset"}},
            "tasks": {
                "t": {
                    "class": "GSM8KZeroShotGenTask",
                    "dataset": "d",
                    "model": "m",
                    "args": {"grader": {"model": "gpt-4.1"}},
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any(
            "grader" in e and "does not declare matching constructor" in e
            for e in result.errors
        )

    def test_model_role_supported_by_task_constructor_is_accepted(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "InverseIFEvalDataset"}},
            "tasks": {
                "t": {
                    "class": "InverseIFEvalZeroShotGenTask",
                    "dataset": "d",
                    "model": "m",
                    "args": {"grader": {"model": "gpt-4.1"}},
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not any("constructor" in e for e in result.errors)

    def test_unresolvable_task_class_still_checks_composition_owned_keys(self):
        # Fail-soft: the import failure is reported by the class-import check,
        # and the role-free half of the argument check must keep working.
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {
                "t": {
                    "class": "NoSuchTaskClass",
                    "dataset": "d",
                    "model": "m",
                    "args": {"dataset": None},
                }
            },
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("composition-owned" in e and "dataset" in e for e in result.errors)

    def test_task_missing_class(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"dataset": "d", "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("class" in e for e in result.errors)

    def test_task_legacy_task_field_accepted(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"task": "MyTask", "dataset": "d", "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert result.ok

    def test_task_dataset_ref_not_found(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {},
            "tasks": {"t": {"class": "X", "dataset": "missing", "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("missing" in e for e in result.errors)

    def test_task_inline_dataset_missing_class(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {},
            "tasks": {"t": {"class": "X", "dataset": {"path": "/data"}, "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok

    def test_task_inline_dataset_valid(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {},
            "tasks": {"t": {"class": "X", "dataset": {"class": "DS"}, "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert result.ok

    def test_task_model_ref_not_found(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d", "model": "missing"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("missing" in e for e in result.errors)

    def test_task_model_omitted_single_model(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d"}},
        }
        result = validate_eval_config(cfg)
        assert result.ok

    def test_task_model_omitted_zero_models_error(self):
        cfg = {
            "models": {},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("no models" in e.lower() for e in result.errors)

    def test_task_model_omitted_multi_model_error(self):
        cfg = {
            "models": {"a": {"name": "gpt-4"}, "b": {"name": "gpt-3.5"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d"}},
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("model" in e.lower() for e in result.errors)


# ---------------------------------------------------------------------------
# Schema validation — runner_config
# ---------------------------------------------------------------------------


class TestValidateRunnerConfig:
    def test_runner_config_not_dict(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {},
            "runner_config": "bad",
        }
        result = validate_eval_config(cfg)
        assert not result.ok
        assert any("runner_config" in e and "dict" in e for e in result.errors)

    def test_unknown_runner_config_field(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {},
            "runner_config": {"unknown_field": 42},
        }
        result = validate_eval_config(cfg)
        assert result.ok
        assert any("unknown_field" in w for w in result.warnings)

    def test_stop_after_names_a_stage(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {},
            "runner_config": {"stop_after": "infer"},
        }
        result = validate_eval_config(cfg)
        assert any(
            "runner_config.stop_after must be one of" in e for e in result.errors
        )
        cfg["runner_config"]["stop_after"] = "inference"
        assert validate_eval_config(cfg).ok

    def test_stop_after_is_session_wide(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {"t": {"runner_config": {"stop_after": "inference"}}},
        }
        result = validate_eval_config(cfg)
        assert any("Task 't': 'stop_after' is session-wide" in e for e in result.errors)

    def test_a_lifecycle_is_checked_on_a_launched_root(self):
        cfg = {
            "models": {
                "ok": {"path": "/m", "lifecycle": {"until": "inference"}},
                "bad": {"path": "/m", "lifecycle": {"until": "infer"}},
                "child": {"base": "ok", "lifecycle": {"until": "inference"}},
                "api": {
                    "api_base": "http://x/v1",
                    "name": "a",
                    "lifecycle": {"from": "inference"},
                },
            },
            "datasets": {},
            "tasks": {},
        }
        errors = validate_eval_config(cfg).errors
        assert not any("'ok'" in e for e in errors)
        assert any("Model 'bad': 'lifecycle'.until must be one of" in e for e in errors)
        assert any(
            "Model 'child': derived models cannot set 'lifecycle'" in e for e in errors
        )
        assert any("Model 'api': 'lifecycle' applies to a model" in e for e in errors)

    def test_a_model_named_as_grader_is_referenced(self):
        cfg = {
            "models": {"s": {"path": "/s"}, "j": {"path": "/j"}},
            "datasets": {"d": {}},
            "tasks": {"t": {"model": "s", "dataset": "d", "args": {"grader": "j"}}},
        }
        warnings = validate_eval_config(cfg).warnings
        assert not any("Model 'j' defined but not referenced" in w for w in warnings)

    def test_invalid_concurrency_limits_key(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {},
            "concurrency_limits": {"infer": 10, "typo_stage": 5},
        }
        result = validate_eval_config(cfg)
        assert result.ok
        assert any("typo_stage" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Schema validation — unreferenced entities
# ---------------------------------------------------------------------------


class TestUnreferencedEntities:
    def test_non_dict_task_item_in_unreferenced(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {},
            "tasks": {"t": "not_a_dict"},
        }
        # non-dict task items are caught by _validate_structure,
        # but _validate_unreferenced should not crash on them
        result = validate_eval_config(cfg)
        assert not result.ok

    def test_unreferenced_model(self):
        cfg = {
            "models": {"used": {"name": "gpt-4"}, "unused": {"name": "other"}},
            "datasets": {"d": {"class": "X"}},
            "tasks": {"t": {"class": "X", "dataset": "d", "model": "used"}},
        }
        result = validate_eval_config(cfg)
        assert result.ok
        assert any("unused" in w for w in result.warnings)

    def test_unreferenced_dataset(self):
        cfg = {
            "models": {"m": {"name": "gpt-4"}},
            "datasets": {"used": {"class": "X"}, "unused": {"class": "Y"}},
            "tasks": {"t": {"class": "X", "dataset": "used", "model": "m"}},
        }
        result = validate_eval_config(cfg)
        assert result.ok
        assert any("unused" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Import validation
# ---------------------------------------------------------------------------


class TestValidateImports:
    def test_successful_imports(self):
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {"t": {"class": "MyTask", "dataset": {"class": "MyDS"}}},
        }
        with (
            patch("sieval.cli.validation.resolve_task_class") as mock_task,
            patch("sieval.cli.validation.resolve_dataset_class") as mock_ds,
        ):
            mock_task.return_value = type("MyTask", (), {})
            mock_ds.return_value = type("MyDS", (), {})
            result = validate_eval_config_imports(cfg)
        assert result.ok
        assert result.warnings == []

    def test_builtin_task_import_failure_becomes_error(self):
        """Simple name (no dot) -> built-in -> failure is an error."""
        cfg = {
            "models": {},
            "datasets": {},
            "tasks": {"t": {"class": "BadTask", "dataset": {"class": "MyDS"}}},
        }
        with (
            patch(
                "sieval.cli.validation.resolve_task_class",
                side_effect=ImportError("no module"),
            ),
            patch("sieval.cli.validation.resolve_dataset_class") as mock_ds,
        ):
            mock_ds.return_value = type("MyDS", (), {})
            result = validate_eval_config_imports(cfg)
        assert not result.ok  # built-in import failures are errors
        assert any("BadTask" in e for e in result.errors)

    def test_builtin_dataset_import_failure_becomes_error(self):
        """Simple name (no dot) -> built-in -> failure is an error."""
        cfg = {
            "models": {},
            "datasets": {"d": {"class": "BadDS"}},
            "tasks": {},
        }
        with patch(
            "sieval.cli.validation.resolve_dataset_class",
            side_effect=ImportError("no module"),
        ):
            result = validate_eval_config_imports(cfg)
        assert not result.ok
        assert any("BadDS" in e for e in result.errors)

    def test_sieval_dotted_path_failure_becomes_error(self):
        """Dotted path starting with ``sieval.`` -> built-in -> error."""
        cfg = {
            "models": {},
            "datasets": {"d": {"class": "sieval.datasets.NoSuch"}},
            "tasks": {},
        }
        with patch(
            "sieval.cli.validation.resolve_dataset_class",
            side_effect=ImportError("no module"),
        ):
            result = validate_eval_config_imports(cfg)
        assert not result.ok
        assert any("sieval.datasets.NoSuch" in e for e in result.errors)

    def test_thirdparty_import_failure_becomes_warning(self):
        """Dotted path outside ``sieval.`` -> third-party -> warning."""
        cfg = {
            "models": {},
            "datasets": {"d": {"class": "my_pkg.datasets.CustomDS"}},
            "tasks": {},
        }
        with patch(
            "sieval.cli.validation.resolve_dataset_class",
            side_effect=ImportError("no module"),
        ):
            result = validate_eval_config_imports(cfg)
        assert result.ok  # third-party failures stay as warnings
        assert any("my_pkg.datasets.CustomDS" in w for w in result.warnings)

    def test_skips_entries_without_class(self):
        cfg = {
            "models": {},
            "datasets": {"d": {}},
            "tasks": {"t": {}},
        }
        result = validate_eval_config_imports(cfg)
        assert result.ok
        assert result.warnings == []

    def test_non_dict_sections_return_early(self):
        cfg = {"tasks": [], "datasets": {}}
        result = validate_eval_config_imports(cfg)
        assert result.ok
        assert result.warnings == []

    def test_non_dict_items_skipped(self):
        cfg = {
            "tasks": {"t": "not_a_dict"},
            "datasets": {"d": "not_a_dict"},
        }
        result = validate_eval_config_imports(cfg)
        assert result.ok
        assert result.warnings == []

    def test_relative_import_becomes_error(self):
        """Relative import syntax (`.Foo`) is always invalid — must be an error."""
        cfg = {
            "models": {},
            "datasets": {"d": {"class": ".RelDS"}},
            "tasks": {"t": {"class": ".RelTask", "dataset": {"class": ".InlineDS"}}},
        }
        result = validate_eval_config_imports(cfg)
        assert not result.ok
        assert len(result.errors) == 3
        assert all("Relative import" in e for e in result.errors)


# ---------------------------------------------------------------------------
# _is_builtin_class_spec
# ---------------------------------------------------------------------------


class TestIsBuiltinClassSpec:
    def test_simple_name_is_builtin(self):
        assert _is_builtin_class_spec("AIME2024Dataset") is True

    def test_sieval_dotted_path_is_builtin(self):
        assert _is_builtin_class_spec("sieval.datasets.AIME2024Dataset") is True
        assert _is_builtin_class_spec("sieval.tasks.math.MathTask") is True

    def test_relative_import_is_not_builtin(self):
        assert _is_builtin_class_spec(".MyClass") is False

    def test_thirdparty_dotted_path_is_not_builtin(self):
        assert _is_builtin_class_spec("my_pkg.MyClass") is False
        assert _is_builtin_class_spec("lm_eval.tasks.Custom") is False


# ---------------------------------------------------------------------------
# CLI integration — eval --dry-run
# ---------------------------------------------------------------------------


class TestEvalDryRunCli:
    def test_dry_run_valid_config(self, tmp_path: Path):
        config = tmp_path / "config.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: gpt-4\n"
            "datasets:\n"
            "  d:\n"
            "    class: FakeDataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: FakeTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )
        with (
            patch("sieval.cli.validation.resolve_task_class"),
            patch("sieval.cli.validation.resolve_dataset_class"),
            patch(
                "sieval.cli.validation._capability_reconcile_check",
                return_value=[{"name": "capability_reconcile", "ok": True}],
            ),
        ):
            result = cli_runner.invoke(app, ["eval", "--dry-run", str(config)])
        assert result.exit_code == 0
        assert "Dry-run passed" in result.output

    def test_dry_run_invalid_config_exit_code_1(self, tmp_path: Path):
        config = tmp_path / "config.yaml"
        config.write_text(
            "models:\n  m:\n    type: invalid\ndatasets: []\ntasks: {}\n",
            encoding="utf-8",
        )
        result = cli_runner.invoke(app, ["eval", "--dry-run", str(config)])
        assert result.exit_code == 1
        assert "Dry-run failed" in result.output

    def test_dry_run_file_not_found(self, tmp_path: Path):
        result = cli_runner.invoke(
            app, ["eval", "--dry-run", str(tmp_path / "nonexistent.yaml")]
        )
        assert result.exit_code == 1
        assert "not found" in result.output

    def test_dry_run_invalid_yaml_syntax(self, tmp_path: Path):
        config = tmp_path / "config.yaml"
        config.write_text("models:\n  - [broken\n", encoding="utf-8")
        result = cli_runner.invoke(app, ["eval", "--dry-run", str(config)])
        assert result.exit_code == 1
        assert "YAML syntax error" in result.output


# ---------------------------------------------------------------------------
# CLI integration — run --dry-run
# ---------------------------------------------------------------------------


class TestRunDryRunCli:
    """Test --dry-run flag on ``sieval run`` command."""

    def test_run_dry_run_valid_config(self, tmp_path: Path):
        config = tmp_path / "config.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: gpt-4\n"
            "datasets:\n"
            "  d:\n"
            "    class: FakeDataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: FakeTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )
        with (
            patch("sieval.cli.validation.resolve_task_class"),
            patch("sieval.cli.validation.resolve_dataset_class"),
            patch(
                "sieval.cli.validation._capability_reconcile_check",
                return_value=[{"name": "capability_reconcile", "ok": True}],
            ),
            # Planning builds the run, which these fake classes cannot.
            patch(
                "sieval.cli.run._plan_tasks",
                new=AsyncMock(return_value=({}, {})),
            ),
        ):
            result = cli_runner.invoke(app, ["run", "--dry-run", str(config)])
        assert result.exit_code == 0
        assert "Dry-run passed" in result.output

    def test_run_dry_run_invalid_config(self, tmp_path: Path):
        config = tmp_path / "config.yaml"
        config.write_text(
            "models:\n  m:\n    type: invalid\ndatasets: []\ntasks: {}\n",
            encoding="utf-8",
        )
        result = cli_runner.invoke(app, ["run", "--dry-run", str(config)])
        assert result.exit_code == 1
        assert "Dry-run failed" in result.output

    def test_run_dry_run_file_not_found(self, tmp_path: Path):
        result = cli_runner.invoke(
            app, ["run", "--dry-run", str(tmp_path / "nonexistent.yaml")]
        )
        assert result.exit_code == 1
        assert "not found" in result.output


# ---------------------------------------------------------------------------
# run_dry_run() unit tests
# ---------------------------------------------------------------------------


class TestPreparePrelaunchReconciliation:
    def test_normalizes_typed_plans_and_delegates(self, tmp_path: Path):
        from sieval.cli.validation import prepare_prelaunch_reconciliation
        from sieval.infer.topology.models import (
            DeploymentPlan,
            DeviceGroup,
            ParallelTopology,
            RoleAssignment,
            WellKnownRole,
        )

        plan = DeploymentPlan(
            checkpoint="/models/example",
            backend="vllm",
            assignments=(
                RoleAssignment(
                    role=WellKnownRole.FULL,
                    devices=DeviceGroup(count=1),
                    topology=ParallelTopology(),
                    engine_params={"max_model_len": 4096},
                ),
            ),
        )
        expected = object()
        session = MagicMock()
        session.prepare_prelaunch.return_value = expected

        with patch(
            "sieval.cli.session.EvalSession",
            return_value=session,
        ) as session_type:
            result = prepare_prelaunch_reconciliation(
                tmp_path / "config.yaml",
                infer_plans={"model": plan},
                self_managed_endpoints=frozenset({"model"}),
            )

        assert result is expected
        session.prepare_prelaunch.assert_called_once_with(enforce_python_requires=False)
        normalized = session_type.call_args.kwargs["infer_plans"]["model"]
        assert normalized["assignments"][0]["engine_params"] == {"max_model_len": 4096}
        assert isinstance(normalized["assignments"], list)

    def test_propagates_prepare_error(self, tmp_path: Path):
        from sieval.cli.validation import prepare_prelaunch_reconciliation

        session = MagicMock()
        session.prepare_prelaunch.side_effect = ValueError("binding is invalid")

        with (
            patch(
                "sieval.cli.session.EvalSession",
                return_value=session,
            ),
            pytest.raises(ValueError, match="binding is invalid"),
        ):
            prepare_prelaunch_reconciliation(tmp_path / "config.yaml")

    def test_checks_services_only_when_asked(self, tmp_path: Path, monkeypatch):
        """`sieval run` asks, before its engines start; a bad copy is caught then."""
        from sieval.cli.services import CODE_EVAL_DIR_ENV
        from sieval.cli.validation import prepare_prelaunch_reconciliation
        from sieval.core.tasks.services import CODE_EVAL, SERVICE_ENDPOINT_ENV

        monkeypatch.setenv(CODE_EVAL_DIR_ENV, str(tmp_path / "missing"))
        monkeypatch.delenv(SERVICE_ENDPOINT_ENV[CODE_EVAL], raising=False)
        session = MagicMock()
        session.required_services = frozenset({CODE_EVAL})
        with patch("sieval.cli.session.EvalSession", return_value=session):
            prepare_prelaunch_reconciliation(tmp_path / "config.yaml")
            with pytest.raises(FileNotFoundError, match=CODE_EVAL_DIR_ENV):
                prepare_prelaunch_reconciliation(
                    tmp_path / "config.yaml", check_services=True
                )


class TestRunDryRun:
    @staticmethod
    def _capability_config(
        tmp_path: Path,
        *,
        dialect: str = "openai_chat",
    ) -> Path:
        config = tmp_path / f"capability-{dialect}.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    infer:\n"
            "      backend: vllm\n"
            "      checkpoint: /models/example-model\n"
            f"    dialect: {dialect}\n"
            "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.aime_2024.AIME2024Dataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: sieval.tasks.aime_2024_0shot_gen.AIME2024ZeroShotGenTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )
        return config

    _AIME_TASK = "sieval.tasks.aime_2024_0shot_gen.AIME2024ZeroShotGenTask"

    def test_dependencies_check_passes_with_nothing_declared(self, tmp_path):
        from sieval.cli.validation import run_dry_run

        result = run_dry_run(self._capability_config(tmp_path))
        check = next(c for c in result["checks"] if c["name"] == "dependencies")
        assert check == {
            "name": "dependencies",
            "ok": True,
            "detail": "0 declared Python packages installed",
            "plan": {"unmet": {}, "declared": {}},
        }

    @pytest.mark.parametrize(
        ("max_tokens", "warnings"),
        [
            (
                38000,
                [
                    "task 't' leaves 2960 tokens for the prompt at window 40960; "
                    "longer prompts overflow per sample"
                ],
            ),
            (32768, None),
        ],
    )
    def test_an_endpoint_with_little_prompt_room_warns(
        self, tmp_path: Path, max_tokens: int, warnings: list[str] | None
    ) -> None:
        """#289: refused before as needing 42096; now the run goes ahead."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "endpoint.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    api_base: http://x/v1\n"
            "    name: x\n"
            "    context_limit: 40960\n"
            "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.aime_2024.AIME2024Dataset\n"
            "tasks:\n"
            "  t:\n"
            f"    class: {self._AIME_TASK}\n"
            "    dataset: d\n"
            "    model: m\n"
            f"    infer_args: {{max_tokens: {max_tokens}}}\n",
            encoding="utf-8",
        )

        result = run_dry_run(config)

        check = next(c for c in result["checks"] if c["name"] == "capability_reconcile")
        assert check["ok"] is True
        assert check.get("warnings") == warnings
        assert result["n_errors"] == 0

    def test_dependencies_check_fails_on_an_unmet_declaration(self, tmp_path):
        from sieval.cli.validation import run_dry_run
        from sieval.tasks.aime_2024_0shot_gen import AIME2024ZeroShotGenTask

        declared = {"packaging": "packaging", "sieval_no_such_mod": "nope>=1"}
        with patch.object(AIME2024ZeroShotGenTask, "python_requires", declared):
            result = run_dry_run(self._capability_config(tmp_path))
        checks = {c["name"]: c for c in result["checks"]}
        # Reported on its own; the capability check still passes.
        assert checks["capability_reconcile"]["ok"] is True
        check = checks["dependencies"]
        assert check["ok"] is False
        assert (
            "- t: nope>=1 [import sieval_no_such_mod]: not installed"
            in (check["detail"])
        )
        assert check["plan"] == {
            "unmet": {
                "t": [
                    {
                        "import": "sieval_no_such_mod",
                        "requirement": "nope>=1",
                        "reason": "not installed",
                    }
                ]
            },
            "declared": {
                "t": [
                    {"import": "packaging", "requirement": "packaging"},
                    {"import": "sieval_no_such_mod", "requirement": "nope>=1"},
                ]
            },
        }
        assert result["n_errors"] == 1

    def test_dependencies_check_reads_the_per_config_hook(self, tmp_path):
        from sieval.cli.validation import run_dry_run
        from sieval.tasks.aime_2024_0shot_gen import AIME2024ZeroShotGenTask

        seen = []

        def hook(context):
            seen.append(context)
            return {"sieval_no_such_mod": "nope"}

        with patch.object(
            AIME2024ZeroShotGenTask, "python_requires_for", side_effect=hook
        ):
            result = run_dry_run(self._capability_config(tmp_path))
        check = next(c for c in result["checks"] if c["name"] == "dependencies")
        assert check["ok"] is False
        assert len(seen) == 1

    def test_prepare_prelaunch_refuses_an_unmet_declaration(self, tmp_path):
        from sieval.cli.validation import prepare_prelaunch_reconciliation
        from sieval.core.tasks.python_requires import MissingPythonRequirementsError
        from sieval.tasks.aime_2024_0shot_gen import AIME2024ZeroShotGenTask

        with (
            patch.object(
                AIME2024ZeroShotGenTask,
                "python_requires",
                {"sieval_no_such_mod": "nope"},
            ),
            pytest.raises(MissingPythonRequirementsError) as excinfo,
        ):
            prepare_prelaunch_reconciliation(
                self._capability_config(tmp_path), check_python_requires=True
            )
        assert excinfo.value.task == "t"

    def test_prepare_prelaunch_ignores_python_requires_unless_asked(self, tmp_path):
        """`infer start` only serves a model, so a grader package is not its concern."""
        from sieval.cli.validation import prepare_prelaunch_reconciliation
        from sieval.tasks.aime_2024_0shot_gen import AIME2024ZeroShotGenTask

        with patch.object(
            AIME2024ZeroShotGenTask, "python_requires", {"sieval_no_such_mod": "nope"}
        ):
            result = prepare_prelaunch_reconciliation(self._capability_config(tmp_path))
        assert result.binding_plans

    def test_dependencies_check_is_absent_when_reconcile_fails(self, tmp_path):
        """Not evaluated, so absent: one root cause counts as one error."""
        from sieval.cli.validation import run_dry_run

        with patch(
            "sieval.cli.session.EvalSession.prepare_prelaunch",
            side_effect=ValueError("binding is invalid"),
        ):
            result = run_dry_run(self._capability_config(tmp_path))
        checks = {c["name"]: c for c in result["checks"]}
        assert checks["capability_reconcile"]["detail"] == "binding is invalid"
        assert "dependencies" not in checks
        assert result["n_errors"] == 1

    def test_returns_dict_on_valid_config(self, tmp_path):
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "test.yaml"
        config.write_text("models: {}\ndatasets: {}\ntasks: {}")
        result = run_dry_run(config)
        assert isinstance(result, dict)
        assert "checks" in result
        assert "n_errors" in result
        assert "n_warnings" in result
        for check in result["checks"]:
            assert "name" in check
            assert "ok" in check

    def test_explicit_sglang_native_reaches_prelaunch(self, tmp_path):
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "sglang-native.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: org/model\n"
            "    type: gen\n"
            "    engine: sglang\n"
            "    dialect: sglang_native\n"
            "    api_base: http://127.0.0.1:30000\n"
            "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.human_eval.HumanEvalDataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: sieval.tasks.human_eval_0shot_base_gen."
            "HumanEvalZeroShotBaseGenTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )

        result = run_dry_run(config)
        checks = {check["name"]: check for check in result["checks"]}

        assert result["n_errors"] == 0
        assert checks["schema"]["ok"] is True
        assert checks["imports"]["ok"] is True
        assert checks["capability_reconcile"]["ok"] is True

    @pytest.mark.parametrize(
        ("extra_yaml", "ok"),
        [
            ("    extra:\n      sequence_wrappers: {dna: '<dna>'}\n", False),
            (
                "    args:\n      extra:\n        sequence_wrappers: {dna: '<dna>'}\n",
                False,
            ),
            ("    extra: {}\n    args:\n      extra: {}\n", False),
            ("    extra:\n      sequence_wrappers: {dna: '<dna>{seq}</dna>'}\n", True),
        ],
        ids=["top-level-malformed", "args-malformed", "both", "top-level-valid"],
    )
    def test_schema_check_sees_top_level_extra(self, tmp_path, extra_yaml, ok):
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "eval.yaml"
        config.write_text(
            "models:\n  m:\n    name: org/m\n    api_base: http://x/v1\n"
            + extra_yaml
            + "datasets:\n  d:\n    class: HumanEvalDataset\n"
            "tasks:\n  t:\n    class: sieval.tasks.human_eval_0shot_base_gen."
            "HumanEvalZeroShotBaseGenTask\n    dataset: d\n    model: m\n",
            encoding="utf-8",
        )
        checks = {c["name"]: c for c in run_dry_run(config)["checks"]}
        assert checks["schema"]["ok"] is ok, checks["schema"]

    def test_returns_dict_on_missing_file(self, tmp_path):
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "nonexistent.yaml"
        result = run_dry_run(config)
        assert result["n_errors"] >= 1
        file_check = result["checks"][0]
        assert file_check["name"] == "file_exists"
        assert file_check["ok"] is False

    def test_returns_dict_on_bad_yaml(self, tmp_path):
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "bad.yaml"
        config.write_text("models: {\\n  invalid yaml")
        result = run_dry_run(config)
        yaml_check = next(c for c in result["checks"] if c["name"] == "yaml_syntax")
        assert yaml_check["ok"] is False

    @pytest.mark.parametrize(
        "model_yaml",
        [
            "    dialect: chat\n",
            "    dialect: null\n",
            "    dialect: openai_chat\n    capabilities: null\n",
            (
                "    dialect: openai_chat\n"
                "    capabilities:\n"
                "      not_a_capability: true\n"
            ),
        ],
    )
    def test_capability_schema_diagnostics_match_direct_validation(
        self, tmp_path, model_yaml
    ):
        """Ordinary validation and dry-run share one capability schema path."""
        from sieval.cli.validation import run_dry_run

        content = (
            f"models:\n  m:\n    name: model\n{model_yaml}datasets: {{}}\ntasks: {{}}\n"
        )
        config = tmp_path / "capability-schema.yaml"
        config.write_text(content, encoding="utf-8")
        direct = validate_eval_config(yaml.safe_load(content))

        dry_run = run_dry_run(config)
        schema_check = next(
            check for check in dry_run["checks"] if check["name"] == "schema"
        )

        assert not direct.ok
        assert schema_check["ok"] is False
        assert schema_check["detail"] == "; ".join(direct.errors)

    def test_active_responses_dialect_reconciles_to_its_runtime_plan(self, tmp_path):
        """Dry-run carries Responses through task reconciliation, not just schema."""
        from sieval.cli.validation import run_dry_run

        config = self._capability_config(tmp_path, dialect="openai_responses")
        content = config.read_text(encoding="utf-8")

        direct = validate_eval_config(yaml.safe_load(content))
        dry_run = run_dry_run(config)
        schema_check = next(
            check for check in dry_run["checks"] if check["name"] == "schema"
        )
        reconcile_check = next(
            check
            for check in dry_run["checks"]
            if check["name"] == "capability_reconcile"
        )

        assert direct.ok, direct.errors
        assert schema_check["ok"] is True
        assert reconcile_check["ok"] is True
        binding_plans = reconcile_check["plan"]["binding_plans"]
        assert len(binding_plans) == 1
        assert next(iter(binding_plans.values()))["dialect_id"] == "openai_responses"

    @pytest.mark.parametrize(
        ("dataset", "task", "expected"),
        [
            (
                "sieval.datasets.hellaswag.HellaSwagDataset",
                "sieval.tasks.hellaswag_kshot_ppl.HellaSwagFewShotPPLTask",
                "sglang_native",
            ),
            (
                "sieval.datasets.gsm8k.GSM8KDataset",
                "sieval.tasks.gsm8k_kshot_base_gen.GSM8KFewShotBaseGenTask",
                "openai_completions",
            ),
        ],
        ids=["input-scoring", "generation"],
    )
    def test_external_sglang_endpoint_records_its_default_dialect(
        self, tmp_path, dataset, task, expected
    ):
        """An endpoint's engine assertion selects the dialect, and the dry-run
        records the one each model resolved to (#306)."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "sglang-endpoint.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: org/model\n"
            "    type: gen\n"
            "    engine: sglang\n"
            "    api_base: https://sglang.example/v1\n"
            "datasets:\n"
            "  d:\n"
            f"    class: {dataset}\n"
            "tasks:\n"
            "  t:\n"
            f"    class: {task}\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )

        dry_run = run_dry_run(config)
        checks = {check["name"]: check for check in dry_run["checks"]}

        assert checks["capability_reconcile"]["ok"] is True, checks[
            "capability_reconcile"
        ]
        binding_plans = checks["capability_reconcile"]["plan"]["binding_plans"]
        assert binding_plans["model:m"]["dialect_id"] == expected

    def test_active_anthropic_dialect_reconciles_to_its_runtime_plan(self, tmp_path):
        """Dry-run carries native Messages through schema and reconciliation."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "anthropic-messages.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: claude-sonnet-4-6\n"
            "    type: chat\n"
            "    dialect: anthropic_messages\n"
            "    api_base: https://api.anthropic.com/v1\n"
            "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.aime_2024.AIME2024Dataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: sieval.tasks.aime_2024_0shot_gen.AIME2024ZeroShotGenTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )
        direct = validate_eval_config(
            yaml.safe_load(config.read_text(encoding="utf-8"))
        )
        dry_run = run_dry_run(config)
        checks = {check["name"]: check for check in dry_run["checks"]}

        assert direct.ok, direct.errors
        assert checks["schema"]["ok"] is True
        assert checks["capability_reconcile"]["ok"] is True
        binding_plans = checks["capability_reconcile"]["plan"]["binding_plans"]
        assert len(binding_plans) == 1
        assert next(iter(binding_plans.values()))["dialect_id"] == (
            "anthropic_messages"
        )

    @pytest.mark.parametrize("version_path", ["", "/v1", "/v1beta"])
    def test_active_google_dialect_reconciles_to_its_runtime_plan(
        self, tmp_path, version_path
    ):
        """Static validation and dry-run carry Google through reconciliation."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "google-genai.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: gemini-2.5-flash\n"
            "    type: chat\n"
            "    dialect: google_genai\n"
            f"    api_base: https://generativelanguage.googleapis.com{version_path}\n"
            "    api_key: test-key\n"
            "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.aime_2024.AIME2024Dataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: sieval.tasks.aime_2024_0shot_gen.AIME2024ZeroShotGenTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )

        direct = validate_eval_config(
            yaml.safe_load(config.read_text(encoding="utf-8"))
        )
        dry_run = run_dry_run(config)
        checks = {check["name"]: check for check in dry_run["checks"]}

        assert direct.ok, direct.errors
        assert dry_run["n_errors"] == 0
        assert checks["schema"]["ok"] is True
        assert checks["imports"]["ok"] is True
        assert checks["capability_reconcile"]["ok"] is True
        binding_plans = checks["capability_reconcile"]["plan"]["binding_plans"]
        assert len(binding_plans) == 1
        assert next(iter(binding_plans.values()))["dialect_id"] == "google_genai"

    @pytest.mark.parametrize(
        ("capability_yaml", "args_yaml"),
        [
            ("    capabilities:\n      reasoning:\n        summary: auto\n", ""),
            ("    capabilities:\n      reasoning:\n        budget_tokens: 512\n", ""),
            ("", "    args:\n      reasoning_effort: low\n"),
        ],
    )
    def test_google_yaml_binding_admits_reasoning(
        self, tmp_path, capability_yaml, args_yaml
    ):
        """Google 400s what a model cannot do, so YAML reasoning reconciles."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "google-genai-capability.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: gemini-2.5-flash\n"
            "    type: chat\n"
            "    dialect: google_genai\n"
            "    api_base: https://generativelanguage.googleapis.com\n"
            + capability_yaml
            + args_yaml
            + "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.aime_2024.AIME2024Dataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: sieval.tasks.aime_2024_0shot_gen.AIME2024ZeroShotGenTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )

        dry_run = run_dry_run(config)
        checks = {check["name"]: check for check in dry_run["checks"]}

        assert checks["capability_reconcile"]["ok"] is True, checks[
            "capability_reconcile"
        ]["detail"]
        assert dry_run["n_errors"] == 0
        [plan] = checks["capability_reconcile"]["plan"]["binding_plans"].values()
        assert "reasoning" in plan["required_capabilities"]
        assert "reasoning" in plan["pending_capabilities"]

    @pytest.mark.parametrize(
        ("dialect", "declaration_yaml"),
        [
            # An OpenAI-compatible server may ignore reasoning_effort.
            ("openai_chat", "    args:\n      reasoning_effort: low\n"),
            # Google returned 200 for these on every model probed, so a model
            # lacking them has no measured refusal.
            (
                "google_genai",
                "    capabilities:\n      hosted_tools:\n"
                "        kinds: [google_search]\n",
            ),
            (
                "google_genai",
                "    capabilities:\n      structured_output:\n"
                "        formats: [json_schema]\n",
            ),
        ],
    )
    def test_yaml_binding_without_a_measured_refusal_requires_profile_evidence(
        self, tmp_path, dialect, declaration_yaml
    ):
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "unmeasured-capability.yaml"
        config.write_text(
            "models:\n"
            "  m:\n"
            "    name: some-model\n"
            "    type: chat\n"
            f"    dialect: {dialect}\n"
            "    api_base: http://127.0.0.1:9/v1\n" + declaration_yaml + "datasets:\n"
            "  d:\n"
            "    class: sieval.datasets.aime_2024.AIME2024Dataset\n"
            "tasks:\n"
            "  t:\n"
            "    class: sieval.tasks.aime_2024_0shot_gen.AIME2024ZeroShotGenTask\n"
            "    dataset: d\n"
            "    model: m\n",
            encoding="utf-8",
        )

        dry_run = run_dry_run(config)
        checks = {check["name"]: check for check in dry_run["checks"]}

        assert checks["capability_reconcile"]["ok"] is False
        assert "model_outcome_missing" in checks["capability_reconcile"]["detail"]

    def test_schema_validation_failure(self, tmp_path):
        """Config with bad schema returns schema check failure."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "bad_schema.yaml"
        # Missing required 'models' key ->  schema error
        # models as a list instead of dict triggers schema error
        config.write_text("models: [1, 2, 3]\ntasks: {}")
        result = run_dry_run(config)
        assert result["n_errors"] >= 1
        schema_check = next(
            (c for c in result["checks"] if c["name"] == "schema"), None
        )
        assert schema_check is not None
        assert schema_check["ok"] is False
        assert "detail" in schema_check

    def test_import_validation_failure(self, tmp_path):
        """Config with valid schema but bad task import."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "import_fail.yaml"
        config.write_text(
            "models:\n  m1:\n"
            "    name: test\n"
            "    api_base: http://localhost:8000/v1\n"
            "datasets:\n  d1:\n"
            "    class: sieval.datasets.nonexistent.Fake\n"
            "tasks:\n  t1:\n"
            "    class: sieval.tasks.nonexistent.Fake\n"
            "    dataset: d1\n    model: m1\n"
        )
        result = run_dry_run(config)
        imports_check = next(
            (c for c in result["checks"] if c["name"] == "imports"),
            None,
        )
        assert imports_check is not None
        assert imports_check["ok"] is False
        assert "detail" in imports_check

    def test_schema_warnings_attached_to_check(self, tmp_path):
        """Schema warnings (e.g. unrecognized keys) appear on the schema check."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "extra_key.yaml"
        config.write_text("models: {}\ndatasets: {}\ntasks: {}\nfoobar: 123\n")
        result = run_dry_run(config)
        schema_check = next(c for c in result["checks"] if c["name"] == "schema")
        assert schema_check["ok"] is True
        assert any("foobar" in w for w in schema_check.get("warnings", []))
        assert result["n_warnings"] >= 1

    def test_duplicate_key_is_an_error(self, tmp_path):
        """A repeated key fails the yaml_syntax check and stops the dry-run."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "dup.yaml"
        config.write_text(
            "models:\n  m1:\n    api_base: http://localhost:8000/v1\n"
            "models:\n  m2:\n    api_base: http://localhost:8001/v1\n"
            "datasets: {}\ntasks: {}\n"
        )
        result = run_dry_run(config)
        assert result["checks"][-1] == {
            "name": "yaml_syntax",
            "ok": False,
            "detail": f"{config}: duplicate key 'models' at line 4 (first at line 1)",
            "warnings": [],
        }
        assert result["n_errors"] == 1
        assert result["n_warnings"] == 0

    def test_schema_ok_no_detail_when_sections_not_dicts(self, tmp_path):
        """Schema check omits detail when models/datasets/tasks aren't all dicts."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "no_detail.yaml"
        # models is a string, not a dict -> detail is not set
        config.write_text("models: not_a_dict\ndatasets: {}\ntasks: {}\n")
        result = run_dry_run(config)
        schema_check = next(
            (c for c in result["checks"] if c["name"] == "schema"), None
        )
        assert schema_check is not None
        # schema fails because models isn't a dict
        assert "detail" not in schema_check or schema_check.get("ok") is False

    def test_import_warnings_attached(self, tmp_path):
        """Import warnings (e.g. third-party class) appear on the imports check."""
        from sieval.cli.validation import run_dry_run

        config = tmp_path / "import_warn.yaml"
        config.write_text(
            "models:\n  m1:\n"
            "    name: test\n"
            "    api_base: http://localhost:8000/v1\n"
            "datasets:\n  d1:\n"
            "    class: thirdparty.datasets.SomeDataset\n"
            "tasks:\n  t1:\n"
            "    class: thirdparty.tasks.SomeTask\n"
            "    dataset: d1\n    model: m1\n"
        )
        result = run_dry_run(config)
        imports_check = next(
            (c for c in result["checks"] if c["name"] == "imports"), None
        )
        assert imports_check is not None
        # Third-party imports produce warnings (not errors)
        warnings = imports_check.get("warnings", [])
        assert len(warnings) > 0

    def test_capability_reconcile_good_config_is_pure_and_passes(self, tmp_path):
        from sieval.cli.session import EvalSession
        from sieval.cli.validation import run_dry_run
        from sieval.core.models import Engine

        config = self._capability_config(tmp_path)
        with (
            patch("sieval.core.models.connection_factory.AsyncOpenAI") as client,
            patch.object(
                EvalSession,
                "_setup_postlaunch_reconciliation",
                side_effect=AssertionError("postlaunch must not run"),
            ) as postlaunch,
            patch.object(
                EvalSession,
                "_setup_models",
                side_effect=AssertionError("model setup must not run"),
            ) as model_setup,
            patch.object(
                EvalSession,
                "_persist_effective_config",
                new_callable=AsyncMock,
            ) as persist,
            patch.object(
                EvalSession,
                "_persist_infer_plans",
                new_callable=AsyncMock,
            ) as persist_plans,
            patch.object(
                Engine,
                "verify_deployment",
                new_callable=AsyncMock,
            ) as probe,
            patch.object(
                Path,
                "write_text",
                side_effect=AssertionError("dry-run must not write files"),
            ) as write_text,
        ):
            result = run_dry_run(config)

        check = next(
            item for item in result["checks"] if item["name"] == "capability_reconcile"
        )
        assert check["ok"] is True
        assert check["detail"] == "1 bindings, 1 deployment roots"
        assert set(check["plan"]) == {
            "binding_plans",
            "deployment_plans",
            "runtime_plans",
            "diagnostics",
        }
        assert not check["plan"]["runtime_plans"]
        assert result["n_errors"] == 0
        client.assert_not_called()
        postlaunch.assert_not_called()
        model_setup.assert_not_called()
        persist.assert_not_awaited()
        persist_plans.assert_not_awaited()
        probe.assert_not_awaited()
        write_text.assert_not_called()

    def test_dry_run_serializes_the_exact_normal_prelaunch_plan(self, tmp_path):
        from sieval.cli.session import EvalSession
        from sieval.cli.validation import run_dry_run

        config = self._capability_config(tmp_path)
        normal_plan = EvalSession(config).prepare_prelaunch().to_json_value()

        dry_run = run_dry_run(config)
        check = next(
            item for item in dry_run["checks"] if item["name"] == "capability_reconcile"
        )

        assert check["ok"] is True
        assert check["plan"] == normal_plan

    def test_bad_task_dialect_pair_matches_normal_prepare_error(self, tmp_path):
        from sieval.cli.session import EvalSession
        from sieval.cli.validation import run_dry_run

        config = self._capability_config(tmp_path, dialect="openai_completions")
        with pytest.raises(ValueError) as normal:
            EvalSession(config).prepare_prelaunch()

        result = run_dry_run(config)
        check = next(
            item for item in result["checks"] if item["name"] == "capability_reconcile"
        )
        assert check["ok"] is False
        assert check["detail"] == str(normal.value)
        assert "legacy type 'chat'" in check["detail"]
        assert "must agree" in check["detail"]
        assert result["n_errors"] == 1
