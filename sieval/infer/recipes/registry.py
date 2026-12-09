"""
Recipe registry: load, match, and resolve infer recipes.

Supports two-level matching:
  1. Family match: model architecture → recipe YAML file (e.g. qwen3 → qwen.yaml)
  2. Size match: parameter count → size bucket within that file (e.g. ~4B → qwen3-4b),
     among the recipes of the checkpoint's kind only: a recipe declaring
     ``moe: true`` serves MoE checkpoints, any other recipe dense ones. A MoE
     recipe may also bound the active count (``active_range``), which a
     variant with more experts keeps while its total grows.

A matched recipe carries two independent param layers, resolved separately and
merged by the caller (capabilities last):

* ``hardware[gpu][precision][framework]`` — perf/memory/parallelism/context,
  looked up by fuzzy GPU matching.
* ``capabilities[model_type][framework]`` — behavior (parsers, tool choice),
  looked up by model type, so one entry serves a family/size's instruct **and**
  base checkpoint without the base one inheriting instruct-only params.

AI-Generated Code - Claude Opus 4.6 (Anthropic)
"""

import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Literal

import yaml
from loguru import logger
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from sieval.infer.config import ParamValue

_RECIPE_DIR = Path(__file__).parent


@cache
def _parse_recipe_file(path: str, _stamp: tuple[int, int]) -> dict:
    """Parse one recipe YAML, keyed on the file's path and its on-disk stamp.

    Every lookup helper below re-reads *all* recipe files, and `yaml.safe_load`
    is ~99% of a lookup's cost, so resolving a batch of models re-parses the
    same unchanging ~20 files hundreds of times.

    `_stamp` is `(st_mtime_ns, st_size)`, underscored because the body never
    reads it — it is there to be keyed on, so an edited file, or a
    `_RECIPE_DIR` pointed somewhere else, gets a fresh parse instead of a
    stale entry.

    The returned mapping must not be mutated; it is shared across callers.
    """
    with open(path) as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _read_recipe_file(path: Path) -> dict:
    """Return *path* parsed as a top-level mapping, or `{}` if it is not one."""
    stat = path.stat()
    return _parse_recipe_file(str(path), (stat.st_mtime_ns, stat.st_size))


def _coerce_param(value: object) -> ParamValue:
    """Coerce a YAML scalar to a typed ParamValue.

    yaml.safe_load returns Python-native types for scalars (str, int,
    float, bool), but the static type is ``object``.  This validates
    at runtime and satisfies the type checker without ``# type: ignore``.
    """
    if isinstance(value, (str, int, float, bool)):
        return value
    # Fallback: stringify anything unexpected (e.g. None from YAML null)
    return str(value)


CAPABILITY_MODEL_TYPES: tuple[str, ...] = ("instruct", "base")
"""Model-type keys a recipe's ``capabilities`` layer may declare."""


def capability_model_type(model_type: str | None) -> str:
    """Map an eval config's model ``type`` onto a recipe capability key.

    ``"chat"`` → ``"instruct"``, ``"gen"`` → ``"base"``. ``None`` → ``"instruct"``,
    matching the eval config's own default for an undeclared ``type``.

    Anything else raises. The config vocabulary (``chat``/``gen``) and the recipe
    vocabulary (``instruct``/``base``) differ, so writing the recipe's word into
    a model config is an easy mistake — and ``type: base`` silently defaulting
    would select the *opposite* capability layer. The eval session rejects an
    unknown ``type`` too, but only once it builds the model, which is after the
    engine has been launched; failing here keeps the typo cheap.

    Raises:
        ValueError: If ``model_type`` is neither ``"chat"``, ``"gen"`` nor ``None``.
    """
    if model_type is None or model_type == "chat":
        return "instruct"
    if model_type == "gen":
        return "base"
    raise ValueError(
        f"Unknown model type {model_type!r}; expected 'chat' or 'gen'. "
        f"('instruct' / 'base' are recipe capability keys, not config types.)"
    )


@dataclass
class Recipe:
    """Typed representation of a model infer recipe.

    A recipe entry serves both the instruct and the base checkpoint of a
    family/size, so serving params are split by who owns them:

    Fields:
        name: Recipe name (e.g. "qwen3-8b")
        size_range: [min_b, max_b) parameter count range in billions
        moe: Whether the recipe serves mixture-of-experts checkpoints.
            ``size_range`` counts every expert, so MoE and dense buckets of
            one family may overlap; matching only considers the checkpoint's
            own kind.
        active_range: [min_b, max_b) of a MoE's parameters used per token,
            or None. A checkpoint matches only when both ranges hold it.
        measured_weight_gb: The checkpoint weight size, in GB, the memory
            settings were measured on, or None. A heavier checkpoint gets a
            warning: those settings are a starting point, not a guarantee.
        hardware: Per-hardware, per-precision, per-framework perf/memory
            params, e.g. {"H100-80G": {"bf16": {"vllm": {"dtype": ...}}}}
        capabilities: Per-model-type, per-framework behavior params (parsers,
            tool choice), e.g. {"instruct": {"vllm": {"tool_call_parser": ...}}}
        known_issues: Human-readable issue descriptions
        tested_versions: Per-framework version specifiers
    """

    name: str = ""
    size_range: tuple[float, float] = (0.0, float("inf"))
    moe: bool = False
    active_range: tuple[float, float] | None = None
    measured_weight_gb: float | None = None
    hardware: dict[str, dict[str, dict[str, dict[str, ParamValue]]]] = field(
        default_factory=dict,
    )
    capabilities: dict[str, dict[str, dict[str, ParamValue]]] = field(
        default_factory=dict,
    )
    known_issues: list[str] = field(default_factory=list)
    tested_versions: dict[str, list[str]] = field(default_factory=dict)


def _coerce_params(raw: object) -> dict[str, ParamValue]:
    """Coerce a raw YAML mapping into a flat framework param dict."""
    if not isinstance(raw, dict):
        return {}
    return {str(k): _coerce_param(v) for k, v in raw.items()}


def _coerce_framework_map(raw: object) -> dict[str, dict[str, ParamValue]]:
    """Coerce a raw YAML mapping of ``framework -> params``."""
    if not isinstance(raw, dict):
        return {}
    return {str(fw): _coerce_params(params) for fw, params in raw.items()}


def _parse_recipe(name: str, raw: dict[str, object]) -> Recipe:
    """Parse a raw YAML dict into a typed Recipe.

    Old fields (``frameworks``, ``hardware_overrides``, ``precision_overrides``)
    are silently ignored if present. The pre-split ``profiles`` key is rejected
    outright — recipe files ship in-repo, so there is no legacy on-disk state to
    support, and silently reading it would hand base checkpoints the parser
    params the split exists to withhold.
    """
    if "profiles" in raw:
        raise ValueError(
            f"Recipe {name!r} uses the removed 'profiles' key. Split it into "
            "'hardware' (hw -> precision -> framework: dtype, memory, "
            "parallelism, context) and 'capabilities' (instruct|base -> "
            "framework: parsers, tool choice)."
        )
    # size_range (optional)
    raw_range = raw.get("size_range")
    if isinstance(raw_range, list) and len(raw_range) == 2:
        lo, hi = raw_range
        size_range = (
            float(lo) if isinstance(lo, (int, float, str)) else 0.0,
            float(hi) if isinstance(hi, (int, float, str)) else float("inf"),
        )
    else:
        size_range = (0.0, float("inf"))

    # moe (optional) — a YAML bool; anything else is a typo, not "dense"
    raw_moe = raw.get("moe", False)
    if not isinstance(raw_moe, bool):
        raise ValueError(
            f"Recipe {name!r} declares moe: {raw_moe!r}; expected true or false."
        )

    # active_range (optional, MoE only) — [lo, hi) of active billions
    raw_active = raw.get("active_range")
    active_range: tuple[float, float] | None = None
    if raw_active is not None:
        if not raw_moe:
            raise ValueError(f"Recipe {name!r} declares active_range but not moe.")
        if not (
            isinstance(raw_active, list)
            and len(raw_active) == 2
            and all(isinstance(v, (int, float)) for v in raw_active)
        ):
            raise ValueError(
                f"Recipe {name!r} declares active_range: {raw_active!r}; "
                "expected [low, high]."
            )
        active_range = (float(raw_active[0]), float(raw_active[1]))

    raw_measured = raw.get("measured_weight_gb")
    if raw_measured is not None and (
        isinstance(raw_measured, bool) or not isinstance(raw_measured, (int, float))
    ):
        raise ValueError(
            f"Recipe {name!r} declares measured_weight_gb: {raw_measured!r}; "
            "expected a number."
        )
    measured_weight_gb = float(raw_measured) if raw_measured is not None else None

    # hardware (optional) — hw_key → prec_key → framework → params
    raw_hardware = raw.get("hardware", {})
    hardware: dict[str, dict[str, dict[str, dict[str, ParamValue]]]] = {}
    if isinstance(raw_hardware, dict):
        for hw_key, prec_map in raw_hardware.items():
            if not isinstance(prec_map, dict):
                continue
            hardware[str(hw_key)] = {
                str(prec_key): _coerce_framework_map(fw_map)
                for prec_key, fw_map in prec_map.items()
            }

    # capabilities (optional) — model_type → framework → params
    raw_caps = raw.get("capabilities", {})
    capabilities: dict[str, dict[str, dict[str, ParamValue]]] = {}
    if isinstance(raw_caps, dict):
        for model_type, fw_map in raw_caps.items():
            if str(model_type) not in CAPABILITY_MODEL_TYPES:
                raise ValueError(
                    f"Recipe {name!r} declares unknown capability model type "
                    f"{model_type!r}; expected one of "
                    f"{', '.join(CAPABILITY_MODEL_TYPES)}."
                )
            capabilities[str(model_type)] = _coerce_framework_map(fw_map)

    # known_issues (optional)
    raw_issues = raw.get("known_issues", [])
    known_issues: list[str] = []
    if isinstance(raw_issues, list):
        known_issues = [str(issue) for issue in raw_issues]

    # tested_versions (optional) — top-level, NOT inside frameworks
    raw_tv = raw.get("tested_versions", {})
    tested_versions: dict[str, list[str]] = {}
    if isinstance(raw_tv, dict):
        for fw_name, specs in raw_tv.items():
            if isinstance(specs, list):
                tested_versions[str(fw_name)] = [str(s) for s in specs]
            elif isinstance(specs, str):
                tested_versions[str(fw_name)] = [specs]

    return Recipe(
        name=name,
        size_range=size_range,
        moe=raw_moe,
        active_range=active_range,
        measured_weight_gb=measured_weight_gb,
        hardware=hardware,
        capabilities=capabilities,
        known_issues=known_issues,
        tested_versions=tested_versions,
    )


def _emit_known_issues(recipe: Recipe) -> None:
    """Log recipe.known_issues as warnings. Call only from lookup paths."""
    for issue in recipe.known_issues:
        logger.warning("Recipe {!r} known issue: {}", recipe.name, issue)


def check_tested_versions(
    framework: str,
    installed_version: str,
    specifiers: list[str],
) -> bool:
    """Check if the installed framework version satisfies the tested specifiers.

    Each item in *specifiers* is an independent version constraint (OR
    semantics across items).  A single item may itself contain comma-
    separated sub-specifiers which are ANDed together per PEP 440 (e.g.
    ``">=0.4.0,<1.0"``).

    This allows recipes to declare both an official release range **and**
    a specific dev build, e.g.::

        tested_versions:
          sglang: [">=0.4.6.post1", "==0.0.0.dev1"]

    Logs a warning if the version matches none of the specifiers.

    Args:
        framework: Framework name (e.g. "vllm", "sglang")
        installed_version: Installed version string (e.g. "0.8.3")
        specifiers: List of PEP 440 version specifiers — OR across items

    Returns:
        True if the version satisfies **any** specifier, False otherwise.
    """
    try:
        ver = Version(installed_version)
    except InvalidVersion:
        logger.warning(
            "Cannot parse {} version {!r} — skipping version check",
            framework,
            installed_version,
        )
        return False

    for raw_spec in specifiers:
        try:
            spec = SpecifierSet(raw_spec)
        except InvalidSpecifier:
            logger.warning(
                "Invalid version specifier {!r} for {} — skipping",
                raw_spec,
                framework,
            )
            continue
        if ver in spec:
            return True

    logger.warning(
        "{} version {} does not satisfy any tested specifier {} — "
        "results may differ from validated configurations",
        framework,
        installed_version,
        specifiers,
    )
    return False


def load_family_recipes(family: str) -> list[Recipe]:
    """Load all recipes for a given family from YAML files.

    Scans all .yaml files for a `_family` metadata field matching the
    requested family. Returns all recipe entries (excluding `_family`).
    """
    recipes: list[Recipe] = []
    for yaml_file in sorted(_RECIPE_DIR.glob("*.yaml")):
        data = _read_recipe_file(yaml_file)
        file_family = data.get("_family", "")
        if file_family != family:
            continue
        for key, raw in data.items():
            if key.startswith("_") or not isinstance(raw, dict):
                continue
            recipes.append(_parse_recipe(key, raw))
    return recipes


def _range_text(lo: float, hi: float) -> str:
    return f"[{lo:g}, {hi:g})"


def _describe_ranges(recipe: Recipe) -> str:
    parts = []
    if recipe.size_range != (0.0, float("inf")):
        parts.append(_range_text(*recipe.size_range))
    if recipe.active_range is not None:
        parts.append(f"active {_range_text(*recipe.active_range)}")
    return f"{recipe.name} {' '.join(parts) or '(any size)'}"


def match_recipe(
    family: str,
    param_billions: float,
    *,
    is_moe: bool,
    active_billions: float | None = None,
) -> Recipe | None:
    """Two-level recipe matching: family → size bucket of the same kind.

    Args:
        family: Model family name (e.g. "qwen3")
        param_billions: Approximate parameter count in billions, every
            expert counted for a MoE checkpoint
        is_moe: Whether the checkpoint is mixture-of-experts. Only recipes
            whose ``moe`` equals it are candidates: a MoE's total can fall in
            a dense bucket (a 37B Qwen3-MoE in ``qwen3-32b``), and a dense
            estimate in a MoE one, and neither recipe fits the other kind.
        active_billions: A MoE's parameters used per token. A recipe
            declaring ``active_range`` matches only when it holds them, so
            the lab's 160-expert Qwen3-MoE (37B total, 3B active) matches
            ``qwen3-30b-a3b`` while a 22B-active one does not.

    Returns:
        Matching Recipe, or None if no match found.
        Returns None (instead of guessing) when the checkpoint falls
        outside every range of its kind — fail early, fail loudly.
    """
    family_recipes = load_family_recipes(family)
    if not family_recipes:
        logger.warning("No recipes found for family {!r}", family)
        return None
    kind = "MoE" if is_moe else "dense"
    candidates = [r for r in family_recipes if r.moe == is_moe]
    if not candidates:
        logger.warning(
            "No {} recipes in family {!r}. Available: {}",
            kind,
            family,
            ", ".join(r.name for r in family_recipes),
        )
        return None

    for recipe in candidates:
        lo, hi = recipe.size_range
        if not lo <= param_billions < hi:
            continue
        if recipe.active_range is not None:
            if active_billions is None:
                continue
            alo, ahi = recipe.active_range
            if not alo <= active_billions < ahi:
                continue
        logger.info(
            "Matched recipe {} for {:.1f}B {} params{}",
            _describe_ranges(recipe),
            param_billions,
            kind,
            f", {active_billions:.1f}B active" if active_billions else "",
        )
        _emit_known_issues(recipe)
        return recipe

    # No exact match — report available ranges and return None (fail early)
    logger.warning(
        "No size match for {:.1f}B {} params{} in family {!r}. Available {}: {}",
        param_billions,
        kind,
        f" ({active_billions:.1f}B active)" if active_billions else "",
        family,
        kind,
        ", ".join(_describe_ranges(r) for r in candidates),
    )
    return None


def heavier_weights_warning(recipe: Recipe, weight_bytes: int | None) -> str | None:
    """A warning when *weight_bytes* exceed what *recipe*'s memory settings
    were measured on; ``None`` when they do not, or either is unknown.

    The settings stay as the recipe states them: how much room CUDA graphs and
    activations need beside heavier weights is measured on the hardware, not
    derived here. The warning tells the user to watch the first launch.
    """
    if recipe.measured_weight_gb is None or weight_bytes is None:
        return None
    weight_gb = weight_bytes / 1e9
    if weight_gb <= recipe.measured_weight_gb * 1.05:
        return None
    return (
        f"Recipe {recipe.name!r} memory settings were measured on "
        f"{recipe.measured_weight_gb:g} GB of weights; this checkpoint holds "
        f"{weight_gb:.1f} GB. They may leave too little room beside them: watch "
        f"the first launch, and lower the memory fraction in 'overrides' if it "
        f"runs out of memory."
    )


# A key's memory token ("80G") states capacity; the rest name the model ("H200").
# nvidia-smi reports capacity for some cards but not others, so the two kinds of
# token cannot be required alike.
_MEMORY_TOKEN_RE = re.compile(r"^\d+(?:g|gb|gib)$")

# A reported capacity must start on a boundary: the "10G" in "NVIDIA A10G" names
# the model, and reading it as a size would deny that card the model-name
# fallback below.
_GPU_STATES_MEMORY_RE = re.compile(r"(?<![a-z0-9])\d+\s*(?:g|gb|gib)\b")


def _model_token_matches(token: str, gpu_lower: str) -> bool:
    """Does *token* name the GPU model, sitting on a token boundary?

    A model-only match has no memory token corroborating it, so a bare
    substring would let one card's key claim another's name: "h20" sits inside
    "h200", "h200" inside "gh200".
    """
    pattern = rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])"
    return re.search(pattern, gpu_lower) is not None


def _classify_hardware_key(
    gpu_lower: str, hw_key: str
) -> Literal["exact", "model"] | None:
    """Classify how well *hw_key* describes the GPU named by *gpu_lower*.

    ``"exact"`` when every token of the key appears in the GPU string,
    ``"model"`` when only the model tokens do, ``None`` when they disagree —
    which includes a key naming no model at all, such as a bare ``"80G"``.
    """
    tokens = re.split(r"[-_\s]+", hw_key.lower())
    if all(token in gpu_lower for token in tokens):
        return "exact"
    model_tokens = [t for t in tokens if not _MEMORY_TOKEN_RE.match(t)]
    if model_tokens and all(_model_token_matches(t, gpu_lower) for t in model_tokens):
        return "model"
    return None


def resolve_hardware_profile(
    recipe: Recipe,
    gpu_model: str | None,
    precision: str | None,
    framework: str,
) -> dict[str, ParamValue] | None:
    """Look up the perf/memory parameter set from the recipe's hardware layer.

    Uses fuzzy GPU matching: splits the hardware key on ``[-_\\s]+`` and checks
    that every resulting token appears in ``gpu_model`` (case-insensitive).
    For example, key ``"H100-80G"`` matches GPU string
    ``"NVIDIA H100-SXM5-80GB"``.

    Some drivers report a bare product name — ``"NVIDIA H200"`` — that no
    ``<model>-<memory>`` key can match that way. A GPU string stating no
    capacity may therefore match on model tokens alone, and only when exactly
    one key does; two candidates are refused rather than guessed. One that
    *does* state a capacity must still agree with the key, so a 40G card never
    inherits an 80G profile.

    Args:
        recipe: Typed Recipe with a ``hardware`` field.
        gpu_model: Detected GPU name (e.g. ``"NVIDIA A100-SXM4-80GB"``).
            ``None`` → return ``None`` immediately.
        precision: Precision key (e.g. ``"bf16"``, ``"fp8"``).
            ``None`` → defaults to ``"bf16"``.
        framework: Framework name (e.g. ``"vllm"``, ``"sglang"``).

    Returns:
        A shallow copy of the matched params dict, or ``None`` when any
        level of the lookup fails (GPU, precision, or framework).
    """
    if gpu_model is None:
        return None

    if precision is None:
        precision = "bf16"

    if not recipe.hardware:
        return None

    gpu_lower = gpu_model.lower()
    matched_key: str | None = None
    model_only: list[str] = []

    for hw_key in recipe.hardware:
        kind = _classify_hardware_key(gpu_lower, hw_key)
        if kind == "exact":
            matched_key = hw_key
            break
        if kind == "model":
            model_only.append(hw_key)

    if matched_key is not None:
        logger.info("GPU {!r} matched hardware key {!r}", gpu_model, matched_key)
    elif _GPU_STATES_MEMORY_RE.search(gpu_lower):
        # The GPU named its capacity and no key agreed with it. Falling back to
        # the model name would hand an 80G profile to a 40G card.
        logger.info(
            "GPU {!r} states a memory size that matches no hardware key in "
            "recipe {!r} (available: {})",
            gpu_model,
            recipe.name,
            ", ".join(recipe.hardware),
        )
        return None
    elif len(model_only) == 1:
        matched_key = model_only[0]
        logger.warning(
            "GPU {!r} reports no memory size; matching hardware key {!r} on its "
            "model name alone. Pass the engine flags explicitly after `--` if "
            "that is the wrong memory tier.",
            gpu_model,
            matched_key,
        )
    elif model_only:
        logger.warning(
            "GPU {!r} reports no memory size and matches several hardware keys "
            "in recipe {!r} ({}); refusing to guess a memory tier.",
            gpu_model,
            recipe.name,
            ", ".join(model_only),
        )
        return None
    else:
        logger.info(
            "GPU {!r} did not match any hardware key in recipe {!r} (available: {})",
            gpu_model,
            recipe.name,
            ", ".join(recipe.hardware),
        )
        return None

    prec_map = recipe.hardware[matched_key]
    if precision not in prec_map:
        logger.warning(
            "Precision {!r} not in hardware {!r} (available: {})",
            precision,
            matched_key,
            ", ".join(prec_map),
        )
        return None
    fw_map = prec_map[precision]
    if framework not in fw_map:
        logger.info(
            "Framework {!r} not in hardware {}[{}] (available: {})",
            framework,
            matched_key,
            precision,
            ", ".join(fw_map),
        )
        return None
    return dict(fw_map[framework])


def resolve_capability_profile(
    recipe: Recipe,
    capability: str,
    framework: str,
) -> dict[str, ParamValue]:
    """Look up behavior params for a capability layer + framework.

    The parameter is named ``capability``, not ``model_type``, because it takes
    the *recipe* vocabulary (``instruct``/``base``) rather than the config's
    (``chat``/``gen``). The two coexist one call apart — see
    :func:`capability_model_type`, which translates — and an unrecognized key
    would otherwise resolve to ``{}``, i.e. silently to base-like serving.

    Args:
        recipe: Typed Recipe with a ``capabilities`` field.
        capability: A recipe capability key — ``"instruct"`` or ``"base"``.
            Use :func:`capability_model_type` to map an eval config's
            ``type`` onto it.
        framework: Framework name (e.g. ``"vllm"``, ``"sglang"``).

    Returns:
        A shallow copy of the matched params, or ``{}`` when the recipe declares
        no entry for this ``capability``/``framework`` — the expected case for a
        base checkpoint, which declares no capability params.

    Raises:
        ValueError: If ``capability`` is not one of
            :data:`CAPABILITY_MODEL_TYPES`. A key outside that set can only be
            a caller bug, and returning ``{}`` for it would withhold the very
            params this layer exists to supply.
    """
    if capability not in CAPABILITY_MODEL_TYPES:
        raise ValueError(
            f"Unknown recipe capability {capability!r}; expected one of "
            f"{', '.join(CAPABILITY_MODEL_TYPES)}. (Config model types are "
            f"'chat' / 'gen' — map them with capability_model_type() first.)"
        )
    return dict(recipe.capabilities.get(capability, {}).get(framework, {}))


def load_recipe(name: str) -> Recipe:
    """Load a recipe by exact name from the registry.

    Searches for recipe files (.yaml) in the recipes directory.
    Recipe names are top-level keys in YAML files. A recipe named
    "qwen3-8b" could be in any .yaml file (e.g., qwen.yaml).

    Raises ``LookupError`` when no recipe carries *name*, and ``ValueError``
    when *name* is not a legal recipe name or the entry it selects is
    malformed. Neither is a ``KeyError``: these messages are sentences meant
    for the user, and ``KeyError.__str__`` is ``repr(args[0])``, so a
    ``KeyError`` would reach the CLI wrapped in a second layer of quotes.
    """
    if name.startswith("_"):
        raise ValueError(
            f"Recipe name {name!r} must not start with '_' (reserved for metadata)"
        )

    for yaml_file in _RECIPE_DIR.glob("*.yaml"):
        data = _read_recipe_file(yaml_file)
        if name in data:
            raw = data[name]
            if not isinstance(raw, dict):
                raise ValueError(f"Recipe {name!r} is not a dict")
            recipe = _parse_recipe(name, raw)
            _emit_known_issues(recipe)
            return recipe

    available = list_recipes()
    raise LookupError(
        f"Recipe {name!r} not found. Available: {', '.join(available) or '(none)'}"
    )


def list_recipes() -> list[str]:
    """List all available recipe names across all YAML files."""
    names: list[str] = []
    for yaml_file in sorted(_RECIPE_DIR.glob("*.yaml")):
        data = _read_recipe_file(yaml_file)
        names.extend(k for k in data if not k.startswith("_"))
    return sorted(set(names))
