"""
Introspect a HuggingFace checkpoint to extract model identity.

Reads config.json from a local model directory to determine architecture
family and approximate parameter count, which are used for recipe matching.

Two strategies for identifying model size:
  1. Path-based: extract size label (e.g. "8B", "72B") from directory name
     or _name_or_path field — fast and reliable for standard HF checkpoints.
  2. Estimation: compute approximate param count from config.json dimensions
     — fallback for renamed/custom checkpoints.

AI-Generated Code - Claude Opus 4.6 (Anthropic)
"""

import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anyio
import orjson
from loguru import logger

# Architecture class → recipe family mapping.
# Keys are regex patterns matched against HF config.json "architectures" entries.
#
# Note: Qwen2.5 shares architecture class Qwen2ForCausalLM with Qwen2.
# Disambiguation is handled in _refine_family_from_name() using _name_or_path.
_ARCHITECTURE_MAP: dict[str, str] = {
    r"Qwen3": "qwen3",
    r"Qwen2": "qwen2",
    r"GptOss": "gpt-oss",
}

# Regex to extract size label from model name/path.
# Matches patterns like "8B", "72b", "0.5B", "1.5B", "4b". The digits must follow
# a separator, so a MoE's active-parameter label ("A3B" in "Qwen3-30B-A3B") is
# never read as its total size.
_SIZE_LABEL_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)[Bb](?:[-_/]|$)")


@dataclass(frozen=True, slots=True)
class QuantizationInfo:
    """Quantization metadata extracted from config.json, preserved for audit."""

    quant_method: str  # "awq", "gptq", "compressed-tensors", "fp8", ...
    bits: int  # effective bits (unified extraction)
    raw_config: dict[str, Any]  # original quantization_config, kept intact


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    """Introspected model identity from config.json."""

    architecture: str  # raw HF architecture class, e.g. "Qwen3ForCausalLM"
    family: str  # normalized family name, e.g. "qwen3"
    param_billions: float  # approximate parameter count in billions
    dtype: str  # recommended dtype from config, e.g. "bfloat16"
    quantization: QuantizationInfo | None = None
    # Mixture-of-experts, per extract_moe_info(). Recipe matching keeps MoE and
    # dense checkpoints apart: param_billions counts every expert, so a MoE's
    # total can land in a dense bucket of the same family (scitix/sieval#307).
    is_moe: bool = False
    # A MoE's parameters used per token: every expert replaced by the ones it
    # routes to. MoE recipes match on it, since a variant with more experts
    # keeps its active count. None for a dense checkpoint, or when the config
    # names no experts-per-token.
    active_param_billions: float | None = None


def _extract_size_from_name(name: str) -> float | None:
    """Extract parameter count (in billions) from a model name or path.

    Matches patterns like "Qwen3-8B", "Qwen3-0.5B", "Qwen2.5-72B".
    Returns None if no size label found.
    """
    match = _SIZE_LABEL_RE.search(name)
    if match:
        return float(match.group(1))
    return None


# A MoE's routed-expert count, by the key each family's config uses.
_EXPERT_KEYS = ("num_local_experts", "num_experts", "n_routed_experts")
_EXPERTS_PER_TOKEN_KEYS = ("num_experts_per_tok", "num_experts_per_token")


def language_config(config: dict[str, Any]) -> dict[str, Any]:
    """The part of *config* that describes the language model.

    A multimodal or wrapper checkpoint (Qwen3.5-MoE, GLM-5, DeepSeek-V4,
    Kimi-K3) keeps its dimensions and experts under ``text_config``; reading
    only the top level would call it dense and size it at zero.
    """
    text = config.get("text_config")
    if isinstance(text, dict) and text.get("hidden_size"):
        return text
    return config


def _first_int(config: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = config.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _estimate_params_billions(config: dict, *, active: bool = False) -> float:
    """Estimate parameter count from HF config.json fields.

    Uses the standard dense-transformer parameter formula (see
    https://blog.eleuther.ai/transformer-math/ §"Parameter Counting").
    This is a rough estimate — good enough for recipe size-bucket
    matching, not for precise memory planning.  For exact counts,
    HuggingFace's ``accelerate estimate-memory`` loads the model on a
    ``meta`` device — but that requires the transformers library and
    the full model definition, which we intentionally avoid here.

    Used as fallback when the size label cannot be extracted from the
    model name, and always for a MoE's active count.

    MoE width: prefer ``moe_intermediate_size`` when present (Qwen3-MoE
    style); fall back to ``intermediate_size`` (gpt-oss style). Shared
    experts and leading dense layers (``first_k_dense_replace``) count too.
    With *active*, a sparse layer counts only the experts a token routes to;
    0.0 when the config names no experts-per-token.

    Note: counts output embeddings even if tied (overestimates by ~0.4B
    for large-vocab models), but this doesn't affect bucket matching.
    """
    config = language_config(config)
    vocab = config.get("vocab_size", 0)
    hidden = config.get("hidden_size", 0)
    n_layers = config.get("num_hidden_layers", 0)
    n_heads = config.get("num_attention_heads", 1)
    n_kv_heads = config.get("num_key_value_heads", n_heads)
    dense_intermediate = config.get("intermediate_size", 4 * hidden)
    num_experts = _first_int(config, _EXPERT_KEYS) or 1
    moe_intermediate = config.get("moe_intermediate_size")

    if not all([vocab, hidden, n_layers]):
        return 0.0

    head_dim = hidden // n_heads if n_heads else hidden
    kv_dim = n_kv_heads * head_dim

    # Embedding layers
    # input_embed + output_embed (often weight-tied, counted twice for simplicity)
    embed_params = vocab * hidden * 2

    # Attention projections: Q(h×h) + K(h×kv) + V(h×kv) + O(h×h)
    attn_params = hidden * hidden + hidden * kv_dim + hidden * kv_dim + hidden * hidden

    # MLP (SwiGLU): gate_proj + up_proj + down_proj, each hidden × width.
    # MoE layers add a small router term (hidden × num_experts).
    is_moe = num_experts > 1
    expert_width = moe_intermediate if moe_intermediate else dense_intermediate
    dense_mlp = hidden * dense_intermediate * 3

    if is_moe:
        counted = num_experts
        if active:
            per_token = _first_int(config, _EXPERTS_PER_TOKEN_KEYS)
            if per_token is None:
                return 0.0
            counted = per_token
        shared_width = config.get("shared_expert_intermediate_size") or (
            (config.get("n_shared_experts") or 0) * expert_width
        )
        sparse_mlp = (
            hidden * expert_width * 3 * counted
            + hidden * shared_width * 3
            + hidden * num_experts
        )
        # HF rule: layer is dense iff in mlp_only_layers OR
        # (layer_idx + 1) % decoder_sparse_step != 0; DeepSeek-style configs
        # keep their first ``first_k_dense_replace`` layers dense.
        dense_set = set(config.get("mlp_only_layers") or [])
        sparse_step = config.get("decoder_sparse_step", 1) or 1
        first_dense = config.get("first_k_dense_replace") or 0
        n_dense = sum(
            1
            for i in range(n_layers)
            if i < first_dense or i in dense_set or (i + 1) % sparse_step != 0
        )
        n_sparse = n_layers - n_dense
        total_mlp = n_sparse * sparse_mlp + n_dense * dense_mlp
    else:
        total_mlp = n_layers * dense_mlp

    total = embed_params + n_layers * attn_params + total_mlp
    return total / 1e9


def _match_family(architecture: str) -> str:
    """Map an HF architecture class name to a recipe family."""
    for pattern, family in _ARCHITECTURE_MAP.items():
        if re.search(pattern, architecture):
            return family
    # Fallback: lowercase, strip "ForCausalLM" etc.
    cleaned = re.sub(r"For\w+$", "", architecture).lower()
    return cleaned


# Pattern to detect "Qwen2.5" in model name/path (case-insensitive).
# Qwen2.5 and Qwen2 share the same architecture class (Qwen2ForCausalLM),
# so we need the model name to disambiguate.
_QWEN2_5_NAME_RE = re.compile(r"qwen2[\.\-_]5", re.IGNORECASE)


def _refine_family_from_name(family: str, checkpoint: str, config: dict) -> str:
    """Refine family using model name when architecture alone is ambiguous.

    Qwen2.5 uses Qwen2ForCausalLM, so architecture-based detection returns
    "qwen2".  This checks _name_or_path and checkpoint path for "Qwen2.5"
    to upgrade to "qwen2.5".
    """
    if family != "qwen2":
        return family
    name_or_path = config.get("_name_or_path", "")
    if _QWEN2_5_NAME_RE.search(name_or_path):
        logger.debug(
            "Refined family qwen2 → qwen2.5 from _name_or_path: {}", name_or_path
        )
        return "qwen2.5"
    if _QWEN2_5_NAME_RE.search(checkpoint):
        logger.debug(
            "Refined family qwen2 → qwen2.5 from checkpoint path: {}", checkpoint
        )
        return "qwen2.5"
    return family


def _resolve_param_billions(checkpoint: str, config: dict) -> float:
    """Resolve parameter count using name extraction first, estimation as fallback.

    Priority:
      1. _name_or_path field in config.json (set by transformers at save time)
      2. Directory name of the checkpoint path
      3. Estimation from config.json dimensions
    """
    # Try _name_or_path from config (often contains HF model ID like "Qwen/Qwen3-8B")
    name_or_path = config.get("_name_or_path", "")
    if name_or_path:
        size = _extract_size_from_name(name_or_path)
        if size is not None:
            logger.debug(
                "Extracted size {:.1f}B from _name_or_path: {}",
                size,
                name_or_path,
            )
            return size

    # Try directory name (e.g. /models/Qwen3-8B → "Qwen3-8B")
    dir_name = Path(checkpoint).name
    size = _extract_size_from_name(dir_name)
    if size is not None:
        logger.debug("Extracted size {:.1f}B from directory name: {}", size, dir_name)
        return size

    # Fallback: estimate from config dimensions
    estimated = _estimate_params_billions(config)
    if estimated > 0:
        logger.debug("Estimated size {:.1f}B from config dimensions", estimated)
    return estimated


def _extract_bits(quant_config: dict[str, Any]) -> int:
    """Extract effective weight bits from a HuggingFace quantization_config.

    Different quant methods store bits in different fields.  This unifies
    extraction into a single int used by the TP formula.
    """
    method = quant_config.get("quant_method", "")

    # AWQ, GPTQ, AutoRound — top-level "bits" field
    if "bits" in quant_config:
        return int(quant_config["bits"])
    # HQQ — uses "nbits" instead
    if "nbits" in quant_config:
        return int(quant_config["nbits"])

    # compressed-tensors — dig into config_groups
    if method == "compressed-tensors":
        groups = quant_config.get("config_groups", {})
        for group in groups.values():
            if isinstance(group, dict):
                weights = group.get("weights")
                if isinstance(weights, dict) and "num_bits" in weights:
                    return int(weights["num_bits"])

    # BitsAndBytes — boolean flags
    if method == "bitsandbytes":
        if quant_config.get("load_in_4bit"):
            return 4
        if quant_config.get("load_in_8bit"):
            return 8

    # fbgemm_fp8, fp8 (DeepSeek-style) — always 8-bit
    if method in ("fbgemm_fp8", "fp8"):
        return 8

    # MXFP4 is ~4.25 effective bpw (E2M1 + shared E8M0 scale per block).
    # Approximating as 4 underestimates memory by ~6% — acceptable for
    # bucket-level TP decisions.
    if method == "mxfp4":
        return 4

    # Unknown method — conservative fallback
    logger.warning(
        "Unknown quant_method {!r}, assuming 8-bit weights",
        method,
    )
    return 8


def _extract_quantization(config: dict[str, Any]) -> QuantizationInfo | None:
    """Extract QuantizationInfo from a HuggingFace config.json dict.

    Returns None if no quantization_config is present.
    """
    qc = config.get("quantization_config")
    if not isinstance(qc, dict):
        return None
    method = qc.get("quant_method", "")
    if not method:
        return None
    bits = _extract_bits(qc)
    return QuantizationInfo(quant_method=str(method), bits=bits, raw_config=dict(qc))


def extract_moe_info(config: dict[str, Any]) -> tuple[bool, int | None, int]:
    """Extract MoE structure from HF config.json.

    Returns:
        (is_moe, num_experts, num_layers)

    ``num_local_experts`` is the standard HuggingFace key for MoE models
    (Mixtral, gpt-oss). ``num_experts`` is Qwen-MoE's, ``n_routed_experts``
    DeepSeek's and GLM's. A model with exactly 1 expert is not considered
    MoE (degenerate case).
    Read from :func:`language_config`, so a multimodal checkpoint's
    ``text_config`` counts; DeepSeek and GLM name their experts
    ``n_routed_experts``.
    """
    config = language_config(config)
    num_layers = config.get("num_hidden_layers", 0)
    num_experts = _first_int(config, _EXPERT_KEYS)
    is_moe = num_experts is not None and num_experts > 1
    return is_moe, num_experts if is_moe else None, num_layers


_DTYPE_BYTES: dict[str, float] = {
    "float64": 8.0,
    "float32": 4.0,
    "bfloat16": 2.0,
    "float16": 2.0,
}


def bytes_per_param(identity: ModelIdentity) -> float:
    """Compute bytes per parameter based on quantization or dtype.

    When quantized, uses QuantizationInfo.bits.  Otherwise falls back
    to the model's torch_dtype.  Default is 2.0 (float16/bfloat16).
    """
    if identity.quantization is not None:
        return identity.quantization.bits / 8
    return _DTYPE_BYTES.get(identity.dtype, 2.0)


def _read_checkpoint_config(checkpoint: str) -> tuple[dict[str, Any], str]:
    """Read and validate config.json from a checkpoint directory.

    Returns (config_dict, config_path_str).
    """
    config_path = Path(checkpoint) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(
            f"No config.json found at {config_path}. "
            f"Is {checkpoint!r} a valid HuggingFace model directory?"
        )

    raw = config_path.read_bytes()
    config = orjson.loads(raw)

    architectures = config.get("architectures", [])
    if not architectures:
        raise ValueError(f"config.json at {config_path} has no 'architectures' field")

    return config, str(config_path)


def _identity_from_config(checkpoint: str, config: dict[str, Any]) -> ModelIdentity:
    """Build ModelIdentity from an already-read config dict."""
    architectures = config.get("architectures", [])
    architecture = architectures[0]
    family = _match_family(architecture)
    family = _refine_family_from_name(family, checkpoint, config)
    param_b = _resolve_param_billions(checkpoint, config)
    dtype = config.get("torch_dtype", "float16")
    quantization = _extract_quantization(config)
    is_moe, _, _ = extract_moe_info(config)
    active_b = _estimate_params_billions(config, active=True) if is_moe else 0.0

    logger.debug(
        "Introspected {}: family={}, ~{:.1f}B params, moe={}, ~{:.1f}B active, "
        "dtype={}",
        architecture,
        family,
        param_b,
        is_moe,
        active_b,
        dtype,
    )

    return ModelIdentity(
        architecture=architecture,
        family=family,
        param_billions=param_b,
        dtype=dtype,
        quantization=quantization,
        is_moe=is_moe,
        active_param_billions=active_b or None,
    )


def introspect_checkpoint_sync(checkpoint: str) -> ModelIdentity:
    """Read config.json from a local checkpoint and return ModelIdentity.

    Synchronous version for use in non-async contexts (e.g. YAML config
    resolution in the CLI layer).

    Args:
        checkpoint: Path to a local HuggingFace model directory.

    Raises:
        FileNotFoundError: If config.json does not exist.
        ValueError: If config.json is missing required fields.
    """
    config, _ = _read_checkpoint_config(checkpoint)
    return _identity_from_config(checkpoint, config)


def introspect_checkpoint_with_config(
    checkpoint: str,
) -> tuple[ModelIdentity, dict[str, Any]]:
    """Like :func:`introspect_checkpoint_sync` but also returns the raw config.

    Avoids re-reading config.json in callers that need both identity and
    the raw config dict (e.g. for MoE detection).
    """
    config, _ = _read_checkpoint_config(checkpoint)
    identity = _identity_from_config(checkpoint, config)
    return identity, config


def _text_configs(checkpoint: str) -> list[dict[str, Any]]:
    """*checkpoint*'s ``config.json``, then its nested ``text_config`` (a
    multimodal checkpoint's language model); empty when unreadable."""
    try:
        config = orjson.loads((Path(checkpoint) / "config.json").read_bytes())
    except (OSError, orjson.JSONDecodeError):
        return []
    if not isinstance(config, dict):
        return []
    text = config.get("text_config")
    return [config, text] if isinstance(text, dict) else [config]


def _positive_config_int(checkpoint: str, key: str) -> int | None:
    for source in _text_configs(checkpoint):
        value = source.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def native_context_window(checkpoint: str) -> int | None:
    """The context window *checkpoint* was trained for, in tokens.

    ``max_position_embeddings`` from its ``config.json``, or from the nested
    ``text_config`` of a multimodal checkpoint. ``None`` when the file is
    missing or unreadable, or holds no such positive integer.
    """
    return _positive_config_int(checkpoint, "max_position_embeddings")


def checkpoint_numerics(checkpoint: str) -> dict[str, str] | None:
    """*checkpoint*'s ``torch_dtype`` (or ``dtype``) and
    ``quantization_config.quant_method``, from ``config.json`` or its
    ``text_config``; each absent when unstated, ``None`` when unreadable."""
    sources = _text_configs(checkpoint)
    if not sources:
        return None
    out: dict[str, str] = {}
    for source in sources:
        for key in ("torch_dtype", "dtype"):
            value = source.get(key)
            if isinstance(value, str) and "dtype" not in out:
                out["dtype"] = value
        quantization = _extract_quantization(source)
        if quantization is not None and "quantization" not in out:
            out["quantization"] = quantization.quant_method
    return out


def logit_shape(checkpoint: str) -> tuple[int, float] | None:
    """*checkpoint*'s output vocabulary and the bytes of one logit in its dtype.

    ``vocab_size`` from ``config.json`` (or its ``text_config``), and
    ``torch_dtype`` in bytes (2 when unstated or unknown, as
    :func:`bytes_per_param`). ``None`` when no vocabulary size can be read.
    """
    vocab = _positive_config_int(checkpoint, "vocab_size")
    if vocab is None:
        return None
    dtypes = [s.get("torch_dtype") for s in _text_configs(checkpoint)]
    dtype = next((d for d in dtypes if isinstance(d, str)), "bfloat16")
    return vocab, _DTYPE_BYTES.get(dtype, 2.0)


@dataclass(frozen=True, slots=True)
class KvShape:
    """Per-token KV cache of one layer: *heads* × *width* elements.

    *width* counts K and V together. *sharded* is whether the heads split
    across tp; an MLA latent is one replicated "head".
    """

    layers: int
    heads: int
    width: int
    sharded: bool = True


def kv_shape(checkpoint: str) -> KvShape | None:
    """*checkpoint*'s KV cache shape, from ``config.json`` (or ``text_config``).

    GQA/MHA: ``num_key_value_heads`` (else ``num_attention_heads``) heads of
    K and V, each ``head_dim`` (else ``hidden_size // num_attention_heads``).
    MLA: one latent of ``kv_lora_rank + qk_rope_head_dim``, replicated per GPU.
    ``None`` when a dimension cannot be read.
    """
    layers = _positive_config_int(checkpoint, "num_hidden_layers")
    if layers is None:
        return None
    lora_rank = _positive_config_int(checkpoint, "kv_lora_rank")
    if lora_rank is not None:
        rope = _positive_config_int(checkpoint, "qk_rope_head_dim")
        if rope is None:
            return None
        return KvShape(layers, 1, lora_rank + rope, sharded=False)
    heads = _positive_config_int(checkpoint, "num_attention_heads")
    if heads is None:
        return None
    kv_heads = _positive_config_int(checkpoint, "num_key_value_heads") or heads
    head_dim = _positive_config_int(checkpoint, "head_dim")
    if head_dim is None:
        hidden = _positive_config_int(checkpoint, "hidden_size")
        if hidden is None:
            return None
        head_dim = hidden // heads
    return KvShape(layers, kv_heads, 2 * head_dim)


def checkpoint_weight_bytes(checkpoint: str) -> int | None:
    """The bytes of *checkpoint*'s weights as stored, so mixed precision counts.

    ``metadata.total_size`` of ``model.safetensors.index.json``, else the sum
    of its ``*.safetensors`` files; ``None`` when neither can be read.
    """
    root = Path(checkpoint)
    try:
        index = orjson.loads((root / "model.safetensors.index.json").read_bytes())
    except (OSError, orjson.JSONDecodeError):
        index = None
    if isinstance(index, dict):
        metadata = index.get("metadata")
        total = metadata.get("total_size") if isinstance(metadata, dict) else None
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            return total
    try:
        total = sum(f.stat().st_size for f in root.glob("*.safetensors"))
    except OSError:
        return None
    return total or None


def dtype_bytes(dtype: str) -> float:
    """Bytes of one element of a ``torch_dtype`` name; 2 when unknown."""
    return _DTYPE_BYTES.get(dtype, 2.0)


async def introspect_checkpoint(checkpoint: str) -> ModelIdentity:
    """Read config.json from a local checkpoint and return ModelIdentity.

    Thin async wrapper around :func:`introspect_checkpoint_sync`.
    Reading a single small JSON file is fast enough to run inline.

    Args:
        checkpoint: Path to a local HuggingFace model directory.

    Raises:
        FileNotFoundError: If config.json does not exist.
        ValueError: If config.json is missing required fields.
    """
    return introspect_checkpoint_sync(checkpoint)


@dataclass(frozen=True, slots=True)
class GPUInfo:
    """Local GPU hardware information."""

    model: str  # e.g. "NVIDIA A100-SXM4-80GB"
    count: int  # number of GPUs
    memory_mib: int  # per-GPU memory in MiB


async def detect_local_gpu() -> GPUInfo | None:
    """Detect local GPU hardware via nvidia-smi (native async).

    Uses ``anyio.open_process`` to run nvidia-smi without blocking the
    event loop — no worker-thread wrapper needed.
    Returns None if nvidia-smi is not available or no GPUs found. A timeout
    raises instead: a busy driver may answer next time, so it is not "no GPU".
    """
    try:
        process = await anyio.open_process(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        logger.debug("nvidia-smi not found")
        return None

    try:
        with anyio.fail_after(10):
            chunks: list[bytes] = []
            assert process.stdout is not None  # guaranteed by stdout=PIPE
            async for chunk in process.stdout:
                chunks.append(chunk)
            stdout_bytes = b"".join(chunks)
            await process.wait()
    except TimeoutError:
        process.kill()
        await process.wait()
        raise RuntimeError("nvidia-smi did not answer within 10s") from None

    if process.returncode != 0:
        logger.debug("nvidia-smi failed (exit code {})", process.returncode)
        return None

    stdout = stdout_bytes.decode()
    lines = [line.strip() for line in stdout.strip().split("\n") if line.strip()]
    if not lines:
        return None

    # Parse first GPU line for model and memory
    parts = lines[0].split(", ")
    if len(parts) < 2:
        return None

    gpu_model = parts[0].strip()
    try:
        memory_mib = int(float(parts[1].strip()))
    except ValueError:
        memory_mib = 0

    info = GPUInfo(model=gpu_model, count=len(lines), memory_mib=memory_mib)
    logger.debug(
        "Detected GPU: {} x{} ({} MiB each)",
        info.model,
        info.count,
        info.memory_mib,
    )
    return info


#: The GPUs a serving plan is resolved for, read instead of ``nvidia-smi``.
TARGET_GPU_ENV = "SIEVAL_TARGET_GPU"

_TARGET_GPU_FORM = (
    "'<name>:<count>:<memory MiB>', with <name> and <memory MiB> as "
    "`nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` "
    "prints them on that node, e.g. 'NVIDIA H100 80GB HBM3:8:81559'"
)


def parse_target_gpu(text: str) -> GPUInfo:
    """Parse a GPU declaration, ``<name>:<count>:<memory MiB>``.

    The fields are the ones :func:`detect_local_gpu` reads, verbatim: the name
    selects the recipe's hardware profile and is recorded in a path-only plan,
    and the memory decides tensor parallelism. A shorthand such as
    ``H100-80G`` would resolve another plan than the node does.
    """
    parts = text.rsplit(":", 2)
    name = parts[0].strip() if len(parts) == 3 else ""
    try:
        count, memory_mib = int(parts[1]), int(parts[2])
    except (IndexError, ValueError):
        count = memory_mib = 0
    if not name or count < 1 or memory_mib < 1:
        raise ValueError(f"{TARGET_GPU_ENV}={text!r} is not {_TARGET_GPU_FORM}")
    return GPUInfo(model=name, count=count, memory_mib=memory_mib)


def format_target_gpu(gpu: GPUInfo) -> str:
    """The declaration :func:`parse_target_gpu` reads back as *gpu*."""
    return f"{gpu.model}:{gpu.count}:{gpu.memory_mib}"


def declared_target_gpu(environ: Mapping[str, str] | None = None) -> GPUInfo | None:
    """The GPUs :data:`TARGET_GPU_ENV` declares; ``None`` when it is unset."""
    raw = (os.environ if environ is None else environ).get(TARGET_GPU_ENV, "")
    return parse_target_gpu(raw) if raw.strip() else None


LaunchGpuReason = Literal["no_gpu", "mismatch"]


class LaunchGpuError(RuntimeError):
    """An engine launch, or its plan, refused on this node's GPUs."""

    def __init__(self, reason: LaunchGpuReason, message: str) -> None:
        self.reason = reason
        super().__init__(message)


async def check_launch_gpu(*, required: bool = False) -> None:
    """Refuse to launch an engine on GPUs other than the declared ones.

    A plan resolved for :data:`TARGET_GPU_ENV` is only that node's plan on the
    declared hardware, so every field must match, memory included: two nodes
    of one SKU can report different ``memory.total`` (ECC, PCIe vs SXM), and
    the memory decides tensor parallelism. Without a declaration nothing is
    checked, unless *required* (some engine will launch): then a node where
    ``nvidia-smi`` finds no GPU is refused before anything starts.
    """
    declared = declared_target_gpu()
    if declared is None and not required:
        return
    detected = await detect_local_gpu()
    if declared is None:
        if detected is None:
            raise LaunchGpuError(
                "no_gpu",
                "This run needs an inference engine, and nvidia-smi finds no "
                "GPU on this node. Run it on a GPU node.",
            )
        return
    if detected == declared:
        return
    if detected is None:
        here = "no GPU"
    else:
        differing = [
            f"{field} {theirs!r} (declared {ours!r})"
            for field, ours, theirs in (
                ("name", declared.model, detected.model),
                ("count", declared.count, detected.count),
                ("memory MiB", declared.memory_mib, detected.memory_mib),
            )
            if ours != theirs
        ]
        here = f"{format_target_gpu(detected)!r}: {', '.join(differing)}"
    raise LaunchGpuError(
        "mismatch",
        f"The serving plan was resolved for {TARGET_GPU_ENV}="
        f"{format_target_gpu(declared)!r}, but this node has {here}. "
        "Declare the GPUs this node has, or run on a node that has the "
        "declared ones.",
    )
