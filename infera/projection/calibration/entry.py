"""entry.py: a model's registry entry, completed from the cell's launch (speculative method, KV dtype, precision).

A model the registry does not name gets a generated entry from its InferaSim preset and engine, so a new model
calibrates without one being written first; the pre-flight reports it as ``generated``.
"""

from __future__ import annotations

import json
import re

import cell_config
import preflight

ENGINE_PATTERNS = {"sglang": "sglang-rocm", "vllm": "vllm-rocm"}
# SGLang's fused activation (act_and_mul) is elementwise, which the default pattern misses; the registry's own entries
# keep the default so their calibrations stay as they were measured.
SGLANG_ELEMENTWISE = cell_config.PATTERNS["sglang-rocm"]["elementwise"] + "|act_and_mul|silu"


def spec_of(flags: str) -> tuple[str | None, list[str]]:
    """InferaSim's --spec and extra args from a vLLM or SGLang launch's speculative flags."""
    m = re.search(r"--speculative-config[ =]+'?(\{[^}]*\})", flags)
    if m:
        cfg = json.loads(m.group(1))
        method = str(cfg.get("method", "mtp")).lower()
        k = int(cfg.get("num_speculative_tokens") or 3)
        extra = (
            ["--speculative-acceptance-length", str(cfg["synthetic_acceptance_length"])]
            if cfg.get("synthetic_acceptance_length")
            else []
        )
        return f"{method}:{k}", extra
    algo = preflight.flag(flags, "--speculative-algorithm")
    if not algo:
        return None, []
    algo = algo.lower()
    if algo == "dflash":
        k = int(preflight.flag(flags, "--speculative-num-draft-tokens", 8)) - 1
        return f"dflash:{k}-{k}", []
    steps = int(preflight.flag(flags, "--speculative-num-steps", 3))
    return f"{'eagle' if algo.startswith('eagle') else algo}:{steps}", []


def generated(preset: str, engine: str, flags: str) -> dict:
    """An entry for a model the registry does not name: its InferaSim preset, its engine and the launch's flags."""
    if engine not in ENGINE_PATTERNS:
        raise SystemExit(
            f"no generated entry for engine {engine!r}: one of {', '.join(ENGINE_PATTERNS)}"
        )
    spec, _ = spec_of(flags)
    draft = re.search(r":(\d+)", spec or "")
    entry = {
        "status": "generated",
        "preset": preset,
        "engine": engine,
        "patterns": ENGINE_PATTERNS[engine],
        "step": "VERIFY" if spec else "DECODE",
        "q_per_seq": 1 + int(draft.group(1)) if draft else 1,
    }
    if engine == "sglang":
        entry["pattern_overrides"] = {"elementwise": SGLANG_ELEMENTWISE}
        if "--enable-mixed-chunk" not in flags:
            # SGLang without mixed chunks runs a prefill batch alone while the resident decodes wait.
            entry["extra_sim_args"] = ["--des-exclusive-prefill"]
    return entry


def entry_for(
    model: str | None,
    record: dict,
    registry: dict,
    preset: str | None = None,
    engine: str | None = None,
) -> dict:
    """The registry's entry for ``model`` over what the launch says; the registry wins where it sets a field.

    A ``model`` the registry does not name takes the entry :func:`generated` makes from ``preset`` and ``engine``.
    """
    host, launch = record.get("host") or {}, record.get("launch") or {}
    flags = host.get("server_flags") or ""
    reg = dict(registry.get(model) or {}) if model else {}
    if not reg:
        if not preset or not engine:
            raise SystemExit(
                f"{model!r} is not in registry.yaml: give its InferaSim --preset and --engine"
            )
        reg = generated(preset, engine, flags)
    spec, extra = spec_of(flags)
    kv = preflight.flag(flags, "--kv-cache-dtype")
    derived = {
        "spec": spec,
        "sim_args": extra + (["--kv-cache-dtype", "fp8"] if kv and kv.startswith("fp8") else []),
    }
    path = str(host.get("model_path") or launch.get("model_id") or "")
    if "mxfp4" in path.lower() and not reg.get("precision"):
        derived["precision"] = "mxfp4moe"
    entry = derived | {k: v for k, v in reg.items() if v not in (None, [], "")}
    entry["sim_args"] = list(entry.get("sim_args") or []) + list(reg.get("extra_sim_args") or [])
    return entry
