"""entry.py: a model's registry entry, completed from the cell's launch (speculative method, KV dtype, precision)."""
from __future__ import annotations

import json
import re

import preflight


def spec_of(flags: str) -> tuple[str | None, list[str]]:
    """InferaSim's --spec and extra args from a vLLM or SGLang launch's speculative flags."""
    m = re.search(r"--speculative-config[ =]+'?(\{[^}]*\})", flags)
    if m:
        cfg = json.loads(m.group(1))
        method = str(cfg.get("method", "mtp")).lower()
        k = int(cfg.get("num_speculative_tokens") or 3)
        extra = (["--speculative-acceptance-length", str(cfg["synthetic_acceptance_length"])]
                 if cfg.get("synthetic_acceptance_length") else [])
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


def entry_for(model: str, record: dict, registry: dict) -> dict:
    """The registry's entry for ``model`` over what the launch says; the registry wins where it sets a field."""
    host, launch = record.get("host") or {}, record.get("launch") or {}
    flags = host.get("server_flags") or ""
    reg = dict(registry.get(model) or {})
    spec, extra = spec_of(flags)
    kv = preflight.flag(flags, "--kv-cache-dtype")
    derived = {"spec": spec, "sim_args": extra + (["--kv-cache-dtype", "fp8"] if kv and kv.startswith("fp8") else [])}
    path = str(host.get("model_path") or launch.get("model_id") or "")
    if "mxfp4" in path.lower() and not reg.get("precision"):
        derived["precision"] = "mxfp4moe"
    entry = derived | {k: v for k, v in reg.items() if v not in (None, [], "")}
    entry["sim_args"] = list(entry.get("sim_args") or []) + list(reg.get("extra_sim_args") or [])
    return entry
