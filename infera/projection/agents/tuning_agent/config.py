"""Agent configuration: .env, target_cluster.yaml, optimization knobs.

LLM credentials are resolved from standard provider environment variables,
exactly as DSPy/LiteLLM expect them.  Common examples:

    # OpenAI
    OPENAI_API_KEY=sk-...

    # Anthropic
    ANTHROPIC_API_KEY=sk-ant-...

    # Any OpenAI-compatible endpoint (local Ollama, vLLM, LiteLLM proxy, …)
    OPENAI_API_KEY=<key-or-dummy>
    OPENAI_API_BASE=http://localhost:11434/v1

    # Override the model from the environment (takes precedence over YAML)
    LLM_MODEL=openai/gpt-4o

The ``model`` field follows LiteLLM's provider-prefixed convention:
``openai/gpt-4o``, ``anthropic/claude-opus-4-5``, ``ollama/llama3``, etc.
See https://docs.litellm.ai/docs/providers for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None  # type: ignore[assignment]


DEFAULT_MODEL = "openai/gpt-4o"


def _resolve_api_key() -> str:
    """Return the first populated credential env var, in priority order."""
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "LLM_API_KEY"):
        val = os.environ.get(key)
        if val:
            return val
    return ""


_ENV_CANDIDATES = (
    Path.cwd() / ".env",
    Path(__file__).resolve().parents[3] / ".env",  # repo root
    Path.home() / ".env",
)


def load_env(extra: Path | None = None) -> Path | None:
    """Load .env from the first candidate that exists. Returns the loaded path."""
    if load_dotenv is None:
        return None
    candidates = list(_ENV_CANDIDATES)
    if extra:
        candidates.insert(0, extra)
    for cand in candidates:
        if cand.is_file():
            load_dotenv(cand, override=False)
            return cand
    return None


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TargetCluster:
    name: str = "unnamed"
    num_nodes: int = 1
    gpus_per_node: int = 8
    gpu_arch: str = "mi355x"
    hardware_config: str | None = None  # path to existing hardware yaml
    gpu_clock_mhz: int | None = None
    # The customer's per-GPU board power limit (W). When set, every trial is
    # projected under it: latency and throughput are the power-capped ones and
    # a config whose power cannot fit the cap is rejected.
    power_cap_w: float | None = None
    # Optional power YAML (profile, infrastructure, capacity budget); see
    # ``inferasim inference --power-config``.
    power_config: str | None = None
    power_cap_mode: str | None = None  # "instantaneous" (default) | "average"
    # Per-GPU caps the tuner may choose between: each efficiency objective
    # keeps, per trial, the cap that scores best while still meeting the SLO.
    power_cap_candidates_w: list[float] = field(default_factory=list)
    # GPU-hour cost for the $ objectives (see ``power/cost.py``).
    cost: dict[str, Any] = field(default_factory=dict)
    # Serving weight precisions the search may pick (default: all it models).
    weight_dtypes: list[str] | None = None

    @property
    def power_enabled(self) -> bool:
        return bool(
            self.power_cap_w or self.power_config or self.power_cap_candidates_w or self.cost
        )

    def power_prompt_dict(self) -> dict[str, Any]:
        return {
            "power_cap_w": self.power_cap_w,
            "power_cap_mode": self.power_cap_mode or "instantaneous",
            "power_cap_candidates_w": self.power_cap_candidates_w or None,
            "cost": self.cost or None,
        }


@dataclass
class BenchmarkHost:
    has_gpu: bool = False
    benchmark_gpus: int = 0
    benchmark_arch: str | None = None


@dataclass
class Budget:
    max_proposals: int = 30  # LLM-proposed candidates
    max_perf_calls: int = 30  # simulate calls
    max_benchmark_calls: int = 0  # GPU benchmark calls
    max_rounds: int = 8  # outer agent rounds
    max_rlm_iterations: int = 30  # inner RLM iterations per round


@dataclass
class OptimizationConfig:
    # ``mode`` selects the search surface:
    #   "training"  — distributed pretraining throughput (default).
    #   "inference" — serving (TTFT / ITL / throughput / KV capacity).
    mode: str = "training"
    objective: str = "tokens_per_s_per_gpu"
    memory_safety_margin: float = 0.10
    hbm_capacity_gb: float = 192.0  # MI300X/MI325X/MI355X = 192/256/288
    budget: Budget = field(default_factory=Budget)
    axes: dict[str, bool] = field(
        default_factory=lambda: {
            "tp": True,
            "pp": True,
            "ep": True,
            "cp": True,
            "mbs": True,
            "gbs": False,
            "vpp": True,
            "pp_schedule": True,
            "recompute": True,
            "overlap_grad_reduce": False,
        }
    )
    # Serving request profile (only used when mode == "inference").
    #   input_len / output_len: prompt + generation lengths (tokens)
    #   max_concurrency: resident sequences for KV sizing (default: batch)
    #   prefix_cache_hit_rate: fraction of each prompt already resident from an
    #     earlier turn. This is a property of the traffic, not a knob to tune:
    #     an agentic trace resends a long transcript and reprefills almost none
    #     of it, so leaving it at 0 tunes for a workload nobody runs.
    inference: dict[str, Any] = field(
        default_factory=lambda: {
            "input_len": 1024,
            "output_len": 128,
            "max_concurrency": None,
            "prefix_cache_hit_rate": 0.0,
        }
    )
    # Latency service-level objectives, in milliseconds (inference mode). A
    # trial that misses any of them is rejected the same way an over-memory one
    # is, which turns the single-objective search into the constrained one
    # serving actually poses: maximize throughput *subject to* a latency
    # promise. Without this, "max_throughput" always walks to the largest batch
    # that fits, and the interactive configuration never appears in the
    # results. ``None`` leaves an SLO unconstrained.
    slo: dict[str, Any] = field(
        default_factory=lambda: {
            "ttft_ms": None,
            "tpot_ms": None,
            "request_latency_ms": None,
        }
    )
    # What a power cap does to a trial (inference mode, with
    # ``target_cluster.power_cap_w``): "throttle" scores it at the clock the cap
    # forces; "reject" rejects any config the cap would throttle at all. A cap
    # the config cannot fit even at the lowest clock is rejected either way.
    power_policy: str = "throttle"


@dataclass
class LLMConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = DEFAULT_MODEL
    timeout: int = 300
    max_tokens: int = 16000
    # Extra HTTP headers sent with every completion. An API-gateway-fronted
    # endpoint typically wants a subscription key and a caller identity that
    # neither the bearer token nor the base URL carries, and without them the
    # gateway rejects the request before any model sees it.
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass
class AgentConfig:
    target_cluster: TargetCluster
    benchmark_host: BenchmarkHost
    optimization: OptimizationConfig
    llm: LLMConfig
    out_dir: Path = field(default_factory=lambda: Path("./tuning_runs"))
    workload_yaml: Path = field(default_factory=lambda: Path("."))
    extra_prompt: str = ""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _resolve_relative(path: str | None, anchor_yaml: Path) -> str | None:
    """*path* relative to the YAML that names it; trials run from another cwd."""
    if not path:
        return None
    p = Path(path)
    if not p.is_absolute() and (anchor_yaml.parent / p).exists():
        p = anchor_yaml.parent / p
    return str(p)


def _from_env(key: str, default: Any = None) -> Any:
    val = os.environ.get(key)
    return val if val not in (None, "") else default


def load_config(
    target_cluster_yaml: Path, workload_yaml: Path, out_dir: Path | None = None
) -> AgentConfig:
    """Build the agent config from a target-cluster YAML and the env."""
    load_env()

    raw = yaml.safe_load(target_cluster_yaml.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{target_cluster_yaml} is not a mapping")

    tc_raw = raw.get("target_cluster", {})
    bh_raw = raw.get("available_for_benchmark", {})
    opt_raw = raw.get("optimization", {})
    agent_raw = raw.get("agent", {})
    llm_raw = (agent_raw.get("llm") or {}) if isinstance(agent_raw, dict) else {}

    target_cluster = TargetCluster(
        name=tc_raw.get("name", "unnamed"),
        num_nodes=int(tc_raw.get("num_nodes", 1)),
        gpus_per_node=int(tc_raw.get("gpus_per_node", 8)),
        gpu_arch=str(tc_raw.get("gpu_arch", "mi355x")),
        hardware_config=tc_raw.get("hardware_config"),
        gpu_clock_mhz=tc_raw.get("gpu_clock_mhz"),
        power_cap_w=(float(tc_raw["power_cap_w"]) if tc_raw.get("power_cap_w") else None),
        power_config=_resolve_relative(tc_raw.get("power_config"), target_cluster_yaml),
        power_cap_mode=tc_raw.get("power_cap_mode"),
        power_cap_candidates_w=[float(c) for c in tc_raw.get("power_cap_candidates_w") or []],
        cost=dict(raw.get("cost") or tc_raw.get("cost") or {}),
        weight_dtypes=[str(d).lower() for d in tc_raw.get("weight_dtypes") or []] or None,
    )

    benchmark_host = BenchmarkHost(
        has_gpu=bool(bh_raw.get("has_gpu", False)),
        benchmark_gpus=int(bh_raw.get("benchmark_gpus", 0)),
        benchmark_arch=bh_raw.get("benchmark_arch"),
    )

    budget_raw = (opt_raw.get("budget") or {}) if isinstance(opt_raw, dict) else {}
    mode = str(opt_raw.get("mode", "training")).strip().lower()
    # Sensible default objective per mode (training keeps the historical one).
    default_objective = (
        "decode_throughput_tps_per_gpu" if mode == "inference" else "tokens_per_s_per_gpu"
    )
    optimization = OptimizationConfig(
        mode=mode,
        objective=opt_raw.get("objective", default_objective),
        memory_safety_margin=float(opt_raw.get("memory_safety_margin", 0.10)),
        hbm_capacity_gb=float(opt_raw.get("hbm_capacity_gb", 192.0)),
        inference={**OptimizationConfig().inference, **(opt_raw.get("inference") or {})},
        slo={**OptimizationConfig().slo, **(opt_raw.get("slo") or {})},
        power_policy=str(opt_raw.get("power_policy", "throttle")).strip().lower(),
        budget=Budget(
            max_proposals=int(budget_raw.get("max_proposals", 30)),
            max_perf_calls=int(budget_raw.get("max_perf_calls", 30)),
            max_benchmark_calls=int(budget_raw.get("max_benchmark_calls", 0)),
            max_rounds=int(budget_raw.get("max_rounds", 8)),
            max_rlm_iterations=int(budget_raw.get("max_rlm_iterations", 30)),
        ),
        axes={**OptimizationConfig().axes, **(opt_raw.get("axes") or {})},
    )
    if mode == "inference":
        from .inference_tuning import COST_OBJECTIVES, resolve_objective

        cost = target_cluster.cost
        if resolve_objective(optimization.objective) in COST_OBJECTIVES and not (
            cost.get("gpu_hour_usd") or cost.get("gpu_capex_usd")
        ):
            raise ValueError(
                f"objective '{optimization.objective}' needs cost.gpu_hour_usd or cost.gpu_capex_usd"
            )

    llm = LLMConfig(
        base_url=str(llm_raw.get("base_url") or _from_env("OPENAI_API_BASE") or ""),
        api_key=str(llm_raw.get("api_key") or _resolve_api_key()),
        model=str(llm_raw.get("model") or _from_env("LLM_MODEL", DEFAULT_MODEL)),
        timeout=int(llm_raw.get("timeout", 300)),
        max_tokens=int(llm_raw.get("max_tokens", 16000)),
        extra_headers={str(k): str(v) for k, v in (llm_raw.get("extra_headers") or {}).items()},
    )

    return AgentConfig(
        target_cluster=target_cluster,
        benchmark_host=benchmark_host,
        optimization=optimization,
        llm=llm,
        out_dir=Path(out_dir) if out_dir else Path("./tuning_runs") / target_cluster.name,
        workload_yaml=Path(workload_yaml).resolve(),
        extra_prompt="\n".join(agent_raw.get("prompt_extras") or [])
        if isinstance(agent_raw, dict)
        else "",
    )
