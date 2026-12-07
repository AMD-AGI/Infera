###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################

"""Power projection for a serving deployment.

A serving GPU does not run iterations; it runs a steady mix of prompt work
(prefill: wide GEMMs, compute-bound, clock-sensitive) and generation (decode:
weight and KV streaming, memory-bound, mostly clock-insensitive), plus exposed
collectives and, under an offered load below capacity, idle time.  Power
follows that mix, so the same cap throttles TTFT far more than ITL.

:func:`serving_loads` turns a serving projection into one second of per-GPU
time per pool (one pool when colocated; prefill and decode pools when
disaggregated).  :class:`ServingFootprintRecorder` records the simulator's
matrix ops during the projection and splits them by phase, which gives each
phase its own utilization and compute-bound share.  :func:`project_serving_power`
solves power under the cap per pool and reports capped throughput, latency,
GPU energy per token and node / cluster / facility power.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field, replace
from typing import Any

from infera.projection.core.projection.power.cost import CostModel, cap_sweep, format_sweep_row
from infera.projection.core.projection.power.fleet import (
    FleetConfig,
    GPUUnit,
    rebase_units,
    units_from_spread,
)
from infera.projection.core.projection.power.footprint import OpRecorder, WorkloadFootprint
from infera.projection.core.projection.power.infrastructure import (
    InfraConfig,
    capacity_plan,
    cluster_power,
)
from infera.projection.core.projection.power.model import (
    ParametricPowerModel,
    Phase,
    PowerSolution,
)
from infera.projection.core.projection.power.projector import PowerConfig, resolve_cap_w
from infera.projection.core.projection.power.registry import get_power_model
from infera.projection.core.projection.power.specs import GPUPowerProfile, resolve_power_profile

SERVING_PHASES = ("prefill", "decode")
WINDOW_MS = 1000.0
MAX_COMM_SHARE = 0.9

# Used when the projection ran no simulated matrix ops (a measured anchor with
# no simulator, or a cached profile).  Documented assumptions, not measurements.
DEFAULT_FOOTPRINTS = {
    "prefill": WorkloadFootprint(
        matrix_utilization=0.55,
        matrix_hbm_utilization=0.25,
        matrix_clock_sensitivity=0.85,
        non_matrix_fraction=0.15,
    ),
    "decode": WorkloadFootprint(
        matrix_utilization=0.08,
        matrix_hbm_utilization=0.70,
        matrix_clock_sensitivity=0.25,
        non_matrix_fraction=0.25,
    ),
}
NON_MATRIX_HBM_UTILIZATION = 0.55
NON_MATRIX_CLOCK_SENSITIVITY = 0.2
COMM_KERNEL_BUSY = 0.3
COMM_HBM_UTILIZATION = 0.2

SCOPE = "GPU board power only; excludes host, network, cooling and facility power"


# ---------------------------------------------------------------------------
# Footprint recording
# ---------------------------------------------------------------------------


class ServingFootprintRecorder:
    """Records simulated matrix ops per serving phase.

    Patches, for the duration of a ``with`` block, the projector class's
    ``_forward_times`` (which names the phase being priced) and the GEMM / SDPA
    backend classes (so the per-pool projectors a disaggregated projection
    builds are seen too).  Only the outermost backend call is recorded.
    """

    def __init__(self, peak_tflops, hbm_gbps: float | None, classes: tuple = ()):
        self.recorders = {p: OpRecorder(peak_tflops, hbm_gbps) for p in SERVING_PHASES}
        self._classes = classes
        self._state = threading.local()
        self._patched: list[tuple] = []

    @classmethod
    def for_projector(
        cls, projector: Any, gpu_arch: str | None, gpu_clock_mhz: int | None = None
    ) -> ServingFootprintRecorder:
        peak, hbm = _hardware_peaks(gpu_arch, gpu_clock_mhz)
        gemm = getattr(projector, "_gemm", None)
        sdpa = getattr(projector, "_sdpa", None)
        classes = (
            type(projector),
            type(gemm) if gemm is not None else None,
            type(sdpa) if sdpa is not None else None,
        )
        return cls(peak, hbm, classes)

    def __enter__(self) -> ServingFootprintRecorder:
        projector_cls, gemm_cls, sdpa_cls = (tuple(self._classes) + (None, None, None))[:3]
        if projector_cls is not None:
            self._patch(projector_cls, "_forward_times", self._phase_wrapper)
        if gemm_cls is not None:
            self._patch(gemm_cls, "simulate_gemm", self._op_wrapper(OpRecorder._gemm_cost))
        if sdpa_cls is not None:
            self._patch(sdpa_cls, "simulate_sdpa", self._op_wrapper(OpRecorder._sdpa_cost))
        return self

    def __exit__(self, *exc) -> None:
        for cls, attr, own in reversed(self._patched):
            if own is not None:
                setattr(cls, attr, own)
            else:
                try:
                    delattr(cls, attr)
                except AttributeError:
                    pass
        self._patched.clear()

    def _patch(self, cls, attr: str, make) -> None:
        inner = getattr(cls, attr, None)
        if inner is None or not callable(inner):
            return
        self._patched.append((cls, attr, cls.__dict__.get(attr)))
        setattr(cls, attr, make(inner))

    def _phase_wrapper(self, inner):
        state = self._state

        def wrapped(this, *args, **kwargs):
            phase = kwargs.get("phase", args[2] if len(args) > 2 else None)
            prev = getattr(state, "phase", None)
            state.phase = phase
            try:
                return inner(this, *args, **kwargs)
            finally:
                state.phase = prev

        return wrapped

    def _op_wrapper(self, cost_fn):
        state, recorders = self._state, self.recorders

        def make(inner):
            def wrapped(this, *args, **kwargs):
                depth = getattr(state, "depth", 0)
                state.depth = depth + 1
                try:
                    result = inner(this, *args, **kwargs)
                finally:
                    state.depth = depth
                rec = recorders.get(getattr(state, "phase", None))
                if depth == 0 and rec is not None:
                    rec.record_result(cost_fn, result, args, kwargs)
                return result

            return wrapped

        return make

    def footprints(self) -> dict[str, WorkloadFootprint]:
        out = {}
        for phase, rec in self.recorders.items():
            default = DEFAULT_FOOTPRINTS[phase]
            if rec.num_ops:
                out[phase] = rec.footprint(non_matrix_fraction=default.non_matrix_fraction)
            else:
                out[phase] = WorkloadFootprint.from_dict(default.as_dict())
        return out


def _hardware_peaks(gpu_arch: str | None, gpu_clock_mhz: int | None):
    """Public per-dtype matrix peak lookup and HBM bandwidth for *gpu_arch*."""
    try:
        from infera.projection.core.projection.simulation_backends.origami_backend import (
            dtype_peak_tflops,
        )
        from infera.projection.core.projection.simulation_backends.sdpa_simulator import (
            _get_hardware_spec,
        )

        hbm = _get_hardware_spec(gpu_arch, gpu_clock_mhz).hbm_bandwidth_gbps
        return (lambda dtype: dtype_peak_tflops(gpu_arch, dtype, gpu_clock_mhz)), hbm
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Serving duty cycle
# ---------------------------------------------------------------------------


@dataclass
class PoolLoad:
    """One second of one GPU's time in a pool, split by what it is doing (ms)."""

    name: str
    gpus: int
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    idle_ms: float = 0.0
    prefill_comm_share: float = 0.0
    decode_comm_share: float = 0.0
    # Offered load over capacity, when the busy time is not proportional to it.
    offered_fraction: float | None = None
    # GPUs of one replica: they advance together, at the pace of the slowest.
    group_gpus: int = 1

    @property
    def window_ms(self) -> float:
        return self.prefill_ms + self.decode_ms + self.idle_ms

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "gpus": self.gpus,
            "prefill_ms": self.prefill_ms,
            "decode_ms": self.decode_ms,
            "idle_ms": self.idle_ms,
            "prefill_comm_share": self.prefill_comm_share,
            "decode_comm_share": self.decode_comm_share,
        }


def _share(part: float, whole: float) -> float:
    if whole <= 0 or part <= 0:
        return 0.0
    return min(MAX_COMM_SHARE, part / whole)


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def collective_wait_share(
    share: float, collectives: float, latency_us: float, step_ms: float
) -> float:
    """Decode communication share, raised to the time *collectives* spend at a per-collective latency floor.

    Priced by bytes, the small all-reduces of a tensor-parallel decode step look free; each one still costs at least
    a launch-and-synchronize latency during which the GPU reports busy but draws little power.
    """
    if latency_us <= 0 or collectives <= 0 or step_ms <= 0:
        return share
    return max(share, min(MAX_COMM_SHARE, collectives * latency_us / 1000.0 / step_ms))


def serving_loads(
    perf: Any, inference_config: Any, collective_latency_us: float = 0.0
) -> list[PoolLoad]:
    """Per-pool GPU time split for the projected steady state."""
    req = inference_config.request_config
    extras = getattr(perf, "extras", None) or {}
    input_len = max(1, int(req.input_seq_len))
    output_len = max(0, int(req.output_seq_len))
    decode_tps = float(perf.decode_throughput_tps or 0.0)
    prefill_tps = float(perf.prefill_throughput_tps or 0.0)
    # Prompt tokens per second the deployment has to process to sustain its
    # generation rate; billed tokens, as the prefill throughput is.
    prompt_tps = decode_tps * input_len / output_len if output_len > 0 else prefill_tps
    decode_comm = collective_wait_share(
        _share(
            float(extras.get("comm_decode_total_ms", 0.0) or 0.0),
            float(perf.decode_step_latency_ms),
        ),
        float(extras.get("comm_decode_collectives", 0) or 0),
        collective_latency_us,
        float(perf.decode_step_latency_ms),
    )

    if perf.is_disaggregated:
        p_reps = max(1, int(extras.get("prefill_replicas", 1) or 1))
        d_reps = max(1, int(extras.get("decode_replicas", 1) or 1))
        per_replica_prefill = prefill_tps / p_reps
        fwd_ms = input_len * 1000.0 / per_replica_prefill if per_replica_prefill > 0 else 0.0
        prefill_comm = _share(float(extras.get("comm_prefill_total_ms", 0.0) or 0.0), fwd_ms)
        busy = _clamp01(prompt_tps / prefill_tps) if prefill_tps > 0 else 0.0
        return [
            PoolLoad(
                name="prefill",
                gpus=int(perf.prefill_replica_gpus) * p_reps,
                group_gpus=int(perf.prefill_replica_gpus),
                prefill_ms=WINDOW_MS * busy,
                idle_ms=WINDOW_MS * (1.0 - busy),
                prefill_comm_share=prefill_comm,
            ),
            # A decode pool keeps stepping whatever it is fed: a smaller batch
            # still streams every weight each step.
            PoolLoad(
                name="decode",
                gpus=int(perf.decode_replica_gpus) * d_reps,
                group_gpus=int(perf.decode_replica_gpus),
                decode_ms=WINDOW_MS,
                decode_comm_share=decode_comm,
            ),
        ]

    continuous = bool(extras.get("serving_continuous_batching"))
    prefill_batch = 1 if continuous else max(1, int(req.batch_size))
    fwd_ms = prefill_batch * input_len * 1000.0 / prefill_tps if prefill_tps > 0 else 0.0
    prefill_comm = _share(float(extras.get("comm_prefill_total_ms", 0.0) or 0.0), fwd_ms)
    # The projected throughputs are capacities; an offered load below capacity
    # leaves the engine idle for the rest of the time.
    busy = 1.0
    if "offered_request_rate" in extras and not extras.get("saturated"):
        busy = _clamp01(float(extras.get("utilization", 1.0) or 0.0))
    prefill_frac = min(busy, busy * prompt_tps / prefill_tps) if prefill_tps > 0 else 0.0
    offered = None
    if "des_utilization" in extras:
        offered = busy
        # A light load still steps the engine for every request in flight, and a
        # small decode batch streams the same weights as a full one, so the
        # engine is busy far longer than offered/capacity suggests.  The DES
        # replays the arrivals and measures that busy time directly.
        busy = _clamp01(float(extras["des_utilization"]))
        rate = float(extras.get("offered_request_rate", 0.0) or 0.0)
        prefill_frac = min(busy, rate * input_len / prefill_tps) if prefill_tps > 0 else 0.0
    return [
        PoolLoad(
            name="engine",
            gpus=int(perf.replica_gpus),
            group_gpus=int(perf.replica_gpus),
            prefill_ms=WINDOW_MS * prefill_frac,
            decode_ms=WINDOW_MS * (busy - prefill_frac),
            idle_ms=WINDOW_MS * (1.0 - busy),
            prefill_comm_share=prefill_comm,
            decode_comm_share=decode_comm,
            offered_fraction=offered,
        )
    ]


def pool_phases(load: PoolLoad, footprints: dict[str, WorkloadFootprint]) -> list[Phase]:
    phases: list[Phase] = []
    for kind in SERVING_PHASES:
        t = getattr(load, f"{kind}_ms")
        if t <= 0:
            continue
        fp = footprints.get(kind) or DEFAULT_FOOTPRINTS[kind]
        comm = t * getattr(load, f"{kind}_comm_share")
        compute = t - comm
        vector = compute * _clamp01(fp.non_matrix_fraction)
        phases += [
            Phase(
                name=f"{kind}-matrix",
                time_ms=compute - vector,
                busy=1.0,
                matrix=fp.matrix_utilization,
                hbm=fp.matrix_hbm_utilization,
                clock_sensitivity=fp.matrix_clock_sensitivity,
            ),
            Phase(
                name=f"{kind}-vector",
                time_ms=vector,
                busy=1.0,
                hbm=NON_MATRIX_HBM_UTILIZATION,
                clock_sensitivity=NON_MATRIX_CLOCK_SENSITIVITY,
            ),
            Phase(
                name=f"{kind}-comm",
                time_ms=comm,
                busy=COMM_KERNEL_BUSY,
                hbm=COMM_HBM_UTILIZATION,
                link=1.0,
                clock_sensitivity=0.0,
            ),
        ]
    if load.idle_ms > 0:
        phases.append(Phase(name="idle", time_ms=load.idle_ms, busy=0.0, clock_sensitivity=0.0))
    return phases


# ---------------------------------------------------------------------------
# Solve
# ---------------------------------------------------------------------------


@dataclass
class PoolPower:
    load: PoolLoad
    solution: PowerSolution
    avg_power_w: float
    base_busy_ms: float
    capped_busy_ms: float
    stretch: dict[str, float]

    def headroom(self, capped: bool = True) -> float:
        """How many times its current work the pool could do in the window."""
        busy = self.capped_busy_ms if capped else self.base_busy_ms
        return self.load.window_ms / busy if busy > 0 else math.inf

    def as_dict(self) -> dict[str, Any]:
        return {
            "load": self.load.as_dict(),
            "avg_power_w": self.avg_power_w,
            "base_busy_ms": self.base_busy_ms,
            "capped_busy_ms": self.capped_busy_ms,
            "stretch": dict(self.stretch),
            "solution": self.solution.as_dict(),
        }


def _pool_terms(sol: PowerSolution):
    """Busy time before and after the cap, busy energy and the stretch per kind of one GPU's solution."""
    busy = [r for r in sol.phases if r.name != "idle"]
    stretch = {}
    for kind in SERVING_PHASES:
        rs = [r for r in busy if r.name.startswith(kind + "-")]
        base = sum(r.base_time_ms for r in rs)
        stretch[kind] = sum(r.time_ms for r in rs) / base if base > 0 else 1.0
    return (
        sum(r.base_time_ms for r in busy),
        sum(r.time_ms for r in busy),
        sum(r.energy_j for r in busy),
        stretch,
    )


def _solve_pool(model, load: PoolLoad, phases, cap_w, cap_mode, s0, idle_w) -> PoolPower:
    sol = model.solve(phases, cap_w=cap_w, cap_mode=cap_mode, base_clock_fraction=s0)
    base_busy_ms, capped_busy_ms, busy_energy_j, stretch = _pool_terms(sol)
    # Idle time absorbs a stretched busy period until there is none left; past
    # that the pool falls behind.
    window_ms = max(load.window_ms, capped_busy_ms)
    idle_j = idle_w * max(0.0, window_ms - capped_busy_ms) / 1000.0
    avg = (busy_energy_j + idle_j) * 1000.0 / window_ms if window_ms > 0 else idle_w
    return PoolPower(load, sol, avg, base_busy_ms, capped_busy_ms, stretch)


# Replicas of one GPU differ independently; this many representative GPUs stand for a pool of them.
_MAX_REPLICA_UNITS = 16


def pool_units(fleet: FleetConfig, load: PoolLoad, profile: GPUPowerProfile) -> list[GPUUnit]:
    """The GPUs that stand for one pool: one replica's GPUs, or representative single-GPU replicas."""
    if fleet.units or fleet.unit_clocks_mhz:
        return fleet.group_units(load.group_gpus, profile.alpha, profile.tbp_w - profile.idle_w)
    n = load.group_gpus if load.group_gpus > 1 else min(max(load.gpus, 1), _MAX_REPLICA_UNITS)
    return rebase_units(
        units_from_spread(fleet.clocked_power_spread, n, fleet.thermal), fleet.reference
    )


def _solve_pool_fleet(
    fleet: FleetConfig, profile: GPUPowerProfile, load: PoolLoad, phases, cap_w, cap_mode, s0
) -> PoolPower:
    """One pool whose GPUs differ in clocked power, static power and cooling.

    A replica that spans several GPUs steps at the pace of its slowest GPU; the others wait, busy but doing no
    work.  Single-GPU replicas each run at their own pace and the pool delivers the mean of their rates.  A GPU
    with a thermal path is also held to the average power it can sustain over the window, idle time included.
    """
    units = pool_units(fleet, load, profile)
    models = [ParametricPowerModel(u.profile(profile)) for u in units]
    sols = []
    for u, m in zip(units, models):
        limit = u.thermal.sustainable_power_w if u.thermal else None
        sols.append(
            m.solve(
                phases,
                cap_w=cap_w,
                cap_mode=cap_mode,
                base_clock_fraction=s0,
                average_limit_w=limit if limit is not None and math.isfinite(limit) else None,
            )
        )
    terms = [_pool_terms(s) for s in sols]
    base_busy_ms = terms[0][0]
    synchronous = load.group_gpus > 1
    if synchronous:
        slowest = max(range(len(units)), key=lambda i: terms[i][1])
        capped_busy_ms, stretch, rep = terms[slowest][1], terms[slowest][3], sols[slowest]
    else:
        # Mean rate over the replicas: harmonic mean of their busy times.
        rate = sum(base_busy_ms / t[1] for t in terms if t[1] > 0) / len(terms)
        capped_busy_ms = base_busy_ms / rate if rate > 0 else base_busy_ms
        stretch = {}
        for kind in SERVING_PHASES:
            inv = sum(1.0 / t[3][kind] for t in terms) / len(terms)
            stretch[kind] = 1.0 / inv if inv > 0 else 1.0
        rep = sorted(sols, key=lambda s: s.iteration_ms)[len(sols) // 2]
    wait = Phase("wait", 1.0, busy=fleet.wait_busy, clock_sensitivity=0.0)
    powers = []
    for m, sol, t in zip(models, sols, terms):
        own_busy_ms, busy_j = t[1], t[2]
        # In a replica that spans GPUs, a GPU that is done early waits for the slowest one.
        wait_ms = max(0.0, capped_busy_ms - own_busy_ms) if synchronous else 0.0
        s = sol.effective_clock_fraction
        wait_j = m.phase_power_w(wait, s, s) * wait_ms / 1000.0
        window_ms = max(load.window_ms, own_busy_ms + wait_ms)
        idle_j = m.profile.idle_w * max(0.0, window_ms - own_busy_ms - wait_ms) / 1000.0
        powers.append(
            (busy_j + wait_j + idle_j) * 1000.0 / window_ms if window_ms > 0 else m.profile.idle_w
        )
    avg = sum(powers) / len(powers)
    limited = sum(1 for s in sols if s.average_limited)
    if limited:
        rep = replace(
            rep,
            warnings=list(rep.warnings)
            + [
                f"{load.name}: {limited} of {len(units)} GPUs are limited by temperature, not by the cap"
            ],
        )
    return PoolPower(load, rep, avg, base_busy_ms, capped_busy_ms, stretch)


@dataclass
class ServingPowerReport:
    profile: GPUPowerProfile
    footprints: dict[str, WorkloadFootprint]
    pools: list[PoolPower]
    cap_w: float
    cap_mode: str
    ttft_ms: float
    itl_ms: float
    decode_tps: float
    total_tps: float
    infra: InfraConfig
    capacity: list[dict[str, Any]] = field(default_factory=list)
    cost: CostModel = field(default_factory=CostModel)
    cap_sweep: list[dict[str, Any]] = field(default_factory=list)

    @property
    def num_gpus(self) -> int:
        return sum(p.load.gpus for p in self.pools)

    def _fleet_avg(self, attr: str) -> float:
        gpus = self.num_gpus
        if not gpus:
            return 0.0
        return sum(p.load.gpus * attr_of(p, attr) for p in self.pools) / gpus

    @property
    def avg_power_w(self) -> float:
        return self._fleet_avg("avg_power_w")

    @property
    def uncapped_avg_power_w(self) -> float:
        return self._fleet_avg("solution.uncapped_avg_power_w")

    @property
    def peak_phase_power_w(self) -> float:
        return max((p.solution.peak_phase_power_w for p in self.pools), default=0.0)

    def _headroom(self, capped: bool) -> float:
        h = min((p.headroom(capped) for p in self.pools), default=1.0)
        return h if math.isfinite(h) else 1.0

    def _offered(self) -> float | None:
        fracs = [p.load.offered_fraction for p in self.pools if p.load.offered_fraction is not None]
        return min(fracs) if fracs else None

    @property
    def load_fraction(self) -> float:
        """Share of the uncapped capacity the offered load uses (1 = saturated)."""
        offered = self._offered()
        if offered is not None:
            return min(1.0, offered)
        return min(1.0, 1.0 / self._headroom(False))

    @property
    def slowdown(self) -> float:
        """How much the cap shrinks the deployment's serving capacity."""
        return max(1.0, self._headroom(False) / self._headroom(True))

    @property
    def delivered_fraction(self) -> float:
        """Share of the uncapped capacity actually served under the cap."""
        if self._offered() is not None:
            return self.load_fraction * min(1.0, self._headroom(True))
        return min(self.load_fraction, 1.0 / self._headroom(False) * self._headroom(True))

    def _gpus_doing(self, kind: str) -> int:
        return sum(p.load.gpus for p in self.pools if getattr(p.load, f"{kind}_ms") > 0)

    def stretch(self, kind: str) -> float:
        owners = [p for p in self.pools if getattr(p.load, f"{kind}_ms") > 0]
        return max((p.stretch[kind] for p in owners), default=1.0)

    @property
    def feasible(self) -> bool:
        return all(p.solution.feasible for p in self.pools)

    @property
    def warnings(self) -> list[str]:
        return [f"{p.load.name}: {w}" for p in self.pools for w in p.solution.warnings]

    @property
    def effective_clock_mhz(self) -> float:
        num = den = 0.0
        for p in self.pools:
            for r in p.solution.phases:
                if r.name != "idle":
                    num += p.load.gpus * r.clock_fraction * r.time_ms
                    den += p.load.gpus * r.time_ms
        frac = num / den if den > 0 else 1.0
        return frac * self.profile.peak_clock_mhz

    @property
    def capped_decode_tps(self) -> float:
        """Decode capacity under the cap (the projection reports capacity)."""
        return self.decode_tps / self.slowdown

    @property
    def capped_total_tps(self) -> float:
        return self.total_tps / self.slowdown

    @property
    def capped_decode_tps_per_gpu(self) -> float:
        gpus = self._gpus_doing("decode") or self.num_gpus
        return self.capped_decode_tps / gpus if gpus else 0.0

    @property
    def capped_total_tps_per_gpu(self) -> float:
        return self.capped_total_tps / self.num_gpus if self.num_gpus else 0.0

    @property
    def delivered_decode_tps(self) -> float:
        return self.decode_tps * self.delivered_fraction

    @property
    def delivered_total_tps(self) -> float:
        return self.total_tps * self.delivered_fraction

    @property
    def capped_ttft_ms(self) -> float:
        return self.ttft_ms * self.stretch("prefill")

    @property
    def capped_itl_ms(self) -> float:
        return self.itl_ms * self.stretch("decode")

    def _joules_per(self, tps: float) -> float:
        return self.avg_power_w * self.num_gpus / tps if tps > 0 else 0.0

    @property
    def joules_per_output_token(self) -> float:
        return self._joules_per(self.delivered_decode_tps)

    @property
    def joules_per_total_token(self) -> float:
        return self._joules_per(self.delivered_total_tps)

    @property
    def tokens_per_joule_per_gpu(self) -> float:
        p = self.avg_power_w * self.num_gpus
        return self.delivered_total_tps / p if p > 0 else 0.0

    @property
    def delivered_output_tps_per_gpu(self) -> float:
        """Generated tokens per second per GPU of the deployment, under the cap."""
        return self.delivered_decode_tps / self.num_gpus if self.num_gpus else 0.0

    def efficiency(self) -> dict[str, float | None]:
        return self.cost.metrics(self.delivered_output_tps_per_gpu, self.avg_power_w)

    @property
    def num_nodes(self) -> int:
        return max(1, math.ceil(self.num_gpus / max(1, self.infra.gpus_per_node)))

    def cluster(self):
        return cluster_power(self.num_nodes, self.avg_power_w, self.infra)

    def as_dict(self) -> dict[str, Any]:
        return {
            "gpu_arch": self.profile.name,
            "profile_source": self.profile.source,
            "tbp_w": self.profile.tbp_w,
            "scope": SCOPE,
            "cap_w": self.cap_w,
            "cap_mode": self.cap_mode,
            "num_gpus": self.num_gpus,
            "footprints": {k: v.as_dict() for k, v in self.footprints.items()},
            "pools": [p.as_dict() for p in self.pools],
            "uncapped_avg_power_w": self.uncapped_avg_power_w,
            "avg_power_w": self.avg_power_w,
            "peak_phase_power_w": self.peak_phase_power_w,
            "effective_clock_mhz": self.effective_clock_mhz,
            "slowdown": self.slowdown,
            "load_fraction": self.load_fraction,
            "delivered_fraction": self.delivered_fraction,
            "prefill_stretch": self.stretch("prefill"),
            "decode_stretch": self.stretch("decode"),
            "capped_ttft_ms": self.capped_ttft_ms,
            "capped_itl_ms": self.capped_itl_ms,
            "capped_decode_tps_per_gpu": self.capped_decode_tps_per_gpu,
            "capped_total_tps_per_gpu": self.capped_total_tps_per_gpu,
            "delivered_decode_tps_per_gpu": self.delivered_decode_tps / self.num_gpus
            if self.num_gpus
            else 0.0,
            "joules_per_output_token": self.joules_per_output_token,
            "joules_per_total_token": self.joules_per_total_token,
            "tokens_per_joule_per_gpu": self.tokens_per_joule_per_gpu,
            "feasible": self.feasible,
            "warnings": self.warnings,
            "cluster": self.cluster().as_dict(),
            "capacity": self.capacity,
            "cost": self.cost.as_dict() if self.cost.configured else None,
            "efficiency": self.efficiency(),
            "cap_sweep": self.cap_sweep,
        }

    def print(self) -> None:
        cp = self.cluster()
        print("=" * 100)
        print("[inferasim:Power] Power Projection (serving)")
        print("=" * 100)
        print(
            f"  GPU: {self.profile.name} (TBP {self.profile.tbp_w:.0f} W, peak clock "
            f"{self.profile.peak_clock_mhz:.0f} MHz, profile: {self.profile.source})"
        )
        for kind, fp in self.footprints.items():
            print(
                f"  Footprint {kind} ({fp.source}): matrix util {fp.matrix_utilization:.2f}, "
                f"HBM util {fp.matrix_hbm_utilization:.2f}, clock-bound share "
                f"{fp.matrix_clock_sensitivity:.2f}, non-matrix share {fp.non_matrix_fraction:.2f}"
            )
        for p in self.pools:
            print(
                f"  Pool {p.load.name}: {p.load.gpus} GPU, per GPU per second "
                f"(busy {p.base_busy_ms:.0f} -> {p.capped_busy_ms:.0f} ms, "
                f"avg {p.avg_power_w:.1f} W):"
            )
            for r in p.solution.phases:
                flag = " [capped]" if r.capped else ""
                print(
                    f"    {r.name:<15s} {r.base_time_ms:8.1f} ms -> {r.time_ms:8.1f} ms  "
                    f"clock {r.clock_fraction * 100:5.1f}%  {r.power_w:7.1f} W{flag}"
                )
        print(f"  Uncapped Avg Power/GPU:          {self.uncapped_avg_power_w:.1f} W")
        print(f"  Power Cap/GPU:                   {self.cap_w:.0f} W ({self.cap_mode})")
        print(
            f"  Avg Power/GPU:                   {self.avg_power_w:.1f} W "
            f"(peak phase {self.peak_phase_power_w:.1f} W)"
        )
        print(f"  Effective Clock:                 {self.effective_clock_mhz:.0f} MHz")
        print(
            f"  Power-Capped Slowdown:           {self.slowdown:.3f}x "
            f"(prefill {self.stretch('prefill'):.3f}x, decode {self.stretch('decode'):.3f}x)"
        )
        print(f"  Power-Capped TTFT:               {self.capped_ttft_ms:.2f} ms")
        print(f"  Power-Capped ITL:                {self.capped_itl_ms:.2f} ms")
        print(
            f"  Power-Capped Decode Throughput / GPU: {self.capped_decode_tps_per_gpu:.1f} tok/s/gpu"
        )
        print(
            f"  Power-Capped Total Throughput / GPU:  {self.capped_total_tps_per_gpu:.1f} tok/s/gpu"
        )
        if self.load_fraction < 0.999:
            print(
                f"  Offered load: {self.load_fraction * 100:.0f}% of capacity "
                f"({self.delivered_fraction * 100:.0f}% served under the cap)"
            )
        print(f"  Energy / Output Token (GPU):     {self.joules_per_output_token:.4f} J")
        print(f"  Energy / Total Token (GPU):      {self.joules_per_total_token:.4f} J")
        print(f"  Tokens/J/GPU:                    {self.tokens_per_joule_per_gpu:.3f}")
        if self.cost.configured:
            eff = self.efficiency()
            print(
                f"  Cost/GPU-hour: ${eff['gpu_hour_usd']:.4f} (energy {eff['energy_share'] * 100:.1f}%) | "
                f"Output Tokens/$: {eff['tokens_per_dollar']:,.0f} | Perf/W/$: "
                f"{eff['perf_per_watt_per_dollar']:.5f}"
            )
        print(
            f"  Node Power: {cp.node['node_w'] / 1000:.2f} kW | Cluster IT Power: "
            f"{cp.it_w / 1000:.1f} kW ({cp.num_nodes} nodes, {cp.switches} switches) | "
            f"Facility Power: {cp.facility_w / 1000:.1f} kW (PUE {self.infra.pue:.2f})"
        )
        if cp.racks is not None:
            print(f"  Racks @ {self.infra.rack_power_kw:.0f} kW: {cp.racks}")
        print(f"  Power Feasible: {'yes' if self.feasible else 'no'}")
        for w in self.warnings:
            print(f"  WARNING: {w}")
        print(f"  Scope: {SCOPE}")
        if self.capacity:
            print("  Capacity plan (fixed power budget):")
            print(
                f"    {'cap W':>7s} {'tok/s/GPU':>11s} {'avg W':>7s} {'nodes':>6s} {'GPUs':>6s} "
                f"{'cluster tok/s':>15s} {'run MW':>7s} {'tok/kWh':>12s}"
            )
            for o in self.capacity:
                print(
                    f"    {o['gpu_cap_w']:7.0f} {o['tokens_per_s_per_gpu']:11,.0f} "
                    f"{o['avg_gpu_power_w']:7.0f} {o['num_nodes']:6d} {o['num_gpus']:6d} "
                    f"{o['cluster_tokens_per_s']:15,.0f} {o['facility_w'] / 1e6:7.3f} "
                    f"{o['tokens_per_kwh']:12,.0f}"
                )
            best = max(self.capacity, key=lambda o: o["cluster_tokens_per_s"])
            print(
                f"  Best cap under budget: {best['gpu_cap_w']:.0f} W/GPU -> "
                f"{best['cluster_tokens_per_s']:,.0f} tokens/s"
            )
        if self.cap_sweep:
            print("  Power cap sweep (per GPU, output tokens):")
            for row in self.cap_sweep:
                print(format_sweep_row(row, prefix="    "))
        print("=" * 100)


def attr_of(obj: Any, dotted: str) -> float:
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return float(obj)


def _total_tps(perf: Any, inference_config: Any) -> float:
    req = inference_config.request_config
    out = max(1, int(req.output_seq_len))
    return (
        float(perf.decode_throughput_tps) * (int(req.input_seq_len) + int(req.output_seq_len)) / out
    )


def project_serving_power(
    perf: Any,
    inference_config: Any,
    gpu_arch: str | None = None,
    config: PowerConfig | None = None,
    footprints: dict[str, WorkloadFootprint] | None = None,
    cap_w: float | None = None,
    cap_mode: str | None = None,
    base_clock_mhz: float | None = None,
    gpus_per_node: int | None = None,
    cap_sweep_w: list[float] | None = None,
    hardware_calibration: dict[str, Any] | None = None,
) -> ServingPowerReport | None:
    """Per-GPU power of a serving projection under the cap, rolled up to the cluster.

    ``hardware_calibration`` is a benchmark's calibration payload; with ``power.fleet.from_calibration`` its
    per-GPU clocks describe how the GPUs differ.
    """
    config = config or PowerConfig()
    arch = config.gpu_arch or gpu_arch
    profile = resolve_power_profile(arch, config.profile_files, config.profile_overrides)
    if profile is None:
        print(
            f"[inferasim:Power] No power profile for '{arch}'. Give tbp_w and peak_clock_mhz "
            f"under power.profile in --power-config, or a profile in "
            f"${{INFERASIM_POWER_PROFILE_DIR}}."
        )
        return None
    fps = {k: WorkloadFootprint.from_dict(v.as_dict()) for k, v in (footprints or {}).items()}
    for kind in SERVING_PHASES:
        fps.setdefault(kind, WorkloadFootprint.from_dict(DEFAULT_FOOTPRINTS[kind].as_dict()))
        override = (config.footprint_overrides or {}).get(kind)
        if override:
            fps[kind] = WorkloadFootprint.from_dict(
                {**fps[kind].as_dict(), **override, "source": "config"}
            )
    model = get_power_model(config.model, profile, {"power": config})
    cap = resolve_cap_w(config, cap_w, profile)
    mode = cap_mode or config.cap_mode
    s0 = min(1.0, float(base_clock_mhz) / profile.peak_clock_mhz) if base_clock_mhz else 1.0
    loads = serving_loads(perf, inference_config, config.collective_latency_us)
    phases = [pool_phases(load, fps) for load in loads]

    fleet = FleetConfig.from_dict(config.fleet)
    # The projection ran at the median GPU's clock, so the reference GPU stays the median one.
    reference = fleet.reference
    if fleet.use_calibration(hardware_calibration):
        fleet.reference = reference
    if fleet.configured and (config.model or "parametric").lower() != "parametric":
        print(
            "[inferasim:Power] WARNING: power.fleet needs the parametric power model; ignoring it."
        )
        fleet = FleetConfig()

    def solve(c: float) -> list[PoolPower]:
        if fleet.configured:
            return [
                _solve_pool_fleet(fleet, profile, load, ph, c, mode, s0)
                for load, ph in zip(loads, phases)
            ]
        return [
            _solve_pool(model, load, ph, c, mode, s0, profile.idle_w)
            for load, ph in zip(loads, phases)
        ]

    per_node = int(gpus_per_node or os.getenv("GPUS_PER_NODE", 8) or 8)
    infra = InfraConfig.from_dict(config.infrastructure, gpus_per_node=per_node)
    report = ServingPowerReport(
        profile=profile,
        footprints=fps,
        pools=solve(cap),
        cap_w=cap,
        cap_mode=mode,
        ttft_ms=float(perf.ttft_ms),
        itl_ms=float(perf.itl_ms),
        decode_tps=float(perf.decode_throughput_tps),
        total_tps=_total_tps(perf, inference_config),
        infra=infra,
        cost=CostModel.from_dict(config.cost, pue=infra.pue),
    )

    sweep_caps = list(cap_sweep_w or config.cap_sweep_w or [])
    if sweep_caps:

        def at_sweep_cap(c: float) -> dict[str, Any]:
            r = ServingPowerReport(
                **{**report.__dict__, "pools": solve(c), "capacity": [], "cap_w": c}
            )
            return {
                "tokens_per_s_per_gpu": r.delivered_output_tps_per_gpu,
                "avg_power_w": r.avg_power_w,
                "feasible": r.feasible,
                "first_token_ms": r.capped_ttft_ms,
                "step_ms": r.capped_itl_ms,
            }

        report.cap_sweep = cap_sweep(sweep_caps, at_sweep_cap, report.cost)

    cap_cfg = config.capacity or {}
    budget_kw = cap_cfg.get("facility_power_kw") or cap_cfg.get("it_power_kw")
    if budget_kw:
        caps = cap_cfg.get("caps_w") or [profile.tbp_w * f for f in (1.0, 0.9, 0.8, 0.7, 0.6)]

        def at_cap(c: float) -> dict[str, float]:
            r = ServingPowerReport(**{**report.__dict__, "pools": solve(c), "capacity": []})
            return {
                "tokens_per_s_per_gpu": r.capped_total_tps_per_gpu,
                "avg_power_w": r.avg_power_w,
            }

        options = capacity_plan(
            budget_w=float(budget_kw) * 1000.0,
            caps_w=[float(c) for c in caps],
            throughput_at_cap=at_cap,
            cfg=infra,
            budget_is_facility=bool(cap_cfg.get("facility_power_kw")),
            max_nodes=cap_cfg.get("max_nodes"),
            node_multiple=int(cap_cfg.get("node_multiple", 1) or 1),
        )
        report.capacity = [o.as_dict() for o in options]
    return report
