###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################

"""Serving deployments planned against a power budget.

A budget-limited site does not ask which configuration is fastest per GPU; it asks how to spend a fixed number of
watts. Prefill is compute-bound and runs at the power limit, decode streams memory and draws well below it, so the
same budget buys different deployments depending on how GPUs are split between the two pools, which parallelism and
batch each pool runs, and how much power each pool's GPUs are allowed.

The planner works on :class:`PoolPoint`: one pool configuration at one per-GPU cap, with the rate one replica sustains
fully busy, its latency, and its power. The serving projector and the power model produce them (one projection per
configuration, one power solve per cap). :func:`plan` then chooses the configuration, cap and replica count of each
pool to maximize the output-token rate that meets the TTFT and TPOT objectives, with every GPU provisioned at its cap
and the host, network and power-supply losses included. :func:`evaluate` prices a fixed deployment the same way, so a
power-unaware deployment under a uniform firmware cap can be compared with the plan on equal terms.

Queueing at the prefill pool is approximated as M/D/1 on the per-request service time; a prefill pool is never
planned above ``max_prefill_utilization``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .cost import CostModel
from .infrastructure import InfraConfig, cluster_power

OBJECTIVES = ("goodput", "tokens_per_joule", "tokens_per_usd")


@dataclass(frozen=True)
class PoolPoint:
    """One pool configuration at one per-GPU cap, per replica, fully busy."""

    role: str  # "prefill" or "decode"
    config: str
    gpus: int  # per replica
    cap_w: float
    rate_tps: float  # prompt tokens/s (prefill) or output tokens/s (decode)
    latency_ms: float  # prefill: service time of one request; decode: time per output token
    busy_w: float  # per-GPU average power while busy
    idle_w: float
    clock_fraction: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Deployment:
    prefill: PoolPoint
    decode: PoolPoint
    prefill_replicas: int
    decode_replicas: int
    goodput_tps: float = 0.0  # output tokens/s within the objectives
    throughput_tps: float = (
        0.0  # output tokens/s the pools sustain, whether or not the objectives hold
    )
    tokens_per_usd: float = 0.0
    prefill_utilization: float = 0.0
    ttft_ms: float = math.inf
    tpot_ms: float = math.inf
    provisioned_it_w: float = 0.0
    running_it_w: float = 0.0
    running_gpu_w: float = 0.0
    feasible: bool = False
    reason: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def gpus(self) -> int:
        return self.prefill_replicas * self.prefill.gpus + self.decode_replicas * self.decode.gpus

    @property
    def tokens_per_joule(self) -> float:
        return self.goodput_tps / self.running_it_w if self.running_it_w > 0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k not in ("prefill", "decode")}
        d.update(
            prefill=self.prefill.as_dict(),
            decode=self.decode.as_dict(),
            gpus=self.gpus,
            tokens_per_joule=self.tokens_per_joule,
        )
        return d


def ttft_utilization_limit(service_ms: float, ttft_slo_ms: float, cap: float) -> float:
    """Highest prefill utilization whose M/D/1 TTFT, ``S (1 + u / (2 (1 - u))) ``, meets the objective."""
    if service_ms <= 0 or service_ms > ttft_slo_ms:
        return 0.0
    r = ttft_slo_ms / service_ms - 1.0
    return min(cap, 2.0 * r / (1.0 + 2.0 * r))


def ttft_at(service_ms: float, u: float) -> float:
    return math.inf if u >= 1.0 else service_ms * (1.0 + u / (2.0 * (1.0 - u)))


def it_power_w(gpu_watts: Iterable[tuple[int, float]], infra: InfraConfig) -> float:
    """IT power of GPUs given as (count, watts each), packed onto whole nodes."""
    groups = list(gpu_watts)
    gpus = sum(n for n, _ in groups)
    if gpus <= 0:
        return 0.0
    nodes = math.ceil(gpus / infra.gpus_per_node)
    per_slot = sum(n * w for n, w in groups) / (nodes * infra.gpus_per_node)
    return cluster_power(nodes, per_slot, infra).it_w


def evaluate(
    prefill: PoolPoint,
    decode: PoolPoint,
    prefill_replicas: int,
    decode_replicas: int,
    *,
    isl: int,
    osl: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    infra: InfraConfig,
    budget_w: float | None = None,
    max_prefill_utilization: float = 0.9,
    cost: CostModel | None = None,
) -> Deployment:
    """Goodput, latency and power of a fixed deployment; the output rate is the largest both pools sustain."""
    dep = Deployment(prefill, decode, prefill_replicas, decode_replicas)
    dep.tpot_ms = decode.latency_ms
    if prefill_replicas <= 0 or decode_replicas <= 0:
        dep.reason = "empty pool"
        return dep
    u_lim = ttft_utilization_limit(prefill.latency_ms, ttft_slo_ms, max_prefill_utilization)
    decode_cap = decode_replicas * decode.rate_tps
    prefill_cap = prefill_replicas * prefill.rate_tps * u_lim * osl / isl
    dep.goodput_tps = min(decode_cap, prefill_cap)
    u = (
        dep.goodput_tps * isl / osl / (prefill_replicas * prefill.rate_tps)
        if prefill.rate_tps > 0
        else 1.0
    )
    dep.prefill_utilization = u
    dep.ttft_ms = ttft_at(prefill.latency_ms, u)
    np_g, nd_g = prefill_replicas * prefill.gpus, decode_replicas * decode.gpus
    dep.provisioned_it_w = it_power_w([(np_g, prefill.cap_w), (nd_g, decode.cap_w)], infra)
    p_prefill = prefill.idle_w + u * (prefill.busy_w - prefill.idle_w)
    dep.running_gpu_w = (np_g * p_prefill + nd_g * decode.busy_w) / max(np_g + nd_g, 1)
    dep.running_it_w = it_power_w([(np_g, p_prefill), (nd_g, decode.busy_w)], infra)
    if decode.latency_ms > tpot_slo_ms:
        dep.reason = f"TPOT {decode.latency_ms:.1f} ms over {tpot_slo_ms:g} ms"
    elif u_lim <= 0:
        dep.reason = f"prefill service {prefill.latency_ms:.0f} ms over the TTFT objective"
    elif budget_w is not None and dep.provisioned_it_w > budget_w * (1 + 1e-9):
        dep.reason = f"provisioned {dep.provisioned_it_w / 1e3:.1f} kW over the {budget_w / 1e3:.1f} kW budget"
    else:
        dep.feasible = True
    dep.throughput_tps = dep.goodput_tps
    if not dep.feasible:
        dep.goodput_tps = 0.0
    if cost is not None and cost.configured and dep.gpus:
        per_hour = dep.gpus * cost.per_gpu_hour_usd(dep.running_gpu_w)
        dep.tokens_per_usd = dep.goodput_tps * 3600.0 / per_hour if per_hour > 0 else 0.0
    return dep


def plan(
    prefill_points: Sequence[PoolPoint],
    decode_points: Sequence[PoolPoint],
    *,
    isl: int,
    osl: int,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    budget_w: float,
    infra: InfraConfig,
    max_gpus: int | None = None,
    max_prefill_utilization: float = 0.9,
    objective: str = "goodput",
    cost: CostModel | None = None,
) -> Deployment | None:
    """Best deployment within the budget (and the fleet, if ``max_gpus``) over every pool point pair.

    For a pair, the decode pool sets the output rate and the prefill pool is the smallest that feeds it within the
    TTFT objective. For goodput the decode replica count is the largest that fits; for tokens per joule or per dollar,
    smaller pools are scored too, since the best rate per watt or per dollar need not use the whole budget. Ties go
    to the higher goodput, then to the higher provisioned GPU power, so a cap the model predicts to be free is not
    taken unless the budget needs it.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if objective == "tokens_per_usd" and (cost is None or not cost.configured):
        raise ValueError("tokens_per_usd needs a configured cost model")
    best: Deployment | None = None

    def score(a: Deployment) -> tuple[float, float, float]:
        provisioned = (
            a.prefill_replicas * a.prefill.gpus * a.prefill.cap_w
            + a.decode_replicas * a.decode.gpus * a.decode.cap_w
        )
        return (
            {
                "goodput": a.goodput_tps,
                "tokens_per_joule": a.tokens_per_joule,
                "tokens_per_usd": a.tokens_per_usd,
            }[objective],
            a.goodput_tps,
            provisioned,
        )

    def better(a: Deployment, b: Deployment | None) -> bool:
        return b is None or score(a) > score(b)

    decodes = [d for d in decode_points if d.latency_ms <= tpot_slo_ms and d.rate_tps > 0]
    prefills = []
    for p in prefill_points:
        u_lim = ttft_utilization_limit(p.latency_ms, ttft_slo_ms, max_prefill_utilization)
        if u_lim > 0 and p.rate_tps > 0:
            prefills.append(
                (p, p.rate_tps * u_lim * osl / isl)
            )  # output tokens/s one replica can feed

    def largest(ok) -> int:
        """Largest n >= 1 with ok(n), for ok monotone decreasing; 0 if ok(1) fails."""
        if not ok(1):
            return 0
        lo, hi = 1, 2
        while ok(hi):
            lo, hi = hi, hi * 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
        return lo

    for d in decodes:
        for p, feed in prefills:
            # The closures below are used only inside this iteration; the defaults bind its pair of points.
            def fits(npr: int, n_dec: int, p: PoolPoint = p, d: PoolPoint = d) -> bool:
                if max_gpus is not None and npr * p.gpus + n_dec * d.gpus > max_gpus:
                    return False
                return (
                    it_power_w([(npr * p.gpus, p.cap_w), (n_dec * d.gpus, d.cap_w)], infra)
                    <= budget_w
                )

            def nd_max(npr: int, fits=fits) -> int:
                return largest(lambda n_dec: fits(npr, n_dec))

            # Goodput is min(nd * decode rate, npr * feed) with nd the largest decode pool that fits beside npr
            # prefill replicas: the first term falls with npr and the second rises, so the best npr is at the
            # crossing.
            np_star = largest(
                lambda npr, nd_max=nd_max, feed=feed, d=d: (
                    nd_max(npr) > 0 and npr * feed <= nd_max(npr) * d.rate_tps
                )
            )
            pairs = {(n, nd_max(n)) for n in (np_star, np_star + 1, max(np_star, 1)) if n >= 1}
            pairs = {(n, m) for n, m in pairs if m >= 1}
            if not pairs:
                continue
            if objective != "goodput":
                n0, m0 = max(pairs, key=lambda x: min(x[1] * d.rate_tps, x[0] * feed))
                for k in range(1, 8):
                    nd = max(1, m0 * k // 8)
                    pairs.add((math.ceil(nd * d.rate_tps / feed - 1e-9), nd))
            for npr, nd in pairs:
                dep = evaluate(
                    p,
                    d,
                    npr,
                    nd,
                    isl=isl,
                    osl=osl,
                    ttft_slo_ms=ttft_slo_ms,
                    tpot_slo_ms=tpot_slo_ms,
                    infra=infra,
                    budget_w=budget_w,
                    max_prefill_utilization=max_prefill_utilization,
                    cost=cost,
                )
                if dep.feasible and better(dep, best):
                    best = dep
    return best


def uniform_cap_for(budget_w: float, gpus: int, infra: InfraConfig, lo: float, hi: float) -> float:
    """Highest per-GPU cap in [lo, hi] at which ``gpus`` GPUs provisioned at the cap fit the budget."""
    if it_power_w([(gpus, lo)], infra) > budget_w:
        return lo
    if it_power_w([(gpus, hi)], infra) <= budget_w:
        return hi
    a, b = lo, hi
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if it_power_w([(gpus, m)], infra) <= budget_w else (a, m)
    return a
