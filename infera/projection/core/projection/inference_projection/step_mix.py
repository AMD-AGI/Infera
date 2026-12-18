###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A replay's step mix: record it once, re-derive any deployment's kernels from it.

A DES replay decides two things: which steps run (how many sequences each
carries and how far back they attend), and how long each takes. The kernels a
step launches, and their shapes, follow from the first and the deployment
alone. So a step mix, the replay's distinct step compositions with their
counts, is enough to report every kernel for another tensor, expert or
pipeline split, other weight, KV or activation dtypes, another drafter or
another GPU, without replaying the trace again.

Each step also keeps the key the DES's cost kernel priced it by, so the mix can
be re-priced under the new deployment: the same steps, charged what the new
configuration's cost model charges them. That gives an end-to-end estimate
without a replay, and, with measured kernel speedups
(:mod:`kernel_speedups`), an estimate of what they buy end to end.

Reuse is exact when the schedule could not have changed: the same workload,
scheduler limits and speculation, a closed loop with no think time (a client's
next request waits on completions, not on the clock), and a KV pool that still
holds what the replay kept resident. :func:`check` says which of these hold.
An open-loop replay's steps interleave with arrivals, so a deployment that is
much faster or slower would have batched differently; :func:`check` reports
how much the step time moved.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass, field

from . import gemm_shapes
from . import kernel_shapes as ks
from . import layer_plan as lp

SCHEMA = "inferasim.step_mix"
VERSION = 1

# Fields that set the schedule itself. A change to any of them means the
# replay's steps are not the steps the new deployment would run.
SCHEDULE_KEYS = (
    "input_len",
    "output_len",
    "max_concurrency",
    "max_num_batched_tokens",
    "chunked_prefill_size",
    "arrival",
    "request_rate",
    "num_requests",
    "seed",
    "warmup_frac",
    "burstiness",
    "range_ratio",
    "workload",
    "think_ms",
    "prefix",
    "spec",
    "disaggregated",
    "kv_pool",
    "block_size",
)


# ── the recorded schedule ───────────────────────────────────────────────────


def _file_digest(path: str | None) -> str | None:
    if not path:
        return None
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return None


def _spec(projector) -> list:
    req = projector.cfg.request_config
    k = int(getattr(req, "speculative_num_tokens", 0) or 0)
    rates = None
    sched = getattr(projector, "speculative_schedule", None)
    if callable(sched):
        try:
            got = sched()
        except Exception:
            got = None
        if got is not None:
            k, rates = got
    if k <= 0:
        return [0, None]
    if rates is None:
        rates = [float(getattr(req, "speculative_acceptance_rate", 0.0) or 0.0)]
    return [int(k), [round(float(r), 6) for r in rates]]


# Set by the replay's own flags. Re-deriving a mix inherits them: the mix is that replay.
REPLAY_KEYS = (
    "arrival",
    "num_requests",
    "seed",
    "warmup_frac",
    "burstiness",
    "range_ratio",
    "workload",
    "think_ms",
    "prefix",
    "kv_pool",
    "block_size",
)


def schedule_of(cfg, args, projector, replay: dict | None = None) -> dict:
    """What decided the replay's steps, as the CLI and config gave it.

    With ``replay`` (a mix's recorded schedule) the replay's own settings are
    taken from it, and only what the deployment's config decides is read here.
    """
    req = cfg.request_config
    closed = bool(getattr(args, "des_closed_loop", False))
    arrival = "closed" if closed else (getattr(req, "arrival_model", "closed") or "closed")
    trace = getattr(args, "des_mooncake_trace", None)
    workload = getattr(args, "des_workload_file", None)
    if trace or workload:
        arrival = "trace"
    split = getattr(cfg, "disaggregation_config", None)
    disagg = None
    if getattr(split, "enabled", False):
        disagg = {
            k: getattr(split, k, None)
            for k in ("prefill_replicas", "decode_replicas")
            if getattr(split, k, None) is not None
        } or {"enabled": True}
    sched = {
        "input_len": int(req.input_seq_len),
        "output_len": int(req.output_seq_len),
        "max_concurrency": int(req.resolved_max_concurrency()),
        "max_num_batched_tokens": int(req.max_num_batched_tokens or 0),
        "chunked_prefill_size": int(req.chunked_prefill_size or 0),
        "arrival": arrival,
        "request_rate": float(req.request_rate or 0.0) if arrival != "closed" else 0.0,
        "num_requests": int(getattr(args, "des_num_requests", 400) or 400),
        "seed": int(getattr(args, "des_seed", 0) or 0),
        "warmup_frac": float(getattr(args, "des_warmup_frac", 0.1) or 0.0),
        "burstiness": float(getattr(args, "des_burstiness", 1.0) or 1.0),
        "range_ratio": float(getattr(args, "des_range_ratio", 1.0) or 1.0),
        "workload": _file_digest(trace or workload),
        "think_ms": float(getattr(args, "des_client_think_ms", 0.0) or 0.0),
        "prefix": [
            int(getattr(args, "des_num_prefixes", 0) or 0),
            int(getattr(args, "des_prefix_len", 0) or 0),
            float(getattr(args, "des_prefix_zipf", 0.0) or 0.0),
        ],
        "spec": _spec(projector),
        "disaggregated": disagg,
        "kv_pool": "memory"
        if getattr(args, "des_kv_pool_from_memory", False)
        else int(getattr(args, "des_kv_cache_tokens", 0) or 0),
        "block_size": int(getattr(args, "des_block_size", 0) or 0),
    }
    if replay is not None:
        sched.update({k: replay.get(k) for k in REPLAY_KEYS if k in replay})
        if sched.get("arrival") == "closed":
            sched["request_rate"] = 0.0
    return sched


def deployment_of(cfg, args=None) -> dict:
    """What the kernels' shapes depend on, for the record (not for reuse checks)."""
    mc, mp, req = cfg.model_config, cfg.model_parallel_config, cfg.request_config
    tp, atp, dp, ep, dcp = ks._ranks(mp)
    return {
        "model": getattr(mc, "model_name", None) or os.environ.get("INFERASIM_MODEL"),
        "num_layers": int(mc.num_layers),
        "hidden_size": int(mc.hidden_size),
        "tp": tp,
        "attention_dp": dp,
        "ep": ep,
        "pp": int(getattr(mp, "pipeline_model_parallel_size", 1) or 1),
        "dcp": dcp,
        "kv_cache_dtype": ks._kv_dtype(cfg),
        "linear_weight_dtype": gemm_shapes._weight_dtype(cfg, "linear_weight_dtype"),
        "moe_expert_dtype": gemm_shapes._weight_dtype(cfg, "moe_expert_dtype"),
        "act_quant_dtype": ks._act_quant_dtype(cfg),
        "serving_engine": getattr(req, "serving_engine", None),
        "cudagraph_mode": getattr(req, "cudagraph_mode", None),
        "gpu_arch": getattr(args, "gpu_arch", None) if args is not None else None,
        "window": list(lp.window_of(cfg)),
        "decode_window_capped": bool(getattr(mc, "sink_window_decode_capped", False)),
    }


# ── the mix ─────────────────────────────────────────────────────────────────


def _seqs(s: ks.Seqs | None):
    return None if s is None else [s.n, s.q, s.max_q, s.max_kv, s.mean_kv]


def _unseqs(v) -> ks.Seqs | None:
    return None if v is None else ks.Seqs(*(int(x) for x in v))


@dataclass
class Pool:
    q_len: int = 1
    dpa_spread: bool = False
    window: tuple[int, float] = (0, 0.0)
    capped: bool = False
    # (step, cost key) -> count, and the recorded price of each cost key.
    priced: Counter = field(default_factory=Counter)
    recorded_ms: dict = field(default_factory=dict)

    @property
    def num_steps(self) -> int:
        return sum(self.priced.values())


@dataclass
class Mix:
    pools: dict[str, Pool]
    schedule: dict
    deployment: dict
    des: dict
    path: str | None = None

    @property
    def num_steps(self) -> int:
        return sum(p.num_steps for p in self.pools.values())


def _cost_kernel(projector, pool: str, meta: Pool):
    from .des import _CostKernel

    return _CostKernel(projector, meta.q_len, dpa_spread=meta.dpa_spread, pool=pool)


def price(kernel, cost) -> float | None:
    """What ``kernel`` (a DES cost kernel) charges a step recorded as ``cost``."""
    if not cost:
        return None
    with gemm_shapes.paused():
        if cost[0] == "decode":
            return float(kernel.decode_step_ms(int(cost[1]), int(cost[2])))
        if cost[0] == "mixed":
            nd, tok, ctx, pkv, reqs = (int(x) for x in cost[1:6])
            return float(kernel.mixed_step_ms(nd, tok, ctx, pkv, reqs))
    return None


def from_trace(
    trace: ks.KernelTrace, projectors: dict, schedule: dict, deployment: dict, des: dict
):
    """The step mix a :class:`kernel_shapes.KernelTrace` recorded, priced as it ran."""
    pools = {}
    for name, priced in trace._priced.items():
        meta = trace._pool_meta.get(name, {})
        cfg = trace._cfgs[name]
        p = Pool(
            q_len=int(meta.get("q_len", 1)),
            dpa_spread=bool(meta.get("dpa_spread", False)),
            window=lp.window_of(cfg),
            capped=bool(getattr(cfg.model_config, "sink_window_decode_capped", False)),
            priced=Counter(priced),
        )
        proj = projectors.get(name)
        if proj is not None:
            kernel = _cost_kernel(proj, name, p)
            for _, cost in priced:
                if cost and cost not in p.recorded_ms:
                    p.recorded_ms[cost] = price(kernel, cost)
        pools[name] = p
    return Mix(pools, schedule, deployment, des)


def dump(mix: Mix, path: str) -> None:
    pools = {}
    for name, p in mix.pools.items():
        steps = []
        for (step, cost), n in sorted(
            p.priced.items(), key=lambda kv: (-kv[1], kv[0][0].tokens, str(kv[0][1]))
        ):
            steps.append(
                {
                    "count": n,
                    "tokens": step.tokens,
                    "sampled_rows": step.sampled_rows,
                    "decode": _seqs(step.decode),
                    "prefill": _seqs(step.prefill),
                    "decode_window": _seqs(step.decode_window),
                    "cost": list(cost) if cost else None,
                    "ms": None if not cost else p.recorded_ms.get(cost),
                }
            )
        pools[name] = {
            "q_len": p.q_len,
            "dpa_spread": p.dpa_spread,
            "window": list(p.window),
            "decode_window_capped": p.capped,
            "num_steps": p.num_steps,
            "steps": steps,
        }
    doc = {
        "schema": SCHEMA,
        "version": VERSION,
        "schedule": mix.schedule,
        "deployment": mix.deployment,
        "des": mix.des,
        "pools": pools,
    }
    with open(path, "w") as fh:
        json.dump(doc, fh, indent=1)


def load(path: str) -> Mix:
    with open(path) as fh:
        doc = json.load(fh)
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a step mix (schema {doc.get('schema')!r})")
    if int(doc.get("version", 0)) > VERSION:
        raise ValueError(f"{path} is step-mix version {doc['version']}; this reads {VERSION}")
    pools = {}
    for name, raw in doc["pools"].items():
        p = Pool(
            q_len=int(raw.get("q_len", 1)),
            dpa_spread=bool(raw.get("dpa_spread", False)),
            window=tuple(raw.get("window") or (0, 0.0)),
            capped=bool(raw.get("decode_window_capped", False)),
        )
        for s in raw["steps"]:
            step = ks.Step(
                int(s["tokens"]),
                int(s["sampled_rows"]),
                _unseqs(s.get("decode")),
                _unseqs(s.get("prefill")),
                _unseqs(s.get("decode_window")),
            )
            cost = tuple(s["cost"]) if s.get("cost") else None
            p.priced[(step, cost)] += int(s["count"])
            if cost and s.get("ms") is not None:
                p.recorded_ms[cost] = float(s["ms"])
        pools[name] = p
    return Mix(pools, doc.get("schedule", {}), doc.get("deployment", {}), doc.get("des", {}), path)


# ── reuse ───────────────────────────────────────────────────────────────────


def _rewindow(step: ks.Step, cfg) -> ks.Step:
    """The step's windowed decode spans under ``cfg``'s window.

    Exact when the window is the recorded one; otherwise each span is capped
    at the new window from the step's longest and mean spans, which is exact
    when every span is at least the window (the usual case: windows are short
    next to the contexts they slide over).
    """
    w, frac = lp.window_of(cfg)
    capped = w and frac > 0 and getattr(cfg.model_config, "sink_window_decode_capped", False)
    if not capped or step.decode is None:
        return ks.Step(step.tokens, step.sampled_rows, step.decode, step.prefill, None)
    d, cap = step.decode, ks._up(w, ks.KV_BUCKET)
    return ks.Step(
        step.tokens,
        step.sampled_rows,
        d,
        step.prefill,
        ks.Seqs(d.n, d.q, d.max_q, min(d.max_kv, cap), min(d.mean_kv, cap)),
    )


def to_trace(mix: Mix, projectors: dict) -> ks.KernelTrace:
    """A kernel trace of the mix's steps, under each pool's new ``projectors[pool]``."""
    trace = ks.KernelTrace()
    for name, p in mix.pools.items():
        proj = projectors.get(name)
        if proj is None:
            raise ValueError(f"the step mix has pool {name!r}; no projector was given for it")
        trace.bind(name, proj, p.q_len, p.dpa_spread)
        same_window = tuple(lp.window_of(proj.cfg)) == tuple(p.window)
        for (step, cost), n in p.priced.items():
            if not same_window:
                step = _rewindow(step, proj.cfg)
            trace.add_step(name, step, cost, n)
            trace._steps[name][(ks.graph_tokens(proj.cfg, step), step.sampled_rows)] += n
    return trace


@dataclass
class Check:
    exact: bool
    allowed: bool
    reasons: list[str]

    def as_dict(self) -> dict:
        return {"exact": self.exact, "allowed": self.allowed, "reasons": list(self.reasons)}


def _resident_peak(p: Pool) -> int:
    """An upper bound on the KV the replay kept resident in one step (bucketed spans)."""
    peak = 0
    for step, _ in p.priced:
        t = 0
        for s in (step.decode, step.prefill):
            if s is not None:
                t += s.n * s.mean_kv
        peak = max(peak, t)
    return peak


def check(mix: Mix, schedule: dict, kv_capacity: dict | None = None) -> Check:
    """Whether the mix's steps are the steps ``schedule`` would run.

    ``kv_capacity``: per pool, the tokens of KV the new deployment's pool holds
    (0 or missing when the replay's pool was unbounded).
    """
    reasons, allowed, exact = [], True, True
    rec = mix.schedule
    for key in SCHEDULE_KEYS:
        if key in rec and key in schedule and rec[key] != schedule[key]:
            allowed = exact = False
            reasons.append(f"{key} differs: recorded {rec[key]!r}, now {schedule[key]!r}")
    if rec.get("arrival") != "closed":
        exact = False
        reasons.append(
            f"the replay was open-loop ({rec.get('arrival')}): its steps interleave with "
            "arrivals, so a faster or slower deployment would batch differently"
        )
    elif float(rec.get("think_ms") or 0.0) > 0:
        exact = False
        reasons.append(
            "closed-loop clients think between requests, so issue times follow the clock"
        )
    for name, cap in (kv_capacity or {}).items():
        p = mix.pools.get(name)
        if p is None or not cap:
            continue
        peak = _resident_peak(p)
        if peak > cap:
            exact = False
            reasons.append(
                f"{name}: the replay kept up to ~{peak} KV tokens resident; this deployment "
                f"holds {cap}, so it would preempt or admit fewer"
            )
    return Check(exact, allowed, reasons)


@dataclass
class Estimate:
    """The mix re-priced under a deployment, per pool and end to end."""

    pools: dict
    des: dict

    def as_dict(self) -> dict:
        return {"pools": self.pools, "des": self.des}


def reprice(mix: Mix, trace: ks.KernelTrace, projectors: dict, speedups=None) -> Estimate:
    """Charge every recorded step what the new deployment's cost model charges it.

    With ``speedups`` each step is further scaled by how much its own kernels
    got faster (:meth:`kernel_speedups.Speedups.step_factor`).
    """
    pools = {}
    for name, p in mix.pools.items():
        kernel = _cost_kernel(projectors[name], name, p)
        cfg = trace._cfgs[name]
        stages = lp.stage_counts(cfg)
        draft = trace._drafts.get(name)
        prices: dict = {}
        rec = new = base = dec_rec = dec_new = 0.0
        for (step, cost), n in p.priced.items():
            if cost not in prices:
                prices[cost] = price(kernel, cost)
            ms = prices[cost]
            if ms is None:
                continue
            f = _step_factor(trace, name, cfg, stages, draft, step, speedups) if speedups else 1.0
            base += n * ms
            new += n * ms * f
            r = p.recorded_ms.get(cost)
            rec += n * (r if r is not None else ms)
            if step.prefill is None:
                dec_rec += n * (r if r is not None else ms)
                dec_new += n * ms * f
        pools[name] = {
            "steps": p.num_steps,
            "recorded_busy_ms": round(rec, 3),
            "busy_ms": round(base, 3),
            "busy_ms_with_speedups": round(new, 3) if speedups else None,
            "ratio": round(new / rec, 4) if rec else None,
            "decode_ratio": round(dec_new / dec_rec, 4) if dec_rec else None,
        }
    return Estimate(pools, _rescale(mix.des, pools))


def _step_factor(trace, pool, cfg, stages, draft, step, speedups) -> float:
    memo = trace.__dict__.setdefault("_factors", {})
    key = (pool, step)
    if key not in memo:
        memo[key] = speedups.step_factor(_timed(trace, pool, cfg, stages, draft, step))
    return memo[key]


def _timed(trace, pool, cfg, stages, draft, step) -> list:
    """One step's ``(row, us, calls)`` kernels, calibrated, the calibration's engine kernels included."""
    memo = trace.__dict__.setdefault("_timed_steps", {})
    key = (pool, step)
    if key in memo:
        return memo[key]
    timed = []
    for stage, c in enumerate(stages):
        for k, m in ks.step_kernels(cfg, step, c):
            us, _ = trace.time(pool, k)
            timed.append(
                (
                    {
                        "pool": pool,
                        "stage": stage,
                        "kind": k.kind,
                        "op": k.op,
                        "dtype": k.dtype,
                        **dict(k.dims),
                        "floor_us": trace.floor(pool, k),
                        "model_us": trace.estimate(pool, k)[0],
                        "model_source": trace.estimate(pool, k)[1],
                    },
                    us,
                    m,
                )
            )
    if draft is not None and step.decode is not None:
        dpool = f"{pool}/draft"
        for s, m, extra in ks.draft_passes(draft, step.decode):
            for k, c in ks.step_kernels(draft.cfg, s) + extra:
                us, _ = trace.time(dpool, k)
                timed.append(
                    (
                        {
                            "pool": dpool,
                            "kind": k.kind,
                            "op": k.op,
                            "dtype": k.dtype,
                            **dict(k.dims),
                            "floor_us": trace.floor(dpool, k),
                            "model_us": trace.estimate(dpool, k)[0],
                            "model_source": trace.estimate(dpool, k)[1],
                        },
                        us,
                        m * c,
                    )
                )
    cal = getattr(trace, "calibration", None)
    if cal is not None:
        launch = cal.launch_us()
        for row, _, _ in timed:
            row["min_us"] = cal.min_us(row)
            row["launch_us"] = launch
        kernels_us = sum((us or 0.0) * n for _, us, n in timed)
        for e in cal.extras_for(pool):
            timed.append(({"pool": pool, "kind": "engine", "op": e.op}, e.share * kernels_us, 1))
    memo[key] = timed
    return timed


def step_of_cost(cfg, cost, q_len: int = 1) -> ks.Step:
    """A representative step for a cost-kernel key: every sequence at the key's mean span."""
    up = ks._up
    if cost[0] == "decode":
        b, ctx = int(cost[1]), int(cost[2])
        dec = ks.Seqs(
            b, b * q_len, q_len, up(ctx + q_len, ks.KV_BUCKET), up(ctx + q_len, ks.KV_BUCKET)
        )
        return _rewindow(ks.Step(b * q_len, b * q_len, dec, None, None), cfg)
    nd, tok, ctx, pkv, reqs = (int(x) for x in cost[1:6])
    reqs = max(1, reqs)
    dec = None
    if nd:
        span = up(ctx + q_len, ks.KV_BUCKET)
        dec = ks.Seqs(nd, nd * q_len, q_len, span, span)
    span = up(pkv, ks.KV_BUCKET)
    pre = ks._bucket_q(ks.Seqs(reqs, tok, max(1, -(-tok // reqs)), span, span))
    return _rewindow(ks.Step(nd * q_len + tok, nd * q_len + reqs, dec, pre, None), cfg)


def _cost_trace(owner, projector, pool: str, q_len: int, calibration) -> ks.KernelTrace:
    traces = owner.__dict__.setdefault("_traces", {})
    key = (id(projector), pool, q_len)
    if key not in traces:
        t = ks.KernelTrace()
        t.bind(pool, projector, q_len)
        t.calibration = calibration
        traces[key] = t
    return traces[key]


def cost_step_factor(speedups, projector, pool: str, q_len: int, cost) -> float:
    """How much a DES step priced as ``cost`` speeds up under ``speedups``."""
    memo = speedups.__dict__.setdefault("_cost_factors", {})
    key = (id(projector), pool, q_len, tuple(cost))
    if key in memo:
        return memo[key]
    trace = _cost_trace(speedups, projector, pool, q_len, getattr(speedups, "calibration", None))
    cfg = projector.cfg
    step = step_of_cost(cfg, cost, q_len)
    memo[key] = _step_factor(
        trace, pool, cfg, lp.stage_counts(cfg), trace._drafts.get(pool), step, speedups
    )
    return memo[key]


#: The kernel-report ops that ``fusion.PATTERNS`` fold into a neighbour at the fusion
#: ceiling: the norms (add_rmsnorm), RoPE (rope_kvstore), the expert permute
#: (moe_routing) and the activations (moe_expert, act_quant).
FUSED_AT_CEILING = frozenset(
    {"rmsnorm", "moe_latent_rmsnorm", "rope", "moe_align", "moe_silu_and_mul", "silu_and_mul"}
)


#: Kernel kinds a neighbour can absorb whatever the op is called: a norm and an
#: activation cast are one pass over the rows the GEMM beside them reads or writes.
FUSABLE_KINDS = frozenset({"norm", "quant"})


def fusable(row: dict) -> bool:
    """Whether a kernel-report row is a pass a neighbouring kernel can absorb
    (``fusion.PATTERNS``): what a fusion of part of the step may name."""
    op = str(row.get("op") or "")
    return op in FUSED_AT_CEILING or row.get("kind") in FUSABLE_KINDS or op.endswith("silu_and_mul")


def modelled(row: dict) -> bool:
    """Whether a model of the kernel stands behind the row's estimate (Origami for a
    GEMM, the SDPA simulator for attention, the collectives model), not the flop/byte
    roofline the simulators fall back on for a kernel they have no model of."""
    if row.get("kind") == "engine":
        return False  # a kernel the engine adds: a share of the step, nothing models it
    src = str(row.get("model_source") or row.get("est_source") or "")
    return src.split("+", 1)[0] != "roofline"


@dataclass(frozen=True)
class Scope:
    """The part of a step the kernel and fusion levers act on (``RequestConfig.ceiling_*``)."""

    kernel_ops: tuple = ()  # op patterns the kernel lever is held to; empty: every kernel
    fused_ops: tuple = ()  # op patterns the fusion lever folds; empty: FUSED_AT_CEILING
    target: str = "floor"  # what the kernel lever prices a kernel at (ceiling.KERNEL_TARGETS)
    # target "scale": the fraction of today's time a named kernel is left;
    # target "bytes": the fraction of its bytes it still moves
    scale: float = 1.0
    overlap_ops: tuple = ()  # op patterns the overlap lever hides; empty: every collective

    def kernel(self, row: dict) -> bool:
        return not self.kernel_ops or _named(row, self.kernel_ops)

    def hidden(self, row: dict) -> bool:
        """Whether the overlap lever runs the row beside the step's compute."""
        if self.overlap_ops:
            return _named(row, self.overlap_ops)
        return row.get("kind") == "collective"

    def fused(self, row: dict) -> bool:
        if self.fused_ops:
            return _named(row, self.fused_ops)
        return row.get("op") in FUSED_AT_CEILING


def _named(row: dict, patterns: tuple) -> bool:
    """Whether one of ``patterns`` names the row: ``OP``, or ``POOL:OP`` to hold it
    to one pool's kernels (``engine/draft:*`` is the drafter's), each an ``fnmatch``
    pattern. ``@KEY=VALUE`` after it holds it to the rows whose field ``KEY`` is
    ``VALUE`` (``!VALUE``: is not; a row without the field counts as 0):
    ``attn_decode@window=0`` is full attention, ``attn_decode@window=!0`` the
    sliding-window calls of the same op."""
    op, pool = str(row.get("op") or ""), str(row.get("pool") or "")
    for p in patterns:
        p, at, cond = p.partition("@")
        where, sep, what = p.rpartition(":")
        if not (fnmatch.fnmatchcase(op, what) and (not sep or fnmatch.fnmatchcase(pool, where))):
            continue
        if at and not _holds(row, cond):
            continue
        return True
    return False


def _holds(row: dict, cond: str) -> bool:
    """``KEY=VALUE`` or ``KEY=!VALUE`` of a kernel-report row (a missing field is 0)."""
    key, _, want = cond.partition("=")
    have = row.get(key.strip())
    have = "0" if have in (None, "") else f"{have:g}" if isinstance(have, float) else str(have)
    want = want.strip()
    return have != want[1:] if want.startswith("!") else have == want


def scope_of(cfg) -> Scope | None:
    """The scope ``cfg``'s request holds its levers to; None when they act on the whole step."""
    req = getattr(cfg, "request_config", None)
    ops = tuple(getattr(req, "ceiling_kernel_ops", ()) or ())
    fused = tuple(getattr(req, "ceiling_fused_ops", ()) or ())
    target = str(getattr(req, "ceiling_kernel_target", "floor") or "floor")
    scale = float(getattr(req, "ceiling_kernel_scale", 1.0))
    beside = tuple(getattr(req, "ceiling_overlap_ops", ()) or ())
    if ops or fused or beside or target != "floor":
        return Scope(ops, fused, target, scale, beside)
    return None


def _levers(projector) -> tuple:
    from .ceiling import LEVERS

    at = getattr(projector, "_at_ceiling", None)
    on = {lv for lv in LEVERS if at(lv)} if callable(at) else set()
    # A lever held to part of the step is not the projector's (``_at_ceiling``): it is priced here.
    req = getattr(getattr(projector, "cfg", None), "request_config", None)
    if req is not None and hasattr(req, "ceiling_scoped"):
        on |= {lv for lv in LEVERS if req.at_ceiling(lv) and req.ceiling_scoped(lv)}
    return tuple(lv for lv in LEVERS if lv in on)


def ceiling_us(
    timed, levers, efficiency: float = 1.0, occupancy_us: float = 0.0, scope: Scope | None = None
) -> float:
    """A step's kernel time with ``levers`` at their best: fused kernels cost nothing,
    every kernel runs at its physical floor (``Timer.floor_us``; the engine's kernels
    and any whose traffic isn't known cost nothing), and collectives hide behind the
    step's compute up to that compute.

    ``efficiency`` is the fraction of peak the kernel lever reaches and
    ``occupancy_us`` what issuing a kernel costs on top: a kernel then takes its floor
    over ``efficiency`` plus ``occupancy_us``, and no longer than it does today.

    ``scope`` holds the kernel and fusion levers to part of the step: the kernels it
    names, the rest as they run today. With its target the "estimate", a named kernel
    takes the simulators' estimate of it (``model_us``) where today is above that;
    with "body", no less than one call is measured to cost either: the kernel's own
    launch (``min_us``) or, without one, the cheapest launch the profile saw on the
    stack (``launch_us``). The estimate is a kernel model's where there is one
    (``modelled``) and the roofline's where there is none; a roofline is bytes and
    FLOPs, and for a small kernel it is far under what launching one costs. With its
    target "scale", a named kernel takes ``scope.scale`` of what it takes today and
    no less than its floor: a technique's effect measured elsewhere, applied here.
    With "bytes", a named kernel moves ``scope.scale`` of its bytes: where bytes are
    what bounds it (HBM traffic, a link), the rest of them at the raw rate (the part
    of its floor they are) comes off what it takes today, and nothing else does: what
    the call costs beyond moving bytes stays.

    ``scope.overlap_ops`` holds the overlap lever to the kernels it names. A named
    collective hides behind the step's compute as every collective does under the
    lever on the whole step, and the ones not named stay as they are. A named
    compute kernel runs on a stream of its own beside the rest: the longest named
    call stays on the main stream, and each of the others still costs a launch (the
    fork and the join) and the device time its work needs (its floor); only what it
    takes beyond those hides, and only behind compute that is there to hide it."""
    compute = comm = kept = 0.0
    side: list[tuple[float, float, int]] = []  # (us a call, what stays of it, calls)
    eff = efficiency if 0.0 < efficiency < 1.0 else 1.0
    beside = "overlap" in levers and scope is not None and bool(scope.overlap_ops)
    for row, t, n in timed:
        if "fusion" in levers and (
            scope.fused(row) if scope else row.get("op") in FUSED_AT_CEILING
        ):
            continue
        us = t
        if "kernel" in levers and scope is not None and scope.target in ("scale", "bytes"):
            if scope.kernel(row) and t is not None:
                floor = row.get("floor_us")
                if scope.target == "scale":
                    us = max(t * scope.scale, min(t, floor) if floor is not None else 0.0)
                elif floor is not None and row.get("floor_bound") != "flops":
                    us = t - (1.0 - scope.scale) * min(t, floor)
        elif "kernel" in levers and scope is not None and scope.target != "floor":
            model = row.get("model_us")
            if scope.kernel(row) and model is not None and t is not None:
                # "body": the call still costs what launching it costs today.
                least = 0.0
                if scope.target == "body":
                    least = max(row.get("min_us") or 0.0, row.get("launch_us") or 0.0)
                us = min(t, max(model, least))
        elif "kernel" in levers and (scope is None or scope.kernel(row)):
            us = row.get("floor_us")
            if us is not None and (eff < 1.0 or occupancy_us > 0.0):
                reach = us / eff + occupancy_us
                us = max(us, min(t, reach)) if t is not None else reach
            if scope is not None and scope.kernel_ops and t is not None:
                # One change, not a bound on the step: a named kernel without a
                # floor keeps today's time, and none is priced above it.
                us = t if us is None else min(t, us)
        us = us or 0.0
        if row.get("kind") == "collective":
            if beside and not scope.hidden(row):
                kept += us * n
            else:
                comm += us * n
        elif beside and scope.hidden(row):
            stays = max(row.get("min_us") or 0.0, row.get("launch_us") or 0.0)
            stays = min(us, max(stays, row.get("floor_us") or 0.0))
            side.append((us, stays, n))
        else:
            compute += us * n
    if side:
        # The longest named call is the main stream's; the others fork beside it.
        side.sort(key=lambda s: -s[0])
        compute += side[0][0] * side[0][2]
        for us, stays, n in side[1:]:
            compute += stays * n
            comm += (us - stays) * n
    if "overlap" in levers:
        comm = max(0.0, comm - compute)
    return compute + comm + kept


def reach_us(timed, efficiency: float, occupancy_us: float) -> tuple[float, float]:
    """``(today, reachable)`` kernel time of a step, in us.

    A kernel reaches its floor over ``efficiency`` plus ``occupancy_us``, and is left
    alone where it already beats that. One without a floor (the engine's own) and a
    collective keep today's time: a collective at decode message sizes is bound by
    its latency, not by the link bandwidth its floor is."""
    eff = efficiency if 0.0 < efficiency < 1.0 else 1.0
    today = reach = 0.0
    for row, t, n in timed:
        if not t:
            continue
        floor = row.get("floor_us")
        today += t * n
        if floor is None or row.get("kind") == "collective":
            reach += t * n
        else:
            reach += max(floor, min(t, floor / eff + occupancy_us)) * n
    return today, reach


def kernel_reach_factor(calibration, projector, pool: str, q_len: int, cost) -> float:
    """What a reachable kernel ceiling leaves of a step's kernel time (``reach_us``):
    the step's kernels at what they can reach, over the same kernels as the trace
    prices them today. The projector scales its own step by it, so what that step
    pays beyond its kernels' trace stays."""
    req = projector.cfg.request_config
    eff = req.resolved_ceiling_efficiency()
    occ = max(0.0, float(req.ceiling_kernel_occupancy_us or 0.0))
    memo = calibration.__dict__.setdefault("_reach_factors", {})
    key = (id(projector), pool, q_len, tuple(cost), eff, occ)
    if key not in memo:
        trace = _cost_trace(calibration, projector, pool, q_len, calibration)
        cfg = projector.cfg
        step = step_of_cost(cfg, cost, q_len)
        today, reach = reach_us(
            _timed(trace, pool, cfg, lp.stage_counts(cfg), trace._drafts.get(pool), step), eff, occ
        )
        memo[key] = min(1.0, reach / today) if today > 0.0 else 1.0
    return memo[key]


def scoped_levers(projector) -> tuple:
    """The levers this projection holds to part of the step (``RequestConfig.ceiling_scoped``)."""
    req = getattr(getattr(projector, "cfg", None), "request_config", None)
    if req is None or not hasattr(req, "ceiling_scoped"):
        return ()
    return tuple(
        lv
        for lv in ("overlap", "fusion", "kernel")
        if req.at_ceiling(lv) and req.ceiling_scoped(lv)
    )


def scoped_left(projector, pool: str, q_len: int, cost) -> float:
    """What the levers held to part of a step leave of its kernel time, without a
    profile: the step's kernels with those levers on, over the same kernels as the
    simulators estimate them. The replay scales the projector's own step by it, as a
    reachable kernel ceiling does (``kernel_reach_factor``)."""
    levers = scoped_levers(projector)
    if not levers:
        return 1.0
    from . import kernel_calibration

    cfg = projector.cfg
    scope = scope_of(cfg)
    req = cfg.request_config
    eff = req.resolved_ceiling_efficiency() if "kernel" in levers else 1.0
    occ = req.today_occupancy_us() if eff < 1.0 else 0.0
    owner = projector.__dict__.setdefault(
        "_scope_pricing", kernel_calibration.Calibration([], [], steps={})
    )
    memo = owner.__dict__.setdefault("_scoped_left", {})
    key = (pool, q_len, tuple(cost), levers, eff, occ, scope)
    if key not in memo:
        trace = _cost_trace(owner, projector, pool, q_len, None)
        step = step_of_cost(cfg, cost, q_len)
        timed = _timed(trace, pool, cfg, lp.stage_counts(cfg), trace._drafts.get(pool), step)
        today = sum((t or 0.0) * n for _, t, n in timed)
        left = ceiling_us(timed, levers, eff, occ, scope)
        memo[key] = min(1.0, left / today) if today > 0.0 else 1.0
    return memo[key]


def scoped_folded_share(projector, pool: str, q_len: int, cost) -> float:
    """The share of a step's kernel calls that a fusion lever held to named kernels
    folds, without a profile; 0 without such a lever. A folded kernel is no longer
    launched, so the per-kernel occupancy the projector charges a simulated decode
    step goes with it, as the fusion lever on the whole step takes it
    (``_fusion_rows``)."""
    if "fusion" not in scoped_levers(projector):
        return 0.0
    from . import kernel_calibration

    cfg = projector.cfg
    scope = scope_of(cfg)
    owner = projector.__dict__.setdefault(
        "_scope_pricing", kernel_calibration.Calibration([], [], steps={})
    )
    memo = owner.__dict__.setdefault("_scoped_folded", {})
    key = (pool, q_len, tuple(cost), scope)
    if key not in memo:
        trace = _cost_trace(owner, projector, pool, q_len, None)
        step = step_of_cost(cfg, cost, q_len)
        timed = _timed(trace, pool, cfg, lp.stage_counts(cfg), trace._drafts.get(pool), step)
        calls = sum(n for _, _, n in timed)
        folded = sum(n for row, _, n in timed if scope.fused(row))
        memo[key] = folded / calls if calls > 0 else 0.0
    return memo[key]


def _reach(cfg, levers, floors: bool) -> tuple[float, float]:
    """``(efficiency, occupancy_us)`` of the kernel lever on this deployment (``ceiling_us``).

    A profiled kernel's time holds its own occupancy, so its ceiling keeps what the
    launch lever leaves of it, or today's without that lever. A step priced from
    floors alone (``floors``) pays occupancy beside its kernels instead
    (``beside_kernels_ms``)."""
    req = getattr(cfg, "request_config", None)
    if "kernel" not in levers or not hasattr(req, "resolved_ceiling_efficiency"):
        return 1.0, 0.0
    eff = req.resolved_ceiling_efficiency()
    if floors:
        return eff, 0.0
    if eff >= 1.0 and req.resolved_ceiling_occupancy_us() <= 0.0:
        return 1.0, 0.0  # the physical floor: nothing of today's is kept
    return eff, (
        req.resolved_ceiling_occupancy_us() if "launch" in levers else req.today_occupancy_us()
    )


def cost_step_ms(calibration, projector, pool: str, q_len: int, cost) -> float:
    """A DES step priced as ``cost`` on the calibrated stack: its kernels' calibrated
    time, the engine's kernels, and the stack's measured gap between them. Under the
    ceiling bound its levers act on those terms (``ceiling_us``; launch drops the gap).
    An empty calibration prices the ceiling's kernel floors without a profile, and the
    projector adds what such a step pays beside its kernels."""
    memo = calibration.__dict__.setdefault("_cost_ms", {})
    levers = _levers(projector)
    cfg = projector.cfg
    floors = calibration is projector.__dict__.get("_floor_pricing")
    eff, occ = _reach(cfg, levers, floors)
    scope = scope_of(cfg)
    key = (id(projector), pool, q_len, tuple(cost), levers, eff, occ, scope)
    if key in memo:
        return memo[key]
    trace = _cost_trace(calibration, projector, pool, q_len, calibration)
    step = step_of_cost(cfg, cost, q_len)
    timed = _timed(trace, pool, cfg, lp.stage_counts(cfg), trace._drafts.get(pool), step)
    us = ceiling_us(timed, levers, eff, occ, scope)
    # The measured prefill scale is today's stack's. Kernels at their floors over
    # the whole step replace it; a kernel lever on part of the step, or to the
    # kernels' estimates, changes those kernels and keeps the rest of today.
    whole = "kernel" in levers and (
        scope is None or not (scope.kernel_ops or scope.target != "floor")
    )
    scale = calibration.prefill_scale(pool) if cost[0] != "decode" and not whole else 1.0
    if scale != 1.0:
        # What the prefill adds to the step: its kernels less those of its
        # decode rows alone, which a decode step already prices as measured.
        nd = int(cost[1])
        rows = 0.0
        if nd:
            alone = step_of_cost(cfg, ("decode", nd, int(cost[3])), q_len)
            rows = ceiling_us(
                _timed(trace, pool, cfg, lp.stage_counts(cfg), trace._drafts.get(pool), alone),
                levers,
                eff,
                occ,
                scope,
            )
        us = min(us, rows) + scale * max(0.0, us - rows)
    gap = 0.0 if "launch" in levers else calibration.step_gap_us(pool, cost[0])
    ms = (us + gap) / 1000.0
    beside = getattr(projector, "beside_kernels_ms", None)
    if floors and callable(beside):
        ms = beside(ms, cost[0], int(cost[1]), q_len)
    memo[key] = ms
    return memo[key]


def _rescale(des: dict, pools: dict) -> dict:
    """The recorded replay's headline numbers, moved by the re-priced busy time.

    The makespan keeps the replay's idle time and swaps the busiest pool's busy
    time for its re-priced one; throughputs scale inversely with it, TPOT and
    ITL with the decode steps' ratio. TTFT and end-to-end latency include
    queueing that moves non-linearly with the step time, so they are scaled by
    the overall ratio and should be read as indicative.
    """
    if not des or not pools:
        return {}
    busiest = max(pools.values(), key=lambda v: v["recorded_busy_ms"])
    rec_busy = busiest["recorded_busy_ms"]
    new_busy = busiest["busy_ms_with_speedups"] or busiest["busy_ms"]
    makespan = float(des.get("makespan_ms") or 0.0)
    if not makespan or not rec_busy:
        return {}
    idle = max(0.0, makespan - rec_busy)
    est = idle + new_busy
    for v in pools.values():
        est = max(est, v["busy_ms_with_speedups"] or v["busy_ms"])
    ratio = est / makespan
    dec = busiest.get("decode_ratio") or busiest.get("ratio") or 1.0
    out = {"makespan_ms": round(est, 3), "makespan_ratio": round(ratio, 4)}
    for key in ("system_throughput_tps", "system_total_throughput_tps", "achieved_rate"):
        if des.get(key):
            out[key] = round(float(des[key]) / ratio, 3)
    for key, r in (("tpot", dec), ("itl", dec), ("ttft", ratio), ("e2e", ratio)):
        if isinstance(des.get(key), dict):
            out[key] = {p: round(float(v) * r, 3) for p, v in des[key].items()}
    return out


def des_summary(point) -> dict:
    """The replay's headline numbers, kept with the mix to rescale later."""
    out = {}
    for key in (
        "makespan_ms",
        "utilization",
        "num_requests",
        "system_throughput_tps",
        "system_total_throughput_tps",
        "achieved_rate",
    ):
        v = getattr(point, key, None)
        if v is not None:
            out[key] = v
    for key in ("ttft", "tpot", "itl", "e2e"):
        v = getattr(point, key, None)
        if isinstance(v, dict) and v:
            out[key] = {k: float(x) for k, x in v.items() if isinstance(x, (int, float))}
    return out
