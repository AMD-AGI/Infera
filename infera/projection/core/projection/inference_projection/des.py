###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Lightweight single-engine discrete-event simulation (DES) for serving.

This is Phase 3 of the inference roadmap: an opt-in event loop that turns the
analytical steady-state projector into a *time-driven* simulation.  It answers
the questions the closed-form model structurally cannot:

  * **percentiles** — p50/p90/p99 of TTFT, TPOT/ITL, and end-to-end latency,
  * **request rate / arrivals** — open-loop Poisson / gamma-bursty /
    deterministic arrivals (or a caller-supplied / file-based workload) with
    real queueing and admission, and
  * **throughput-vs-latency curve** — sweep offered load to find the knee.

**Closed-loop arrivals (``closed_loop_clients``).**  A serving benchmark run
with ``--max-concurrency C`` is not an open-loop stream: ``C`` clients each
submit one request, block until it completes, then immediately submit the next.
Driving the DES that way is what makes **TTFT an observed quantity** — the
difference between two simulated timestamps — rather than a closed-form prefill
service time.  It matters because under a colocated engine a prompt's prefill
chunks ride scheduler steps that are also carrying the resident decodes, so the
step a prefill waits on *dilates with the decode batch*.  Measured TTFT is
therefore roughly a constant number of scheduler steps across three decades of
concurrency, while a model that prices prefill as standalone work holds it
constant in milliseconds and reads progressively early as load rises.  The step
loop below already mixes prefill chunks with decodes, so that dilation is
structural here and needs no separate term.

The per-step prefill allocation is the one input this needs and no export
records: ``chunked_prefill_size`` is the per-request cap on prefill tokens per
step (vLLM's ``long_prefill_token_threshold``), and it sets how many steps a
prompt takes.  It is a *declared* input, not a fitted one — leaving it unset
lets a prompt prefill in a single step, which is the behaviour that reads early.

**Scheduler fidelity (vLLM V1 unified batch).**  The step scheduler mirrors the
``tools/serving_sim`` token-step model: each forward pass first advances every
already-running request (decodes + in-progress prefill chunks) under a shared
``max_num_batched_tokens`` budget (**Phase 1**), then admits new waiting
requests subject to the resident-sequence cap and a **full-ISL KV reservation**
against a flat ``kv_cache_tokens`` pool (**Phase 2**).  Chunked prefill emerges
naturally from the budget; a step can therefore mix prefill chunks and decodes.
Per-request prompt/output lengths are heterogeneous (uniform sampling or a
workload file), and per-step batch composition (query/KV shapes) is recorded.

**The time axis ("benchmark calibration inside a DES").**  On top of that
packing model, every simulated step's *duration* is drawn from the existing
:class:`InferencePerformanceProjector` cost kernel
(:meth:`decode_step_latency_ms` / :meth:`mixed_step_latency_ms`), which is itself
analytical *or* benchmark-calibrated — so the DES turns accurate per-pass costs
into accurate latency **distributions**.  Speculative decoding is modelled as a
per-request draft→verify→commit cycle so accept variance is preserved.

The steady-state model (``arrival_model == "closed"``) remains the validation
path: at low utilisation the DES means should agree with it.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import os
import random
import sys
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

from infera.projection.core.projection.training_config import InferenceConfig

from . import gemm_shapes, kernel_calibration, kernel_speedups
from .performance import InferencePerformanceProjector, _split_host_projectors

# Context-length bucket (tokens) for memoising step-cost kernel calls. Decode
# step latency varies slowly with context, so bucketing keeps the number of
# (expensive) profiler evaluations small while the DES iterates many steps.
_CTX_BUCKET = 256
# Query-token bucket for prefill chunk sizes (heterogeneous per step); keeps the
# mixed-step cost cache small without materially changing the composed cost.
_TOK_BUCKET = 64
# Advance a stretch of decode-only steps in ``simulate_once`` without rebuilding
# the schedule for each one. The stretch is stepped with the same arithmetic,
# in the same order, as the general path, so results are identical with this
# off; it exists as a switch for the test that checks exactly that.
_FAST_DECODE_RUNS = True


def _slope(xs: list[float], ys: list[float]) -> float:
    """Least-squares slope dy/dx; 0.0 for degenerate input."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    return sxy / sxx


def _band(xs: list[float], lo: float, hi: float) -> float:
    """Mean of the sorted values from rank ``lo`` to rank ``hi`` (fractions); 0.0 for empty input.

    A percentile of a few hundred requests is one request's value, and which
    request holds that rank changes when a step gets a little faster: an hour
    of 220 agentic requests reads a 0.8 ms shorter step as +7.3% at its P90 and
    a 1.0 ms shorter one as +0.6%. The mean over the ranks around it moves with
    the step (+3.8%, +5.6%), so a small change is sized on this and the
    percentile itself is kept for comparing with a measurement.
    """
    return _band_sorted(sorted(xs), lo, hi)


def _band_sorted(s: list[float], lo: float, hi: float) -> float:
    """``_band`` over a list that is already sorted ascending."""
    if not s:
        return 0.0
    a = int(len(s) * lo)
    b = max(a + 1, int(len(s) * hi))
    part = s[a:b] or s[-1:]
    return sum(part) / len(part)


def _pct(xs: list[float], p: float) -> float:
    """Linear-interpolation percentile (p in [0, 1]); 0.0 for empty input."""
    if not xs:
        return 0.0
    return _pct_sorted(sorted(xs), p)


def _pct_sorted(s: list[float], p: float) -> float:
    """``_pct`` over a list that is already sorted ascending."""
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def _dist(xs: list[float]) -> dict[str, float]:
    """Mean, percentiles and the band around the P90 of one latency sample."""
    # One sort serves every percentile and the band; the inter-token sample of
    # a long run holds millions of gaps.
    s = sorted(xs)
    return {
        "mean": (sum(xs) / len(xs)) if xs else 0.0,
        "p50": _pct_sorted(s, 0.50),
        "p75": _pct_sorted(s, 0.75),
        "p90": _pct_sorted(s, 0.90),
        "p90_band": _band_sorted(s, 0.85, 0.95),
        "p99": _pct_sorted(s, 0.99),
    }


def _floor_pricing(projector):
    """Prices a step at its kernels' physical floors, when the ceiling's kernel lever is
    on and no profile calibrates the step."""
    at = getattr(projector, "_at_ceiling", None)
    if not (callable(at) and at("kernel")):
        return None
    return projector.__dict__.setdefault(
        "_floor_pricing", kernel_calibration.Calibration([], [], steps={})
    )


@dataclass
class _Req:
    """One request's live scheduling state (vLLM-V1 style token accounting)."""

    idx: int
    arrival_ms: float
    prompt_len: int
    output_len: int
    num_computed: int = 0  # prompt tokens already processed (prefill progress)
    prefix_id: int = -1  # shared-prefix identity (-1 = unique / no pool)
    cached_prefix: int = 0  # prompt tokens served from a prefix-cache hit
    blocks: list[int] = field(default_factory=list)  # ordered KV block-hash ids
    generated: int = 0  # output tokens emitted so far
    prefill_done: bool = False
    status: str = "WAITING"  # WAITING | RUNNING | FINISHED
    admit_ms: float = -1.0  # when it left the waiting queue (server admit)
    first_token_ms: float = -1.0
    # When the client sees its first token: the first stream flush, once
    # ``stream_interval`` tokens are decoded (or the request ends).
    visible_ms: float = -1.0
    finish_ms: float = -1.0
    itls: list[float] = field(default_factory=list)
    # When the request last emitted a token; the client's inter-token gap runs
    # from here, including steps it sat out (an exclusive prefill batch).
    last_emit_ms: float = -1.0
    # Whether the credit below applies. It is a property of *who the sharers
    # are*, not of the engine: see ``reserved_kv``.
    shared_prefix_credit: bool = True
    # Closed loop only: the client's idle time before issuing this request,
    # from the trace. ``None`` falls back to the run's single think time.
    think_ms: float | None = None
    # Host-side TTFT latency; see ``_set_host_ms``.
    host_ms: float = 0.0
    # This request's acceptance length over the run's (INFERASIM_DES_ACCEPT_SPREAD).
    accept_factor: float = 1.0
    # Uncached prompt tokens already billed to steps (INFERASIM_DES_STEP_UNCACHED_US).
    unc_billed: int = 0
    # Whether its one-off engine time is billed (INFERASIM_DES_ADMIT_MS).
    admit_billed: bool = False
    # Split serving: whether a decode server has emitted this request's token yet.
    decode_seen: bool = False
    # Split serving: when its KV landed on the decode replica.
    decode_ready_ms: float = -1.0
    # Cache-hit blocks held below HBM, per lower tier, and how long loading
    # them back delayed this request's admission.
    load_blocks: tuple = ()
    kv_load_ms: float = 0.0
    # Split serving: the prefill replica whose cache warmed this request's
    # prefix (-1: none), which is where its prefill runs.
    pool_inst: int = -1
    # Session replay (closed loop): which client session this request belongs
    # to, in the order a shared sampler hands sessions out, and the requests
    # it waits on -- the previous turn of its own stream (``dep``) and any
    # subagents it joins. ``sess < 0`` is the plain one-request-per-slot loop.
    sess: int = -1
    dep: int = -1
    joins: tuple = ()
    # Session replay: a subagent the capture started while the turn that spawned
    # it (``dep``) was still streaming is sent this long after that turn is
    # *sent*, not after it finishes -- the AgentX client dispatches such a branch
    # when it issues the parent's request, each child at its recorded offset.
    # ``None``: released when ``dep`` finishes, after ``think_ms``.
    after_start_ms: float | None = None

    @property
    def reserved_kv(self) -> int:
        # Full-ISL reservation: the whole sequence is reserved up front, less
        # the leading blocks that are already resident. A prefix-cache hit
        # means those blocks are *in* the pool -- some earlier request put them
        # there and this one attends to the same physical KV -- so charging
        # them again per request double-counts the one copy the engine keeps.
        # On an agentic replay that is not a small correction: at the 96-98%
        # block reuse these corpora carry it inflates a request's footprint
        # 25-50x, so a measured 7.67M-token pool looks full at ~19 concurrent
        # and the replay queues from there, while the MI355X ladder reports its
        # pool at 0.1-0.8% utilization at every concurrency it was run at and
        # never binds at all.
        #
        # The credit is not refcounted: when the request that warmed a block
        # retires, its reservation is released even though the block stays
        # resident for reuse. Both directions are approximations of a
        # refcounted pool, and undercharging shared blocks lands far nearer the
        # measured occupancy than charging every sharer in full. A cold run is
        # untouched -- ``cached_prefix`` is zero without a cache to hit, which
        # is every fixed-sequence workpoint.
        #
        # The credit accounts for one physical copy only where the sharers are
        # resident *at the same time*. On the agentic corpora they are not:
        # reuse there is a conversation hitting its own previous turn, and a
        # closed loop gives each client one turn in flight, so the requests
        # running together are always different conversations whose contexts
        # are disjoint past a short shared head. Credited anyway, C concurrent
        # 200k-token histories cost a few thousand tokens each and the pool
        # never binds at any concurrency these ladders reach -- which is why
        # reuse holds at its ceiling in the replay and degrades on every one
        # of these systems as C approaches what the pool holds.
        if not self.shared_prefix_credit:
            return self.prompt_len + self.output_len
        return self.prompt_len - self.cached_prefix + self.output_len

    @property
    def in_prefill(self) -> bool:
        return not self.prefill_done

    @property
    def kv_len(self) -> int:
        """Context length attended to right now."""
        return self.prompt_len + self.generated if self.prefill_done else self.num_computed


def _itl_dist(sample: list[_Req], detok_ms: float, keep: bool) -> tuple:
    """Distribution of the scored requests' inter-token gaps, as the client sees them.

    Each gap carries the per-token detokenize cost. Returns ``(_dist(gaps),
    gaps)``, the second ``None`` unless ``keep``: a long run has one gap per
    generated token, and only a caller that pools samples needs the list.
    """
    itl_all: list[float] = []
    for r in sample:
        itl_all.extend([x + detok_ms for x in r.itls])
    return _dist(itl_all), (itl_all if keep else None)


@dataclass
class DESResult:
    arrival_model: str
    offered_rate: float  # req/s requested
    achieved_rate: float  # req/s completed over makespan
    utilization: float  # busy time / makespan
    num_requests: int
    makespan_ms: float
    system_throughput_tps: float  # output tokens/s
    saturated: bool
    # latency distributions (ms)
    ttft: dict[str, float] = field(default_factory=dict)  # from admission (queue-excluded)
    ttft_arrival: dict[str, float] = field(default_factory=dict)  # from arrival (incl. queue wait)
    queue_wait: dict[str, float] = field(default_factory=dict)  # arrival -> admission
    tpot: dict[str, float] = field(default_factory=dict)
    itl: dict[str, float] = field(default_factory=dict)
    e2e: dict[str, float] = field(default_factory=dict)
    # end-to-end latency per output token, per request (ms): InferenceX's E2E
    # normalized interactivity is 1000 / a percentile of it
    e2e_per_token: dict[str, float] = field(default_factory=dict)
    # batch-composition / packing summary (serving_sim-style)
    packing: dict[str, float] = field(default_factory=dict)
    # multi-instance routing / prefix-cache summary (only when instances>1 or a
    # prefix pool is configured)
    prefix: dict[str, float] = field(default_factory=dict)
    # optional per-step records (only when record_steps=True)
    steps: list[dict] | None = None
    # optional raw per-request latency samples (only when return_samples=True);
    # used to pool distributions across instances in the multi-instance driver.
    samples: dict[str, list[float]] | None = None
    # Prompt plus generated tokens/s over the same requests and span as
    # system_throughput_tps -- InferenceX's total_tput_tps, which counts every
    # prompt token, cached or not.
    system_total_throughput_tps: float = 0.0


class _CostKernel:
    """Memoised view over the projector's step-cost methods."""

    def __init__(
        self,
        projector: InferencePerformanceProjector,
        q_len: int,
        dpa_spread: bool = False,
        pool: str = "engine",
    ):
        self._p = projector
        self._q = q_len
        self._pool = pool
        self._decode: dict[tuple, float] = {}
        self._mixed: dict[tuple, float] = {}
        # The simulated scheduler is one of this many that step in lockstep
        # (SGLang attention-DP ranks meet at every MoE layer), so a step costs
        # what the combined batch costs.
        self._sync = max(1, int(os.getenv("INFERASIM_DES_LOCKSTEP", "1") or 1))
        # Opt-in: under attention-DP the requests one prefill step carries
        # belong to different ranks, which attend over their own share in
        # parallel; only the MoE sees the whole step's tokens.
        self._dp = 1
        if dpa_spread or os.getenv("INFERASIM_DES_DPA_SPREAD") == "1":
            from .kv_cache import attention_dp_size

            self._dp = max(1, int(attention_dp_size(projector.cfg)))
        # Pipeline stages hand this many micro-batches round. Once two or more
        # are in flight no stage waits on its neighbour, so each pays its
        # scheduler host time (pp_host_us + pp_host_per_req_us per request) in
        # series with its forward.
        self._pp_n = max(1, int(os.getenv("INFERASIM_PP_INFLIGHT", "1") or 1))
        self._pp_stages = 1
        self._pp_host = (0.0, 0.0)
        if self._pp_n > 1:
            try:
                cc = projector.cfg.collective_config
                self._pp_stages = max(
                    1, projector.cfg.model_parallel_config.pipeline_model_parallel_size
                )
                self._pp_host = (
                    float(getattr(cc, "pp_host_us", 0.0) or 0.0) / 1000.0,
                    float(getattr(cc, "pp_host_per_req_us", 0.0) or 0.0) / 1000.0,
                )
            except Exception:
                self._pp_stages = 1

    def _pp_sync(self, v: float, batch: int) -> float:
        if self._pp_n <= 1:
            return v
        h0, h1 = self._pp_host
        return v + self._pp_stages * (h0 + h1 * max(1, batch))

    @staticmethod
    def _bucket(ctx: int) -> int:
        return max(_CTX_BUCKET, int(round(ctx / _CTX_BUCKET)) * _CTX_BUCKET)

    @staticmethod
    def _tok(n: int) -> int:
        return max(_TOK_BUCKET, int(round(n / _TOK_BUCKET)) * _TOK_BUCKET)

    @staticmethod
    def recording() -> bool:
        """Whether a shape trace wants each step's per-sequence lengths."""
        return gemm_shapes.active() is not None

    def _record(self, tokens: int, sampled_rows: int, decode=None, prefill=None, cost=None) -> None:
        trace = gemm_shapes.active()
        if trace is not None:
            trace.record(
                self._p,
                self._pool,
                tokens,
                sampled_rows,
                decode=decode,
                prefill=prefill,
                q_len=self._q,
                cost=cost,
                dpa_spread=self._dp > 1,
            )

    def _sped_up(self, v: float, cost: tuple) -> float:
        cal = kernel_calibration.active()
        scoped = cal is None  # levers on named kernels are still to price
        if cal is not None:
            from .step_mix import cost_step_ms

            v = cost_step_ms(cal, self._p, self._pool, self._q, cost)
        elif (cal := _floor_pricing(self._p)) is not None:
            from .step_mix import cost_step_ms, kernel_reach_factor

            req = getattr(getattr(self._p, "cfg", None), "request_config", None)
            if req is not None and req.reachable_ceiling():
                # A reachable ceiling scales the projector's step by what its
                # kernels can reach. A simulated decode step already carries it
                # (``_analytic_decode_step_ms``); a step with a prefill in it
                # does not, nor one restored from a measurement.
                if cost[0] != "decode" or getattr(self._p, "_measured_mode", False):
                    ov = self._p._decode_step_overhead_ms()
                    left = kernel_reach_factor(cal, self._p, self._pool, self._q, cost)
                    v = ov + max(0.0, v - ov) * left
            else:
                # A lever only speeds a step up. ``v`` is the projector's price
                # with the other levers at their best, and the kernels' floors
                # are derived apart from it: where they come out above it, the
                # step keeps the price it has.
                v = min(v, cost_step_ms(cal, self._p, self._pool, self._q, cost))
                scoped = False  # ``cost_step_ms`` priced them with the floors
        if scoped:
            # A lever held to named kernels, without a profile: the projector's
            # step, its kernels scaled by what the lever leaves of them.
            from .step_mix import scoped_folded_share, scoped_left

            left = scoped_left(self._p, self._pool, self._q, cost)
            folded = 0.0
            occ = 0.0
            if cost[0] == "decode" and not getattr(self._p, "_measured_mode", False):
                folded = scoped_folded_share(self._p, self._pool, self._q, cost)
                occ = self._p._decode_occupancy_ms() if folded > 0.0 else 0.0
            if left < 1.0 or folded > 0.0:
                ov = self._p._decode_step_overhead_ms()
                occ = min(occ, max(0.0, v - ov))
                v = ov + max(0.0, v - ov - occ) * left + occ * (1.0 - folded)
        sp = kernel_speedups.active()
        if sp is None:
            return v
        from .step_mix import cost_step_factor

        return v * cost_step_factor(sp, self._p, self._pool, self._q, cost)

    def decode_step_ms(self, batch: int, ctx: int, kvs=None) -> float:
        """``kvs``: each decode's KV already computed, for a shape trace."""
        key = (batch, self._bucket(ctx))
        self._record(batch * self._q, batch * self._q, decode=kvs, cost=("decode", *key))
        v = self._decode.get(key)
        if v is None:
            v = self._pp_sync(
                self._p.decode_step_latency_ms(batch * self._sync, key[1], self._q), batch
            )
            v = self._sped_up(v, ("decode", *key))
            self._decode[key] = v
        return v

    def mixed_step_ms(
        self,
        num_decode: int,
        prefill_tokens: int,
        ctx: int,
        prefill_kv: int,
        prefill_reqs: int = 1,
        decode_kvs=None,
        prefill_seqs=None,
    ) -> float:
        """``decode_kvs`` and ``prefill_seqs`` (``(query tokens, KV computed)``
        per prefill) are each sequence's lengths, for a shape trace."""
        spread = min(self._dp, max(1, int(prefill_reqs)))
        key = (
            num_decode,
            self._tok(prefill_tokens),
            self._bucket(ctx),
            self._bucket(prefill_kv),
            spread,
        )
        cost = ("mixed", *key[:4], max(1, int(prefill_reqs)))
        self._record(
            num_decode * self._q + prefill_tokens,
            num_decode * self._q + max(1, prefill_reqs),
            decode=decode_kvs,
            prefill=prefill_seqs,
            cost=cost,
        )
        v = self._mixed.get(key)
        if v is None:
            # One chunk per rank: under attention-DP each rank attends over its
            # own chunk with every head, and only the MoE sees all of them.
            kw = {"prefill_batch": self._sync} if self._sync > 1 else {}
            if os.getenv("INFERASIM_DES_LOCKSTEP_PREFILL") == "solo":
                # The other ranks' chunks land on their own steps, not this one.
                kw = {}
            tok = key[1]
            if spread > 1:
                kw = {"prefill_batch": spread}
                tok = max(1, key[1] // spread)
            v = self._p.mixed_step_latency_ms(
                num_decode * self._sync, tok, key[2], key[3], self._q, **kw
            )
            v = self._pp_sync(v, key[0] + 1)
            v = self._sped_up(v, cost)
            self._mixed[key] = v
            if os.getenv("INFERASIM_DEBUG_DES_STEPS"):
                print(
                    f"[dbg-des] mixed num_decode={key[0]} prefill_tok={key[1]} "
                    f"ctx={key[2]} prefill_kv={key[3]} -> {v:.2f} ms"
                )
        return v


def _set_host_ms(reqs: list[_Req], req_cfg, projectors: Sequence = ()) -> None:
    """Per-request host latency: ``request_overhead_ms``, plus
    ``tokenize_overhead_us`` per prompt token (the prompt arrives as text and is
    tokenized server-side after the TTFT clock starts), plus
    ``uncached_prompt_latency_us`` for each prompt token the cache did not serve,
    up to ``uncached_prompt_latency_max_tokens`` of them, plus the host latency
    each of ``projectors`` measured with its anchor (``measured_host_ms``).

    Charged to TTFT and end-to-end latency only: the scheduler, and a closed
    loop's issue times, are unchanged.
    """
    fixed = max(0.0, float(getattr(req_cfg, "request_overhead_ms", 0.0) or 0.0))
    tok = max(0.0, float(getattr(req_cfg, "tokenize_overhead_us", 0.0) or 0.0)) / 1000.0
    unc = max(0.0, float(getattr(req_cfg, "uncached_prompt_latency_us", 0.0) or 0.0)) / 1000.0
    cap = int(getattr(req_cfg, "uncached_prompt_latency_max_tokens", 0) or 0)
    for r in reqs:
        u = max(0, r.prompt_len - r.cached_prefix)
        r.host_ms = fixed + tok * r.prompt_len + unc * (min(u, cap) if cap > 0 else u)
        r.host_ms += sum(
            p.measured_host_ms(r.prompt_len) for p in projectors if hasattr(p, "measured_host_ms")
        )


def _resident_cap(
    reqs: list[_Req], kv_cache_tokens: int, max_running: int, enabled: bool = False
) -> int:
    """How many of these requests the KV pool holds at once.

    Length-biased, not the arithmetic mean: a request occupies the pool for a
    time proportional to its own length, so the set resident at any instant is
    sampled in proportion to length and the plain mean overstates how many
    fit. Zero when there is no pool to divide, which leaves the caller's
    ordering policy unconstrained.

    Off unless ``enabled``, because measuring the reordering window against
    this is a modelling choice that did not pay for itself on the AgentX
    corpus. It is the right account of what a scheduler can reorder, and it
    does improve ITL ordering (8 of 11 model-engine pairs at 0.90 or better,
    against 9), but it costs more than that in throughput (8 pairs to 7) --
    reuse at the low rungs falls further than the hardware's did. Kept
    available because the effect it describes is real and the band it applies
    to is narrow; a caller that wants it has to ask.
    """
    if not enabled:
        return 0
    if kv_cache_tokens <= 0 or not reqs:
        return 0
    ctx = [max(1, r.prompt_len + r.output_len) for r in reqs]
    biased = sum(c * c for c in ctx) / max(1, sum(ctx))
    fits = int(kv_cache_tokens / max(1.0, biased))
    return max(1, min(fits, max_running if max_running > 0 else fits))


def _swa_cache(inference_config, kv_cache_tokens: int, block_size: int) -> dict[str, int]:
    """The windowed-layer pool a hybrid sliding-window model's prefix cache also
    needs (see :class:`_BlockCache`), in blocks: ``ratio`` times the full pool,
    less the trailing window each running request holds in it."""
    from .kv_tiers import swa_pools

    split = swa_pools(inference_config)
    if split is None or kv_cache_tokens <= 0 or block_size <= 0:
        return {}
    if inference_config.request_config.at_ceiling("cache"):
        return {}
    ratio, window, _ = split
    running = inference_config.request_config.resolved_max_concurrency() * window
    free = max(0.0, ratio * kv_cache_tokens - running)
    return {
        "swa_window_blocks": -(-window // block_size),
        "swa_cache_blocks": max(1, int(free // block_size)),
    }


def _free_cache_blocks(
    kv_cache_tokens: int, live_tokens: float, block_size: int, cap_blocks: int
) -> int:
    """Block-cache capacity left over once the running set has its KV.

    There is one pool. ``_Req.reserved_kv`` already declines to charge a
    request for the leading blocks it hit on, on the grounds that an earlier
    request is holding them -- which is right, and which only balances if
    whatever *is* holding them is charged instead. The block cache is that
    holder, and it was being handed the whole pool at the same time as the
    running set, so both structures booked the same memory and neither ever
    saw it run out.

    The error is invisible wherever the pool is large against the working set
    and total wherever it is not. On the AgentX ladders DeepSeek-V4 has room
    for 44-132 conversations and reuse holds near its ceiling at every
    concurrency run; GLM-5.2 on MI325X has room for 5.5, and the hardware's
    reuse falls 0.79 -> 0.30 -> 0.12 across C=4,5,6 as the live contexts crowd
    the cached prefixes out, taking TTFT from 3s to 198s. Double-booked, the
    replay kept reporting a 0.96 hit rate and a flat TTFT through the whole
    collapse.

    Residency does not depend on reuse -- a hit skips prefill compute, it does
    not free blocks -- so the live figure measured with the cache at one
    capacity is still the live figure at another, and a single corrective pass
    lands on the answer rather than approaching it.

    Never returns zero: ``_BlockStore`` reads a zero capacity as unbounded, and
    a pool with no room left is the opposite of that.
    """
    if kv_cache_tokens <= 0 or block_size <= 0:
        return cap_blocks
    free = max(0, int(kv_cache_tokens) - int(max(0.0, live_tokens)))
    blocks = free // int(block_size)
    if cap_blocks > 0:
        blocks = min(blocks, cap_blocks)
    return max(1, int(blocks))


def _scored_sample(done: list[_Req], warmup_frac: float, warmup_requests: int) -> list[_Req]:
    """The requests whose latencies get reported.

    ``warmup_requests`` drops the opening transient by *issue* order, which is
    the only order that removes it. A closed loop starts every one of its C
    clients at once, so the first C requests queue against each other and wait
    far longer than anything that follows -- a mean of 17 s against a run
    median of 0 on glm5.2 at C=8, and 16% of all the queue wait in the run.
    Dropping a fraction of the *earliest completions* instead, as
    ``warmup_frac`` does, keeps every one of them: a request that waited 40 s
    for a slot is among the last to finish, not the first.

    The harness has the same transient and excludes it the same way -- it
    advances each lane by ``AIPERF_WARMUP_REQUESTS_PER_LANE`` requests, waits
    for them to drain, and only then starts profiling -- so matching it is a
    matter of dropping the same requests rather than a comparable number of
    them. At least half the run is always kept, so a short trace still reports
    over something.
    """
    keep = done
    if warmup_requests > 0:
        cut = min(int(warmup_requests), len(done) // 2)
        keep = [r for r in done if r.idx >= cut]
        if len(keep) >= 8:
            return keep
        keep = done
    drop = int(len(keep) * max(0.0, min(0.9, warmup_frac)))
    return keep[drop:] if len(keep) - drop >= 8 else keep


def _generate_arrivals(
    n: int, rate_per_s: float, model: str, rng: random.Random, burstiness: float = 1.0
) -> list[float]:
    """Arrival timestamps (ms) for ``n`` requests at ``rate_per_s`` req/s.

    ``deterministic`` → fixed spacing; ``poisson`` → gamma inter-arrivals with
    shape ``burstiness`` (1.0 = exponential / Poisson, <1 = burstier, >1 =
    smoother). ``rate_per_s`` non-positive / infinite ⇒ all arrive at t=0.
    """
    if rate_per_s <= 0 or math.isinf(rate_per_s):
        return [0.0] * n
    mean_dt_ms = 1000.0 / rate_per_s
    t = 0.0
    out: list[float] = []
    for _ in range(n):
        if model == "deterministic":
            dt = mean_dt_ms
        else:  # poisson / gamma-bursty
            shape = max(1e-3, burstiness)
            dt = rng.gammavariate(shape, mean_dt_ms / shape)  # mean = mean_dt_ms
        t += dt
        out.append(t)
    return out


def _sample_accepted(
    rng: random.Random, k: int, accept: float, cap: int, rates: list[float] | None = None
) -> int:
    """Tokens committed in one verify step under speculative decoding.

    Bonus token (always) + a run of accepted drafts until the first rejection
    (each accepted independently w.p. ``accept``), capped at ``k+1`` and at the
    remaining ``cap`` tokens. Reproduces the per-step *variable-commit* variance
    that the analytical scalar-expectation model averages away. ``rates``, from
    the analytical drafter, gives each draft position its own conditional rate.
    """
    if k <= 0:
        return min(1, cap) if cap > 0 else 1
    accepted = 1
    if rates is not None:
        for r in rates[:k]:
            if rng.random() < r:
                accepted += 1
            else:
                break
    elif accept >= 1.0:
        accepted = k + 1
    else:
        for _ in range(k):
            if rng.random() < accept:
                accepted += 1
            else:
                break
    return max(1, min(accepted, cap if cap > 0 else accepted))


def _accept_spread(path: str | None) -> dict | None:
    """Per-request acceptance factors, from a JSON file; None without a path.

    ``{"requests": {"<idx>": f, ...}, "groups": [{"max_prompt": N, "factors":
    [f, ...]}, ...]}`` (a bare list is the groups). A request's acceptance
    length is the run's times its factor: the one ``requests`` names for its
    index, else one drawn, each equally likely, from the first group whose
    ``max_prompt`` its prompt fits (the last group takes the rest), else 1.

    A draft is accepted by what is being written, and that belongs to the
    request: one served hour of an agentic trace logs 2.3 to 4.1 accepted
    tokens a verify step between its 10th and 90th percentile of ten-second
    windows, and its requests decode at 5.0 to 7.0 ms a token between their
    quartiles, the subagents' slowest. One acceptance rate for every request
    decodes them all within 2% of each other, and the slow requests are the
    ones a tail percentile of end-to-end time a token is made of. ``requests``
    is for a replay of a served hour, whose requests are known one by one.
    """
    if not path:
        return None
    with open(path) as fh:
        doc = json.load(fh)
    if isinstance(doc, list):
        doc = {"groups": doc}
    groups = []
    for row in doc.get("groups") or []:
        factors = [float(f) for f in row.get("factors") or []]
        if not factors or min(factors) <= 0.0:
            raise ValueError(f"{path}: every acceptance factor must be positive")
        groups.append((int(row.get("max_prompt") or 0), factors))
    groups.sort(key=lambda e: e[0] if e[0] > 0 else math.inf)
    requests = {int(k): float(v) for k, v in (doc.get("requests") or {}).items()}
    if any(f <= 0.0 for f in requests.values()):
        raise ValueError(f"{path}: every acceptance factor must be positive")
    return {"groups": groups, "requests": requests}


def _accept_factor(spread: dict | None, seed: int, idx: int, prompt_len: int) -> float:
    """The factor of request ``idx`` under ``spread``; 1.0 without one.

    A drawn factor depends on the seed and the request alone, not on what was
    drawn before it, so two runs that differ in the server see the same
    requests.
    """
    if not spread:
        return 1.0
    if idx in spread["requests"]:
        return spread["requests"][idx]
    groups = spread["groups"]
    if not groups:
        return 1.0
    factors = next((f for cap, f in groups if cap <= 0 or prompt_len <= cap), groups[-1][1])
    u = random.Random(seed * 1_000_003 + idx).random()
    return factors[min(len(factors) - 1, int(u * len(factors)))]


def _expected_accepted(rates: list[float]) -> float:
    """Expected tokens a verify step commits at these per-position rates."""
    total, run = 1.0, 1.0
    for r in rates:
        run *= r
        total += run
    return total


def _scaled_rates(k: int, accept: float, rates: list[float] | None, factor: float) -> list[float]:
    """Per-position acceptance rates whose expected length is ``factor`` times the base's.

    Every position's rate is multiplied by one number (and held at 1.0), found
    by bisection; the result is bounded by one token and by ``k + 1``.
    """
    base = [
        min(1.0, max(0.0, float(r))) for r in (rates[:k] if rates is not None else [accept] * k)
    ]
    if factor == 1.0 or not base or max(base) <= 0.0:
        return base
    target = min(float(len(base) + 1), max(1.0, factor * _expected_accepted(base)))
    lo, hi = 0.0, 1.0 / min(r for r in base if r > 0.0)
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if _expected_accepted([min(1.0, mid * r) for r in base]) < target:
            lo = mid
        else:
            hi = mid
    return [min(1.0, hi * r) for r in base]


def _sample_len(rng: random.Random, max_len: int, range_ratio: float) -> int:
    """Uniform length in ``[range_ratio*max_len, max_len]`` (inclusive)."""
    max_len = max(1, int(max_len))
    lo = max(1, int(max_len * max(0.0, min(1.0, range_ratio))))
    return rng.randint(lo, max_len)


def _load_workload_file(path: str) -> list[tuple[float, int, int]]:
    """Load ``(arrival_ms, isl, osl)`` rows from JSON (list of dicts) or CSV.

    Keys/columns are case-insensitive: ``arrival`` (ms; aliases arrival_ms/time/
    step), ``isl`` (aliases input_len/prompt_len), ``osl`` (aliases output_len).
    Missing arrival ⇒ 0; missing lengths ⇒ 1.
    """
    if path.endswith(".json"):
        with open(path) as f:
            rows = json.load(f)
    else:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))

    def get(row: dict, *names: str, default: float = 0.0) -> float:
        lower = {str(k).lower(): v for k, v in row.items()}
        for nm in names:
            if nm in lower and lower[nm] not in (None, ""):
                return float(lower[nm])
        return default

    out: list[tuple[float, int, int]] = []
    for row in rows:
        arrival = get(row, "arrival", "arrival_ms", "time", "step", default=0.0)
        isl = int(get(row, "isl", "input_len", "prompt_len", default=1.0))
        osl = int(get(row, "osl", "output_len", default=1.0))
        out.append((float(arrival), max(1, isl), max(1, osl)))
    return out


def _build_workload(
    n: int,
    arrivals: list[float],
    input_len: int,
    output_len: int,
    range_ratio: float,
    rng: random.Random,
) -> list[_Req]:
    """Construct ``n`` requests with per-request sampled lengths (homogeneous
    when ``range_ratio >= 1``)."""
    reqs: list[_Req] = []
    for i in range(n):
        isl = _sample_len(rng, input_len, range_ratio)
        osl = _sample_len(rng, output_len, range_ratio)
        reqs.append(_Req(idx=i, arrival_ms=arrivals[i], prompt_len=isl, output_len=osl))
    return reqs


# The native scheduling loop (``des_loop`` of the Rust extension), or ``None``.
# Set once at import by ``_install_native``; ``simulate_once`` works without it.
_NATIVE_LOOP = None
# What the native loop reproduces without calling: if any of these has been
# replaced since import, the Python loop runs.
_NATIVE_LOOP_GUARDS: tuple = ()
# ``_CostKernel.decode_step_ms`` and what it is built from. While these are
# the stock ones the native loop asks for each ``(batch, context bucket)``
# once and reuses the answer, which is what the method's own memo does.
_NATIVE_DECODE_GUARDS: tuple = ()
# The same for ``simulate_disaggregated``'s event loop.
_NATIVE_SPLIT_LOOP = None
_NATIVE_SPLIT_GUARDS: tuple = ()


def _stock_decode(kernel) -> bool:
    """Whether ``kernel.decode_step_ms`` is the memoised method and nothing else.

    Then a repeat of a ``(batch, context bucket)`` it has already answered
    returns the stored value and does nothing more, so a native loop can keep
    the answers itself instead of calling back for each step.
    """
    return (
        _NATIVE_DECODE_GUARDS
        == (
            _CostKernel.__dict__.get("decode_step_ms"),
            _CostKernel.__dict__.get("_bucket"),
            _CostKernel.__dict__.get("_record"),
        )
        and "decode_step_ms" not in vars(kernel)
        and type(vars(kernel).get("_decode")) is dict
        and type(_CTX_BUCKET) is int
        and not kernel.recording()
    )


def _native_loop(pending, kernel, rng, spec_k, params):
    """Run ``simulate_once``'s scheduling loop natively, or return ``None``.

    The extension takes step costs from ``kernel`` and random draws from
    ``rng`` exactly as the Python loop does and leaves ``pending`` untouched
    unless it finishes. When it gives up part-way, the draws it consumed are
    put back so the Python loop starts from the same generator state.
    """
    loop = _NATIVE_LOOP
    if (
        loop is None
        or type(kernel) is not _CostKernel
        or type(rng) is not random.Random
        or _NATIVE_LOOP_GUARDS
        != (_Req.__dict__.get("reserved_kv"), _Req.__dict__.get("kv_len"), _sample_accepted)
    ):
        return None
    state = rng.getstate() if spec_k > 0 else None
    out = loop(
        _Req,
        pending,
        kernel.decode_step_ms,
        kernel.mixed_step_ms,
        rng.random,
        params,
        _CTX_BUCKET if _stock_decode(kernel) else 0,
    )
    if out is None and state is not None:
        rng.setstate(state)
    return out


def _native_split_loop(pending, p_kernel, d_kernel, rng, projector, decode_proj, spec_k, params):
    """Run ``simulate_disaggregated``'s event loop natively, or return ``None``.

    The contract is ``_native_loop``'s: the same step costs, handoff costs and
    random draws are asked of the same objects in the same order, ``pending``
    is untouched unless the loop finishes, and the draws are put back when it
    does not.
    """
    loop = _NATIVE_SPLIT_LOOP
    if (
        loop is None
        or type(p_kernel) is not _CostKernel
        or type(d_kernel) is not _CostKernel
        or type(rng) is not random.Random
        or _NATIVE_SPLIT_GUARDS
        != (
            _Req.__dict__.get("reserved_kv"),
            _Req.__dict__.get("kv_len"),
            _Req.__dict__.get("__eq__"),
            _sample_accepted,
        )
        or p_kernel.recording()
        or d_kernel.recording()
    ):
        return None
    state = rng.getstate() if spec_k > 0 else None
    out = loop(
        _Req,
        pending,
        p_kernel.mixed_step_ms,
        d_kernel.decode_step_ms,
        rng.random,
        projector.kv_handoff_ms,
        decode_proj,
        params,
        _CTX_BUCKET if _stock_decode(d_kernel) else 0,
    )
    if out is None and state is not None:
        rng.setstate(state)
    return out


def simulate_once(
    inference_config: InferenceConfig,
    projector: InferencePerformanceProjector,
    *,
    rate_per_s: float,
    arrival_model: str = "poisson",
    num_requests: int = 400,
    warmup_frac: float = 0.1,
    warmup_requests: int = 0,
    seed: int = 0,
    arrivals: list[float] | None = None,
    burstiness: float = 1.0,
    range_ratio: float = 1.0,
    kv_cache_tokens: int = 0,
    workload_file: str | None = None,
    record_steps: bool = False,
    prebuilt: list[_Req] | None = None,
    return_samples: bool = False,
    closed_loop_clients: int = 0,
    closed_loop_think_ms: float = 0.0,
    whole_context_residency: bool = False,
    prefill_exclusive: bool = False,
    new_seqs_per_step: int = 0,
    duration_ms: float = 0.0,
    closed_loop_idle_cap_ms: float = 0.0,
    tier_block_ms: Sequence[float] = (),
) -> DESResult:
    """Run one single-engine DES at a fixed offered load.

    ``tier_block_ms`` is, per storage tier below HBM, how long one block takes
    to load into HBM. A request whose cache hit includes blocks held there
    (``_Req.load_blocks``) is not schedulable until they have arrived, and each
    tier's link moves one request's blocks at a time, so loads queue behind
    each other when the link is the bottleneck. The GPU keeps stepping while
    they load -- engines stage tier hits asynchronously -- so the cost lands on
    that request's TTFT and on how soon its client can issue again, not on
    everyone's step time.

    vLLM-V1 unified-batch scheduler: each forward pass advances running requests
    (Phase 1) then admits waiting ones under the resident-sequence cap + full-ISL
    KV reservation (Phase 2), all sharing a per-step ``max_num_batched_tokens``
    budget; each step's duration comes from the (optionally benchmark-calibrated)
    cost kernel.

    ``closed_loop_clients > 0`` replaces the arrival stream with that many
    clients, each of which resubmits the moment its previous request finishes,
    reproducing a fixed-concurrency benchmark harness. All ``C`` start at once,
    which is what the harness does and what makes its *mean* TTFT carry an
    opening-burst transient; ``warmup_frac`` decides whether that transient is
    scored, so match it to whatever the harness reports over.

    ``duration_ms`` stops the run on the clock instead of on a request count,
    which is how a fixed-concurrency harness is actually bounded: it runs for
    a set wall time and reports whatever completed. The distinction is not
    cosmetic under a closed loop. A request budget split across ``C`` lanes
    fixes how far *each lane* walks into its conversation -- 400 turns deep at
    C=1 against 40 at C=16 for the same budget -- and an agentic turn's prompt
    grows with its position in the conversation, so a budget-bounded replay
    offers systematically different prompt lengths at each concurrency than
    the run it is being compared against. A clock-bounded one lets the lane
    depth fall out of how fast the engine actually is, which is the same thing
    that decided it on the hardware.

    A request's own ``think_ms`` (from the trace) overrides
    ``closed_loop_think_ms``. ``closed_loop_idle_cap_ms > 0`` bounds how long
    the engine can sit with nothing in flight: pending client timers are pulled
    forward so the next request lands at most that long after the engine went
    idle. That is the replay harness's system-idle guard, and it is what makes
    a single client's idle time much shorter than the trace's own gaps.
    """
    req = inference_config.request_config
    input_len = max(1, req.input_seq_len)
    output_len = max(1, req.output_seq_len)
    max_running = max(1, req.resolved_max_concurrency())
    token_budget = int(req.max_num_batched_tokens or 0)  # 0 = unlimited
    long_prefill = int(req.chunked_prefill_size or 0)  # per-request chunk cap
    max_model_len = max(2, int(req.resolved_max_context_len()))
    spec_k = int(req.speculative_num_tokens or 0)
    accept = float(req.speculative_acceptance_rate or 0.0)
    spec_rates = None
    schedule = (
        projector.speculative_schedule() if hasattr(projector, "speculative_schedule") else None
    )
    if schedule is not None:
        spec_k, spec_rates = schedule
    q_len = (spec_k + 1) if spec_k > 0 else 1
    kv_pool = int(kv_cache_tokens or 0)  # 0 = unlimited

    rng = random.Random(seed)
    clients = max(0, int(closed_loop_clients))
    closed_loop = clients > 0
    think_ms = max(0.0, float(closed_loop_think_ms))

    # ---- workload (arrivals + per-request lengths) ----
    if closed_loop:
        # No arrival process: a client slot releases the next request when its
        # previous one retires. Everything past the first ``clients`` is issued
        # from the retirement handler below, so its arrival is unknown up front.
        #
        # A caller-supplied request list is kept and only its arrivals are
        # replaced. That is what lets a trace's real lengths and its
        # content-addressed cache hits be measured at a fixed concurrency
        # instead of at the rate the trace happens to have been recorded at: an
        # under-loaded replay leaves concurrency inert and every configuration
        # tied on throughput. The hits survive the substitution because
        # ``_route_and_warm`` derives them from request *order*, which the
        # retirement handler preserves -- it issues ``pending`` by index -- and
        # not from arrival timestamps.
        if prebuilt is not None:
            pending = prebuilt
            clients = min(clients, len(pending))
        else:
            n_total = max(clients, int(num_requests))
            pending = _build_workload(
                n_total, [0.0] * n_total, input_len, output_len, range_ratio, rng
            )
        session_mode = any(r.sess >= 0 for r in pending)
        for i, r in enumerate(pending):
            r.arrival_ms = 0.0 if (i < clients and not session_mode) else math.inf
    elif prebuilt is not None:
        # Caller supplied a fully-formed request list (multi-instance router:
        # arrivals, lengths, prefix ids + seeded ``num_computed`` for hits).
        pending = prebuilt
    elif workload_file:
        rows = _load_workload_file(workload_file)
        rows.sort(key=lambda r: r[0])
        pending = [
            _Req(idx=i, arrival_ms=a, prompt_len=isl, output_len=osl)
            for i, (a, isl, osl) in enumerate(rows)
        ]
    else:
        if arrivals is None:
            arrivals = _generate_arrivals(num_requests, rate_per_s, arrival_model, rng, burstiness)
        pending = _build_workload(len(arrivals), arrivals, input_len, output_len, range_ratio, rng)
    if prebuilt is None:
        # Seed the flat prefix-cache hit rate. The multi-instance router derives
        # each request's hit from a content-addressed block cache and hands the
        # result over in ``prebuilt``; the single-engine path had no equivalent,
        # so ``--prefix-cache-hit-rate`` was accepted and then ignored and every
        # request reprefilled its whole prompt. On an agentic shape that is the
        # difference between a 10k prefill and a 130k one, which showed up as the
        # DES saturating at 0.08 req/s where the analytical path sustained 1.78.
        # Same rule as ``_prefix_cached_tokens``: at least one token stays
        # uncached so a fully-cached prompt still runs a forward to emit token 1.
        hit = inference_config.request_config.resolved_prefix_cache_hit_rate()
        if hit > 0.0:
            for r in pending:
                cached = max(0, min(int(r.prompt_len * hit), r.prompt_len - 1))
                if cached > 0:
                    r.cached_prefix = cached
                    r.num_computed = cached
    if whole_context_residency:
        for r in pending:
            r.shared_prefix_credit = False
    _set_host_ms(pending, req, (projector,))
    # Opt-in: each request's own acceptance length (see ``_accept_spread``).
    req_rates: dict[float, list[float]] = {}
    spread = _accept_spread(os.environ.get("INFERASIM_DES_ACCEPT_SPREAD")) if spec_k > 0 else None
    for r in pending:
        r.accept_factor = _accept_factor(spread, seed, r.idx, r.prompt_len)
        if r.accept_factor != 1.0 and r.accept_factor not in req_rates:
            req_rates[r.accept_factor] = _scaled_rates(spec_k, accept, spec_rates, r.accept_factor)
    session_mode = closed_loop and any(r.sess >= 0 for r in pending)
    if session_mode:
        pending.sort(key=lambda r: r.idx)
        # Concurrency here counts sessions, not requests: a session's subagents
        # run at once, so C=1 still puts several requests in flight. The server
        # admits them up to its own sequence limit (KV admission still applies);
        # capping the batch at C instead queued a subagent behind its sibling's
        # whole decode, 42 s at p99 on DeepSeek-V4 at C=1.
        max_running = max(max_running, _SERVER_MAX_RUNNING)
    else:
        pending.sort(key=lambda r: (r.arrival_ms, r.idx))
    cap_seqs = _engine_max_running(req)
    if cap_seqs > 0:
        max_running = min(max_running, cap_seqs)
    n = len(pending)

    kernel = _CostKernel(projector, q_len)
    next_arrival = 0
    # Closed loop only: the first request no client slot has issued yet. Every
    # index below it carries a finite arrival, which is what lets the ingest
    # pointer above stay a simple in-order scan.
    next_unissued = clients if closed_loop else n
    # Closed loop: issued-but-not-arrived requests, keyed on arrival. Per-request
    # think times make arrivals non-monotone in issue order, so the in-order
    # ingest scan cannot be used for them.
    idle_cap_ms = max(0.0, float(closed_loop_idle_cap_ms or 0.0))
    arrivals_heap: list[tuple[float, int, _Req]] = []
    # Opt-in serial front end (us per prompt token): one process tokenizes
    # every prompt in send order before the scheduler can see it. TTFT is still
    # timed from the send, so a prompt queued behind others pays their tokenize.
    fe_us = float(os.environ.get("INFERASIM_DES_SERIAL_FRONTEND_US", "0") or 0.0)
    # Opt-in: the per-uncached-token cost queues there too, rather than being
    # a delay each prompt pays alone.
    fe_unc_us = float(os.environ.get("INFERASIM_DES_SERIAL_UNCACHED_US", "0") or 0.0)
    fe_unc_cap = int(os.environ.get("INFERASIM_DES_SERIAL_UNCACHED_CAP", "0") or 0)
    step_unc_us = float(os.environ.get("INFERASIM_DES_STEP_UNCACHED_US", "0") or 0.0)
    step_unc_cap = int(os.environ.get("INFERASIM_DES_STEP_UNCACHED_CAP", "0") or 0)
    # Opt-in: engine time a request costs once, in the step its prefill starts
    # in, whatever its prompt (ms). A served hour's time to first token, set
    # against a replay of it request by request, is a fixed part plus a part
    # per prompt token plus a part per uncached token, and the fixed part is
    # still there for a request that waited for its slot while the host
    # tokenized it: 0.44 s on one served model, 0.2 s and 0.01 s on two others.
    admit_ms = float(os.environ.get("INFERASIM_DES_ADMIT_MS", "0") or 0.0)
    # Opt-in: that time is each prefill step's, not the request's. One served
    # model reaches its first token in 0.5 s for 1k uncached tokens and 0.66 s
    # for 12k (one step of a 16,384-token budget), and in 1.4, 2.5 and 3.7 s
    # for 21k, 40k and 66k (two, three and five): a step's cost there is its
    # own more than its tokens', and a larger budget takes fewer of them.
    admit_each_step = os.environ.get("INFERASIM_DES_ADMIT_EACH_STEP") == "1"
    fe_heap: list[tuple[float, int, _Req]] = []
    fe_free = 0.0
    # Requests waiting on blocks from a lower tier, keyed on when they land.
    load_heap: list[tuple[float, int, _Req]] = []
    link_free = [0.0] * len(tier_block_ms)
    load_ms_total = 0.0
    load_reqs = 0
    horizon = duration_ms if duration_ms and duration_ms > 0 else math.inf

    def _enqueue(r: _Req, t0: float) -> None:
        nonlocal load_ms_total, load_reqs
        if not tier_block_ms or not r.load_blocks or not any(r.load_blocks):
            waiting.append(r)
            return
        ready = t0
        for i, nb in enumerate(r.load_blocks[: len(tier_block_ms)]):
            if nb <= 0:
                continue
            start = max(t0, link_free[i])
            link_free[i] = start + nb * tier_block_ms[i]
            ready = max(ready, link_free[i])
        r.kv_load_ms = ready - t0
        load_ms_total += r.kv_load_ms
        load_reqs += 1
        heapq.heappush(load_heap, (ready, r.idx, r))

    if session_mode:
        # A request is released when everything it waits on has finished, plus
        # its own recorded gap; a session starts when a client slot frees,
        # which is when the session ``clients`` places ahead of it drains.
        # That is the shared-sampler client the AgentX harness runs: whichever
        # lane frees first takes the next trace, and a lane holds its slot
        # until its whole tree -- root and every subagent -- has drained.
        by_idx = {r.idx: r for r in pending}
        need: dict[int, int] = {}
        ready_at: dict[int, float] = {}
        waiters: dict[int, list] = {}
        # Subagents sent while the turn that spawned them still streams: they
        # wait on that turn being *sent* (``after_start_ms``), not on its end.
        start_waiters: dict[int, list] = {}
        on_start: set[int] = set()
        sess_reqs: dict[int, list] = {}
        for r in pending:
            if r.after_start_ms is not None and r.dep >= 0 and r.dep in by_idx:
                on_start.add(r.idx)
                start_waiters.setdefault(r.dep, []).append(r)
                deps = [d for d in r.joins if d >= 0 and d in by_idx]
                need[r.idx] = len(deps) + 1
            else:
                deps = [d for d in ((r.dep,) + tuple(r.joins)) if d >= 0 and d in by_idx]
                need[r.idx] = len(deps)
            ready_at[r.idx] = 0.0
            for d in deps:
                waiters.setdefault(d, []).append(r)
            sess_reqs.setdefault(r.sess, []).append(r)
        sess_left = {k: len(v) for k, v in sess_reqs.items()}
        sess_order = sorted(sess_reqs)
        next_sess = [0]

        # Opt-in: the host's time on a request (``_set_host_ms``) passes
        # between the client's send and the server's queue, so the turn after
        # it is sent that much later. Without it a replayed hour runs ahead of
        # the served one by the host's time on every request (2% more
        # requests in an hour of 200 at 0.4 to 0.8 s each). The reported
        # latencies add ``host_ms`` to times from ``arrival_ms`` either way.
        host_in_loop = os.environ.get("INFERASIM_DES_HOST_IN_LOOP") == "1"

        def _release(r: _Req, t: float) -> None:
            # ``t`` already holds a start-dependent request's offset.
            sent = t if r.idx in on_start else t + (r.think_ms or 0.0)
            r.arrival_ms = sent + (r.host_ms if host_in_loop else 0.0)
            if r.arrival_ms < horizon:
                heapq.heappush(arrivals_heap, (r.arrival_ms, r.idx, r))
            for w in start_waiters.get(r.idx, ()):
                need[w.idx] -= 1
                ready_at[w.idx] = max(ready_at[w.idx], sent + (w.after_start_ms or 0.0))
                if need[w.idx] == 0:
                    _release(w, ready_at[w.idx])

        def _start_session(t: float) -> None:
            if next_sess[0] >= len(sess_order):
                return
            k = sess_order[next_sess[0]]
            next_sess[0] += 1
            # Taken before any is released: releasing a turn releases the
            # subagents sent while it streams, which then wait on nothing and
            # must not be released again here at the session's start.
            for r in [r for r in sess_reqs[k] if need[r.idx] == 0]:
                _release(r, t)

        for _ in range(clients):
            _start_session(0.0)
        next_arrival = n
        next_unissued = n
    elif closed_loop:
        arrivals_heap = [(pending[i].arrival_ms, i, pending[i]) for i in range(clients)]
        heapq.heapify(arrivals_heap)
        next_arrival = n
    waiting: list[_Req] = []
    running: list[_Req] = []
    done: list[_Req] = []
    kv_used = 0

    now = 0.0
    busy_ms = 0.0
    backlog: list[tuple] = []  # (time_ms, waiting depth) for saturation test
    step_records: list[dict] = [] if record_steps else []
    # packing accumulators
    pk_steps = pk_batch = pk_maxbatch = pk_prefill_reqs = pk_decode_reqs = 0
    pk_qtokens = 0
    pk_prefill_steps = 0
    pk_kv_peak = 0
    pk_kv_sum = 0

    # Exact worst-case iteration bound (batch=1: every token its own step). Both
    # the per-request chunk cap and the shared token budget can split a prefill,
    # so the bound has to follow whichever is tighter.
    pf_cap = min(
        long_prefill if long_prefill > 0 else math.inf,
        token_budget if token_budget > 0 else math.inf,
    )
    total_work = 0
    for r in pending:
        pf = 1 if math.isinf(pf_cap) else max(1, math.ceil(r.prompt_len / pf_cap))
        total_work += pf + r.output_len
    max_steps = total_work + n + 16

    steps = 0
    stalled = 0
    delay_passes = int(os.environ.get("INFERASIM_PREFILL_DELAY_PASSES", "0") or 0)
    if int(getattr(kernel, "_sync", 1)) <= 1:
        delay_passes = 0
    delay_seen: dict[int, int] = {}
    # SGLang's prefill spacing (``prefill-decode-interval``: at most one
    # prefill step every N decode steps while requests decode) and grouped
    # admission (``min-free-slots-delay``: admit only once K slots are free,
    # so K newcomers share one prefill pause).
    pd_interval = max(0, int(getattr(req, "prefill_decode_interval", 0) or 0))
    min_free = max(0, int(getattr(req, "min_free_slots_delay", 0) or 0))
    stream_n = max(1, int(getattr(req, "stream_interval", 1) or 1))
    last_prefill_step = -(1 << 30)
    # See ``_FAST_DECODE_RUNS``. Per-step records and a shape trace want every
    # step's composition, so they take the general path throughout.
    fast_decode = _FAST_DECODE_RUNS and not record_steps and not kernel.recording()
    # Steps to leave before looking for a decode-only stretch again, and how
    # many looks in a row found none. Either path gives the same step, so this
    # only decides where the time goes.
    fast_wait = fast_miss = 0
    # The loop below is the reference. For the modes the native extension
    # covers it is run there instead, on a copy of the state, and hands back
    # the locals the code after the loop reads with the requests updated; when
    # it declines (``None``) nothing has changed and the loop runs here.
    _nat = None
    if not (
        session_mode
        or tier_block_ms
        or record_steps
        or fe_us > 0
        or fe_unc_us > 0
        or step_unc_us > 0
        or delay_passes > 0
        or idle_cap_ms > 0
        or kernel.recording()
        # Prefill spacing, grouped admission, a stream interval, the one-off
        # engine time and per-request acceptance are not in the native loop.
        or pd_interval > 0
        or min_free > 1
        or stream_n > 1
        or admit_ms > 0
        or req_rates
    ):
        _nat = _native_loop(
            pending,
            kernel,
            rng,
            spec_k,
            (
                clients,
                closed_loop,
                think_ms,
                max_running,
                token_budget,
                long_prefill,
                max_model_len,
                spec_k,
                accept,
                spec_rates,
                q_len,
                kv_pool,
                input_len,
                horizon,
                max_steps,
                bool(prefill_exclusive),
                new_seqs_per_step,
                bool(fast_decode),
            ),
        )
    if _nat is not None:
        (
            now,
            busy_ms,
            steps,
            stalled,
            kv_used,
            backlog,
            pk_steps,
            pk_batch,
            pk_maxbatch,
            pk_prefill_reqs,
            pk_decode_reqs,
            pk_qtokens,
            pk_prefill_steps,
            pk_kv_peak,
            pk_kv_sum,
            done,
            running,
            waiting,
        ) = _nat
    # A session replay stops issuing at the horizon and lets what is already
    # in flight finish, which is what the harness reports over.
    while (
        _nat is None
        and len(done) < n
        and steps < max_steps
        and (now < horizon or (session_mode and (running or waiting or fe_heap or load_heap)))
    ):
        steps += 1
        # 1) Ingest arrivals due by ``now`` into the FCFS waiting queue.
        while next_arrival < n and pending[next_arrival].arrival_ms <= now + 1e-9:
            _enqueue(pending[next_arrival], pending[next_arrival].arrival_ms)
            next_arrival += 1
        while arrivals_heap and arrivals_heap[0][0] <= now + 1e-9:
            q_ = heapq.heappop(arrivals_heap)[2]
            if fe_us > 0 or fe_unc_us > 0:
                u_ = max(0, q_.prompt_len - q_.cached_prefix)
                u_ = min(u_, fe_unc_cap) if fe_unc_cap > 0 else u_
                fe_free = (
                    max(fe_free, q_.arrival_ms)
                    + fe_us * 1e-3 * q_.prompt_len
                    + fe_unc_us * 1e-3 * u_
                )
                heapq.heappush(fe_heap, (fe_free, q_.idx, q_))
            else:
                _enqueue(q_, q_.arrival_ms)
        while fe_heap and fe_heap[0][0] <= now + 1e-9:
            t_fe, _i, q_ = heapq.heappop(fe_heap)
            _enqueue(q_, t_fe)
        while load_heap and load_heap[0][0] <= now + 1e-9:
            waiting.append(heapq.heappop(load_heap)[2])

        # 2) Nothing resident and nothing waiting → jump to the next arrival.
        if not running and not waiting:
            nxt = [h[0][0] for h in (arrivals_heap, fe_heap, load_heap) if h]
            if next_arrival < n and math.isfinite(pending[next_arrival].arrival_ms):
                nxt.append(pending[next_arrival].arrival_ms)
            if nxt:
                now = max(now, min(nxt))
                continue
            break

        # 2b) A stretch of decode-only steps over an unchanged batch. Once every
        #     resident sequence is decoding and nothing can be admitted, each
        #     step until the next arrival or the next completion schedules the
        #     same sequences for the same tokens, so the general path below
        #     would rebuild an identical schedule every time. Step through the
        #     stretch here instead and hand back before the step in which a
        #     sequence could finish, which the general path retires.
        if fast_wait > 0:
            fast_wait -= 1
        elif (
            fast_decode
            and running
            and running[-1].prefill_done
            and (not waiting or len(running) >= max_running)
        ):
            nb = len(running)
            # ``room``: the fewest tokens any sequence has left. A step commits
            # at most ``q_len`` per sequence, so nobody finishes while it is
            # larger than that.
            room = 0
            ctx_sum = 0
            # Whether the client is still to see some sequence's first stream
            # flush (``stream_interval``); the stretch then marks it, at the
            # step the general path would.
            unseen = False
            if token_budget <= 0 or token_budget >= nb * q_len:
                room = math.inf
                for r in running:
                    if not r.prefill_done:
                        room = 0
                        break
                    left = r.output_len - r.generated
                    if left < room:
                        room = left
                    ctx_sum += r.prompt_len + r.generated
                    if r.visible_ms < 0:
                        unseen = True
            if room <= q_len:
                fast_miss += 1
                fast_wait = min(fast_miss - 1, 16)
            else:
                fast_miss = 0
                # Nothing is due now (it was just ingested); the stretch ends
                # at whatever comes due first.
                t_evt = pending[next_arrival].arrival_ms if next_arrival < n else math.inf
                for h in (arrivals_heap, fe_heap, load_heap):
                    if h and h[0][0] < t_evt:
                        t_evt = h[0][0]
                nwait = len(waiting)
                if delay_passes > 0 and waiting:
                    # The prefill delayer starts counting passes for the queue's
                    # head at the first step that sees it behind a decode.
                    delay_seen.setdefault(waiting[0].idx, steps)
                took = 0
                if spec_k <= 0:
                    # One token per sequence per step. A sequence's gaps after
                    # the first are the same for all of them, so they are
                    # collected once and appended after the stretch.
                    gaps: list[float] = []
                    first_dt = first_now = 0.0
                    # The clock after each step, kept only while a sequence is
                    # unseen: its first flush falls on one of them.
                    ends: list[float] = []
                    while True:
                        step_dt = kernel.decode_step_ms(nb, int(ctx_sum / nb), kvs=None)
                        before = now
                        now += step_dt
                        busy_ms += step_dt
                        if took == 0:
                            first_dt, first_now = step_dt, now
                        else:
                            gaps.append(now - before)
                        if unseen:
                            ends.append(now)
                        took += 1
                        ctx_sum += nb
                        room -= 1
                        backlog.append((now, nwait))
                        pk_kv_sum += kv_used
                        if (
                            room <= q_len
                            or steps >= max_steps
                            or not (now < horizon or session_mode)
                            or t_evt <= now + 1e-9
                        ):
                            break
                        steps += 1
                    for r in running:
                        last = r.last_emit_ms
                        r.itls.append((first_now - last) if last >= 0 else first_dt)
                        r.itls.extend(gaps)
                        if unseen and r.visible_ms < 0:
                            # Nobody finishes in a stretch, so a flush that
                            # waits for the whole output is not in it.
                            flush = max(1, min(stream_n, r.output_len) - r.generated)
                            if flush <= took:
                                r.visible_ms = ends[flush - 1]
                        r.generated += took
                        r.last_emit_ms = now
                else:
                    while True:
                        step_dt = kernel.decode_step_ms(nb, int(ctx_sum / nb), kvs=None)
                        now += step_dt
                        busy_ms += step_dt
                        room = math.inf
                        for r in running:
                            left = r.output_len - r.generated
                            acc = _sample_accepted(
                                rng,
                                spec_k,
                                accept,
                                left,
                                req_rates.get(r.accept_factor, spec_rates),
                            )
                            r.generated += acc
                            gap = (now - r.last_emit_ms) if r.last_emit_ms >= 0 else step_dt
                            r.last_emit_ms = now
                            per_tok = gap / acc
                            r.itls.extend([per_tok] * acc)
                            if r.visible_ms < 0 and r.generated >= min(stream_n, r.output_len):
                                r.visible_ms = now
                            ctx_sum += acc
                            left -= acc
                            if left < room:
                                room = left
                        took += 1
                        backlog.append((now, nwait))
                        pk_kv_sum += kv_used
                        if (
                            room <= q_len
                            or steps >= max_steps
                            or not (now < horizon or session_mode)
                            or t_evt <= now + 1e-9
                        ):
                            break
                        steps += 1
                pk_steps += took
                pk_batch += nb * took
                pk_maxbatch = max(pk_maxbatch, nb)
                pk_decode_reqs += nb * took
                pk_qtokens += nb * q_len * took
                pk_kv_peak = max(pk_kv_peak, kv_used)
                continue

        # 3) Build the step: Phase 1 (running) then Phase 2 (admit), sharing the
        #    per-step token budget. ``scheduled`` = (req, q, is_prefill, kv_start).
        budget = token_budget if token_budget > 0 else math.inf
        scheduled: list[tuple[_Req, int, bool, int]] = []

        def _schedule_tokens(r: _Req, budget: float) -> int:
            if r.prefill_done:
                # decode: compute q_len speculative tokens (>=1) if not finished
                if r.generated >= r.output_len:
                    return 0
                return int(min(q_len, budget)) if budget >= 1 else 0
            need = r.prompt_len - r.num_computed
            if need <= 0:
                return 0
            if long_prefill > 0:
                need = min(need, long_prefill)
            need = min(need, budget)
            need = min(need, max_model_len - 1 - r.num_computed)
            return int(max(need, 0))

        # Phase 0 — exclusive prefill. Some engines do not co-schedule prefill
        # with decode: a prefill batch takes one request and the whole token
        # budget, and the resident decodes wait. Atom logs exactly that for
        # every prefill it ran on MI355X ("Scheduled prefill batch: 1 reqs,
        # 8192 new tokens" against a budget of 8192, 1270 times out of 1270),
        # and the consequence is not a small one. Because prefill blocks
        # decode, a closed-loop population re-synchronises every round: nobody
        # advances while one request prefills, so all C clients start decoding
        # together, finish together, and resubmit together. The queue that
        # forms is therefore a standing one rather than an opening transient,
        # which is what makes measured TTFT uniform on [0, 2*median] -- the
        # signature the MI355X ladder shows at every concurrency (std/mean
        # 0.564 against 0.577 for a uniform, p99/median 1.96 against 1.98).
        # Chunked co-scheduling dissolves that herd and reads TTFT an order of
        # magnitude early at high concurrency.
        # A prefill step excludes decode but is not limited to one request: it
        # packs as many as the token budget holds, which is why the same engine
        # logs "1 reqs, 8192 new tokens" for 8192-token prompts and "8 reqs,
        # 8192" for 1024-token ones. Serialising one per step regardless would
        # make short prompts queue C-deep when they in fact clear in C*ISL/budget
        # steps.
        # How many *new* sequences may enter this step. The token budget is an
        # upper bound on a prefill batch, not a target: engines admit far fewer
        # requests than would fill it, because every admission reserves KV for a
        # prompt whose length they must assume in full, and over-admitting risks
        # having to retract a running request later. Across 5.4M prefill batches
        # logged by vLLM and SGLang on MI355X, the median batch takes 1 new
        # sequence with an empty queue and 2 with a backlog (mean 2.7, p90 4) --
        # never the 16 that a 16384-token budget would hold at ISL 1024.
        #
        # It changes TTFT twice over, which is why the budget alone read it an
        # order of magnitude early at high concurrency. A wave of C requests
        # needs C/admit prefill batches instead of C*ISL/budget, and each batch
        # is small enough to run at a much worse token rate: those same logs put
        # a 1024-token prefill batch at 9.2k tok/s against 42.7k for a
        # 16384-token one. Both effects push real TTFT up.
        admit_cap = new_seqs_per_step if new_seqs_per_step > 0 else (1 << 30)
        admitted = 0
        if delay_passes > 0 and waiting and any(r.prefill_done for r in running):
            # SGLang's prefill delayer (--enable-prefill-delayer, which the
            # attention-DP recipes turn on) holds prefill while some rank has
            # none to run, and also while a rank's free running slots are fewer
            # than its recent peak prefill batch. With --max-running-requests at
            # the client count a closed loop meets the second condition on
            # nearly every pass, so a prompt waits out the pass limit behind
            # the decodes. Each pass is one of those decode steps; with nothing
            # decoding there are no passes to wait for.
            head = waiting[0]
            if steps - delay_seen.setdefault(head.idx, steps) < delay_passes:
                admit_cap = 0
        decoding = any(r.prefill_done for r in running)
        hold_prefill = decoding and pd_interval > 0 and steps - last_prefill_step <= pd_interval
        if hold_prefill:
            admit_cap = 0
        elif min_free > 1 and waiting and decoding:
            group = min(min_free, len(waiting), max_running)
            if max_running - len(running) < group:
                admit_cap = 0

        prefill_step = False
        if prefill_exclusive:
            for r in running:
                if r.prefill_done or budget < 1 or hold_prefill:
                    continue
                q = _schedule_tokens(r, budget)
                if q > 0:
                    scheduled.append((r, q, True, r.kv_len))
                    budget -= q
                    prefill_step = True
            while waiting and len(running) < max_running and budget >= 1 and admitted < admit_cap:
                head = waiting[0]
                if kv_pool > 0 and kv_used + head.reserved_kv > kv_pool:
                    break
                q = _schedule_tokens(head, budget)
                if q <= 0:
                    break
                waiting.pop(0)
                head.status = "RUNNING"
                head.admit_ms = now
                running.append(head)
                kv_used += head.reserved_kv
                scheduled.append((head, q, True, head.kv_len))
                budget -= q
                admitted += 1
                prefill_step = True

        # Phase 1 — already-running requests.
        for r in [] if prefill_step else running:
            if hold_prefill and not r.prefill_done:
                continue
            q = _schedule_tokens(r, budget)
            if q <= 0:
                continue
            scheduled.append((r, q, r.in_prefill, r.kv_len))
            budget -= q

        # Phase 2 — admit new waiting requests (full-ISL KV reservation gate).
        # Under exclusive prefill, admission is Phase 0's job: admitting here
        # would start a second prefill in a step that is meant to hold one.
        while (
            not prefill_exclusive
            and waiting
            and len(running) < max_running
            and budget >= 1
            and admitted < admit_cap
        ):
            cand = waiting[0]
            if kv_pool > 0 and kv_used + cand.reserved_kv > kv_pool:
                break  # head-of-line block until KV frees up
            q = _schedule_tokens(cand, budget)
            if q <= 0:
                break
            waiting.pop(0)
            cand.status = "RUNNING"
            cand.admit_ms = now
            running.append(cand)
            kv_used += cand.reserved_kv
            scheduled.append((cand, q, True, cand.kv_len))
            budget -= q
            admitted += 1

        if not scheduled:
            # Budget/KV starved this step with nothing runnable; advance to the
            # next arrival if possible, else we are stuck (bound will trip).
            if arrivals_heap or fe_heap or load_heap:
                now = min(h[0][0] for h in (arrivals_heap, fe_heap, load_heap) if h)
                continue
            if next_arrival < n:
                now = pending[next_arrival].arrival_ms
                continue
            stalled = len(running) + len(waiting)
            break

        # 4) Step duration from the cost kernel (composition → time).
        pref = [(r, q, kv) for (r, q, p, kv) in scheduled if p]
        dec = [(r, q, kv) for (r, q, p, kv) in scheduled if not p]
        num_decode = len(dec)
        prefill_q = sum(q for _, q, _ in pref)
        if pref:
            last_prefill_step = steps
        if prefill_q > 0:
            prefill_kv = int(sum(kv + q for _, q, kv in pref) / len(pref))
            decode_ctx = int(sum(kv for _, _, kv in dec) / len(dec)) if dec else input_len
            rec = kernel.recording()
            step_dt = kernel.mixed_step_ms(
                num_decode,
                prefill_q,
                decode_ctx,
                prefill_kv,
                len(pref),
                decode_kvs=[kv for _, _, kv in dec] if rec else None,
                prefill_seqs=[(q, kv) for _, q, kv in pref] if rec else None,
            )
            if step_unc_us > 0:
                # The fitted per-uncached-token cost is engine time, so it
                # lengthens the step every decode in it shares.
                billed = 0
                for r, q, _kv in pref:
                    c = min(q, max(0, step_unc_cap - r.unc_billed)) if step_unc_cap > 0 else q
                    r.unc_billed += c
                    billed += c
                step_dt += step_unc_us * 1e-3 * billed
            if admit_ms > 0:
                # Engine time too: the request holds its running slot for it,
                # so whatever queues behind the request waits it out.
                for r, _q, _kv in pref:
                    if admit_each_step or not r.admit_billed:
                        r.admit_billed = True
                        step_dt += admit_ms
        else:
            decode_ctx = int(sum(kv for _, _, kv in dec) / len(dec)) if dec else input_len
            step_dt = kernel.decode_step_ms(
                num_decode,
                decode_ctx,
                kvs=[kv for _, _, kv in dec] if kernel.recording() else None,
            )

        # 5) Advance the clock.
        now += step_dt
        busy_ms += step_dt

        # 6) Apply the forward pass (prefill progress; decode commits w/ spec).
        for r, q, is_prefill, _kv in scheduled:
            if not r.prefill_done:
                r.num_computed += q
                if r.num_computed >= r.prompt_len:
                    r.prefill_done = True
                    r.first_token_ms = now
                    r.generated = 1  # last prefill chunk emits token 1
                    r.last_emit_ms = now
                    if r.generated >= min(stream_n, r.output_len):
                        r.visible_ms = now
                    if r.generated >= r.output_len:
                        r.status = "FINISHED"
                        r.finish_ms = now
            else:
                cap = r.output_len - r.generated
                if cap <= 0:
                    continue
                acc = _sample_accepted(
                    rng, spec_k, accept, cap, req_rates.get(r.accept_factor, spec_rates)
                )
                r.generated += acc
                gap = (now - r.last_emit_ms) if r.last_emit_ms >= 0 else step_dt
                r.last_emit_ms = now
                per_tok = gap / acc
                r.itls.extend([per_tok] * acc)
                if r.visible_ms < 0 and r.generated >= min(stream_n, r.output_len):
                    r.visible_ms = now
                if r.generated >= r.output_len:
                    r.status = "FINISHED"
                    r.finish_ms = now

        # 7) Retire finished requests, free their KV reservation. Under a closed
        #    load the freed client slot immediately submits its next request, so
        #    the population stays at ``clients`` rather than draining.
        still: list[_Req] = []
        for r in running:
            if r.status == "FINISHED":
                kv_used -= r.reserved_kv
                done.append(r)
                if session_mode:
                    for w in waiters.get(r.idx, ()):
                        need[w.idx] -= 1
                        ready_at[w.idx] = max(ready_at[w.idx], now)
                        if need[w.idx] == 0:
                            _release(w, ready_at[w.idx])
                    sess_left[r.sess] -= 1
                    if sess_left[r.sess] == 0:
                        _start_session(now)
                elif closed_loop and next_unissued < n:
                    nxt = pending[next_unissued]
                    nxt.arrival_ms = now + (think_ms if nxt.think_ms is None else nxt.think_ms)
                    heapq.heappush(arrivals_heap, (nxt.arrival_ms, next_unissued, nxt))
                    next_unissued += 1
            else:
                still.append(r)
        running = still
        if (
            idle_cap_ms > 0
            and not running
            and not waiting
            and not fe_heap
            and not load_heap
            and arrivals_heap
        ):
            lead = arrivals_heap[0][0] - (now + idle_cap_ms)
            if lead > 0:
                # A uniform shift keeps the heap ordered.
                arrivals_heap = [(a - lead, i, q) for a, i, q in arrivals_heap]
                for _a, _i, q in arrivals_heap:
                    q.arrival_ms -= lead

        # 8) Bookkeeping: waiting depth + packing stats (+ optional records).
        backlog.append((now, len(waiting)))
        bs = len(scheduled)
        pk_steps += 1
        pk_batch += bs
        pk_maxbatch = max(pk_maxbatch, bs)
        pk_prefill_reqs += len(pref)
        pk_decode_reqs += num_decode
        pk_qtokens += prefill_q + num_decode * q_len
        pk_prefill_steps += 1 if pref else 0
        pk_kv_peak = max(pk_kv_peak, kv_used)
        pk_kv_sum += kv_used
        if record_steps:
            step_records.append(
                {
                    "step": pk_steps,
                    "time_ms": round(now, 4),
                    "step_ms": round(step_dt, 4),
                    "batch_size": bs,
                    "num_prefill_reqs": len(pref),
                    "num_decode_reqs": num_decode,
                    "total_query_tokens": prefill_q + num_decode * q_len,
                    "kv_tokens_in_use": kv_used,
                    "requests": [
                        {
                            "request_id": r.idx,
                            "phase": "prefill" if is_prefill else "decode",
                            "query_len": q,
                            "kv_len": kv,
                        }
                        for (r, q, is_prefill, kv) in scheduled
                    ],
                }
            )

    # ---- aggregate latency metrics (drop the opening transient) ----
    done.sort(key=lambda r: r.finish_ms)
    if session_mode:
        # The session trace starts at the profiling boundary (the harness's
        # warmup is already applied to it), so every request it completed is
        # scored.
        sample = [r for r in done if r.arrival_ms < horizon]
    else:
        sample = _scored_sample(done, warmup_frac, warmup_requests)
    # Opt-in: requests (by index) the replayed harness served but did not
    # score. A response with no content is an error to it: one served hour
    # of 233 requests has two, a one-token output and a subagent's 165 tokens
    # behind a 7 s wait, and scored they are two more requests in the worst
    # tenth of end-to-end time a token. They hold their slots as before.
    unscored = {
        int(x) for x in os.environ.get("INFERASIM_DES_UNSCORED", "").split(",") if x.strip()
    }
    if os.environ.get("INFERASIM_DES_DUMP"):
        import json as _json

        with open(os.environ["INFERASIM_DES_DUMP"], "w") as _fh:
            for r in sample:
                _fh.write(
                    _json.dumps(
                        {
                            "idx": r.idx,
                            "scored": r.idx not in unscored,
                            "arr": r.arrival_ms,
                            "adm": r.admit_ms,
                            "ft": r.first_token_ms,
                            # What the client sees first (--stream-interval tokens in).
                            "vis": r.visible_ms if r.visible_ms >= 0 else r.first_token_ms,
                            "fin": r.finish_ms,
                            "plen": r.prompt_len,
                            "cached": r.cached_prefix,
                            "olen": r.output_len,
                            "acc": r.accept_factor,
                            "load": getattr(r, "kv_load_ms", 0.0),
                            "res": getattr(r, "reserved_kv", None),
                        }
                    )
                    + "\n"
                )
    if unscored:
        sample = [r for r in sample if r.idx not in unscored]

    # TTFT is measured from *admission* (server start), not arrival, so the
    # client-side wait for a concurrency slot is excluded -- matching the vLLM /
    # InferenceX serving harness, whose TTFT clock (``st``) starts after the
    # request acquires its semaphore. The queue wait and the arrival-relative
    # TTFT are reported separately (queue_wait, ttft_arrival) so the deployment
    # view is not lost.

    def _admit(r):
        return r.admit_ms if r.admit_ms >= 0 else r.arrival_ms

    # The client clocks TTFT to its first streamed token and TPOT over the rest
    # of the response, (end - first visible) / (output - 1) as AgentX does, so a
    # longer stream interval moves decode time from TPOT into TTFT.
    def _vis(r):
        return r.visible_ms if r.visible_ms >= 0 else r.first_token_ms

    ttft = [(_vis(r) - _admit(r)) + r.host_ms for r in sample if r.first_token_ms >= 0]
    ttft_arrival = [(_vis(r) - r.arrival_ms) + r.host_ms for r in sample if r.first_token_ms >= 0]
    queue_wait = [_admit(r) - r.arrival_ms for r in sample if r.first_token_ms >= 0]
    # Per-output-token detokenization + streaming (client-side host cost).
    # Latency-only: added to ITL/TPOT/e2e but not to the server step, so the
    # scheduler, makespan and throughput above are unchanged. Matches the
    # serving harness, which measures ITL client-side.
    detok_ms = max(0.0, req.detokenize_overhead_us) / 1000.0
    e2e = [
        (r.finish_ms - r.arrival_ms) + r.host_ms + detok_ms * r.generated
        for r in sample
        if r.finish_ms >= 0
    ]
    e2e_per_token = [
        ((r.finish_ms - r.arrival_ms) + r.host_ms + detok_ms * r.generated) / r.generated
        for r in sample
        if r.finish_ms >= 0 and r.generated > 0
    ]
    tpot = [
        (r.finish_ms - _vis(r)) / max(1, r.generated - 1) + detok_ms
        for r in sample
        if r.finish_ms >= 0 and r.generated > 1
    ]
    itl_dist, itl_all = _itl_dist(sample, detok_ms, bool(return_samples))

    makespan = max((r.finish_ms for r in done), default=0.0)
    total_out = sum(r.generated for r in done)
    if session_mode and sample:
        # Rated over the profiling window plus the drain, the way the harness
        # divides by its measured duration.
        span_ms = max(horizon if math.isfinite(horizon) else 0.0, max(r.finish_ms for r in sample))
        out_sample = sum(r.generated for r in sample)
        achieved_rate = (len(sample) * 1000.0 / span_ms) if span_ms > 0 else 0.0
        sys_tps = (out_sample * 1000.0 / span_ms) if span_ms > 0 else 0.0
        tot_tokens = out_sample + sum(r.prompt_len for r in sample)
        tot_tps = (tot_tokens * 1000.0 / span_ms) if span_ms > 0 else 0.0
    elif closed_loop and len(sample) >= 2:
        # The tail of a closed run drains: once the last request is issued the
        # population falls below ``clients`` and throughput with it. Rating the
        # whole run would charge that drain against the engine, so the rate is
        # taken over the scored sample's own span, where the population is full.
        span_ms = max(r.finish_ms for r in sample) - min(r.arrival_ms for r in sample)
        out_sample = sum(r.generated for r in sample)
        achieved_rate = (len(sample) * 1000.0 / span_ms) if span_ms > 0 else 0.0
        sys_tps = (out_sample * 1000.0 / span_ms) if span_ms > 0 else 0.0
        tot_tokens = out_sample + sum(r.prompt_len for r in sample)
        tot_tps = (tot_tokens * 1000.0 / span_ms) if span_ms > 0 else 0.0
    else:
        achieved_rate = (len(done) * 1000.0 / makespan) if makespan > 0 else 0.0
        sys_tps = (total_out * 1000.0 / makespan) if makespan > 0 else 0.0
        tot_tokens = total_out + sum(r.prompt_len for r in done)
        tot_tps = (tot_tokens * 1000.0 / makespan) if makespan > 0 else 0.0
    utilization = (busy_ms / makespan) if makespan > 0 else 0.0

    # Saturation: the waiting queue diverges (grows ~linearly) while arrivals are
    # still coming, rather than staying stationary. Restricted to the arrival
    # window because a finite run always drains to empty afterwards. N-invariant,
    # unlike achieved-vs-offered rate (drain-tail biased) or utilisation (~1
    # whenever ≥1 request is resident, common for memory-bound decode).
    # A closed load has no offered rate to outrun -- the population is bounded by
    # the client count -- so the test does not apply and the flag stays clear.
    saturated = False
    last_arrival = pending[-1].arrival_ms if pending else 0.0
    win = [(t, float(d)) for (t, d) in backlog if t <= last_arrival] if rate_per_s > 0 else []
    if rate_per_s > 0 and len(win) >= 30:
        cut = int(0.2 * len(win))
        bs_win = win[cut:]
        ts = [t for t, _ in bs_win]
        ds = [d for _, d in bs_win]
        span = ts[-1] - ts[0]
        if span > 0:
            growth = _slope(ts, ds) * span
            saturated = growth > max_running and max(ds) > max_running
    if rate_per_s > 0 and achieved_rate < 0.5 * rate_per_s:
        saturated = True

    def dist(xs: list[float]) -> dict[str, float]:
        return _dist(xs)

    packing = {
        "num_steps": float(pk_steps),
        "avg_batch_size": (pk_batch / pk_steps) if pk_steps else 0.0,
        "max_batch_size": float(pk_maxbatch),
        "avg_prefill_reqs": (pk_prefill_reqs / pk_steps) if pk_steps else 0.0,
        "avg_decode_reqs": (pk_decode_reqs / pk_steps) if pk_steps else 0.0,
        "avg_query_tokens": (pk_qtokens / pk_steps) if pk_steps else 0.0,
        "prefill_step_fraction": (pk_prefill_steps / pk_steps) if pk_steps else 0.0,
        "kv_peak_tokens": float(pk_kv_peak),
        "kv_utilization": (pk_kv_peak / kv_pool) if kv_pool > 0 else 0.0,
        # Occupancy averaged over steps, not the high-water mark. The peak is
        # set by the opening transient: the cache is cold, nothing is a hit,
        # and the first batch reserves whole prompts, so the peak pins to the
        # pool on any run whose cold working set exceeds it and says nothing
        # about the run that follows. What the cache has to live alongside is
        # the steady occupancy.
        "kv_mean_tokens": (pk_kv_sum / pk_steps) if pk_steps else 0.0,
        "closed_loop_clients": float(clients),
    }
    if tier_block_ms:
        packing["tier_load_reqs"] = float(load_reqs)
        packing["tier_load_ms_mean"] = (load_ms_total / load_reqs) if load_reqs else 0.0
    if stalled:
        # Requests that could never be scheduled -- a prompt past the context
        # limit, or a reservation past the pool -- end the run early, so the
        # result covers fewer requests than were given.
        packing["stalled_reqs"] = float(stalled)

    samples = None
    if return_samples:
        samples = {
            "ttft": ttft,
            "ttft_arrival": ttft_arrival,
            "queue_wait": queue_wait,
            "tpot": tpot,
            "itl": itl_all,
            "e2e": e2e,
            "e2e_per_token": e2e_per_token,
        }

    return DESResult(
        arrival_model=arrival_model,
        offered_rate=rate_per_s,
        achieved_rate=achieved_rate,
        utilization=utilization,
        num_requests=len(done),
        makespan_ms=makespan,
        system_throughput_tps=sys_tps,
        system_total_throughput_tps=tot_tps,
        saturated=saturated,
        ttft=dist(ttft),
        ttft_arrival=dist(ttft_arrival),
        queue_wait=dist(queue_wait),
        tpot=dist(tpot),
        itl=itl_dist,
        e2e=dist(e2e),
        e2e_per_token=dist(e2e_per_token),
        packing=packing,
        steps=step_records if record_steps else None,
        samples=samples,
    )


# Engine-side cap on concurrently running sequences (vLLM's default
# ``max_num_seqs``), for workloads whose client concurrency does not bound it.
_SERVER_MAX_RUNNING = 256

# SGLang's default --max-running-requests when speculative decoding is on and the
# flag is not given.
_SGLANG_SPEC_MAX_RUNNING = 48


def _engine_max_running(req) -> int:
    """The engine's running-sequence cap: ``max_num_seqs`` when set, else the engine default (0 = none)."""
    cap = int(getattr(req, "max_num_seqs", 0) or 0)
    if cap > 0:
        return cap
    engine = str(getattr(req, "serving_engine", "") or "").lower()
    if engine == "sglang" and int(getattr(req, "speculative_num_tokens", 0) or 0) > 0:
        return _SGLANG_SPEC_MAX_RUNNING
    return 0


_ROUTING_POLICIES = ("round_robin", "random", "prefix_aware", "kv")

# Default KV block size (tokens per paged block). 512 matches the Mooncake
# trace convention; also used to blockify synthetic shared prefixes.
_DEFAULT_BLOCK_SIZE = 512


class _BlockCache:
    """Per-instance paged-KV block store (content-addressed, leaf-first eviction).

    Models engine-style automatic prefix caching: a prompt is an ordered
    sequence of block-hash ids; a **hit** is the longest *contiguous prefix* of
    that sequence already resident (prefix caching only reuses a leading run of
    matching blocks). This is the reuse store the KV-aware router scores routes
    against, and what a single engine hits across a sequential stream.

    Eviction is leaf-first, least-recently-used among the leaves, which is what
    a radix prefix cache does -- a block cannot be dropped while a resident
    block continues from it, so the shared head of a corpus survives pressure
    and only the divergent tails are reclaimed.

    Modelling it as a flat LRU instead was not a smaller approximation of that,
    it was the LRU pathology. Blocks are touched in prefix order, so a corpus
    whose working set exceeds the pool is a cyclic sweep, and a cyclic sweep
    evicts every block exactly before it is reused. Replaying the AgentX c256
    trace against DeepSeek-V4's real 231,336-block pool, flat LRU returned a
    0.0% hit rate over 10.5M evictions -- not a degraded rate, every single
    access -- where the same trace and pool under leaf-first eviction return
    90.6%, against the corpus's own published reuse of ~92%. Downstream that
    was throughput at 0.08x of measured on MI355X/SGLang at C=256, and a
    throughput rank correlation of 0.11 on a curve that otherwise orders at
    0.93.

    Blocks are content-addressed over their prefix, so a block id implies its
    predecessor and the parent recorded on first insert is stable.

    A hybrid sliding-window model under SGLang keeps its windowed layers' KV in
    a second, smaller pool (``swa_capacity_blocks``), which reclaims least
    recently used blocks on its own and leaves the full-attention KV in place.
    A cached prefix is only usable up to a point whose last ``window_blocks``
    blocks still have that windowed KV, since the next token attends to them.
    A request keeps windowed KV only for its trailing window, so that is what
    an insert leaves resident.
    """

    def __init__(
        self, capacity_blocks: int = 0, window_blocks: int = 0, swa_capacity_blocks: int = 0
    ) -> None:
        self.capacity = int(capacity_blocks or 0)  # 0 = unbounded
        self._parent: dict[int, int | None] = {}
        self._children: dict[int, int] = {}  # resident children; 0 => a leaf
        self._access: dict[int, int] = {}
        # Candidate leaves by access time. Entries go stale when a block is
        # touched again or stops being a leaf, so they are filtered on pop
        # rather than removed in place.
        self._leaves: list[tuple[int, int]] = []
        self._tick = 0
        self.evictions = 0
        self.window = int(window_blocks or 0) if swa_capacity_blocks else 0
        self.swa_capacity = int(swa_capacity_blocks or 0)
        self._swa: OrderedDict[int, None] = OrderedDict()
        self.swa_evictions = 0

    def prefix_match(self, blocks: list[int]) -> int:
        """Number of leading blocks already resident (contiguous from the head)."""
        m = 0
        for b in blocks:
            if b in self._children:
                m += 1
            else:
                break
        if self.window <= 0:
            return m
        # Back off to the last point whose trailing window has its windowed KV.
        while m > 0:
            gone = [i for i in range(max(0, m - self.window), m) if blocks[i] not in self._swa]
            if not gone:
                break
            m = gone[-1]
        return m

    def insert(self, blocks: list[int]) -> None:
        """Warm a request's blocks, then reclaim leaves beyond capacity."""
        prev: int | None = None
        for b in blocks:
            self._tick += 1
            if b in self._children:
                self._access[b] = self._tick
                # Only leaves are eviction candidates, so only a leaf's touch
                # needs re-filing; an interior block is not reclaimable anyway.
                if self._children[b] == 0:
                    heapq.heappush(self._leaves, (self._tick, b))
            else:
                self._parent[b] = prev
                self._children[b] = 0
                self._access[b] = self._tick
                if prev is not None and prev in self._children:
                    self._children[prev] += 1
                heapq.heappush(self._leaves, (self._tick, b))
            prev = b
        if self.window > 0:
            for b in blocks[-self.window :]:
                self._swa[b] = None
                self._swa.move_to_end(b)
            while len(self._swa) > self.swa_capacity:
                self._swa.popitem(last=False)
                self.swa_evictions += 1
        self._evict()

    def _evict(self) -> None:
        if self.capacity <= 0:
            return
        while len(self._children) > self.capacity:
            victim = None
            while self._leaves:
                t, b = heapq.heappop(self._leaves)
                if b not in self._children:
                    continue  # already reclaimed
                if self._access[b] != t:
                    continue  # touched since; a newer entry stands
                if self._children[b]:
                    continue  # no longer a leaf
                victim = b
                break
            if victim is None:
                # Every resident block is interior. Nothing is reclaimable
                # without orphaning a continuation, which is the one thing a
                # radix cache will not do.
                return
            p = self._parent.pop(victim)
            del self._children[victim]
            del self._access[victim]
            self._swa.pop(victim, None)
            self.evictions += 1
            if p is not None and p in self._children:
                self._children[p] -= 1
                if self._children[p] == 0:
                    heapq.heappush(self._leaves, (self._access[p], p))

    def prefix_match_tiers(self, blocks: list[int]) -> list[int]:
        return [self.prefix_match(blocks)]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._children)


class _TieredBlockCache:
    """A :class:`_BlockCache` with storage tiers below HBM.

    ``lower_tiers`` adds storage below HBM (host DRAM, SSD, remote), given as
    block capacities in order. HBM's victim then moves one tier down instead
    of being dropped, and each tier reclaims by the same leaf-first rule over
    its own blocks; only the last tier drops. A block is placed in HBM
    whenever it is touched -- computed, or loaded back on a hit -- and with it
    every block before it, so a block's parent always sits in the same tier or
    a faster one and a tier's leaf is simply a block with no child in that
    tier. Hits are reported per tier so the caller can charge the loads.

    Kept apart from the single-tier cache because it is about twice as slow per
    block, and the single-tier path is what every replay without tiers runs.
    """

    def __init__(self, capacity_blocks: int = 0, lower_tiers: Sequence[int] = ()) -> None:
        self.capacities = [int(capacity_blocks or 0)] + [max(1, int(c)) for c in lower_tiers]
        self.capacity = self.capacities[0]  # 0 = unbounded
        n = len(self.capacities)
        self._parent: dict[int, int | None] = {}
        self._tier: dict[int, int] = {}
        # Resident children of each block, counted per tier; a block is a leaf
        # of its tier when it has none there.
        self._kids: dict[int, list[int]] = {}
        self._access: dict[int, int] = {}
        # Candidate leaves of each tier by access time. Entries go stale when a
        # block is touched again, changes tier or stops being a leaf, so they
        # are filtered on pop rather than removed in place.
        self._leaves: list[list[tuple[int, int]]] = [[] for _ in range(n)]
        self._count = [0] * n
        self._tick = 0
        self.evictions = 0  # blocks dropped from the last tier
        self.demotions = [0] * n  # blocks moved out of tier i into tier i+1
        self.promotions = [0] * n  # blocks loaded back from tier i into HBM

    def prefix_match(self, blocks: list[int]) -> int:
        """Number of leading blocks already resident (contiguous from the head)."""
        m = 0
        for b in blocks:
            if b in self._tier:
                m += 1
            else:
                break
        return m

    def prefix_match_tiers(self, blocks: list[int]) -> list[int]:
        """The leading resident run, counted by the tier each block sits in."""
        out = [0] * len(self.capacities)
        for b in blocks:
            t = self._tier.get(b)
            if t is None:
                break
            out[t] += 1
        return out

    def _file_leaf(self, b: int) -> None:
        t = self._tier[b]
        if self._kids[b][t] == 0:
            heapq.heappush(self._leaves[t], (self._access[b], b))

    def _move(self, b: int, src: int, dst: int) -> None:
        self._count[src] -= 1
        self._count[dst] += 1
        self._tier[b] = dst
        p = self._parent.get(b)
        if p is not None and p in self._tier:
            k = self._kids[p]
            k[src] -= 1
            k[dst] += 1
            if k[src] == 0 and self._tier[p] == src:
                heapq.heappush(self._leaves[src], (self._access[p], p))
        self._file_leaf(b)

    def insert(self, blocks: list[int]) -> None:
        """Warm a request's blocks into HBM, then reclaim beyond capacity."""
        n = len(self.capacities)
        tier, kids, access = self._tier, self._kids, self._access
        hbm_leaves = self._leaves[0]
        push = heapq.heappush
        tick = self._tick
        prev: int | None = None
        for b in blocks:
            tick += 1
            t = tier.get(b)
            if t is None:
                self._parent[b] = prev
                tier[b] = 0
                kids[b] = [0] * n
                access[b] = tick
                self._count[0] += 1
                if prev is not None:
                    kids[prev][0] += 1
                push(hbm_leaves, (tick, b))
            else:
                access[b] = tick
                if t:
                    self.promotions[t] += 1
                    self._move(b, t, 0)
                elif kids[b][0] == 0:
                    # Only leaves are eviction candidates, so only a leaf's touch
                    # needs re-filing; an interior block is not reclaimable anyway.
                    push(hbm_leaves, (tick, b))
            prev = b
        self._tick = tick
        self._evict()

    def _pop_leaf(self, t: int) -> int | None:
        heap = self._leaves[t]
        tier, kids, access = self._tier, self._kids, self._access
        pop = heapq.heappop
        while heap:
            a, b = pop(heap)
            # Stale unless the block is still in this tier, untouched since the
            # entry was filed, and still a leaf here.
            if tier.get(b) == t and access[b] == a and not kids[b][t]:
                return b
        return None

    def _evict(self) -> None:
        last = len(self.capacities) - 1
        for t, cap in enumerate(self.capacities):
            if cap <= 0 or self._count[t] <= cap:
                continue
            while self._count[t] > cap:
                victim = self._pop_leaf(t)
                if victim is None:
                    # Every block in this tier is interior. Nothing is
                    # reclaimable without orphaning a continuation, which is the
                    # one thing a radix cache will not do.
                    break
                if t < last:
                    self.demotions[t] += 1
                    self._move(victim, t, t + 1)
                    continue
                p = self._parent.pop(victim)
                del self._tier[victim]
                del self._kids[victim]
                del self._access[victim]
                self._count[t] -= 1
                self.evictions += 1
                if p is not None and p in self._tier:
                    k = self._kids[p]
                    k[t] -= 1
                    if k[t] == 0 and self._tier[p] == t:
                        heapq.heappush(self._leaves[t], (self._access[p], p))

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self._tier)


class _BlockHasher:
    """Deterministic ``tuple -> small int`` block-hash id allocator."""

    def __init__(self) -> None:
        self._m: dict[tuple, int] = {}

    def hid(self, key: tuple) -> int:
        h = self._m.get(key)
        if h is None:
            h = len(self._m)
            self._m[key] = h
        return h


def _blocks_from_prefix(
    idx: int,
    prompt_len: int,
    prefix_id: int,
    prefix_len: int,
    block_size: int,
    hasher: _BlockHasher,
) -> list[int]:
    """Blockify a synthetic prompt: leading blocks shared by same-``prefix_id``
    requests, trailing blocks unique to this request.

    Reproduces shared-prefix reuse at block granularity so the block cache sees
    the same overlap a real workload would, without needing token content.
    """
    bs = max(1, block_size)
    n_blocks = max(1, math.ceil(prompt_len / bs))
    n_shared = (
        min(n_blocks, math.ceil(prefix_len / bs)) if (prefix_id >= 0 and prefix_len > 0) else 0
    )
    blocks = [hasher.hid(("P", prefix_id, b)) for b in range(n_shared)]
    blocks += [hasher.hid(("U", idx, b)) for b in range(n_blocks - n_shared)]
    return blocks


def _load_mooncake_trace(path: str) -> list[tuple[float, int, int, list[int]]]:
    """Load a Mooncake-format trace: ``(arrival_ms, isl, osl, hash_ids)`` rows.

    Accepts JSON-lines (one object per line) or a JSON array. Each record uses
    ``timestamp`` (ms), ``input_length``, ``output_length`` and ``hash_ids`` (the
    ordered list of block-hash ids for the prompt). The block hashes drive
    content-addressed prefix-cache matching directly -- consecutive requests that
    share a system prompt share leading ``hash_ids``.
    """
    records: list[dict] = []
    with open(path) as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith("["):
        records = json.loads(stripped)
    else:
        for line in text.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))

    def _g(r: dict, *names: str, default=0):
        low = {str(k).lower(): v for k, v in r.items()}
        for nm in names:
            if nm in low and low[nm] not in (None, ""):
                return low[nm]
        return default

    rows: list[tuple] = []
    for r in records:
        ts = float(_g(r, "timestamp", "arrival", "arrival_ms", "time", default=0.0))
        isl = int(_g(r, "input_length", "isl", "input_len", "prompt_len", default=1))
        osl = int(_g(r, "output_length", "osl", "output_len", default=1))
        hids = _g(r, "hash_ids", "block_hashes", "blocks", default=[]) or []
        if "hp" in r:
            # ``hp = [k, n]``: the first ``n`` blocks are those of file row ``k``.
            k, m = r["hp"]
            hids = list(rows[int(k)][3][: int(m)]) + [int(x) for x in hids]
        think = _g(r, "think_ms", "delay_ms", default=None)
        row = (
            ts,
            max(1, isl),
            max(1, osl),
            [int(x) for x in hids],
            None if think is None else max(0.0, float(think)),
        )
        if "sess" in r:
            after = r.get("after_start_ms")
            row = row + (
                int(r["sess"]),
                int(r.get("dep", -1)),
                tuple(int(j) for j in (r.get("joins") or ())),
                None if after is None else max(0.0, float(after)),
            )
        rows.append(row)
    return rows


def trace_block_tokens(path: str) -> int:
    """Tokens per ``hash_ids`` entry of a Mooncake trace (0 when it has none).

    Mooncake's own traces hash 512-token blocks; others (the AgentX lanes) hash
    64. Cache capacities are counted in these blocks, so they must be sized at
    the trace's granularity, not the engine's.
    """
    ratios = sorted(
        r[1] / len(r[3]) for r in _load_mooncake_trace(path) if r[3] and r[1] >= 4 * len(r[3])
    )
    if not ratios:
        return 0
    med = ratios[len(ratios) // 2]
    return 1 << max(0, round(math.log2(med)))


def _reqs_from_rows(rows) -> list[_Req]:
    """``_Req`` list from Mooncake rows, in timestamp order.

    Rows carry an optional fifth field, the per-request closed-loop think time.
    """
    out: list[_Req] = []
    for i, row in enumerate(sorted(rows or [], key=lambda x: x[0])):
        a, isl, osl, hids = row[:4]
        think = row[4] if len(row) > 4 else None
        sess, dep, joins = (row[5], row[6], row[7]) if len(row) > 7 else (-1, -1, ())
        out.append(
            _Req(
                idx=i,
                arrival_ms=a,
                prompt_len=isl,
                output_len=osl,
                blocks=list(hids),
                think_ms=think,
                sess=sess,
                dep=dep,
                joins=joins,
                after_start_ms=row[8] if len(row) > 8 else None,
            )
        )
    return out


def _draw_prefix_ids(n: int, num_prefixes: int, zipf: float, rng: random.Random) -> list[int]:
    """Assign each of ``n`` requests a shared-prefix id in ``[0, num_prefixes)``.

    ``zipf <= 0`` → uniform popularity; ``zipf > 0`` → power-law skew (a few
    hot prefixes dominate, as with shared system prompts / popular templates).
    """
    if num_prefixes <= 0:
        return [-1] * n
    if zipf and zipf > 0:
        weights = [1.0 / ((k + 1) ** zipf) for k in range(num_prefixes)]
        total = sum(weights)
        cum, acc = [], 0.0
        for w in weights:
            acc += w / total
            cum.append(acc)
        out = []
        for _ in range(n):
            u = rng.random()
            lo = 0
            for k, c in enumerate(cum):
                if u <= c:
                    lo = k
                    break
            else:
                lo = num_prefixes - 1
            out.append(lo)
        return out
    return [rng.randrange(num_prefixes) for _ in range(n)]


# Per-pick decay on each instance's recent-miss total, and the load charged for
# a request carrying no block information. Both mirror the serving router, whose
# policy module explains why each value is what it is.
_KV_RECENT_DECAY = 0.97
_KV_UNKNOWN_COST_BLOCKS = 1.0


def _route_and_warm(
    reqs: list[_Req],
    *,
    policy: str,
    num_instances: int,
    block_size: int,
    cache_blocks: int,
    rng: random.Random,
    overlap_weight: float = 1.0,
    waiting_depth: int = 0,
    resident_cap: int = 0,
    lower_tiers: Sequence[int] = (),
    tier_names: Sequence[str] = (),
    swa_window_blocks: int = 0,
    swa_cache_blocks: int = 0,
) -> tuple[list[list[_Req]], dict[str, float]]:
    """Route requests across instances and derive per-request prefix-cache hits
    from a content-addressed block cache (as real serving engines do).

    ``lower_tiers`` are block capacities of storage below HBM, per instance
    (see :class:`_BlockCache`). A hit counts whichever tier holds it, and the
    blocks it found below HBM are recorded on the request so the scheduler can
    make it wait for them to load.

    Each instance owns a :class:`_BlockCache`. For each request the router picks
    a target, the number of resident leading blocks (longest contiguous prefix
    match) becomes the cache hit -- its ``cached_prefix`` tokens are seeded into
    ``num_computed`` so the scheduler only prefills the uncached suffix -- and
    the request's blocks are then warmed into that instance (evicted under
    ``cache_blocks`` capacity).

    Routing policies: ``kv`` trades cache overlap against load by the serving
    router's own cost function, with ``overlap_weight`` as the dial between them
    (``0`` routes purely by load); ``prefix_aware`` consistently hashes the
    leading block so same-prefix requests co-locate; ``round_robin``/``random``
    ignore locality.

    ``waiting_depth`` is how many requests the engine has outstanding at once,
    and it sets the order they are resolved in. With it unset they are resolved
    oldest-first, which is only the order an engine admits in while everything
    offered fits; once the waiting queue is deep a scheduler chooses from it by
    longest resident prefix rather than by age (SGLang's default policy, and
    what vLLM's prefix-caching scheduler approximates). The distinction does
    not matter below the pressure point -- with room for every outstanding
    context both orders touch the same blocks -- but above it the two diverge
    completely: oldest-first walks the offered lanes round-robin, so a lane's
    context is always evicted before its next turn and every request pays a
    full reprefill, while prefix-first keeps working on what is already
    resident and reuse falls off gradually instead of to zero.

    ``resident_cap`` is how many of those requests fit in the KV pool at once,
    and it is what the reordering window has to be measured against: a
    scheduler can only reorder requests that are actually queued. Below the
    cap nothing waits, so there is no choice to make and admission is just the
    order the lanes arrived in -- which is the regime where reuse degrades,
    because C lanes all resident at once evict each other. Handing the policy
    the full client count instead let it reorder an empty queue and kept reuse
    high everywhere: on kimik3 at C=14 the hardware thrashed to 0.67 and the
    replay reported 0.93, and the band where that happens is exactly where C
    meets the cap. Above the cap the queue is genuinely deep, prefix-first is
    the real policy, and measured reuse recovers -- 0.92 by C=44 -- which the
    replay only gets right if the window grows with the queue and not with C.
    """
    per_inst: list[list[_Req]] = [[] for _ in range(num_instances)]
    caches = [
        _TieredBlockCache(cache_blocks, lower_tiers)
        if lower_tiers
        else _BlockCache(cache_blocks, swa_window_blocks, swa_cache_blocks)
        for _ in range(num_instances)
    ]
    tier_hits = [0] * (1 + len(lower_tiers))
    # Decayed history of blocks each instance had to compute. The router's load
    # term also counts in-flight blocks, which are unknowable here (routing is
    # decided before the simulation runs) and are 0 for everyone anyway whenever
    # a request finishes before the next is picked.
    recent = [0.0] * num_instances
    hits = 0
    cached_total = 0
    blocks_total = 0
    blocks_hit = 0
    inst_hits = [0] * num_instances
    inst_reqs = [0] * num_instances

    ordered = sorted(reqs, key=lambda x: (x.arrival_ms, x.idx))

    prewarm = int(os.environ.get("INFERASIM_DES_PREWARM_SESSIONS", "0") or 0)
    if prewarm > 0 and any(r.sess >= 0 for r in reqs):
        # The harness advances every lane through its warm-up requests and
        # lets them drain before profiling, so each first-wave session opens
        # on a cache already holding its earlier turns. Warm those, all but
        # the new tail a follow-up turn brings, sized from this trace's own
        # turns.
        by_idx = {r.idx: r for r in reqs}
        new = []
        for r in reqs:
            p = by_idx.get(r.dep)
            if p is None or not r.blocks or not p.blocks:
                continue
            k = 0
            for a, b in zip(r.blocks, p.blocks):
                if a != b:
                    break
                k += 1
            new.append(len(r.blocks) - k)
        tail = sorted(new)[len(new) // 2] if new else 0
        first = set(sorted({r.sess for r in reqs if r.sess >= 0})[:prewarm])
        for r in ordered:
            if r.sess in first and r.dep < 0 and not r.joins and len(r.blocks) > tail:
                for c in caches:
                    c.insert(r.blocks[: len(r.blocks) - tail])

    def _admission_order():
        """The order the engine takes requests off its waiting queue.

        A closed loop holds one request per client, so the stream is the
        clients interleaved: client ``i`` owns arrival positions ``i``,
        ``i + depth``, ``i + 2 * depth``. Serving a request frees its own
        client, and the turn that client issues next is the one continuing the
        context just served -- the whole reason its prefix is worth keeping.
        Refilling the slot from a global pointer instead hands it to some other
        client and quietly turns the loop into a sliding window over arrival
        order, which throws that reuse away.
        """
        # Only the backlog is reorderable: what fits in the pool is already
        # running and was admitted in the order it arrived.
        depth = int(waiting_depth or 0) - max(0, int(resident_cap or 0))
        if depth <= 1:
            yield from ordered
            return
        window = list(range(min(depth, len(ordered))))
        # A session turn's prompt extends the context of the request it waits
        # on; resolving it first would hand that request a full hit and this one
        # both prefills. Such a turn is not a candidate until its wait resolves.
        known = {r.idx for r in ordered}
        seen: set[int] = set()

        def _ready(i: int) -> bool:
            r = ordered[i]
            return all(d in seen or d not in known for d in (r.dep, *r.joins) if d >= 0)

        while window:
            # Longest resident prefix anywhere in the fleet: the scheduler is
            # choosing what to run next, not where to run it, so the routing
            # decision below is still the router's to make.
            pick = max(
                [i for i in window if _ready(i)] or [min(window)],
                key=lambda i: max(c.prefix_match(ordered[i].blocks or []) for c in caches),
            )
            seen.add(ordered[pick].idx)
            window.remove(pick)
            if pick + depth < len(ordered):
                window.append(pick + depth)
            yield ordered[pick]

    for r in _admission_order():
        blocks = r.blocks or []
        if num_instances <= 1:
            inst = 0
        elif policy == "kv":
            # The serving router's cost function, so the simulated fleet splits
            # traffic the way the real one does:
            #   cost(i) = overlap_weight * (blocks - hits(i)) + load(i)
            best_i, best_cost = 0, None
            for i in range(num_instances):
                miss = len(blocks) - caches[i].prefix_match(blocks)
                cost = overlap_weight * miss + recent[i]
                if best_cost is None or cost < best_cost:
                    best_i, best_cost = i, cost
            inst = best_i
        elif policy == "prefix_aware":
            key = blocks[0] if blocks else r.idx
            inst = key % num_instances
        elif policy == "random":
            inst = rng.randrange(num_instances)
        else:  # round_robin
            inst = r.idx % num_instances

        inst_reqs[inst] += 1
        by_tier = caches[inst].prefix_match_tiers(blocks)
        matched = sum(by_tier)
        if policy == "kv":
            # Charging misses rather than whole requests is what lets load
            # coexist with affinity: an instance serving a fully-cached prompt
            # accrues nothing and keeps winning it, while one handed a cold
            # prompt accrues it and the next cold prompt goes elsewhere.
            for i in range(num_instances):
                recent[i] *= _KV_RECENT_DECAY
            recent[inst] += float(len(blocks) - matched) if blocks else _KV_UNKNOWN_COST_BLOCKS
        cached = max(0, min(matched * block_size, r.prompt_len - 1))
        if cached > 0:
            r.cached_prefix = cached
            r.num_computed = cached
            hits += 1
            inst_hits[inst] += 1
            cached_total += cached
            if lower_tiers:
                r.load_blocks = tuple(by_tier[1:])
        for i, k in enumerate(by_tier):
            tier_hits[i] += k
        blocks_total += len(blocks)
        blocks_hit += matched
        caches[inst].insert(blocks)
        per_inst[inst].append(r)

    # Resolving prefixes in schedule order says how much each request has to
    # prefill; it does not say when each one arrived. The per-instance loops
    # below are arrival-driven, so hand them back the stream they expect.
    for sub in per_inst:
        sub.sort(key=lambda x: (x.arrival_ms, x.idx))

    n = len(reqs)
    summary = {
        "num_instances": float(num_instances),
        "num_prefixes": float(max(0, max((r.prefix_id for r in reqs), default=-1) + 1)),
        "prefix_len": float(cached_total / max(1, hits)) if hits else 0.0,
        "block_size": float(block_size),
        "cache_blocks": float(cache_blocks),
        "evictions": float(sum(c.evictions for c in caches)),
        "swa_cache_blocks": float(swa_cache_blocks if not lower_tiers else 0),
        "swa_evictions": float(sum(getattr(c, "swa_evictions", 0) for c in caches)),
        "block_hit_rate": (blocks_hit / blocks_total) if blocks_total else 0.0,
        "hit_rate": (hits / n) if n else 0.0,
        "avg_cached_tokens": (cached_total / n) if n else 0.0,
        "min_inst_hit_rate": min(
            (inst_hits[i] / inst_reqs[i]) for i in range(num_instances) if inst_reqs[i]
        )
        if any(inst_reqs)
        else 0.0,
        "max_inst_hit_rate": max(
            (inst_hits[i] / inst_reqs[i]) for i in range(num_instances) if inst_reqs[i]
        )
        if any(inst_reqs)
        else 0.0,
    }
    if lower_tiers:
        names = ["hbm"] + [
            (tier_names[i] if i < len(tier_names) else f"tier{i + 1}")
            for i in range(len(lower_tiers))
        ]
        summary["tiers"] = {
            nm: {
                "capacity_blocks": float(caches[0].capacities[i]),
                "hit_blocks_frac": (tier_hits[i] / blocks_total) if blocks_total else 0.0,
                "demotions": float(sum(c.demotions[i] for c in caches)),
                "resident_blocks": float(sum(c._count[i] for c in caches)),
            }
            for i, nm in enumerate(names)
        }
    return per_inst, summary


def _aggregate_instances(results: list[DESResult], prefix_summary: dict[str, float]) -> DESResult:
    """Pool per-instance DESResults into one fleet-level DESResult.

    Latency distributions are recomputed from the pooled raw samples; system
    throughput / achieved rate sum across instances; makespan is the slowest
    instance; utilization is the per-instance mean.

    Packing is averaged across instances rather than dropped. Every field in it
    describes one engine's steps -- batch size, prefill-step share, KV
    utilisation, client count -- so a fleet mean is the meaningful pooling and a
    single instance passes through unchanged.
    """

    def _pool(key: str) -> list[float]:
        out: list[float] = []
        for r in results:
            if r.samples and r.samples.get(key):
                out.extend(r.samples[key])
        return out

    def dist(xs: list[float]) -> dict[str, float]:
        return _dist(xs)

    n_inst = max(1, len(results))
    makespan = max((r.makespan_ms for r in results), default=0.0)
    packing: dict[str, float] = {}
    for key in {k for r in results for k in (r.packing or {})}:
        vals = [float(r.packing[key]) for r in results if r.packing and key in r.packing]
        packing[key] = sum(vals) / len(vals) if vals else 0.0
    return DESResult(
        arrival_model=results[0].arrival_model if results else "poisson",
        offered_rate=sum(r.offered_rate for r in results),
        achieved_rate=sum(r.achieved_rate for r in results),
        utilization=sum(r.utilization for r in results) / n_inst,
        num_requests=sum(r.num_requests for r in results),
        makespan_ms=makespan,
        system_throughput_tps=sum(r.system_throughput_tps for r in results),
        system_total_throughput_tps=sum(r.system_total_throughput_tps for r in results),
        saturated=any(r.saturated for r in results),
        ttft=dist(_pool("ttft")),
        ttft_arrival=dist(_pool("ttft_arrival")),
        queue_wait=dist(_pool("queue_wait")),
        tpot=dist(_pool("tpot")),
        itl=dist(_pool("itl")),
        e2e=dist(_pool("e2e")),
        e2e_per_token=dist(_pool("e2e_per_token")),
        packing=packing,
        prefix=prefix_summary,
    )


def simulate_disaggregated(
    inference_config: InferenceConfig,
    projector: InferencePerformanceProjector,
    *,
    rate_per_s: float,
    arrival_model: str = "poisson",
    num_requests: int = 400,
    warmup_frac: float = 0.1,
    warmup_requests: int = 0,
    seed: int = 0,
    burstiness: float = 1.0,
    range_ratio: float = 1.0,
    kv_cache_tokens: int = 0,
    prebuilt: list[_Req] | None = None,
    closed_loop_clients: int = 0,
    closed_loop_think_ms: float = 0.0,
    return_samples: bool = False,
    duration_ms: float = 0.0,
    closed_loop_idle_cap_ms: float = 0.0,
    pool_kv_tokens: tuple[int, int] | None = None,
    tier_block_ms: Sequence[float] = (),
) -> DESResult:
    """Run a prefill pool and a decode pool as two stations on one clock.

    ``tier_block_ms`` prices the prefill pool's storage tiers below HBM as
    :func:`simulate_once` does: a request whose cache hit includes lower-tier
    blocks (``_Req.load_blocks``) joins its prefill replica's queue only once
    they have crossed that replica's host link, one request's blocks at a time,
    so the wait is queue time and lands on TTFT measured from arrival.

    The single-engine loop above cannot represent this topology, and did not try
    to: it has no notion of pools, so a disaggregated candidate handed to it was
    scheduled as one unified batch and priced with the parent's parallelism. The
    result was a colocated schedule wearing disaggregated step costs -- a number
    for a deployment that does not exist -- which is why the topology was kept
    out of the trace-driven results rather than reported from that path.

    Two things have to be true at once for the simulation to mean anything, and
    they pull against each other:

    * **The pools do not share a step.** Moving prefill off the decode GPUs is
      the entire argument for splitting, so no decode batch here ever carries a
      prefill chunk. That is the property the colocated path spends 6% of its
      steps and a third of its TPOT on.
    * **The pools do not share GPUs either.** They run *concurrently* on
      disjoint hardware. Time-sharing one engine between prefill-only and
      decode-only steps would also produce no mixed steps, and would be wrong
      in the other direction -- it serialises work that overlaps in the real
      deployment, inflating TTFT and TPOT together. So each station keeps its
      own clock, and they advance independently.

    A request therefore traverses: arrival, prefill queue, prefill batches on
    the prefill pool (whose last chunk emits token 1), a KV handoff charged per
    request, then a decode queue and pure decode steps on one replica of the
    decode pool. Each station is priced by its own pool's projector, so a TP4
    prefill pool beside two TP2 decode replicas costs what those shapes cost.

    Under a closed load the loop spans *both* stations: a client slot is
    released when its request retires from decode, not from prefill. That is
    what makes this a single event loop rather than two sequential replays --
    running the stations one after the other cannot represent the feedback,
    because each one's arrivals are the other's completions.

    Each prefill replica is its own station with its own clock and queue, and a
    request is routed to the least-loaded one when it is submitted, so
    ``prefill_replicas`` adds prefill capacity rather than only GPUs to the bill. Attention-DP inside a pool needs no lockstep here:
    the pool projector already prices attention at the per-rank request count
    for the replica's whole batch, and ``pool_kv_tokens`` carries each pool's
    replica-wide KV budget (the sum of its ranks' under attention-DP).
    """
    from .performance import _replica_gpus

    req = inference_config.request_config
    input_len = max(1, req.input_seq_len)
    output_len = max(1, req.output_seq_len)
    max_running = max(1, req.resolved_max_concurrency())
    # Only an explicit cap. The SGLang speculative default (48) is a colocated
    # server's setting; disaggregated recipes launch each pool with their own
    # (InferenceX's DeepSeek-V4 split runs decode at 1024 under attention-DP).
    cap_seqs = int(getattr(req, "max_num_seqs", 0) or 0)
    if cap_seqs > 0:
        max_running = min(max_running, cap_seqs)
    token_budget = int(req.max_num_batched_tokens or 0)  # 0 = unlimited
    long_prefill = int(req.chunked_prefill_size or 0)
    max_model_len = max(2, int(req.resolved_max_context_len()))
    spec_k = int(req.speculative_num_tokens or 0)
    accept = float(req.speculative_acceptance_rate or 0.0)
    spec_rates = None
    schedule = (
        projector.speculative_schedule() if hasattr(projector, "speculative_schedule") else None
    )
    if schedule is not None:
        spec_k, spec_rates = schedule
    q_len = (spec_k + 1) if spec_k > 0 else 1

    disagg = inference_config.disaggregation_config
    replicas = max(1, int(getattr(disagg, "decode_replicas", 1) or 1))
    p_replicas = max(1, int(getattr(disagg, "prefill_replicas", 1) or 1))
    p_max_running = d_max_running = max_running
    _pc = int(getattr(disagg, "prefill_max_running", 0) or 0)
    _dc = int(getattr(disagg, "decode_max_running", 0) or 0)
    if _pc > 0:
        p_max_running = min(max(1, req.resolved_max_concurrency()), _pc)
    if _dc > 0:
        d_max_running = min(max(1, req.resolved_max_concurrency()), _dc)
    prefill_proj, decode_proj = projector.pool_projectors()
    # A pool is simulated whole, not as one lockstep rank, so a prefill step
    # under attention-DP spreads its requests over the ranks rather than having
    # one rank attend over every prompt token in the step.
    p_kernel = _CostKernel(prefill_proj, q_len, dpa_spread=True, pool="prefill")
    d_kernel = _CostKernel(decode_proj, q_len, pool="decode")
    # Each attention-DP rank schedules prefill against its own token budget, so
    # the replica's step holds that many budgets' worth of prompt tokens, and a
    # request lives on one rank, so its chunk is capped at one rank's budget.
    rank_budget: float = math.inf
    if token_budget > 0:
        from .kv_cache import attention_dp_size

        p_dp = max(1, int(attention_dp_size(prefill_proj.cfg)))
        if p_dp > 1:
            rank_budget = token_budget
        token_budget *= p_dp
    p_gpus = _replica_gpus(prefill_proj.cfg) * p_replicas
    d_gpus = _replica_gpus(decode_proj.cfg) * replicas

    rng = random.Random(seed)
    clients = max(0, int(closed_loop_clients))
    closed_loop = clients > 0
    think_ms = max(0.0, float(closed_loop_think_ms))

    # ---- workload ----
    if prebuilt is not None:
        pending = prebuilt
    else:
        arrivals = (
            [0.0] * num_requests
            if closed_loop
            else _generate_arrivals(num_requests, rate_per_s, arrival_model, rng, burstiness)
        )
        pending = _build_workload(len(arrivals), arrivals, input_len, output_len, range_ratio, rng)
        # The flat prefix-cache hit rate, as in the colocated loop: the prefill
        # server computes only the uncached part of each prompt.
        hit = req.resolved_prefix_cache_hit_rate()
        if hit > 0.0:
            for r in pending:
                cached = max(0, min(int(r.prompt_len * hit), r.prompt_len - 1))
                if cached > 0:
                    r.cached_prefix = cached
                    r.num_computed = cached
    n = len(pending)
    if not n:
        return DESResult(
            arrival_model=arrival_model,
            offered_rate=rate_per_s,
            achieved_rate=0.0,
            utilization=0.0,
            num_requests=0,
            makespan_ms=0.0,
            system_throughput_tps=0.0,
            saturated=False,
        )
    if closed_loop:
        # All C clients start at once and the rest are issued on retirement, so
        # their arrival is unknown up front. Ordering is preserved, which is what
        # keeps a trace's content-addressed cache hits intact.
        clients = min(clients, n)
        for i, r in enumerate(pending):
            r.arrival_ms = 0.0 if i < clients else math.inf
        next_unissued = clients
    else:
        pending.sort(key=lambda r: r.arrival_ms)
        next_unissued = n

    _set_host_ms(pending, req, _split_host_projectors(prefill_proj, decode_proj))
    # The fitted per-uncached-token cost is prefill engine time. A prefill pool
    # carries no decodes for it to slow, so it is billed to the pool's steps,
    # where prompts queue for it, instead of to each prompt alone.
    split_unc_ms = 0.0
    split_unc_cap = 0
    if os.environ.get("INFERASIM_DES_SPLIT_STEP_UNCACHED") == "1":
        split_unc_ms = (
            max(0.0, float(getattr(req, "uncached_prompt_latency_us", 0.0) or 0.0)) / 1000.0
        )
        split_unc_cap = int(getattr(req, "uncached_prompt_latency_max_tokens", 0) or 0)
        if split_unc_ms > 0:
            for r in pending:
                u = max(0, r.prompt_len - r.cached_prefix)
                r.host_ms -= split_unc_ms * (min(u, split_unc_cap) if split_unc_cap > 0 else u)
        # Under attention-DP a step's prompts belong to different ranks, which
        # pay for their own in parallel.
        from .kv_cache import attention_dp_size

        split_unc_ms /= max(1, int(attention_dp_size(prefill_proj.cfg)))
    # Where the client's first token is stamped (INFERASIM_DES_SPLIT_TTFT).
    # "prefill": when the last prefill chunk emits it. "admit" (default): when
    # a decode replica takes the request into its batch, after the KV has
    # landed and a slot is free -- the router streams the response from the
    # decode server, so a request waiting for a decode slot waits before its
    # first token, not between its tokens. Of the three it tracks the 159
    # measured MI355X splits best. "step": at the end of that replica's first
    # decode step for it.
    ttft_mode = os.environ.get("INFERASIM_DES_SPLIT_TTFT", "admit")
    ttft_at_decode = ttft_mode == "step"
    ttft_at_admit = ttft_mode == "admit"

    # The KV pool is per *pool*, not per fleet. A prefill pool holds a prompt
    # only until the handoff, while a decode replica holds the whole sequence
    # for the generation's duration, so splitting the budget evenly would
    # mis-state both. Each station is given the pool it would actually have.
    pool_tokens = int(kv_cache_tokens or 0)
    p_pool, d_pool = (  # 0 = unlimited
        (int(pool_kv_tokens[0] or 0), int(pool_kv_tokens[1] or 0))
        if pool_kv_tokens
        else (pool_tokens, pool_tokens)
    )

    p_waiting: list[list[_Req]] = [[] for _ in range(p_replicas)]
    p_running: list[list[_Req]] = [[] for _ in range(p_replicas)]
    p_kv = [0] * p_replicas
    now_p = [0.0] * p_replicas
    p_busy = [0.0] * p_replicas
    xfer: list[tuple[float, _Req]] = []  # (ready_ms, req) in flight over the link
    d_waiting: list[list[_Req]] = [[] for _ in range(replicas)]
    d_running: list[list[_Req]] = [[] for _ in range(replicas)]
    d_kv = [0] * replicas
    now_d = [0.0] * replicas
    d_busy = [0.0] * replicas
    done: list[_Req] = []
    handoff: dict[int, float] = {}
    next_arrival = 0
    # Closed loop: issued requests keyed on arrival (see ``simulate_once``).
    idle_cap_ms = max(0.0, float(closed_loop_idle_cap_ms or 0.0))
    arrivals_heap: list[tuple[float, int, _Req]] = []
    if closed_loop:
        arrivals_heap = [(pending[i].arrival_ms, i, pending[i]) for i in range(clients)]
        heapq.heapify(arrivals_heap)
        next_arrival = n
    last_retire_ms = 0.0
    p_steps = 0
    d_steps = 0
    pk_p_batch = 0
    pk_d_batch = 0
    pk_q_tokens = 0
    pk_maxbatch = 0
    pk_kv_peak = 0
    backlog: list[tuple[float, int]] = []
    # Requests waiting on blocks from a lower tier: (lands_ms, idx, replica, req).
    p_loading: list[tuple[float, int, int, _Req]] = []
    p_nloading = [0] * p_replicas
    p_link_free = [[0.0] * len(tier_block_ms) for _ in range(p_replicas)]
    load_ms_total = 0.0
    load_reqs = 0

    def _ready_ms(r: _Req) -> float:
        return r.arrival_ms + r.kv_load_ms

    def _prefill_tokens(r: _Req, budget: float) -> int:
        need = r.prompt_len - r.num_computed
        if need <= 0:
            return 0
        if long_prefill > 0:
            need = min(need, long_prefill)
        need = min(need, budget)
        need = min(need, max_model_len - 1 - r.num_computed)
        return int(max(need, 0))

    def _release_arrivals(t: float) -> int:
        nonlocal next_arrival
        got = 0

        def _route(r: _Req) -> None:
            nonlocal load_ms_total, load_reqs
            if 0 <= r.pool_inst < p_replicas:
                j = r.pool_inst
            else:
                j = min(
                    range(p_replicas),
                    key=lambda i: (len(p_running[i]) + len(p_waiting[i]) + p_nloading[i], i),
                )
            if not tier_block_ms or not r.load_blocks or not any(r.load_blocks):
                p_waiting[j].append(r)
                return
            ready = r.arrival_ms
            for i, nb in enumerate(r.load_blocks[: len(tier_block_ms)]):
                if nb <= 0:
                    continue
                start = max(r.arrival_ms, p_link_free[j][i])
                p_link_free[j][i] = start + nb * tier_block_ms[i]
                ready = max(ready, p_link_free[j][i])
            r.kv_load_ms = ready - r.arrival_ms
            load_ms_total += r.kv_load_ms
            load_reqs += 1
            p_nloading[j] += 1
            heapq.heappush(p_loading, (ready, r.idx, j, r))

        while next_arrival < n and pending[next_arrival].arrival_ms <= t:
            _route(pending[next_arrival])
            next_arrival += 1
            got += 1
        while arrivals_heap and arrivals_heap[0][0] <= t:
            _route(heapq.heappop(arrivals_heap)[2])
            got += 1
        while p_loading and p_loading[0][0] <= t:
            _, _, j, r = heapq.heappop(p_loading)
            p_nloading[j] -= 1
            p_waiting[j].append(r)
            got += 1
        return got

    def _deliver_handoffs(t: float) -> int:
        """KV that has landed by ``t`` joins the least-loaded decode replica."""
        ready = [(ts, r) for (ts, r) in xfer if ts <= t]
        if not ready:
            return 0
        xfer[:] = [(ts, r) for (ts, r) in xfer if ts > t]
        # ``t`` is the furthest-ahead station's clock, so a handoff can be
        # delivered while its replica is still behind ``ts`` with requests
        # running. The replica's clock is not moved here: it admits the request
        # once its own clock reaches ``ts`` (``_step_decode``), and only an idle
        # replica jumps forward to meet it. Advancing a busy replica's clock to
        # the handoff skipped the time its running requests still had to
        # decode, which doubled the TPOT of attention-DP splits once prefill
        # steps became small and frequent.
        for ts, r in sorted(ready, key=lambda x: x[0]):
            k = min(range(replicas), key=lambda i: (len(d_running[i]) + len(d_waiting[i]), i))
            r.decode_ready_ms = ts
            d_waiting[k].append(r)
        return len(ready)

    def _step_prefill(j: int) -> bool:
        """One prefill-only batch on prefill replica ``j``."""
        nonlocal p_steps, pk_p_batch, pk_maxbatch, pk_kv_peak, pk_q_tokens
        # An idle prefill pool advances to meet the next request instead of
        # holding its clock where its last batch left it. The two stations keep
        # separate clocks and in a split it is decode that leads: a closed-loop
        # client retires on the decode clock and submits its replacement stamped
        # with that time, so a prefill pool that has drained its queue is behind
        # by however long it sat idle. The decode station already has this rule
        # -- ``_deliver_handoffs`` moves ``now_d`` up to the handoff it is given
        # -- and without the match here every request reissued while prefill was
        # idle stays invisible to it until its clock crawls forward a step at a
        # time, which is what collapsed a 32-client closed loop to one request
        # in flight and pinned the decode batch at 1.
        queue = p_waiting[j]
        if not p_running[j] and queue:
            now_p[j] = max(now_p[j], _ready_ms(queue[0]))
        budget: float = token_budget if token_budget > 0 else math.inf
        scheduled: list[tuple[_Req, int, int]] = []
        for r in p_running[j]:
            if budget < 1:
                break
            q = _prefill_tokens(r, min(budget, rank_budget))
            if q > 0:
                scheduled.append((r, q, r.num_computed))
                budget -= q
        while queue and budget >= 1 and len(p_running[j]) < p_max_running:
            head = queue[0]
            if _ready_ms(head) > now_p[j]:
                # Queued against the simulation clock but not yet submitted on
                # this station's (or its tier blocks not yet landed there), so
                # it waits rather than being prefilled before it can be.
                break
            # A prefill pool reserves the prompt it is about to compute; it hands
            # the KV off and frees it, so it is not charged for the generation.
            need_kv = head.prompt_len
            if p_pool > 0 and p_kv[j] + need_kv > p_pool:
                break
            q = _prefill_tokens(head, min(budget, rank_budget))
            if q <= 0:
                break
            queue.pop(0)
            head.status = "RUNNING"
            head.admit_ms = now_p[j]
            p_running[j].append(head)
            p_kv[j] += need_kv
            pk_kv_peak = max(pk_kv_peak, p_kv[j])
            scheduled.append((head, q, head.num_computed))
            budget -= q
        if not scheduled:
            return False
        prefill_q = sum(q for _, q, _ in scheduled)
        avg_kv = int(sum(kv + q for _, q, kv in scheduled) / len(scheduled))
        # num_decode=0: this station never co-schedules a decode, by construction.
        dt = p_kernel.mixed_step_ms(
            0,
            prefill_q,
            input_len,
            avg_kv,
            len(scheduled),
            prefill_seqs=[(q, kv) for _, q, kv in scheduled] if p_kernel.recording() else None,
        )
        if split_unc_ms > 0:
            billed = 0
            for r, q, _kv in scheduled:
                c = min(q, max(0, split_unc_cap - r.unc_billed)) if split_unc_cap > 0 else q
                r.unc_billed += c
                billed += c
            dt += split_unc_ms * billed
        now_p[j] += dt
        p_busy[j] += dt
        p_steps += 1
        pk_p_batch += len(scheduled)
        pk_q_tokens += prefill_q
        pk_maxbatch = max(pk_maxbatch, len(scheduled))
        finished: list[_Req] = []
        for r, q, _kv in scheduled:
            r.num_computed += q
            if r.num_computed >= r.prompt_len:
                r.prefill_done = True
                r.first_token_ms = now_p[j]  # the last prefill chunk emits token 1
                r.generated = 1
                r.itls.append(dt)
                finished.append(r)
        for r in finished:
            p_running[j].remove(r)
            p_kv[j] -= r.prompt_len
            if r.generated >= r.output_len:
                # A one-token request never reaches the decode pool.
                r.status = "FINISHED"
                r.finish_ms = now_p[j]
                done.append(r)
                if closed_loop:
                    _reissue(now_p[j])
                continue
            ms = projector.kv_handoff_ms(decode_proj, r.prompt_len)
            handoff[r.idx] = ms
            xfer.append((now_p[j] + ms, r))
        return True

    def _step_decode(k: int) -> bool:
        """One pure decode step on replica ``k``."""
        nonlocal d_steps, pk_d_batch, pk_maxbatch, pk_kv_peak, pk_q_tokens
        if not d_running[k] and d_waiting[k]:
            now_d[k] = max(now_d[k], min(r.decode_ready_ms for r in d_waiting[k]))
        while d_waiting[k] and len(d_running[k]) < d_max_running:
            head = d_waiting[k][0]
            if head.decode_ready_ms > now_d[k]:
                break
            need_kv = head.reserved_kv
            if d_pool > 0 and d_kv[k] + need_kv > d_pool:
                break
            d_waiting[k].pop(0)
            head.status = "RUNNING"
            if ttft_at_admit:
                head.first_token_ms = now_d[k]
            d_running[k].append(head)
            d_kv[k] += need_kv
            pk_kv_peak = max(pk_kv_peak, d_kv[k])
        if not d_running[k]:
            return False
        ctx = int(sum(r.kv_len for r in d_running[k]) / len(d_running[k]))
        dt = d_kernel.decode_step_ms(
            len(d_running[k]),
            ctx,
            kvs=[r.kv_len for r in d_running[k]] if d_kernel.recording() else None,
        )
        now_d[k] += dt
        d_busy[k] += dt
        d_steps += 1
        pk_d_batch += len(d_running[k])
        pk_q_tokens += len(d_running[k]) * q_len
        pk_maxbatch = max(pk_maxbatch, len(d_running[k]))
        still: list[_Req] = []
        for r in d_running[k]:
            if ttft_at_decode and not r.decode_seen:
                r.decode_seen = True
                r.first_token_ms = now_d[k]
            cap = r.output_len - r.generated
            if cap > 0:
                acc = _sample_accepted(rng, spec_k, accept, cap, spec_rates)
                r.generated += acc
                r.itls.extend([dt / acc] * acc)
            if r.generated >= r.output_len:
                r.status = "FINISHED"
                r.finish_ms = now_d[k]
                d_kv[k] -= r.reserved_kv
                done.append(r)
                if closed_loop:
                    _reissue(now_d[k])
            else:
                still.append(r)
        d_running[k] = still
        return True

    def _reissue(t: float) -> None:
        """A retired request frees its client slot, which submits the next one.

        The slot is released on *decode* retirement. Releasing it at the handoff
        would let a client hold two requests at once and report a concurrency
        the harness never ran.
        """
        nonlocal next_unissued, last_retire_ms
        last_retire_ms = max(last_retire_ms, t)
        if next_unissued < n:
            nxt = pending[next_unissued]
            nxt.arrival_ms = t + (think_ms if nxt.think_ms is None else nxt.think_ms)
            heapq.heappush(arrivals_heap, (nxt.arrival_ms, next_unissued, nxt))
            next_unissued += 1

    # ---- event loop ----
    # A station that cannot move is held out until something changes rather than
    # re-picked at the same clock, which would spin the loop forever: both step
    # functions decline to advance their own clock when they schedule nothing,
    # so "stuck" and "idle" look identical from outside. It happens for real --
    # a prompt longer than the model's context never finishes prefilling, and a
    # request whose reservation exceeds the whole KV pool is never admitted --
    # and the single-engine loop handles the same case by breaking out.
    stalled_p = [False] * p_replicas
    stalled_d = [False] * replicas

    def _unstall() -> None:
        for j in range(p_replicas):
            stalled_p[j] = False
        for i in range(replicas):
            stalled_d[i] = False

    guard = 0
    bound = 4000 * max(1, n)
    horizon = duration_ms if duration_ms and duration_ms > 0 else math.inf
    # The loop below is the reference. Without storage tiers, the idle cap or
    # the per-step uncached charge it is run by the native extension instead,
    # on a copy of the state, which hands back the locals the code after the
    # loop reads with the requests updated; when that declines (``None``)
    # nothing has changed and the loop runs here.
    _nat = None
    if not (tier_block_ms or idle_cap_ms > 0 or split_unc_ms > 0):
        _nat = _native_split_loop(
            pending,
            p_kernel,
            d_kernel,
            rng,
            projector,
            decode_proj,
            spec_k,
            (
                clients,
                closed_loop,
                think_ms,
                p_max_running,
                d_max_running,
                token_budget,
                rank_budget,
                long_prefill,
                max_model_len,
                spec_k,
                accept,
                spec_rates,
                q_len,
                input_len,
                p_replicas,
                replicas,
                p_pool,
                d_pool,
                ttft_at_decode,
                ttft_at_admit,
                horizon,
                bound,
            ),
        )
    if _nat is not None:
        (
            done,
            handoff,
            now_p,
            now_d,
            p_busy,
            d_busy,
            p_steps,
            d_steps,
            pk_p_batch,
            pk_d_batch,
            pk_q_tokens,
            pk_maxbatch,
            pk_kv_peak,
        ) = _nat
    while _nat is None and guard < bound:
        guard += 1
        # Both stations are fed against the simulation clock rather than the
        # prefill station's own. Gating arrivals on ``now_p`` hid every request
        # a client reissued at a decode-clock time from the pool that has to
        # prefill it.
        now_any = max([*now_p, *now_d])
        if now_any >= horizon:
            break
        moved = _release_arrivals(now_any) + _deliver_handoffs(now_any)
        if moved:
            _unstall()

        runnable: list[tuple[float, int]] = []
        for j in range(p_replicas):
            if (p_running[j] or p_waiting[j]) and not stalled_p[j]:
                runnable.append((now_p[j], -1 - j))
        for k in range(replicas):
            if (d_running[k] or d_waiting[k]) and not stalled_d[k]:
                runnable.append((now_d[k], k))
        if not runnable:
            if (
                idle_cap_ms > 0
                and arrivals_heap
                and not xfer
                and not any(p_running)
                and not any(p_waiting)
                and not any(d_running)
                and not any(d_waiting)
            ):
                lead = arrivals_heap[0][0] - (last_retire_ms + idle_cap_ms)
                if lead > 0:
                    arrivals_heap = [(a - lead, i, q) for a, i, q in arrivals_heap]
                    for _a, _i, q in arrivals_heap:
                        q.arrival_ms -= lead
            # Nothing resident anywhere: jump to the next thing that can happen.
            nxt = [
                t
                for t in (
                    pending[next_arrival].arrival_ms if next_arrival < n else None,
                    arrivals_heap[0][0] if arrivals_heap else None,
                    min((ts for ts, _ in xfer), default=None),
                    p_loading[0][0] if p_loading else None,
                )
                if t is not None and t < math.inf
            ]
            if not nxt:
                break
            t = min(nxt)
            for j in range(p_replicas):
                now_p[j] = max(now_p[j], t)
            for k in range(replicas):
                now_d[k] = max(now_d[k], t)
            continue
        _t, who = min(runnable)
        did = _step_prefill(-1 - who) if who < 0 else _step_decode(who)
        if did:
            # Any progress can unblock the other station -- a retiring decode
            # frees the KV a waiting prefill needs, and vice versa.
            _unstall()
        elif who < 0:
            stalled_p[-1 - who] = True
        else:
            stalled_d[who] = True
        backlog.append((max(now_p), sum(map(len, p_waiting))))

    # ---- aggregate ----
    done.sort(key=lambda r: r.finish_ms)
    sample = _scored_sample(done, warmup_frac, warmup_requests)
    detok_ms = max(0.0, req.detokenize_overhead_us) / 1000.0

    def _admit(r):
        return r.admit_ms if r.admit_ms >= 0 else r.arrival_ms

    # The client clocks TTFT to its first streamed token and TPOT over the rest
    # of the response, (end - first visible) / (output - 1) as AgentX does, so a
    # longer stream interval moves decode time from TPOT into TTFT.
    def _vis(r):
        return r.visible_ms if r.visible_ms >= 0 else r.first_token_ms

    ttft = [(_vis(r) - _admit(r)) + r.host_ms for r in sample if r.first_token_ms >= 0]
    ttft_arrival = [(_vis(r) - r.arrival_ms) + r.host_ms for r in sample if r.first_token_ms >= 0]
    queue_wait = [_admit(r) - r.arrival_ms for r in sample if r.first_token_ms >= 0]
    e2e = [
        (r.finish_ms - r.arrival_ms) + r.host_ms + detok_ms * r.generated
        for r in sample
        if r.finish_ms >= 0
    ]
    e2e_per_token = [
        ((r.finish_ms - r.arrival_ms) + r.host_ms + detok_ms * r.generated) / r.generated
        for r in sample
        if r.finish_ms >= 0 and r.generated > 0
    ]
    # TPOT spans token 1 to the last, so it carries the KV handoff and any wait
    # for a decode slot. Both are real delays between two tokens the client
    # sees, and pricing them anywhere else would hide the cost of the handoff.
    tpot = [
        (r.finish_ms - _vis(r)) / max(1, r.generated - 1) + detok_ms
        for r in sample
        if r.finish_ms >= 0 and r.generated > 1
    ]
    itl_dist, itl_all = _itl_dist(sample, detok_ms, bool(return_samples))

    makespan = max((r.finish_ms for r in done), default=0.0)
    total_out = sum(r.generated for r in done)
    if closed_loop and len(sample) >= 2:
        span_ms = max(r.finish_ms for r in sample) - min(r.arrival_ms for r in sample)
        out_sample = sum(r.generated for r in sample)
        achieved_rate = (len(sample) * 1000.0 / span_ms) if span_ms > 0 else 0.0
        sys_tps = (out_sample * 1000.0 / span_ms) if span_ms > 0 else 0.0
        tot_tokens = out_sample + sum(r.prompt_len for r in sample)
        tot_tps = (tot_tokens * 1000.0 / span_ms) if span_ms > 0 else 0.0
    else:
        achieved_rate = (len(done) * 1000.0 / makespan) if makespan > 0 else 0.0
        sys_tps = (total_out * 1000.0 / makespan) if makespan > 0 else 0.0
        tot_tokens = total_out + sum(r.prompt_len for r in done)
        tot_tps = (tot_tokens * 1000.0 / makespan) if makespan > 0 else 0.0

    # Fleet utilisation, GPU-weighted. An unweighted mean of the two stations
    # would rate a 4-GPU prefill pool and a 12-GPU decode pool as equals.
    total_gpus = max(1, p_gpus + d_gpus)
    busy_gpu_ms = sum(p_busy) * (p_gpus / p_replicas) + sum(d_busy) * (d_gpus / replicas)
    utilization = (busy_gpu_ms / (makespan * total_gpus)) if makespan > 0 else 0.0

    saturated = False
    if rate_per_s > 0 and achieved_rate < 0.5 * rate_per_s:
        saturated = True

    def dist(xs: list[float]) -> dict[str, float]:
        return _dist(xs)

    steps = p_steps + d_steps
    packing = {
        "num_steps": float(steps),
        "avg_batch_size": ((pk_p_batch + pk_d_batch) / steps) if steps else 0.0,
        "max_batch_size": float(pk_maxbatch),
        # Per *station*: a prefill batch and a decode batch are different
        # populations here, unlike the unified loop where one step holds both.
        "avg_prefill_reqs": (pk_p_batch / p_steps) if p_steps else 0.0,
        "avg_decode_reqs": (pk_d_batch / d_steps) if d_steps else 0.0,
        "avg_query_tokens": (pk_q_tokens / steps) if steps else 0.0,
        # Every prefill step is prefill-only and every decode step is
        # decode-only, so there is no mixed step to report a fraction of. This
        # is the topology's defining property, not a missing measurement.
        "prefill_step_fraction": (p_steps / steps) if steps else 0.0,
        "mixed_step_fraction": 0.0,
        "kv_peak_tokens": float(pk_kv_peak),
        "kv_utilization": (pk_kv_peak / d_pool) if d_pool > 0 else 0.0,
        "closed_loop_clients": float(clients),
        "disaggregated": 1.0,
        "prefill_utilization": (sum(p_busy) / p_replicas / makespan) if makespan > 0 else 0.0,
        "decode_utilization": ((sum(d_busy) / replicas / makespan) if makespan > 0 else 0.0),
        "kv_handoff_ms": (sum(handoff.values()) / len(handoff) if handoff else 0.0),
        "prefill_pool_gpus": float(p_gpus),
        "decode_pool_gpus": float(d_gpus),
    }
    if tier_block_ms:
        packing["tier_load_reqs"] = float(load_reqs)
        packing["tier_load_ms_mean"] = (load_ms_total / load_reqs) if load_reqs else 0.0

    # Time-averaged prompt KV the prefill pool holds for requests it has
    # admitted: until the handoff lands (SGLang frees a prefill request's KV
    # once its transfer completes), and, as an upper bound, until the request
    # retires from decode.
    t_end = max([*now_p, *now_d], default=0.0)
    if t_end > 0:
        held_handoff = held_retire = 0.0
        for r in pending:
            if r.admit_ms < 0:
                continue
            land = (r.first_token_ms + handoff.get(r.idx, 0.0)) if r.first_token_ms >= 0 else t_end
            fin = r.finish_ms if r.finish_ms >= 0 else t_end
            held_handoff += r.prompt_len * max(0.0, min(land, t_end) - r.admit_ms)
            held_retire += r.prompt_len * max(0.0, min(fin, t_end) - r.admit_ms)
        packing["prefill_live_tokens_mean"] = held_handoff / t_end / p_replicas
        packing["prefill_live_retire_tokens_mean"] = held_retire / t_end / p_replicas

    samples = None
    if return_samples:
        samples = {
            "ttft": ttft,
            "ttft_arrival": ttft_arrival,
            "queue_wait": queue_wait,
            "tpot": tpot,
            "itl": itl_all,
            "e2e": e2e,
            "e2e_per_token": e2e_per_token,
        }

    return DESResult(
        arrival_model="closed" if closed_loop else arrival_model,
        offered_rate=rate_per_s,
        achieved_rate=achieved_rate,
        utilization=utilization,
        num_requests=len(done),
        makespan_ms=makespan,
        system_throughput_tps=sys_tps,
        system_total_throughput_tps=tot_tps,
        saturated=saturated,
        ttft=dist(ttft),
        ttft_arrival=dist(ttft_arrival),
        queue_wait=dist(queue_wait),
        tpot=dist(tpot),
        itl=itl_dist,
        e2e=dist(e2e),
        e2e_per_token=dist(e2e_per_token),
        packing=packing,
        samples=samples,
    )


def simulate_multi_instance(
    inference_config: InferenceConfig,
    projector: InferencePerformanceProjector,
    *,
    rate_per_s: float,
    arrival_model: str,
    num_requests: int,
    seed: int,
    warmup_frac: float,
    warmup_requests: int,
    burstiness: float,
    range_ratio: float,
    kv_cache_tokens: int,
    num_instances: int,
    routing: str,
    overlap_weight: float,
    num_prefixes: int,
    prefix_len: int,
    prefix_zipf: float,
    block_size: int,
    cache_blocks: int,
    admit_backlog_only: bool = False,
    mooncake_rows: list[tuple[float, int, int, list[int]]] | None = None,
    closed_loop_clients: int = 0,
    duration_ms: float = 0.0,
    prefill_exclusive: bool = False,
    cache_shares_pool: bool = False,
    closed_loop_think_ms: float = 0.0,
    whole_context_residency: bool = False,
    closed_loop_idle_cap_ms: float = 0.0,
    lower_tier_blocks: Sequence[int] = (),
    tier_names: Sequence[str] = (),
    tier_block_ms: Sequence[float] = (),
) -> DESResult:
    """Route one arrival stream across ``num_instances`` replicas and pool.

    Prefix-cache hits are *derived* from a content-addressed block cache + the
    routing policy (not a static rate): ``kv`` / ``prefix_aware`` routing
    co-locate requests that share leading KV blocks on one instance, so a prefix
    is warmed once and reused; ``round_robin`` / ``random`` scatter them, forcing
    every instance to re-warm (more cold misses, higher TTFT). Block sequences
    come from a Mooncake trace (``mooncake_rows``) or are synthesised from the
    shared-prefix pool.
    """
    req = inference_config.request_config
    input_len = max(1, req.input_seq_len)
    output_len = max(1, req.output_seq_len)
    rng = random.Random(seed)
    bs = int(block_size) if block_size and block_size > 0 else _DEFAULT_BLOCK_SIZE
    hasher = _BlockHasher()

    def _trace_requests() -> list[_Req]:
        return _reqs_from_rows(mooncake_rows)

    if mooncake_rows is not None:
        # Trace-driven: arrivals, lengths and block hashes all come from the file.
        reqs = _trace_requests()
    else:
        arrivals = _generate_arrivals(num_requests, rate_per_s, arrival_model, rng, burstiness)
        reqs = _build_workload(len(arrivals), arrivals, input_len, output_len, range_ratio, rng)
        # A prefix pool with ``prefix_len == 0`` defaults to half the prompt.
        eff_prefix_len = (
            prefix_len if prefix_len > 0 else (input_len // 2 if num_prefixes > 0 else 0)
        )
        for r, pid in zip(reqs, _draw_prefix_ids(len(reqs), num_prefixes, prefix_zipf, rng)):
            r.prefix_id = pid
            r.blocks = _blocks_from_prefix(r.idx, r.prompt_len, pid, eff_prefix_len, bs, hasher)

    def _warm_and_run(pool_reqs: list[_Req], cap_blocks: int) -> DESResult:
        per_inst, prefix_summary = _route_and_warm(
            pool_reqs,
            policy=routing,
            num_instances=num_instances,
            block_size=bs,
            cache_blocks=cap_blocks,
            rng=random.Random(seed),
            overlap_weight=overlap_weight,
            waiting_depth=closed_loop_clients,
            resident_cap=_resident_cap(
                pool_reqs,
                kv_cache_tokens,
                inference_config.request_config.resolved_max_concurrency(),
                admit_backlog_only,
            ),
            lower_tiers=lower_tier_blocks,
            tier_names=tier_names,
            **_swa_cache(inference_config, kv_cache_tokens, bs),
        )
        prefix_summary["routing"] = (
            float(_ROUTING_POLICIES.index(routing)) if routing in _ROUTING_POLICIES else -1.0
        )
        prefix_summary["trace_driven"] = 1.0 if mooncake_rows is not None else 0.0

        results: list[DESResult] = []
        for i, sub in enumerate(per_inst):
            if not sub:
                continue
            # Per-instance offered rate ≈ its share of the global stream.
            inst_rate = rate_per_s * (len(sub) / len(pool_reqs)) if pool_reqs else rate_per_s
            results.append(
                simulate_once(
                    inference_config,
                    projector,
                    rate_per_s=inst_rate,
                    arrival_model=arrival_model,
                    seed=seed + i,
                    warmup_frac=warmup_frac,
                    warmup_requests=warmup_requests,
                    kv_cache_tokens=kv_cache_tokens,
                    prebuilt=sub,
                    return_samples=True,
                    # Concurrency is per engine, so every replica runs the full
                    # client count rather than a share of it.
                    closed_loop_clients=closed_loop_clients,
                    closed_loop_think_ms=closed_loop_think_ms,
                    closed_loop_idle_cap_ms=closed_loop_idle_cap_ms,
                    whole_context_residency=whole_context_residency,
                    # Every replica stops on the same clock: the window is the
                    # harness's, so it is not divided across instances the way
                    # the request stream is.
                    duration_ms=duration_ms,
                    # Whether prefill excludes decode is a property of the engine,
                    # so every replica schedules the same way.
                    prefill_exclusive=prefill_exclusive,
                    tier_block_ms=tier_block_ms,
                )
            )
        return _aggregate_instances(results, prefix_summary)

    agg = _warm_and_run(reqs, cache_blocks)
    # The cache and the running set are the same memory, and the warm pass runs
    # before there is a running set to measure. So measure one, then re-warm
    # against what it left free. Residency is independent of reuse, so the
    # second pass is the answer and not a step towards it.
    if cache_shares_pool and mooncake_rows is not None and kv_cache_tokens > 0:
        live = float((agg.packing or {}).get("kv_mean_tokens") or 0.0)
        free_blocks = _free_cache_blocks(kv_cache_tokens, live, bs, cache_blocks)
        if free_blocks != cache_blocks:
            agg = _warm_and_run(_trace_requests(), free_blocks)
            agg.prefix["cache_shares_pool"] = 1.0
            agg.prefix["cache_free_tokens"] = float(max(0.0, kv_cache_tokens - live))
    return agg


def run_des(
    inference_config: InferenceConfig,
    projector: InferencePerformanceProjector,
    *,
    arrival_model: str,
    rate_per_s: float,
    num_requests: int = 400,
    seed: int = 0,
    warmup_frac: float = 0.1,
    warmup_requests: int = 0,
    sweep: bool = False,
    burstiness: float = 1.0,
    range_ratio: float = 1.0,
    kv_cache_tokens: int = 0,
    workload_file: str | None = None,
    record_steps: bool = False,
    num_instances: int = 1,
    routing: str = "round_robin",
    overlap_weight: float = 1.0,
    num_prefixes: int = 0,
    prefix_len: int = 0,
    prefix_zipf: float = 0.0,
    cache_slots: int = 0,
    block_size: int = 0,
    cache_blocks: int = 0,
    mooncake_trace: str | None = None,
    duration_ms: float = 0.0,
    admit_backlog_only: bool = False,
    prefill_exclusive: bool = False,
    new_seqs_per_step: int = 0,
    closed_loop: bool = False,
    closed_loop_think_ms: float = 0.0,
    cache_shares_pool: bool = False,
    whole_context_residency: bool = False,
    closed_loop_idle_cap_ms: float = 0.0,
    kv_tiers: Sequence = (),
    kv_bytes_per_token: float = 0.0,
    pool_kv_tokens: tuple[int, int] | None = None,
) -> dict[str, object]:
    """Run the DES at the configured load and (optionally) a load sweep.

    ``kv_tiers`` (:class:`~.kv_tiers.KvTier`, fastest first) add storage
    below HBM to every instance's block cache, sized and priced from
    ``kv_bytes_per_token``, the per-GPU KV footprint of one token. They change
    anything only where there is a block cache to spill from -- a trace, a
    shared-prefix pool or a fleet. In a disaggregated split they sit under the
    prefill pool's cache, which is the one that serves prefix hits.

    Returns ``{"point": DESResult, "curve": [DESResult, ...],
    "max_sustainable_rate": mu}``. The sweep derives the engine's max-sustainable
    rate ``mu`` from the steady-state projection and samples fractions of it to
    trace the throughput-vs-latency knee.

    ``closed_loop`` runs the fixed-concurrency form instead: the resolved
    concurrency becomes a client count, there is no offered rate, and the load
    sweep is meaningless (concurrency is the load axis), so it is skipped.
    """
    out: dict[str, object] = {}
    # ``cache_blocks`` is the block-cache capacity; fall back to the legacy
    # ``cache_slots`` flag when the new one is unset.
    eff_cache_blocks = max(0, cache_blocks or cache_slots or 0)
    mooncake_rows = _load_mooncake_trace(mooncake_trace) if mooncake_trace else None
    tier_kw: dict[str, object] = {}
    if kv_tiers and kv_bytes_per_token > 0:
        _bs = int(block_size) if block_size and block_size > 0 else _DEFAULT_BLOCK_SIZE
        tier_kw = dict(
            lower_tier_blocks=[t.capacity_blocks(kv_bytes_per_token, _bs) for t in kv_tiers],
            tier_names=[t.name for t in kv_tiers],
            tier_block_ms=[t.block_load_ms(kv_bytes_per_token, _bs) for t in kv_tiers],
        )

    # A split is a different topology, not a different setting, so it gets the
    # two-station loop rather than the unified-batch one. Routed before every
    # other branch because the alternative is not a worse simulation of this
    # deployment -- it is a simulation of a colocated one, which the single
    # engine has no way to say it is doing.
    if getattr(getattr(inference_config, "disaggregation_config", None), "enabled", False):
        bs = int(block_size) if block_size and block_size > 0 else _DEFAULT_BLOCK_SIZE
        # SGLang's prefill server admits first-come-first-served unless the
        # recipe sets another --schedule-policy, and only requests waiting on
        # prefill are queued there, not every client: the longest-prefix window
        # over all C clients keeps reuse near its ceiling at any cache size.
        split_fcfs = os.environ.get("INFERASIM_DES_SPLIT_FCFS") == "1"
        # The prefill pool also holds the KV of the requests it is serving, so
        # the prefix cache gets what they leave free: "handoff" holds a prompt
        # from admission until its transfer lands, "retire" until it leaves
        # decode (an upper bound, not an SGLang behaviour).
        inflight = os.environ.get("INFERASIM_DES_SPLIT_INFLIGHT", "")

        def _split_warm_and_run(cap_blocks: int):
            reqs = None
            prefix_summary: dict[str, float] | None = None
            if mooncake_rows is not None:
                reqs = _reqs_from_rows(mooncake_rows)
                # The prefill pool is what owns a prefix cache here: each prefill
                # replica holds its own, and a conversation stays on the replica
                # that holds its prefix, as across a colocated fleet.
                p_rep = max(
                    1,
                    int(
                        getattr(inference_config.disaggregation_config, "prefill_replicas", 1) or 1
                    ),
                )
                per_inst, prefix_summary = _route_and_warm(
                    reqs,
                    policy="kv",
                    num_instances=p_rep,
                    block_size=bs,
                    cache_blocks=cap_blocks,
                    rng=random.Random(seed),
                    overlap_weight=overlap_weight,
                    waiting_depth=(
                        inference_config.request_config.resolved_max_concurrency()
                        if closed_loop and not split_fcfs
                        else 0
                    ),
                    resident_cap=_resident_cap(
                        reqs,
                        kv_cache_tokens,
                        inference_config.request_config.resolved_max_concurrency(),
                        admit_backlog_only,
                    ),
                    lower_tiers=tier_kw.get("lower_tier_blocks", ()),
                    tier_names=tier_kw.get("tier_names", ()),
                )
                prefix_summary["routing"] = float(_ROUTING_POLICIES.index("kv"))
                prefix_summary["trace_driven"] = 1.0
                for i, sub in enumerate(per_inst):
                    for r in sub:
                        r.pool_inst = i
            eff_rate = rate_per_s
            if mooncake_rows and not closed_loop:
                span_s = (
                    max(r[0] for r in mooncake_rows) - min(r[0] for r in mooncake_rows)
                ) / 1000.0
                eff_rate = (len(mooncake_rows) / span_s) if span_s > 0 else rate_per_s
            point = simulate_disaggregated(
                inference_config,
                projector,
                rate_per_s=eff_rate,
                arrival_model=arrival_model
                if arrival_model in ("poisson", "deterministic")
                else "poisson",
                num_requests=num_requests,
                seed=seed,
                warmup_frac=warmup_frac,
                warmup_requests=warmup_requests,
                burstiness=burstiness,
                range_ratio=range_ratio,
                kv_cache_tokens=kv_cache_tokens,
                prebuilt=reqs,
                closed_loop_clients=(
                    inference_config.request_config.resolved_max_concurrency() if closed_loop else 0
                ),
                closed_loop_think_ms=closed_loop_think_ms,
                closed_loop_idle_cap_ms=closed_loop_idle_cap_ms,
                duration_ms=duration_ms,
                pool_kv_tokens=pool_kv_tokens,
                tier_block_ms=tier_kw.get("tier_block_ms", ()) if reqs is not None else (),
            )
            if prefix_summary is not None and reqs is not None:
                # The summary above covers every trace row; the run is scored on
                # the requests it served inside the window, so report their
                # token split too.
                served = [r for r in reqs if r.first_token_ms >= 0]
                tot = sum(r.prompt_len for r in served)
                if tot > 0 and tier_kw.get("tier_names"):
                    low = [
                        sum(r.load_blocks[i] for r in served if len(r.load_blocks) > i) * bs
                        for i in range(len(tier_kw["tier_names"]))
                    ]
                    hbm = sum(r.cached_prefix for r in served) - sum(low)
                    prefix_summary["served_tiers"] = {
                        "hbm": hbm / tot,
                        **{nm: v / tot for nm, v in zip(tier_kw["tier_names"], low)},
                    }
                    prefix_summary["served_requests"] = float(len(served))
            return point, prefix_summary

        point, prefix_summary = _split_warm_and_run(eff_cache_blocks)
        if inflight in ("handoff", "retire") and mooncake_rows is not None and eff_cache_blocks > 0:
            key = (
                "prefill_live_tokens_mean"
                if inflight == "handoff"
                else "prefill_live_retire_tokens_mean"
            )
            live = float((point.packing or {}).get(key) or 0.0)
            free_blocks = _free_cache_blocks(eff_cache_blocks * bs, live, bs, eff_cache_blocks)
            if free_blocks != eff_cache_blocks:
                point, prefix_summary = _split_warm_and_run(free_blocks)
            if prefix_summary is not None:
                prefix_summary["prefill_live_tokens"] = live
                prefix_summary["cache_free_tokens"] = float(free_blocks * bs)
        # The split warms a prefix cache exactly as the colocated path does,
        # but discarded the summary, so every disaggregated row reported no
        # hit rate at all -- indistinguishable, to anyone reading the output,
        # from a split that never reuses anything.
        out["point"] = point
        if prefix_summary is not None:
            out["point"].prefix = prefix_summary
        return out
    if closed_loop:
        clients = inference_config.request_config.resolved_max_concurrency()
        if mooncake_rows is not None or (num_prefixes or 0) > 0 or (num_instances or 1) > 1:
            # There is a block cache to model, so the requests have to be built
            # and warmed before the arrivals are replaced by client slots.
            out["point"] = simulate_multi_instance(
                inference_config,
                projector,
                rate_per_s=0.0,
                arrival_model="poisson",
                num_requests=num_requests,
                seed=seed,
                warmup_frac=warmup_frac,
                warmup_requests=warmup_requests,
                burstiness=burstiness,
                range_ratio=range_ratio,
                kv_cache_tokens=kv_cache_tokens,
                num_instances=max(1, num_instances or 1),
                routing=routing if routing in _ROUTING_POLICIES else "round_robin",
                overlap_weight=overlap_weight,
                num_prefixes=max(0, num_prefixes or 0),
                prefix_len=max(0, prefix_len or 0),
                prefix_zipf=max(0.0, prefix_zipf or 0.0),
                block_size=max(0, block_size or 0),
                cache_blocks=eff_cache_blocks,
                admit_backlog_only=admit_backlog_only,
                mooncake_rows=mooncake_rows,
                closed_loop_clients=clients,
                closed_loop_think_ms=closed_loop_think_ms,
                closed_loop_idle_cap_ms=closed_loop_idle_cap_ms,
                duration_ms=duration_ms,
                prefill_exclusive=prefill_exclusive,
                cache_shares_pool=cache_shares_pool,
                whole_context_residency=whole_context_residency,
                **tier_kw,
            )
            return out
        out["point"] = simulate_once(
            inference_config,
            projector,
            rate_per_s=0.0,
            arrival_model="closed",
            num_requests=num_requests,
            seed=seed,
            warmup_frac=warmup_frac,
            warmup_requests=warmup_requests,
            range_ratio=range_ratio,
            kv_cache_tokens=kv_cache_tokens,
            record_steps=record_steps,
            closed_loop_clients=clients,
            closed_loop_think_ms=closed_loop_think_ms,
            closed_loop_idle_cap_ms=closed_loop_idle_cap_ms,
            whole_context_residency=whole_context_residency,
            prefill_exclusive=prefill_exclusive,
            new_seqs_per_step=new_seqs_per_step,
            duration_ms=duration_ms,
        )
        return out
    # A block cache is modelled whenever there is a fleet, a synthetic prefix
    # pool, or a trace to replay.
    multi = (num_instances or 1) > 1 or (num_prefixes or 0) > 0 or mooncake_rows is not None
    if multi and not workload_file:
        eff_rate = rate_per_s
        if mooncake_rows:
            span_s = (max(r[0] for r in mooncake_rows) - min(r[0] for r in mooncake_rows)) / 1000.0
            eff_rate = (len(mooncake_rows) / span_s) if span_s > 0 else rate_per_s
        out["point"] = simulate_multi_instance(
            inference_config,
            projector,
            rate_per_s=eff_rate,
            arrival_model=arrival_model
            if arrival_model in ("poisson", "deterministic")
            else "poisson",
            num_requests=num_requests,
            seed=seed,
            warmup_frac=warmup_frac,
            warmup_requests=warmup_requests,
            burstiness=burstiness,
            range_ratio=range_ratio,
            kv_cache_tokens=kv_cache_tokens,
            num_instances=max(1, num_instances or 1),
            routing=routing if routing in _ROUTING_POLICIES else "round_robin",
            overlap_weight=overlap_weight,
            num_prefixes=max(0, num_prefixes or 0),
            prefix_len=max(0, prefix_len or 0),
            prefix_zipf=max(0.0, prefix_zipf or 0.0),
            block_size=max(0, block_size or 0),
            cache_blocks=eff_cache_blocks,
            admit_backlog_only=admit_backlog_only,
            mooncake_rows=mooncake_rows,
            duration_ms=duration_ms,
            prefill_exclusive=prefill_exclusive,
            cache_shares_pool=cache_shares_pool,
            whole_context_residency=whole_context_residency,
            **tier_kw,
        )
        return out
    out["point"] = simulate_once(
        inference_config,
        projector,
        rate_per_s=rate_per_s,
        arrival_model=arrival_model,
        num_requests=num_requests,
        seed=seed,
        warmup_frac=warmup_frac,
        warmup_requests=warmup_requests,
        burstiness=burstiness,
        range_ratio=range_ratio,
        kv_cache_tokens=kv_cache_tokens,
        workload_file=workload_file,
        record_steps=record_steps,
        duration_ms=duration_ms,
    )

    if sweep and not workload_file:
        steady = projector.project()
        osl = max(1, inference_config.request_config.output_seq_len)
        mu = (steady.decode_throughput_tps / osl) if steady.decode_throughput_tps > 0 else 0.0
        curve: list[DESResult] = []
        if mu > 0:
            sweep_n = min(num_requests, 300)
            fracs = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
            rates = sorted({round(f * mu, 4) for f in fracs} | {round(rate_per_s, 4)})
            for lam in rates:
                if lam <= 0:
                    continue
                # The sweep replays other loads; the GEMM trace is of this one.
                with gemm_shapes.paused():
                    curve.append(
                        simulate_once(
                            inference_config,
                            projector,
                            rate_per_s=lam,
                            arrival_model=arrival_model,
                            num_requests=sweep_n,
                            seed=seed,
                            warmup_frac=warmup_frac,
                            warmup_requests=warmup_requests,
                            burstiness=burstiness,
                            range_ratio=range_ratio,
                            kv_cache_tokens=kv_cache_tokens,
                        )
                    )
        out["curve"] = curve
        out["max_sustainable_rate"] = mu
    return out


# ---------------------------
# Optional native acceleration
# ---------------------------
#
# The scheduling loop in ``simulate_once`` is the reference. When the Rust
# extension is available (see ``infera.projection.native``) the same loop runs
# there for the ordinary modes -- open or closed arrivals, KV pool, chunked or
# exclusive prefill, speculative decoding, a horizon -- calling the same cost
# kernel and the same random generator in the same order. Session replays,
# storage tiers, the serial front end, the prefill delayer, the idle cap,
# prefill spacing, grouped admission, a stream interval above one token, the
# one-off engine time, per-request acceptance, per-step records and shape
# traces always run in Python.


def _install_native():
    global _NATIVE_LOOP, _NATIVE_LOOP_GUARDS, _NATIVE_DECODE_GUARDS
    global _NATIVE_SPLIT_LOOP, _NATIVE_SPLIT_GUARDS
    from infera.projection import native as _native

    ext = _native.load()
    if ext is None or not hasattr(ext, "des_loop"):
        return
    _NATIVE_LOOP_GUARDS = (
        _Req.__dict__.get("reserved_kv"),
        _Req.__dict__.get("kv_len"),
        _sample_accepted,
    )
    _NATIVE_DECODE_GUARDS = (
        _CostKernel.__dict__.get("decode_step_ms"),
        _CostKernel.__dict__.get("_bucket"),
        _CostKernel.__dict__.get("_record"),
    )
    _NATIVE_LOOP = ext.des_loop
    if hasattr(ext, "des_split_loop"):
        _NATIVE_SPLIT_GUARDS = (
            _Req.__dict__.get("reserved_kv"),
            _Req.__dict__.get("kv_len"),
            _Req.__dict__.get("__eq__"),
            _sample_accepted,
        )
        _NATIVE_SPLIT_LOOP = ext.des_split_loop
    _install_native_stats(ext)


def _same_number(a, b) -> bool:
    return type(a) is type(b) and float(a).hex() == float(b).hex()


def _native_stats_agree(native_dist, native_slope, native_itl=None) -> bool:
    """Whether the native statistics reproduce this interpreter's, on samples chosen to tell.

    The built-in ``sum()`` adds ``float``s with a compensation term and other
    numbers without one, and how it does so is a detail of the interpreter
    release. The samples below come out differently under any other rule, so
    a native kernel written for a different one is simply not installed.
    """
    np64 = getattr(sys.modules.get("numpy"), "float64", None)
    floats = [1e16, 1.0, 1.0, -1e16, 0.1, 0.2, 0.3, 1e-3, 7.5, -0.0, 0.1, 3e15, 2.5, -3e15]
    samples = [floats, floats[::-1], floats[:3], []]
    if np64 is not None:
        numpy = [np64(x) for x in floats]
        samples += [numpy, floats[:6] + numpy[6:] + floats, numpy[:2] + floats, [np64(1.5)]]
    try:
        for xs in samples:
            want, got = _dist(xs), native_dist(xs)
            if got is None or list(got) != list(want):
                return False
            if not all(_same_number(got[k], want[k]) for k in want):
                return False
            ys = [x * 0.5 + i for i, x in enumerate(xs)]
            if len(xs) >= 2:
                got = native_slope(xs, ys)
                if got is None or not _same_number(got, _slope(xs, ys)):
                    return False
        if native_itl is not None:
            reqs = [
                _Req(idx=i, arrival_ms=0.0, prompt_len=1, output_len=1, itls=list(xs))
                for i, xs in enumerate(samples)
            ]
            for sample, detok_ms, keep in (
                (reqs, 0.0, True),
                (reqs, 0.0125, True),
                (reqs[::-1], 0.0125, False),
                (reqs[3:4], 0.5, True),
                (reqs[-1:], 1e16, False),
            ):
                want = _itl_dist(sample, detok_ms, keep)
                got = native_itl(_Req, sample, detok_ms, keep)
                if got is None or list(got[0]) != list(want[0]):
                    return False
                if not all(_same_number(got[0][k], want[0][k]) for k in want[0]):
                    return False
                if type(got[1]) is not type(want[1]):
                    return False
                if keep and not (
                    len(got[1]) == len(want[1]) and all(map(_same_number, got[1], want[1]))
                ):
                    return False
    except Exception:  # noqa: BLE001 - whatever went wrong, the Python functions stay
        return False
    return True


def _install_native_stats(ext) -> None:
    """Rebind ``_dist``, ``_slope`` and ``_itl_dist`` to wrappers that ask the extension first."""
    native_dist = getattr(ext, "des_dist", None)
    native_slope = getattr(ext, "des_slope", None)
    native_itl = getattr(ext, "des_itl_dist", None)
    if native_dist is None or native_slope is None:
        return
    if not _native_stats_agree(native_dist, native_slope, native_itl):
        return
    py_dist, py_slope, py_itl = _dist, _slope, _itl_dist
    pct_sorted, band_sorted = _pct_sorted, _band_sorted

    def stock_helpers():
        # ``_pct_sorted`` and ``_band_sorted`` are folded into the native functions.
        return _pct_sorted is pct_sorted and _band_sorted is band_sorted

    def dist(xs):
        out = native_dist(xs) if stock_helpers() else None
        return py_dist(xs) if out is None else out

    def slope(xs, ys):
        out = native_slope(xs, ys)
        return py_slope(xs, ys) if out is None else out

    def itl_dist(sample, detok_ms, keep):
        # The native function is ``_itl_dist`` with ``_dist`` folded in.
        out = None
        if _dist is dist and stock_helpers():
            out = native_itl(_Req, sample, detok_ms, keep)
        return py_itl(sample, detok_ms, keep) if out is None else out

    wrappers = [(dist, py_dist), (slope, py_slope)]
    if native_itl is not None:
        wrappers.append((itl_dist, py_itl))
    for wrapper, reference in wrappers:
        wrapper.__name__ = reference.__name__
        wrapper.__qualname__ = reference.__qualname__
        wrapper.__doc__ = reference.__doc__
        wrapper.__wrapped__ = reference
        globals()[reference.__name__] = wrapper


_install_native()
