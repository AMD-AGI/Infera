###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The ceiling bound, and the headroom between it and the expected projection.

An expected projection prices the stack as it runs today, which is what a
calibration fits. A better kernel, a fused one or proper overlap then beats it,
and a projection that a measurement beats cannot say what is left to win. The
ceiling prices the same deployment with each lever at its physical best:

  * ``overlap`` -- communication hides behind the layer's compute, up to that
    compute; the expert A2A and all-reduce share it.
  * ``fusion``  -- norms, residual adds, casts, the expert permute and the
    activation fold into the GEMM or attention kernel beside them, so their
    HBM round trips go.
  * ``launch``  -- no per-step host overhead, per-kernel occupancy, launch
    floor or mixed-step penalty: graph-captured, persistent-kernel behaviour.
  * ``kernel``  -- every kernel at its physical floor: its FLOPs at the dtype's
    datasheet peak or its bytes at peak HBM bandwidth, whichever is longer, and
    a collective's bytes over the links at their raw bandwidth. The engine's
    unmodelled kernels cost nothing. Origami's and the SDPA simulator's
    kernels price the expected bound; a measured kernel can beat them.
  * ``cache``   -- the prefix cache keeps every prefix it has seen, so a
    request misses only on what no earlier request sent.

The DES prices each step from its kernels under these levers, so a measurement
above the ceiling is a modelling error to fix, not a better kernel. The
headroom, split by lever, is what a tuning loop has left to chase, and where.

The physical best is a bound, not a target: no kernel runs at the datasheet
peak, and a step is not one kernel. Two request fields say what can be reached
instead, and the ceiling is then the best a stack could be built to:

  * ``ceiling_kernel_efficiency`` (``--ceiling-kernel-efficiency``) -- the
    fraction of peak the kernel lever prices at: a kernel takes its floor over
    this, and never longer than it takes today.
  * ``ceiling_kernel_occupancy_us`` (``--ceiling-kernel-occupancy-us``) -- the
    device occupancy the launch lever leaves on each kernel fusion did not
    remove. Graph replay takes the host dispatch away, not the kernels, so a
    decode step of a few rows stays bound by how many kernels it issues, and
    fusion is what shortens it. A kernel at its ceiling pays it as well: one
    that is launch-bound today does not shrink to the bytes it moves.

With either set the kernel lever scales the step the projector prices rather
than replacing it with the kernels' floors (``step_mix.kernel_reach_factor``).
The step model and the kernel trace are two descriptions of one step and do
not agree on its level: a long-context decode of a sparse-attention model
keeps a charge in the first, fitted to served steps, that no kernel of the
second carries. Priced from the floors alone that difference was booked as
kernel headroom (DeepSeek-V4 at 535k tokens of context: 2.1x where its kernels
have 1.26x). A collective keeps its latency under the kernel lever: at decode
message sizes it is not bound by link bandwidth, and ``overlap`` is the lever
that hides it.

A lever can also be held to part of the step, which is how one change is
priced rather than a bound on all of them (:mod:`directions`):

  * ``ceiling_kernel_ops`` (``--ceiling-kernel-ops``) -- the kernel lever acts
    on the kernels whose op is named, and the rest run as today.
  * ``ceiling_fused_ops`` (``--ceiling-fused-ops``) -- the fusion lever folds
    the named ops and no others.
  * ``ceiling_kernel_target`` (``--ceiling-kernel-target``) -- what the kernel
    lever prices a kernel at, instead of its floor. ``estimate`` is the
    simulator's estimate of it: the kernel as it is written, efficiently
    implemented and as light to launch as the simulators assume. A
    calibration says how far above that the stack runs it today. ``body`` is
    the same estimate with a call still costing what launching it costs today
    (a calibration's ``min_us``, or the cheapest launch it measured on the
    stack where the kernel has none): a faster kernel body does not remove
    its launch, fewer or lighter launches do. The estimate is a kernel model's
    (Origami, the SDPA simulator, the collectives model) and, for a kernel
    the simulators have no model of, the flop/byte roofline's. ``scale`` is
    ``ceiling_kernel_scale`` (``--ceiling-kernel-scale``) of what the kernel
    takes today, and no less than its floor: the effect a technique was
    measured to have on such kernels elsewhere, applied to this point's
    (:mod:`techniques`). ``bytes`` is the named kernels moving
    ``ceiling_kernel_scale`` of their bytes (a narrower dtype on the wire or
    in the cache): where bytes are what bounds a kernel, the bytes it no
    longer moves come off at the raw rate, and the rest of the call stays.
  * ``ceiling_overlap_ops`` (``--ceiling-overlap-ops``) -- the overlap lever
    hides the kernels named and no others. A named collective hides behind
    the step's compute. A named compute kernel runs on a stream of its own:
    the longest named call stays on the main stream, and each of the others
    still costs a launch (the fork and the join) and its floor (the device
    time its work needs); what it takes beyond those hides behind the rest.

A kernel is named ``OP`` or ``POOL:OP`` (``fnmatch`` patterns), and
``OP@KEY=VALUE`` holds it to the calls whose kernel-report field has that
value: ``attn_decode@window=0`` is full attention.

Such a lever is priced by the replay from the step's kernels
(``step_mix.cost_step_ms`` under a calibration, ``step_mix.scoped_step_ms``
without one); the analytic projection leaves it out.
"""

from __future__ import annotations

LEVERS = ("overlap", "fusion", "launch", "kernel", "cache")
BOUNDS = ("expected", "ceiling")
KERNEL_TARGETS = ("floor", "estimate", "body", "scale", "bytes")


def parse_levers(text) -> tuple:
    names = [t.strip() for t in str(text or "").split(",") if t.strip()]
    bad = [n for n in names if n not in LEVERS]
    if bad or not names:
        raise ValueError(f"ceiling levers {bad or names!r}: choose from {', '.join(LEVERS)}")
    return tuple(dict.fromkeys(names))


def parse_ops(text) -> tuple:
    """Kernel op names (or ``fnmatch`` patterns) a lever is limited to, comma-separated."""
    names = [t.strip() for t in str(text or "").split(",") if t.strip()]
    if not names:
        raise ValueError("a lever's ops: name at least one kernel op")
    return tuple(dict.fromkeys(names))


def check_bound(req, *, benchmark: bool) -> None:
    bound = getattr(req, "projection_bound", "expected")
    if bound not in BOUNDS:
        raise ValueError(f"projection bound {bound!r}: choose from {', '.join(BOUNDS)}")
    bad = [n for n in getattr(req, "ceiling_levers", ()) if n not in LEVERS]
    if bad:
        raise ValueError(f"ceiling levers {bad!r}: choose from {', '.join(LEVERS)}")
    eff = float(getattr(req, "ceiling_kernel_efficiency", 1.0) or 0.0)
    if not 0.0 < eff <= 1.0:
        raise ValueError(f"ceiling kernel efficiency {eff:g}: a fraction of peak in (0, 1]")
    if float(getattr(req, "ceiling_kernel_occupancy_us", 0.0) or 0.0) < 0.0:
        raise ValueError("ceiling kernel occupancy must be >= 0 us")
    target = getattr(req, "ceiling_kernel_target", "floor")
    if target not in KERNEL_TARGETS:
        raise ValueError(
            f"ceiling kernel target {target!r}: choose from {', '.join(KERNEL_TARGETS)}"
        )
    scale = float(getattr(req, "ceiling_kernel_scale", 1.0))
    if not 0.0 <= scale <= 1.0:
        raise ValueError(f"ceiling kernel scale {scale:g}: a fraction of today's time in [0, 1]")
    if target in ("scale", "bytes") and not getattr(req, "ceiling_kernel_ops", ()):
        raise ValueError(
            f"ceiling kernel target {target!r} needs --ceiling-kernel-ops: whose kernels"
        )
    if bound == "ceiling" and benchmark:
        raise ValueError(
            "the ceiling bound is priced from the simulator; a measured anchor "
            "already carries today's overheads, so project it in simulate mode"
        )


def _metrics(perf) -> dict:
    return {
        "output_tput_per_gpu": round(float(perf.decode_throughput_tps_per_gpu), 2),
        "tpot_ms": round(float(perf.itl_ms), 4),
        "ttft_ms": round(float(perf.ttft_ms), 3),
        "decode_step_ms": round(float(perf.decode_step_latency_ms), 4),
    }


def _gain_pct(new: float, base: float) -> float:
    return round(100.0 * (new / base - 1.0), 2) if base > 0 else 0.0


def headroom(projector, measured_tput_per_gpu: float | None = None) -> dict:
    """Expected and ceiling output throughput per GPU, what each lever buys on
    its own, and a waterfall adding them biggest first. Levers interact (less
    compute hides less communication), so the waterfall's steps, not the
    standalone gains, sum to the total."""
    if projector.is_benchmark_calibrated:
        raise ValueError("headroom is priced from the simulator; project in simulate mode")
    with projector.bound("expected"):
        exp = _metrics(projector.project())
    alone = {}
    for lever in LEVERS:
        with projector.bound("ceiling", (lever,)):
            alone[lever] = _metrics(projector.project())
    with projector.bound("ceiling", LEVERS):
        ceil = _metrics(projector.project())

    base = exp["output_tput_per_gpu"]
    order = sorted(LEVERS, key=lambda n: -alone[n]["output_tput_per_gpu"])
    waterfall, applied, prev = [], [], base
    for lever in order:
        applied.append(lever)
        with projector.bound("ceiling", applied):
            tput = float(projector.project().decode_throughput_tps_per_gpu)
        waterfall.append(
            {
                "lever": lever,
                "output_tput_per_gpu": round(tput, 2),
                "step_pct": _gain_pct(tput, prev),
            }
        )
        prev = tput

    rep = {
        "expected": exp,
        "ceiling": ceil,
        "headroom_pct": _gain_pct(ceil["output_tput_per_gpu"], base),
        "levers": [
            {"lever": n, **alone[n], "gain_pct": _gain_pct(alone[n]["output_tput_per_gpu"], base)}
            for n in order
        ],
        "waterfall": waterfall,
    }
    if measured_tput_per_gpu:
        m = float(measured_tput_per_gpu)
        top = ceil["output_tput_per_gpu"]
        rep["measured"] = {
            "output_tput_per_gpu": m,
            "of_expected": round(m / base, 4) if base > 0 else None,
            "of_ceiling": round(m / top, 4) if top > 0 else None,
            "above_ceiling": bool(m > top),
        }
    return rep
