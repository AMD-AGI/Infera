"""Fit the ``hip_ep`` runtime's free terms to measured HIP EP forwards.

The structure is read off HIP EP per-op profiles (``HIPDNN_EP_PERF=1``), not fitted:
q/k/v, o, gate, up and down are separate GEMMs, an RMSNorm is ~10 kernels,
the rest of a layer's element-wise chain ~29, the sampler runs on the host and
a densified MoE runs every expert. The GEMM ceiling (``gemm_compute_eff``,
``gemm_mem_eff``) and the router top-k are measured by probes. Two terms are
left: the per-kernel floor and the fixed cost of one session run, fitted by
grid search on mean absolute percentage error over the anchors given. Every
model is also scored leave-one-model-out. ``--scale-gemm`` opens the GEMM
scale to the search as well.

    python bench/dllm/hip_ep_fit.py --backend roofline \\
        anchors/gfx1151/qwen2.5_0.5B_hip_ep.json anchors/gfx1151/sdar_8B_hip_ep.json \\
        --holdout anchors/gfx1151/llada2_mini_hip_ep.json
"""

import argparse
import itertools
from dataclasses import replace

import numpy as np

from infera.projection.core.projection.inference_projection.dllm import (
    DLLMHardware,
    DLLMStepModel,
    Parallel,
    load_model,
)
from infera.projection.core.projection.inference_projection.dllm.anchor import load_anchor
from infera.projection.core.projection.inference_projection.dllm.runtime import RUNTIMES

# What the checkpoints have that the presets leave to the engine runtime.
OVERRIDES = {
    "sdar_8B": {"qk_norm": True},
    "llada2_mini": {"qk_norm": True, "first_k_dense": 1, "router_topk_calls": 2},
}
GRID = {
    "kernel_floor_us": np.arange(0.0, 20.01, 0.25),
    "scale_gemm": np.array([1.0]),
    "host_step_ms": np.arange(0.0, 3.01, 0.05),
}


def points(anchor):
    spec = load_model(anchor.regime["model"], OVERRIDES.get(anchor.regime["model"]))
    return [(spec, p.seqs(), p.step_ms) for p in anchor.points]


def predict(rt, hw, pts):
    return np.array(
        [DLLMStepModel(s, Parallel(), hw, runtime=rt).step(q).total_ms for s, q, _ in pts]
    )


def fit(base, hw, pts):
    meas = np.array([m for *_, m in pts])
    # step = host + scale_gemm x gemm part + the rest: price the parts once per floor.
    best = None
    for floor in GRID["kernel_floor_us"]:
        rt = replace(
            base, kernel_floor_us=float(floor), scale_gemm=1.0, scale_moe=1.0, host_step_ms=0.0
        )
        total = predict(rt, hw, pts)
        gemm = predict(replace(rt, scale_gemm=2.0, scale_moe=2.0), hw, pts) - total
        for sg, host in itertools.product(GRID["scale_gemm"], GRID["host_step_ms"]):
            pred = total + (sg - 1.0) * gemm + host
            err = float(np.mean(np.abs(pred / meas - 1)))
            if best is None or err < best[0]:
                best = (err, float(floor), float(sg), float(host))
    err, floor, sg, host = best
    # The densified experts run on the same GEMM kernels as the dense projections.
    rt = replace(base, kernel_floor_us=floor, scale_gemm=sg, scale_moe=sg, host_step_ms=host)
    return rt, err


def report(tag, rt, hw, anchors):
    for a in anchors:
        pts = points(a)
        pred = predict(rt, hw, pts)
        rows = "  ".join(
            f"s{q[0].q}: {m:.1f}/{p:.1f} ({100 * (p / m - 1):+.0f}%)"
            for (_, q, m), p in zip(pts, pred)
        )
        print(f"  {tag:9s} {a.regime['model']:14s} meas/pred ms  {rows}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("anchors", nargs="+", help="anchors to fit on")
    ap.add_argument("--holdout", action="append", default=[], help="anchors only scored")
    ap.add_argument("--backend", default="origami", choices=["origami", "roofline"])
    ap.add_argument("--gpu-arch", default="gfx1151")
    ap.add_argument("--scale-gemm", action="store_true", help="fit scale_gemm too (0.5-3)")
    a = ap.parse_args()
    if a.scale_gemm:
        GRID["scale_gemm"] = np.arange(0.5, 3.001, 0.025)
    hw = DLLMHardware.from_arch(a.gpu_arch, backend=a.backend)
    base = RUNTIMES["hip_ep"]
    fit_on = [load_anchor(p) for p in a.anchors]
    held = [load_anchor(p) for p in a.holdout]
    rt, err = fit(base, hw, [x for an in fit_on for x in points(an)])
    print(
        f"[{a.backend}] fit on {', '.join(x.regime['model'] for x in fit_on)}: "
        f"kernel_floor_us={rt.kernel_floor_us:.2f}, scale_gemm={rt.scale_gemm:.3f}, "
        f"host_step_ms={rt.host_step_ms:.2f}  (MAPE {100 * err:.1f}%)"
    )
    report("fit", rt, hw, fit_on)
    report("held out", rt, hw, held)
    if len(fit_on) > 1:
        print("leave-one-model-out:")
        for i, out in enumerate(fit_on):
            rest = [x for j, an in enumerate(fit_on) if j != i for x in points(an)]
            lo, _ = fit(base, hw, rest)
            report("held out", lo, hw, [out])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
