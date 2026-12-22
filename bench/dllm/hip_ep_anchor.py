"""HIP EP benchmark reports -> a dLLM anchor for a compiled HIP EP forward.

A PyTorch frontend compiles the model to one static forward over ``seq``
positions (``input_ids -> logits``) and runs it through the HIP execution
provider; the denoising loop and its sampler stay on the host. Each runner
report is one anchor point: batch 1, ``q = kv = logits = seq``, the median
``compute_ms`` (GPU forward plus the input upload, without the logits copy).

On gfx1151 the same compiled model runs ~1.6x apart from one session to the
next (memory placement; see ``manual/simulation/dllm.md``), while a session's
own iterations agree. Give each point several sessions' reports: the point is
the fastest session's median.

    python bench/dllm/hip_ep_anchor.py --model sdar_8B --gpu-arch gfx1151 \\
        --out anchors/gfx1151/sdar_8B_hip_ep.json results/sdar_8b_s64.json results/sdar_8b_s128.json
"""

import argparse
import json

from infera.projection.core.projection.inference_projection.dllm.anchor import (
    AnchorPoint,
    DLLMAnchor,
    save_anchor,
)

REGIME = {"attention_backend": "sdpa", "graph_mode": "hip_ep", "runtime": "hip_ep"}


def point(path: str, metric: str) -> AnchorPoint:
    with open(path, encoding="utf-8") as f:
        rep = json.load(f)
    if rep.get("status") != "OK":
        raise SystemExit(f"{path}: run status {rep.get('status')!r}")
    ids = next(t for t in rep["inputs"]["tensors"] if t["dtype"] in ("int64", "int32"))
    batch, seq = int(ids["shape"][0]), int(ids["shape"][-1])
    return AnchorPoint(batch, seq, seq, seq, float(rep["timing"][metric]["median"]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "reports",
        nargs="+",
        help="runner report.json files; several sessions per point keep the fastest",
    )
    p.add_argument("--model", required=True, help="the dLLM preset the reports measured")
    p.add_argument("--out", required=True)
    p.add_argument("--gpu-arch", default="gfx1151")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--metric", default="compute_ms", choices=["compute_ms", "wall_ms"])
    a = p.parse_args()
    regime = {
        "model": a.model,
        **{k: a.dtype for k in ("weight_dtype", "act_dtype", "kv_cache_dtype")},
    }
    best: dict[tuple[int, int], AnchorPoint] = {}
    for r in a.reports:
        pt = point(r, a.metric)
        key = (pt.batch, pt.q)
        if key not in best or pt.step_ms < best[key].step_ms:
            best[key] = pt
    anchor = DLLMAnchor(
        regime={**regime, **REGIME},
        points=sorted(best.values(), key=lambda x: (x.batch, x.q)),
        gpu_arch=a.gpu_arch,
        backend="hip_ep",
    )
    save_anchor(anchor, a.out)
    for pt in anchor.points:
        print(f"batch {pt.batch} seq {pt.q:>5}: {pt.step_ms:8.2f} ms")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
