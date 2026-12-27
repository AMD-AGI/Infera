# Modified for the Infera Knowledge release. See the PD task PROMOTION.tsv.
"""Directive 1 (2026-10-21 04:52Z): structural review injected into the stopped MoE campaign.

Exactly the edit that was applied (path parameterized). Context: iterations 2-6 were tile/config retuning of the
existing FlyDSL kernels, each within +-1 %; best 1.059x. The operator's own bound used the 8 TB/s spec
(floor ~161 us, "~1.3x left") — later shown to overstate the headroom (measured ceiling 6.70-6.74 TB/s,
op floor ~194 us, see roofline_directive.md and the KF roofline report).
Effect: on resume the KF log showed "[supervisor] intervening at iteration 8: no new best for 3 consecutive
iterations"; iteration 8 kept a multi-CTA HIP sort + zero-fill prologue (1.096951x). Attribution to the directive
is plausible, not proven.
Usage: KF_WORK=<workspace> python3 directive_1_structural.py   (campaign must be stopped; back up run_state first)
"""

import json
import os

p = os.path.join(os.environ["KF_WORK"], "campaigns/moe_mxfp4/forge_experiments/run_state.json")
s = json.load(open(p))
s["suppressed_directions"] = [
    "config/tile retuning of the existing FlyDSL gemm1/gemm2 instances (BN, xcd, persist, nt, M-key ladder): all within +-1% (iters 2-6)",
    "gemm1 K-pipeline depth (kStages 2-6): no effect, gemm1 is not pipeline-limited",
    "gemm2 SPART/BHOIST code-gen knob sweeps beyond 401: exhausted",
    "aux sort variants (opus vs adaptive): done, ~2 us left",
]
s["active_hypothesis"] = (
    "OPERATOR REVIEW (2026-10-21): step back and re-plan systematically; config tuning is a local optimum. "
    "Roofline: each call streams all 257 experts' MXFP4 weights, ~1.29 GB (w13 ~0.81 GB + w2 ~0.40 GB + scales); "
    "at ~8 TB/s HBM the floor is ~161 us vs 223 us now, so the remaining headroom is structural. Measured split (bs12): "
    "gemm1 ~138 us (~6.2 TB/s achieved), gemm2 ~74 us (~5.6 TB/s), sort ~9 us, act-quant ~9.5 us, plus launch gaps. "
    "Try several DIFFERENT directions, measure each, keep a written comparison: "
    "(1) raise achieved HBM bandwidth of gemm1/gemm2 (wider/vectorized weight loads, more bytes in flight per CU, "
    "fewer idle CUs given ~7-12 rows per expert, persistent scheduling across experts); "
    "(2) fuse act-quant and sort into gemm1's prologue or overlap them with weight streaming; "
    "(3) a single persistent kernel for gemm1+SiLU*up+requant+gemm2 to remove the intermediate round trip and launch gaps; "
    "(4) cross-expert work balancing (experts with 0-1 rows waste a full weight tile pass?) - check the token histogram first. "
    "Keep production a4w4 numerics (SNR gate 30 dB)."
)
s.setdefault("stall", {})["no_improvement_iters"] = 3
json.dump(s, open(p, "w"), indent=1)
print("ok", s["stall"], len(s["active_hypothesis"]))
