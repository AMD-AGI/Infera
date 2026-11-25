#!/usr/bin/env python3
"""Assemble the kf mHC operator workset (Infera operator_workset format, e2e-flow build_workset layout).

usage: make_workset.py OUT_DIR
Writes OUT_DIR/items/codes/{workset.yaml, definitions/, workloads/, environment.yaml} and copies the e2e-flow harness
(_common.py, run_correctness.sh, run_performance.sh) VERBATIM (never edited). Inputs are this directory's defs_src.py and
the live shapes recorded by the profiling hook (results/mhc_shapes_kfp-b/, run kfp-b 2026-11-22).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
WS = HERE.parents[1]                                            # yihou/dsv41_kf_20261120
HARNESS = Path("/home/yihou/dev/git.16-19/infera/agent_sys/examples/llm_e2e_performance_optimization/e2e-flow/"
               "assets/build_workset.task/harness")
AITER_SRC = WS / "workset/source_extract/aiter_ops_mega_mhc.py.txt"
sys.path.insert(0, str(HERE))
import defs_src  # noqa: E402

IMAGE = ("vllm/vllm-openai-rocm@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32"
         " (nightly-9c1d45c2, vllm 0.34.0rc1.dev897, aiter 0.1.29, ROCm 10)")

# Live shapes (hook shape recorder, run kfp-b, colocated decode proxy + its mixed prefill steps, 8 DP ranks):
# decode window T values 174..384 (= running x 6); prefill T 16384 dominant (640 of 1,280 prefill-sized calls), tails.
CASES = [
    # case_id, T, role, primary, note
    ("D_T180", 180, "decode", False, "observed decode step (30 req x 6), kfp-b agg0 dp1"),
    ("D_T258", 258, "decode", True, "observed, most frequent decode T in the kfp-b window (160 calls)"),
    ("D_T318", 318, "decode", False, "observed decode T (53 req x 6)"),
    ("D_T384", 384, "decode", False, "observed max decode T (64 req x 6); also aiter variant boundary mid384"),
    ("P_T1280", 1280, "prefill", False, "observed prefill tail chunk"),
    ("P_T4121", 4121, "prefill", False, "observed prefill tail chunk"),
    ("P_T16384", 16384, "prefill", True, "observed full prefill chunk (16384 = max-num-batched-tokens); 640 calls"),
]

AXES = {
    "T": {"type": "var", "description": "Tokens in the step (decode: running requests x (1 + 5 DSpark drafts); prefill: chunk)."},
    "hc": {"type": "const", "value": 4, "description": "hc_mult (config.json text_config)."},
    "H": {"type": "const", "value": 5120, "description": "hidden_size."},
    "hc3": {"type": "const", "value": 24, "description": "hc_mult * (2 + hc_mult) mix rows."},
    "hcH": {"type": "const", "value": 20480, "description": "hc_mult * hidden_size."},
}


def inputs(weights_file):
    return {
        "weights": {"shape": None, "value": weights_file,
                    "description": "path (relative to the workset codes dir) of the real layer-20 hc weights + norm weight "
                                   "(fn [24,20480] fp32, scale [3], base [24], norm_weight [5120] bf16); load once and cache."},
        "residual": {"shape": ["T", "hc", "H"], "dtype": "bfloat16", "description": "HC residual streams before the post fold."},
        "pre_mix": {"shape": ["T", "hc"], "dtype": "float32", "description": "pre mix carried from the previous seam."},
        "sublayer_out": {"shape": ["T", "H"], "dtype": "bfloat16", "description": "previous sublayer output (post fold)."},
        "post_layer_mix": {"shape": ["T", "hc"], "dtype": "float32", "description": "previous seam's post mix."},
        "comb_res_mix": {"shape": ["T", "hc", "hc"], "dtype": "float32", "description": "previous seam's comb mix."},
        "rms_eps": {"shape": None, "value": 1e-20, "description": "rms_norm_eps (config: 1e-20) for the mix RMS."},
        "hc_eps": {"shape": None, "value": 1e-6, "description": "hc_eps (pre eps and Sinkhorn eps)."},
        "hc_post_mult_value": {"shape": None, "value": 2.0, "description": "hc_post_alpha."},
        "sinkhorn_repeat": {"shape": None, "value": 20, "description": "hc_sinkhorn_iters."},
        "norm_eps": {"shape": None, "value": 1e-20, "description": "RMSNorm variance_epsilon = rms_norm_eps."},
    }


ZERO_COPY = HERE / "baseline_zero_copy.py.txt"


def baseline_source(out_dtype):
    # Zero-copy baseline (2026-11-24): the verbatim baseline below spent most of its timed run() in the harness-only
    # _pack torch.cat (vLLM has no such copy), so Forge "won" 2-4x by removing it. This file = the verbatim module +
    # a norm_out= argument (kernel unchanged) + run() writing residual_out/norm straight into the packed buffer and one
    # Triton launch for the small tail (Forge candidate cf4839e, reviewed: no kernel change). The timed region is now
    # the Mega-MHC kernel plus one small packing launch.
    src = ZERO_COPY.read_text()
    assert src.count("OUT_DTYPE = 'mxfp8'") == 1
    return src.replace("OUT_DTYPE = 'mxfp8'", f"OUT_DTYPE = {out_dtype!r}")


def baseline_source_verbatim(out_dtype):
    src = AITER_SRC.read_text().split("\n", 2)[2]                 # drop the 2 lines the extraction prepended
    src = src.replace("from ..jit.core import compile_ops", "from aiter.jit.core import compile_ops")
    src = src.replace("from ..jit.utils.chip_info import get_gfx_runtime", "from aiter.jit.utils.chip_info import get_gfx_runtime")
    assert "from .." not in src, "unexpected relative import left in aiter/ops/mega_mhc.py"
    return src + f"\n\nOUT_DTYPE = {out_dtype!r}\n" + defs_src.RUN_DELEGATION


# One Forge run per regime (AKLR docs/forge_task.md "One run per regime"): decode (T 180-384) and prefill (T 1280-16384)
# are separate operators over the same seam; the bf16 FFN seam carries the campaigns, the MXFP8 attention seam is the
# second definition of each regime (same kernel family, +MXFP8 epilogue).
OPS = [
    ("mhc_seam_bf16", "bf16", defs_src.REFERENCE_BF16, "data/hc_ffn_L20.pt",
     "FFN seam: Mega-MHC delayed post+pre+Sinkhorn+RMSNorm, bf16 layer input (rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm)."),
    ("mhc_seam_mxfp8", "mxfp8", defs_src.REFERENCE_MXFP8, "data/hc_attn_L20.pt",
     "Attention seam: same + MXFP8 e4m3 layer input with E8M0 scales (rocm_aiter_ops.mhc_mega_post_pre_delayed_rms_norm_mxfp8)."),
]


def main():
    out = Path(sys.argv[1]).resolve()
    codes = out / "items" / "codes"
    (codes / "definitions" / "mhc").mkdir(parents=True, exist_ok=True)
    (codes / "workloads" / "mhc").mkdir(parents=True, exist_ok=True)
    for f in ("_common.py", "run_correctness.sh", "run_performance.sh"):
        shutil.copy2(HARNESS / f, codes / f)
    env = {"schema_version": 1, "fixed": {"image": IMAGE, "gpu_arch": "gfx950", "gpu_count": 1, "tp_size": 1,
                                          "model_name": "deepseek-ai/DeepSeek-V4.1-Flash", "rocm": "10.0.0",
                                          "torch": "2.13.0+rocm10.0.0", "vllm": "0.34.0rc1.dev897+g9c1d45c21",
                                          "image_id": "sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32"},
           "runtime": {"container": "yihou-dsv41kf-ws (ephemeral, --rm)", "transport": "local",
                       "notes": "measured in an ephemeral container of the serving image on the node named by evidence"}}
    (codes / "environment.yaml").write_text(yaml.safe_dump(env, sort_keys=False))
    operators = []
    (codes / "data").mkdir(exist_ok=True)
    for f in ("hc_ffn_L20.pt", "hc_attn_L20.pt"):
        shutil.copy2(HERE / f, codes / "data" / f)
    expanded = []
    for name, out_dtype, ref, wfile, desc in OPS:
        for regime in ("decode", "prefill"):
            expanded.append((f"{name}_{regime}", out_dtype, ref, wfile, desc + f" Regime: {regime}.", regime))
    for name, out_dtype, ref, wfile, desc, regime in expanded:
        d = {"name": name, "op_type": "mhc", "axes": AXES, "inputs": inputs(wfile),
             "outputs": {"packed": {"shape": None, "dtype": "float32",
                                    "description": "bf16 concat: residual_out, layer_input"
                                                   + (", MXFP8 values as bf16" if out_dtype == "mxfp8" else "")
                                                   + ", then post_mix, comb_mix, next_pre_mix"
                                                   + (", E8M0 scale bytes" if out_dtype == "mxfp8" else "")
                                                   + " each scaled by sqrt(numel ratio)."}},
             "reference": ref, "baseline": baseline_source(out_dtype),
             "tags": ["mhc", "deepseek-v4.1", "vllm", "triton", "gfx950"], "description": desc}
        dp = codes / "definitions" / "mhc" / f"{name}.json"
        dp.write_text(json.dumps(d, indent=1))
        shapes, lines = [], []
        for i, (cid, T, role, primary, note) in enumerate(c for c in CASES if c[2] == regime):
            uuid = hashlib.sha256(f"{name}:{cid}".encode()).hexdigest()[:16]
            shapes.append({"case_id": cid, "uuid": uuid, "axes": {"T": T}, "role": "correctness-and-performance",
                           "is_primary": primary, "observed": True, "regime": role, "note": note})
            lines.append(json.dumps({"definition": name, "workload": {"axes": {"T": T}, "inputs": {
                k: {"type": "random"} for k, v in inputs(wfile).items() if v["shape"] is not None}, "uuid": uuid},
                "solution": None, "evaluation": None}))
        (codes / "workloads" / "mhc" / f"{name}.jsonl").write_text("\n".join(lines) + "\n")
        operators.append({
            "operator_id": name, "op_type": "mhc", "status": "complete", "missing_fields": [],
            "definition": f"definitions/mhc/{name}.json", "workload": f"workloads/mhc/{name}.jsonl",
            "shapes": shapes,
            "entrypoints": {"correctness": {"cmd": f"./run_correctness.sh --operator {name}", "report": "evidence/correctness.json", "protected": True},
                            "performance": {"cmd": f"./run_performance.sh --operator {name}", "report": "evidence/performance.json",
                                            "protected": True, "timeout_s": 1800}},
            "reference": {"kind": "imported", "module": "vllm.model_executor.kernels.mhc.torch",
                          "symbol": "mhc_post_torch + mhc_pre_delayed_torch (+ RMSNorm formula"
                                    + (", vllm mxfp8_e4m3_quantize" if out_dtype == "mxfp8" else "") + ")",
                          "source_file": "vllm/model_executor/kernels/mhc/torch.py @9c1d45c2",
                          "rationale": "vLLM's own torch mHC (fp32 math), the forward_native path of MHCPreDelayedOp; RMSNorm by its formula."},
            "baseline": {"kind": "module_verbatim", "path": f"definitions/mhc/{name}.json",
                         "rationale": "zero-copy packing (see make_workset.baseline_source); otherwise "
                                      "aiter/ops/mega_mhc.py of the image verbatim (relative imports made absolute) + run() = "
                                      "vllm rocm_aiter_ops._mega_mhc_seam: the call the served engine makes (code read + live "
                                      "kernel names mega_mhc_kernel<5120,...> in kfp-a2/kfp-b traces)."},
            "edit_target": {"source_owner": "aiter", "source_file": "aiter/ops/mega_mhc.py", "entry_function": "mega_mhc",
                            "editable_sources": ["aiter/ops/mega_mhc.py"],
                            "resolution_evidence": "vllm/model_executor/layers/mhc.py:405-440 (forward_hip) -> "
                                                   "vllm/_aiter_ops.py:5504-5670 -> aiter.ops.mega_mhc.mega_mhc (9c1d45c2)"},
            "gates": {"snr_db": 30.0, "extra": [{"name": "no_nan", "tolerance": None}]},
            "provenance": {"source": "calibrated-profiler windows kfp-a2 (PD prefill) and kfp-b (colocated decode proxy); "
                                     "results/hot_ops.md",
                           "pct_total": {"prefill": 4.5, "decode": 2.4}},
        })
    doc = {"schema_version": 1, "workset_id": "dsv41flash.mhc-seam.gfx950",
           "produced_by": {"package": "yihou/dsv41_kf_20261120 (kf teammate)", "step": "workset/build/make_workset.py"},
           "ground_truth": {"abort_on_mismatch": ["gpu_arch"], "warn_on_mismatch": ["image_id", "rocm", "torch"],
                            "dtypes": {"mhc_seam_bf16": "bfloat16", "mhc_seam_mxfp8": "bfloat16"},
                            "noise_floor": None, "environment": env},
           "entrypoints": {"correctness": {"cmd": "./run_correctness.sh", "report": "evidence/correctness.json", "protected": True},
                           "performance": {"cmd": "./run_performance.sh", "report": "evidence/performance.json", "protected": True,
                                           "timeout_s": 3600,
                                           "impl_contract": {"form": "python-source-file", "entry_symbol": "run",
                                                             "call": "run(**inputs)", "inputs_from": "definition.inputs",
                                                             "replaces": "baseline"}}},
           "protocol": {"groups": 5, "iters_per_group": 100, "warmup": 20, "timing": "cuda_graph_replay"},
           "operators": operators}
    (codes / "workset.yaml").write_text(yaml.safe_dump(doc, sort_keys=False, width=120))
    print(codes)


if __name__ == "__main__":
    main()
