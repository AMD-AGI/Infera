# Independent re-measure of the Forge warm-start commits (2026-11-24 ~17:57Z, crusoe v3-222 GPU 7)

Instruments: workset run_correctness.sh, run_performance.sh (eager default protocol) and --timing cuda_graph_replay,
baseline (no --impl) vs --impl <commit's aiter/ops/mega_mhc.py>. Raw JSON in this directory; impl/ holds the files.

| op | correctness | eager speedup per case | graph speedup per case |
|---|---|---|---|
| bf16_decode 3bcef62 | pass 4/4 | 2.04 / 2.25 / 2.45 / 2.45 | 2.15 / 2.49 / 2.46 / 2.49 |
| bf16_prefill bb30f48 | pass 3/3 | 2.28 / 2.03 / 2.69 | 2.28 / 2.08 / 2.76 |
| mxfp8_decode 75845bb | pass 4/4 | 0.99 / 1.00 / 0.96 / 0.92 | 1.00 / 1.01 / 1.00 / 1.01 |
| mxfp8_prefill 2aa62b4 | pass 3/3 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 0.99 |

What the bf16 gain is (code read of 3bcef62): the HIP Mega-MHC kernel is unchanged. The candidate removes the
workset run()'s output packing copy (torch.cat of residual_out + norm + scaled tails): Mega-MHC writes residual_out
and norm straight into the packed buffer (new norm_out arg) and one Triton kernel writes the small tail.
That copy is a harness artefact (vLLM does not pack), so the ~2x is overhead removed from the workset's
baseline, not a faster mHC kernel. Candidate T16384 bf16 time 0.35 ms is close to the profiled serving
Mega-MHC (~0.4 ms per call at T=16384, results/hot_ops.md).
Forge's warm-start scores for mxfp8 (1.14x / 1.05x) did not reproduce (~1.00x).
