# Independent re-measure of Forge bests (2026-11-24 ~19:05Z, crusoe v3-222 GPU 7)

Same instruments as verify_warm1 (workset run_correctness, run_performance eager + cuda_graph_replay; baseline vs --impl).

| op / commit | correctness | eager ms base -> cand (x) | note |
|---|---|---|---|
| bf16_prefill 7473ad4 | pass 3/3 | T1280 0.1025->0.0451 (2.27), T4121 0.3281->0.1039 (3.16), T16384 0.9267->0.3521 (2.63) | vs the zero-copy warm start bb30f48 (0.0452/0.1625/0.3501): only T4121 moved, 1.56x |
| mxfp8_decode c07f101 | pass 4/4 | 0.049-0.061 -> 0.0149-0.0173 (3.3-3.6x) | +195 lines; split of pack removal vs kernel gain not measured |
| mxfp8_prefill bd2a52a | FAIL P_T1280: Triton CompilationError (AttributeError 'NoneType'.startswith) in _seam_out_kernel; T4121/T16384 pass; perf run produced no numbers | Triton rewrite of the seam (+230 lines); Forge accepted it at 3.379x — cause of the compile error in this container not established |
