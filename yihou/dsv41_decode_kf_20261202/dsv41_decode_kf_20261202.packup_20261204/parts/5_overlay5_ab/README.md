# Part 5: overlay5 + tool3 r5 A/B (DSv4.1-Flash decode, MI355X)

What: one in-process overlay (`ab_overlay5`) that puts all five Forge round-2 kernel commits (moe 97b6aa9, indexer 607d64c,
smla 7c59eef, mhc 9c51a1a, gemm 950c607) plus aiter-main 826369e9a's MoE router top-k (`module_moe_topk_kfmain.so`, vwave
kernel) into the SGLang native image, selected per op with `KFOV_OPS`. Measured with tool3 (in-process spec decode step) as
arm A (image) vs arm X (`moe,indexer,smla,mhc,gemm,topk`), plus leave-one-out (LOO) at B32.

Why: user decision 2026-12-04 ~01:40Z: integrate every op with progress, A/B the decode step; >= 10 % step gain -> c320 AgentX e2e,
else stop and report. Upstream aiter main used only for topk.

When/where: overlay written offline 12-04 01:40-02:50Z (workflow wf_77e4d3a1-037; 2 adversarial reviews); topk built on
crusoe v3-182 02:30-02:35Z; hit smoke sm5 02:52-03:10Z; r5 runner 03:10-04:02Z. Node v3-182 (pool r-1204093707-ceb6, released).
Image lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 (sha256:324984b5...971d; sglang 5d521f0d2a, aiter 581579ab), GPUs 0-3,
container yihou-dsv41-t3n182. Repo infera dev/yihou/dsv41 HEAD at pack time 02a3ff5f880bb4be0e228e682e2f9b6a4557637a
(the overlay files are untracked in that commit; see ASSETS.md).

## Result vs the bar (tool3 step p50, L=131072, tail 2048, OSL 256, accept 3.51 -> realized 3.569 both arms)
| B/rank | A ms | X ms | delta |
|---|---|---|---|
| 8 | 21.245 (n=1) | 19.613 (n=1) | -7.68 % |
| 32 | 33.373 (n=4) | 31.475 (n=2) | -5.69 % |
| 40 | 37.251 (n=1) | 35.318 (n=1) | -5.19 % |

Bar (>= 10 %) NOT met. User at 03:40Z called it "barely acceptable" and approved the c320 e2e anyway (that e2e, incl. the
overlay5q namespace-package fix, is part 6 `parts/6_e2e_c320`). B32 A noise: 4 runs within 0.122 ms (0.37 %).

LOO at B32 (single runs), ms saved by each op: mhc 0.734, smla 0.708, gemm 0.561, indexer 0.222, moe 0.189, topk 0.124;
sum 2.538 > total 1.898 (not additive). Details: `results/r5_summary.md`, `results/r5_ab_loo.csv`.

Hits: check_hits ok at B8/32/40 (all 6 ops hit, no warn); every key matches the architecture derivation in
`source_docs/HITS_EXPECTED.md`. Counters do not count graph replays.

## Contents
- `scripts/overlay5/` verbatim overlay (sitecustomize, `_ov_*.py` shims, check_hits, smokes, tests, tools/, root_r2/src checkouts,
  build_topk_main.sh + manifest; `_moe_fake_pkg`, `_gemm_recon` test fixtures). `__pycache__` dirs came along with cp -a; ignore.
- `scripts/kit_round2/` ab_seq_v2.sh (the A/B runner, unchanged), r2_clean.sh. `scripts/nfs_round2_kit/kit_t3.tgz` (tool3 kit as staged).
- `scripts/node_n182/` the exact node scripts that ran on v3-182 (stage, src, armA, bridge, ov5, sm5, r5, topk, topk2, topk3).
- `source_docs/` RUNPLAN.md (incl. lead amendments), REVIEW_1.md, REVIEW_2.md, HITS_EXPECTED.md, BUILD_NOTE_topk.md.
- `results/nfs_v3182_r5/` full copy of NFS t3_abc_20261203/v3182_r5 (1.6 MB: ab_table_r5.md, every run dir, n182_*.log).
- `results/node_logs/` node logs incl. topk build try 1 and topk smoke. `results/nfs_stage_sha256_vs_local.txt` (NFS stage == local).
- No patches/ dir: the changes are carried as full checkout files (scripts/overlay5/root_r2/src, each with COMMIT) plus the overlay shims; the per-commit format-patch series lives in final_r2_20261203 (another part).
