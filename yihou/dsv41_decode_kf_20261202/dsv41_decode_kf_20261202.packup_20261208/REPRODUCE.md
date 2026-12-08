# Reproduce (packup 20261208)

Order (each part's README has the details; paths below are relative to this kit unless absolute):
1. **Part 19 (CPU, dev host):** AKLR checkout at 600448ee5 (PR #511 branch `dsv41-decode-gemm`; bundle
   `/var/tmp/yihou/aklr_force_20261208/aklr_force_20261208.bundle` also carries the force heads). Option a:
   `git apply parts/19_gemm_aklr_options/patches/a_bshuf.diff`; b2: `git apply parts/19_gemm_aklr_options/patches/b2_optout.diff`.
   Addressing test (needs CPU torch + aiter `aiter/ops/shuffle.py` at 285579b6):
   `python3 parts/19_gemm_aklr_options/tests/test_bshuf_addressing_v2.py parts/18_gemm_preshuffle_bench/kit/forge_src/aklr_bshuf/kernel.py <aiter shuffle.py>`
   -> expect "failures: 0" (`parts/19_gemm_aklr_options/results/v2_pos.log`). ISA: `python parts/19_gemm_aklr_options/tools/compile_isa.py
   <kernel_bshuf.py> <outdir> 1792 5120 6 156` (needs triton with gluon + gfx950 backend; the 12-08 run used forge2's
   environment, not recorded beyond the output files).
2. **Part 18 (openai MI355X node, pool grant):** stage with `parts/18_gemm_preshuffle_bench/kit/stage_perf_apps.sh <AKLR checkout with 600448ee5>`,
   then on the node `TAG=<new> KITN=<staged dir> BENCH_ARGS="--max-m 256 --arms forge,aiter_ps,aiter_plain,aklr_port,forge_ps" bash <node-local copy of launch_oai.sh>`.
   ~3 min on 5 GPUs (g2). Compare with `parts/18_gemm_preshuffle_bench/results/results_oai_20261208/results_g2/SUMMARY.md`.
3. **Part 20 (one crusoe MI355X node, pool grant, ~4 h):** from the dev host, `K=parts/20_aklr_force_dispatch/aklr_force_20261208/kit_force_v2`
   is a copy of the kit; the RUNPLAN commands run the copy STAGED on NFS (`/shared_nfs/yihou/aklr_node_20261204/force_20261208b/kit_force_v2`,
   staged by `parts/20_aklr_force_dispatch/aklr_force_20261208/tools/build_stage_v2.sh`; RUNPLAN.md l.14-17 for the stdin trap). Commands:
   `bash $K/launch.sh $JOB node_prep.sh`, `bash $K/launch.sh $JOB force_pass.sh $JOB <unused rid>`, waiter `bash $K/wait_force.sh $JOB <rid>`
   (RUNPLAN.md "Commands"). A new rid needs unused tags (force_pass.sh refuses reused ones).
   CPU dry run first: `bash parts/20_aklr_force_dispatch/aklr_force_20261208/tools/dry_force_v2.sh <stage dir>` (expect "ALL OK").
   Dispatch simulation: `parts/20_aklr_force_dispatch/aklr_force_20261208/tools/sim_dispatch.py` (header for usage) -> compare with `sim_dispatch.out.json`.

Inputs outside this kit:
- Image `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
  (parts 18 and 20; part 20 also pulls `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` and `v0.5.23-rocm10-mi35x-20261111`, prep.log).
- Model: crusoe `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` copied to node NVMe by node_prep.sh
  (`parts/20_aklr_force_dispatch/aklr_force_20261208/kit_force_v2/env.sh` l.14-15); config.json sha256 8be45ce0...
  (`parts/20_aklr_force_dispatch/results/nfs_snapshot_20261208/crsuse2-m2m-v3-027/prep/model_config.sha256`).
- AKLR trees: 600448ee5 (PR #511), 648f7597 (rid 6 merge), 7cf8a017 (+ b2 4db3492a): bundle above; heads in
  `parts/20_aklr_force_dispatch/aklr_force_20261208/src/aklr_force_20261208.heads`.
- Forge overlay for arm overlay: `/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx` (alk12, packup_20261205).
- /perf_apps kit copies of part 18: `/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_20261208-05*`.

Verify this kit: `python3 -I scripts/check_refs.py .`, `bash scripts/secret_scan.sh .`, `python3 -I scripts/make_git_slim.py .`.
