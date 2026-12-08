# Environment

Time: 2026-12-08 ~05:00-06:00Z (CPU work, dev host); GPU bench g2 by the leader on 2026-12-08 (kit gemmps_kit_20261208-053447).

## CPU host (all builds/tests here)
- dev host (no GPU), user yihou. Python 3 system torch 2.12.1+cpu (address test, pytest);
  venv `/var/tmp/yihou/aklr_pr/gemm/venv`: torch 2.15.0+cpu, triton 3.8.0 (gluon + AMD backend; offline gfx950 compile).
- ruff: `uvx ruff@0.15.1` (line length 110, AKLR config).

## Repos
- AKLR clone `/var/tmp/yihou/aklr_pr/gemm/AKLR`, PR #511 branch `dsv41-decode-gemm` head **600448ee5**.
- Worktrees (created by forge2, uncommitted edits, nothing pushed):
  - `/var/tmp/yihou/aklr_pr/gemm/AKLR_bshuf` branch `dsv41-decode-gemm-bshuf` @600448ee5 + patches/a_bshuf.diff
  - `/var/tmp/yihou/aklr_pr/gemm/AKLR_optout` branch `dsv41-decode-gemm-optout` @600448ee5 + patches/b2_optout.diff
  - `/var/tmp/yihou/aklr_pr/gemm/AKLR_rebase` branch `scratch-rebase-dsv41-gemm`: 92825d4e7, ad13f2983 on upstream/main **fce3cd8ad**
- aiter source for shuffle_weight: `/home/yihou/dev/git.16-19/aiter` @ **285579b6** (= aiter in the AKLR v0.5.23 image),
  and `infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/img_src/aiter/aiter/ops/shuffle.py`.
- Bench kit: `infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/gemm_preshuffle_bench` (+ patches/bench_forge_ps.diff,
  uncommitted in infera.dsv41 branch dev/yihou/dsv41).

## GPU bench g2 (leader's run; header copied from results/g2_bench/SUMMARY.md)
- host smci355-ccs-aus-n04-29, AMD Instinct MI355X gfx950, torch 2.11.0+rocm10.0.0, hip 7.15.26333
- image `lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5`
  (image_id sha256:11714c7927d09447d6ab32b2566f2a4ea71638ede255d06f97fb9435fee8e245), amd-aiter 0.1.26.dev144+g285579b62
- results dir `/perf_apps/yihou/dsv41_decode_kf/gemmps_kit_20261208-053447/results_g2/`

## Secrets
None for the CPU steps. GPU run: openai-cluster access (machine-pool skill); not used by forge2.
