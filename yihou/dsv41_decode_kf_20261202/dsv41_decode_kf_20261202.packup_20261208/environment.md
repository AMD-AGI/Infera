# Environment (packup 20261208)

## Part 18 node (openai cluster)
| item | value | source |
|---|---|---|
| host | `smci355-ccs-aus-n04-29`, Compute-DCPT, pool request r-1208130528-df9f, job 37811 (granted 05:07:10Z, released 05:39:41Z) | `/home/yihou/machine-pool/grants/r-1208130528-df9f.json` |
| GPUs | AMD Instinct MI355X gfx950:sramecc+:xnack-, 8 on the node; GPUs 0-4 used (one (N,K) lane each); 6,7 never | `results_g2/env.txt`, `kit/launch_oai.sh` |
| time | g1 05:31:39-05:33:42Z, g2 05:34:51-05:37:38Z (2026-12-08) | `results_g{1,2}/ctr.log` |
| image | `lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5` (= `v0.5.23-rocm10-mi35x`), image Id `sha256:11714c7927d09447d6ab32b2566f2a4ea71638ede255d06f97fb9435fee8e245` | g2 `SUMMARY.md` header |
| stack | sglang 0.5.23, amd-aiter 0.1.26.dev144+g285579b62.d20261030, torch 2.11.0+rocm10.0.0, HIP 7.15.26333, triton 3.8.0, flydsl 0.4.0, python 3.12.3 | `results_g2/env.txt` |
| AKLR | 600448ee5dc79c5fb99b5b1c206a2d9787ee1651 (archive `aklr_600448ee5.tgz` sha256 4d91d1d4...) | `/perf_apps/.../gemmps_kit_20261208-053447/{AKLR_COMMIT,aklr.sha256}` |
| Forge GEMM | 02f7f9d | g2 `SUMMARY.md` header |
| host driver / kernel / RDMA | NOT captured (single-node micro-bench) | gap |
All part-18 result paths are under `parts/18_gemm_preshuffle_bench/results/results_oai_20261208/`.

## Part 19 (dev host, CPU)
`smc300x-ccs-aus-a16-19`; AKLR worktrees under `/var/tmp/yihou/aklr_pr/gemm/` (AKLR, AKLR_bshuf, AKLR_optout, AKLR_rebase);
AKLR audit reports record torch 2.12.1+cpu, flydsl 0.5.5 (`parts/19_gemm_aklr_options/audits/*/report.md`). The python
env used for `compile_isa.py` (triton with gluon) was not recorded: gap.

## Part 20 node (crusoe)
| item | value | source |
|---|---|---|
| host | `crsuse2-m2m-v3-027`, amd-spur-v2 / amd-agentx-qos, job 395795, request r-1208175347-7a1e, granted 10:07:37Z | `/home/yihou/machine-pool/grants/r-1208175347-7a1e.json` |
| GPUs | 8 x MI355X gfx950, all idle at 10:16Z before the pass | `results/nfs_snapshot_20261208/crsuse2-m2m-v3-027/prep/{image_stack.txt,node_state_20261208-101600.txt}` |
| image (D, AKLR arms) | `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...` | `kit_force_v2/env.sh` l.7, `prep/image_digest.txt` |
| stack in image | sglang 0.5.23, amd-aiter 0.1.26.dev144+g285579b62 (aiter git 285579b6...), triton 3.8.0+git4cff872c.rocm10.0.0, flydsl 0.4.0, torch 2.11.0+rocm10.0.0, transformers 5.19.0, HIP 7.15.26333 | `prep/image_stack.txt` |
| sglang tree | 297e54fd105e974cdf401e5b4d20253a22c16f90 | `prep/image_stack.txt` |
| AKLR | on/forces: 648f7597aacf9d247d7300a2e364d95a12c4a883; force: 7cf8a017b9548164dc2e2b629ea9e8af5d1c127e; origin/main 13fecdce7427 | `force_pass_r13.log` 10:16:23-25Z |
| model | node-local `/mnt/m2m_nobackup/yihou/aklr_node/models/DeepSeek-V4.1-Flash` (from `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash`), config.json sha256 8be45ce0476004a3... | `prep/model_config.sha256`, `kit_force_v2/env.sh` l.14-15 |
| deployment | 2P1D, D TP4 DPA4 EP4, c320 AgentX, accept simulated 3.51 | run tag `2p1d4`, `kit_force_v2/pd/s3_pd_lib8k.sh` l.112 |
| driver / RDMA | not re-captured in this packup | gap (earlier crusoe kits: packup_20261204 environment.md) |
`results/...` and `prep/...` above = `parts/20_aklr_force_dispatch/results/nfs_snapshot_20261208/crsuse2-m2m-v3-027/...`;
`kit_force_v2/...` = `parts/20_aklr_force_dispatch/aklr_force_20261208/kit_force_v2/...`.

## Workstation (packing)
`smc300x-ccs-aus-a16-19`, repo `AMD-AGI/Infera` worktree, branch `dev/yihou/dsv41`, HEAD `44084a898c2652e5afa00a86d1f368765ebacdaa` at pack time.
