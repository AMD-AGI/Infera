# Environment - packup 20261205 (2026-12-04 ~15:56Z to 2026-12-05 ~11:40Z)

Base environment of the task (1.0 nightly stack, client, model, dataset, earlier nodes):
`../dsv41_decode_kf_20261202.packup_20261204/environment.md`; AKLR image deltas as of 12-04: `../dsv41_decode_kf_20261202.packup_20261204b/environment.md`.
Paths `P12=parts/12_forge_overlay_e2e_0523`, `P13=parts/13_aklr_closing`, `P14=parts/14_forge_r3_final`.

## Images
| role | image | digest / id | source |
|---|---|---|---|
| AKLR-supported image: P0/P1/D0 engines of every c320 arm in this window (native, AKLR off/on/main, Forge overlay) and `aklr validate` | `lmsysorg/sglang:v0.5.23-rocm10-mi35x` | `sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5` | `$P13/results/nfs_results/results/crsuse2-m2m-v3-158/prep/image_digest.txt` (same in v3-221, v3-136 prep) |
| 1.0 nightly (task baseline image; Forge round 3 campaigns and re-measures; sgl-router of every c320 arm) | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` | `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` | `../dsv41_decode_kf_20261202.packup_20261204/environment.md`; router use: `$P12/e2e/E2E.md` (PD_RT_IMG) |
| client (AgentX via aiperf) | `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` | digest not recorded in this window | `$P12/e2e/E2E.md` |

## Software stack
| item | value | source |
|---|---|---|
| 0.5.23 image: sglang | 0.5.23, commit 297e54fd105e974cdf401e5b4d20253a22c16f90 | `$P13/results/nfs_results/results/crsuse2-m2m-v3-158/prep/image_stack.txt` |
| 0.5.23 image: aiter | amd-aiter 0.1.26.dev144+g285579b62.d20261030 (commit 285579b6211b0da30f35b91a890c29c823597cd1) | same |
| 0.5.23 image: flydsl / triton / torch / transformers / HIP | 0.4.0 / 3.8.0+git4cff872c.rocm10.0.0 / 2.11.0+rocm10.0.0 / 5.19.0 / 7.15.26333 | same |
| flydsl in the `aklr validate` container | 0.5.0 (report header; after `install_aklr.sh`) | `$P13/results/nfs_results/results/crsuse2-m2m-v3-158/validate/all.pr.20261205-035013/validation-report/report.md` line 3 |
| flydsl in alk12's D overlay | 0.4.2 (wheel sha256 fa9adf075ae9dca48cffee8bc7b5ecde2d060b8a6dbf1d8152867f56766816bf), mounted first on sys.path at `/kfov6_flydsl` | `$P12/LARGE_FILES.md`, `$P12/e2e/E2E.md` |
| router top-k in alk12 | aiter main 826369e9a `topk_gating_kernel_opt_vwave`, built in-arm by `build_topk_0523.sh` | `$P12/kernels/KERNELS.md` |
| fastokens | 0.3.7, pip-installed in every engine container (image-forced difference 6) | `$P12/e2e/E2E.md` |
| Forge r3 HEADs on D (overlay arms) | mhc 3391e7d, smla 5385992, gemm 02f7f9d, indexer 7a52496 (0.5.23 port); MoE not ported | `$P12/README.md`, `$P14/README.md` |
| 1.0 nightly stack (Forge r3 container) | sglang 1.0.0.dev20261201+g5d521f0d2a, amd-aiter 0.1.29.dev156+g581579ab5, triton 3.8.0+git669b31ac, torch 2.11.0+rocm10.0.0, flydsl 0.4.2, HIP 7.15.26333; hyperloom 7d51b4af, aklr 3e4ed985; model Claude-Opus-5.5[1m]; claude 2.1.336 | `$P14/results/nfs_forge_status_r3/setup.txt` |
| AKLR main | 13fecdce (rid 6, includes #515 b2bea5af); 43c6b8b4 (rid 3 on v3-221, rid 4/5) | `$P13/README.md` sections 2-4 |
| AKLR merge of our 5 PRs | rid 6: 648f7597aacf9d247d7300a2e364d95a12c4a883 (`all.pr.20261205-045223`); rid 3/4/5: c5d8d2ae6 | `$P12/results/run_dirs/s16-aln6-*/aklr_arm.txt`, `$P13/README.md` |
| AKLR PR heads (12-05) | #510 mhc ddc56a8ee, #511 gemm 600448ee5, #512 smla 061ebd0e3, #513 moe 95d358ca2, #514 indexer 9626d36fa; base 61fb0fce4 | `$P13/results/github/`, `$P13/REPRODUCE.md` section 1 |
| InferenceX (client) | 8f29d8dc12329bb30a0300cd1c31f4e4cc2a19e4 | `$P12/e2e/E2E.md` |
| dataset | `semianalysisai/cc-traces-weka-062126` rev 23f152f6f0f9399a85901b89a6458def0ef16729 (offline HF cache) | `$P12/e2e/E2E.md` |
| weights | `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` -> node-local copy | `$P12/e2e/E2E.md` |

## Nodes (all crusoe `crsuse2-m2m-v3-*`, 8x MI355X, Spur partition amd-spur)
| node | Spur job (QOS kind) | held (UTC) | used for | recorded hardware | source |
|---|---|---|---|---|---|
| v3-158 | 385614 (agentx), request r-1205114453-2d0e | 12-05 03:47:56Z -> released 10:39:26Z | AKLR validate rid 4/6, rid 5 export, rid 6 A/B, native nax10, overlay alk6/9/7 (failed), alk11, alk12 | 8x gfx950:sramecc+:xnack- (image_stack.txt); `/mnt/m2m_nobackup` 28T NVMe LV (18% used at 03:50Z); RDMA device `ionic_2` used by mooncake | `$P13/results/nfs_results/results/crsuse2-m2m-v3-158/prep/{image_stack.txt,node_state_20261205-035012.txt}`, `$P12/e2e/E2E.md`, part 15 |
| v3-221 | 383883 (agentx), r-1204231049-2b9d | 12-04 15:18:07Z -> released 18:19:46Z | 5-op validate, A/B rid 3 off/on/main | 8x gfx950; 28T NVMe LV (26% used at 15:19Z) | `$P13/results/nfs_results/results/crsuse2-m2m-v3-221/prep/`, part 15 |
| v3-194 | 383145 (oai), r-1204165418-94dd | 12-04 09:18:17Z -> released 20:03:51Z | Forge round 3 (campaigns on GPUs 0/1/2/4/5, re-measure GPU 3) | as in 04b environment.md | `$P14/README.md`, part 15 |
| v3-136 | 383698 (agentx) | 12-04 13:31Z -> 15:04-15:06Z (04b window) | AKLR r1/r2 (04b part 9; NFS copy here identical) | 8x gfx950; 28T NVMe LV | `$P13/results/nfs_results/results/crsuse2-m2m-v3-136/prep/` |
| openai smci355-ccs-aus-n02-29 | 37626 -> 37659 (batch), r-1205114453-5ed9 | 37626 failed pool verification 3x (docker_free 69G), cancelled 06:52:59Z; 37659 PENDING at pack time | round-3 tool3 A/B (not run) | - | part 15 |

Not captured (gap, all nodes): host amdgpu driver and GPU firmware versions, host ROCm, RDMA NIC model/firmware/driver,
host CPU/RAM, kernel version. Only the in-image HIP 7.15.26333 is recorded. Measurement that would answer it: `rocm-smi
--showdriverversion --showfwinfo`, `ibv_devinfo`, `uname -a`, `lscpu`, `free -g` on the node during the hold.

## Workstation
Kit assembled on the infera workstation, worktree `infera.dsv41`, branch `dev/yihou/dsv41`. Scratch for this work lives in
`/var/tmp/yihou/` (AKLR clones `/var/tmp/yihou/aklr_pr/`, node kit `/var/tmp/yihou/aklr_node/`, forge2 flydsl work
`/var/tmp/yihou/forge2_flydsl042/`).
