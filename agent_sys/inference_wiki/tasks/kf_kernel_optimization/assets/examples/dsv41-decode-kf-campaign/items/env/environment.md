# Environment

Sources: `spec/mission.md`, `spec/team-polls.md` (copies; originals EXTERNAL under `${HOME_REPO}/maintainer/dsv41_decode_kf_20261202/`), the parts' README/notes, and the Forge `setup.txt` records in
`parts/3_forge_r1/results/nfs_status/`. Times are UTC.

## Hardware: nodes used
All cluster A nodes are one node pool with 8x AMD Instinct MI355X (gfx950), on one scheduler partition.
Runtime dirs on these nodes were under `${NODE_SCRATCH}/` and were deleted at each node's cleanup.

| node | job / pool request | held (UTC) | used for | part |
|---|---|---|---|---|
| cluster A node A | <job> (<qos>) | 2026-12-02 13:10Z -> 19:15Z (cut early, cleaned) | tool2/tool3 port + parity + grid, e2e v200mp, calibprof e2e v200cp (failed) / v200c2, GEMM retune + A/B | 1, 2 |
| cluster A node A | <job> (<request>) | 2026-12-02 20:55Z -> 21:30Z | released unused (KF kit not ready) | 3 (incident) |
| cluster A node B | <job> (<qos>, <request>) | 2026-12-03 05:33Z -> ~07:15Z | AgentX capture (MoE routing, indexer chains) | 3 |
| cluster A node C | <job> (<qos>, <request>) | 2026-12-03 05:26Z -> 14:40Z (cancelled early) | Forge round 1 (5 campaigns + re-measure), tool3 A/B/C | 3 |
| cluster A node C | <job> (<request>) | 2026-12-03 14:42Z -> 23:50Z | Forge round 2, overlay4 A/B, A-vs-C profile redo | 4 |
| cluster A node D | <job> (<qos>, <request>) | 2026-12-04, in use by 02:09Z (grant time not recorded) -> released ~07:15Z | overlay5 build, tool3 r5 A/B + LOO, c320 e2e k5x182 / k5a182 / dbg2-4 / k5q182 | 5, 6 |
| cluster B node F | <job> | 2026-12-02, start not recorded -> released ~09:57Z | AKLR existing-assets e2e n633ak / n633ab (null result) | 6 (aklr_e2e) |
| cluster A node G | <job> (<qos>, <request>) | 2026-12-04 09:36Z -> 20:03Z | Forge round 3 (5 campaigns + final re-measure) | kit-05 part 14 |
| cluster A node H | <job> | 2026-12-04 (times in kit-04b part 9) | first AKLR validate + c320 attempts (r1/r2) | kit-04b part 9 |
| cluster A node I | <job> | 2026-12-04 (validate 15:22Z; c320 off/on/main r3) | AKLR validate (old heads) + c320 r3 | kit-05 part 13 |
| cluster A node J | <job> (<request>) | 2026-12-05 -> released 10:38Z (arms 05:16Z-10:28Z) | AKLR validate rid 4/6, c320 r4-r6, native, Forge overlay alk11/alk12 on 0.5.23 | kit-05 parts 12, 13 |
| cluster B node K | <job> (<request>) | 2026-12-05 ~12:00Z -> released 18:42Z | round-3 tool3 A/B (12:06-12:55Z) + LOO (16:57-17:30Z), nightly image | external round-3 follow-up, outside the December 4 packup |

kit-04b = infera commit d4556104f `...packup_20261204b`; kit-05 = commit cd9439778 `...packup_20261205` (added 2026-12-06).

GAP: the host kernel driver (amdgpu), GPU firmware, RDMA NIC/firmware and host CPU/RAM were NOT captured for any node.

## Software (0.5.23 AKLR image, 2026-12-04/05 AKLR and six-arm e2e; added 2026-12-06)
| item | value |
|---|---|
| Docker image | `lmsysorg/sglang:v0.5.23-rocm10-mi35x` @ `sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5` |
| sglang / aiter / flydsl | 297e54fd / 285579b6 / 0.4.0 (flydsl 0.4.2 mounted in D's overlay for the Forge indexer arm) |
| AKLR | main 13fecdce (r6 main), merge 648f7597 (r6 off/on: main + PR heads #510 ddc56a8ee, #511 600448ee5, #512 061ebd0e3, #513 95d358ca2, #514 9626d36fa); r3/r5: merge c5d8d2ae on main 43c6b8b4 |
| `aklr validate` report header | rocm 7.15.26333, torch 2.11.0+rocm10.0.0, flydsl 0.5.0 (inside the validate environment) |
| client | same AgentX client and dataset as the nightly e2e |

## Software (baseline, every arm A)
| item | value |
|---|---|
| Docker image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` |
| Image digest | `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` |
| sglang | 5d521f0d2a (`sglang==1.0.0.dev20261201+g5d521f0d2a`) |
| aiter | 581579ab (`amd-aiter==0.1.29.dev156+g581579ab5.d20261201`; full 581579ab51ca26ddd4a08a6aa6aa983a78aaf276) |
| torch | 2.11.0+rocm10.0.0 |
| triton | 3.8.0+git669b31ac.rocm10.0.0 |
| flydsl (image) | 0.4.2 |
| ROCm | 10.0.0 from TheRock wheels inside the image; HIP 7.15.26333 (per the Forge venv setup.txt) |
| python | 3.12.3 |
| numpy | 2.3.5 |
| Dockerfile | N/A: public prebuilt image pinned by digest; no image was built in this task. |

## Client side (every e2e: parts 1 and 6; read from `parts/6_e2e_c320/results/runs/*/bench/client_docker_cmd.txt`)
| item | value | second copy? |
|---|---|---|
| client container image | `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` (only used as a runtime shell for the venv) | digest NOT recorded (GAP); public registry |
| client venv | `${NFS_ROOT}/dsv41_vllm_pd_20261119/venv-agentx` (mounted ro at `${NFS_ROOT_B}/dsv41_vllm_pd_20261119/venv-agentx`; `venv/bin/python -m infx.bench agentic`; agentx-harness 1.0.14, uv-managed CPython 3.11.16) | NFS only. `freeze.txt` copied: `parts/6_e2e_c320/results/client_env/freeze.txt` (sha256 7de6c9d4...); build recipe in the header of `parts/6_e2e_c320/scripts/nightly_base/client_selftest.sh` |
| InferenceX harness | `${NFS_ROOT}/dsv41_vllm_pd_20261119/stage/inferencex-e2e` (client `PYTHONPATH`; not a git checkout, sha "unknown" per the 12-01 packup manifest) | NFS only (GAP: source commit unknown) |
| HF offline cache | `${NFS_ROOT}/dsv41_vllm_pd_20261119/hf_home` (`HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`) | NFS only; re-downloadable (commands in `client_selftest.sh` header) |
| dataset | `semianalysisai/cc-traces-weka-062126` revision `23f152f6f0f9399a85901b89a6458def0ef16729` (NFS `refs/main`, checked 2026-12-04); `WEKA_LOADER_OVERRIDE=semianalysis_cc_traces_weka_062126` | in hf_home (see above) |
| tokenizer snapshot | `hf_home/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6` | in hf_home (see above) |

## Deployment (e2e, parts 1 and 6)
- **Topology:** 2P1D p2d4 on one node.
  - P0 is on GPUs 0,1 and P1 on GPUs 2,3, each TP2 DPA2 EP2.
  - D is on GPUs 4-7 as TP4 DPA4 EP4.
  - DSPARK block 5 with SIMULATED accept length 3.51.
  - Router: sgl-router, sticky.
  - KV transfer: Mooncake over `ionic_2`, P and D on the same node (part 1 README; `parts/1_measure/results/e2e_v200mp/d0/cmd.txt`,
    `s3.log`). NIC driver/firmware: GAP (see above).
- **Workload:** AgentX c320, FAST 1200 s window.
- **P side:** `--enable-hierarchical-cache --hicache-ratio 1.5`, MR 1024.
- **Launch chain:** `go_cluster_a_nightly.sh` -> `launch_nt1s*_maintainer.sh` -> `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh`
  (`${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/chain`).
  - Kernel arms use the `*_kfov5*` variants (part 6 `scripts/e2e_kfov5`).
  - Engram GTT overlay `overlays/e2_engram_gtt_main/engram.py`.
  - GEM allocator `ws/gem_main_r10` (NFS `${NFS_ROOT}/dsv41_vllm_pd_20261119/ws/gem_main_r10/`; built .so is NFS-only;
    sources and hashes: `parts/6_e2e_c320/scripts/nightly_base/gem_main_r10_src/SOURCE.md`, from the 12-01 packup
    `${HOME_REPO}/maintainer/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261201/patches/hip_gem_alloc`).

## Kernel-optimisation tooling
| item | commit / version | where |
|---|---|---|
| Hyperloom (embedded KernelForge) | 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd | rounds 1 and 2 (setup.txt 2026-12-03 05:40Z and 15:00Z) |
| AKLR (KB option A for Forge) | 3e4ed985088574601e07766562d7a7a8d1180691 | same |
| Claude Code CLI on the node / model | 2.1.335 / Claude-Opus-5.5[1m] via gateway | round-2 setup.txt |
| AKLR (12-02 e2e and reference clone) | 7ce3f9485b79de56f2b4a8a82c3aad0797a88839 (+ admit patch for the wheel) | part 6 `patches/aklr_admit_targets.patch`; NFS `refs/aklr_clone` |
| KB option B (prepared, not used) | AKLR 5d59c935, Hyperloom fa94e001 | EXTERNAL `${HOME_REPO}/maintainer/dsv41_decode_kf_20261202/forge/kit/local_test/preflight/sources` |
| Calibrated rocprofiler-sdk fork | <a teammate's rocm-systems fork> branch `diag/rocm72-capture-node-map-v35` @ ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b | part 1 `scripts/calibprof` (KB task calibprof_server_profile) |
| Arm C / topk source: aiter main | 826369e9ab3fd2a52a88239122901512c6e6262d (+ flydsl 0.5.5 overlay for arm C) | NFS `refs/aiter_main` |
| DeepSelect (indexer brief reference) | e90f113014a2b8ad49082ecc4829c4511b1e9c13 | NFS `refs/DeepSelect` |
| MoE references | aiter 333b78da18bd339cea402181bb45133c7ca051c2; Inferact/amd-kernels 5f73434f2bbd06931895be299a5d6d6fc329f71d | EXTERNAL `${HOME_REPO}/maintainer/dsv41_decode_kf_20261202/research/round2_refs/src_moe_{aiter,amdk}` |

Forge round-1 and round-2 best commits are listed in `README.md`. The full patch series stayed in the run packup
(`parts/3_forge_r1/patches/`, `parts/4_forge_r2/patches/`) and are not shipped; `items/code/forge_r2_patches/`
identifies the round-2 bases, commits and head files.

## Repository
- infera, HEAD at pack time `02a3ff5f880bb4be0e228e682e2f9b6a4557637a`.
  The KF kit's KIT_VERSION is the same HEAD.
- The task workspace `maintainer/dsv41_decode_kf_20261202/` and this packup are **untracked** in git at that HEAD, so nothing here
  is versioned yet.
- The original (pre-port) in-process tools are git-tracked at 02a3ff5f8 under `maintainer/inproc_bench_20261125/sglang_inproc/`.

## NFS paths (cluster A shared NFS)
| path | content |
|---|---|
| `${NFS_ROOT}/dsv41_decode_kf/` | measure_src, results_t3/t2/calib, node_v3200_final (incl. calib traces), gemm_tune_*, forge_kit, forge_status_campaigns (round 1), forge_status_consolidated (round 2), kfcap_v3121 (56.4 GB), t3_abc_20261203 (A/B/C, r2_ab, r2_profile*, v3182_r5), round2 (ab_overlay5_stage, kit_t3.tgz), refs, node, e2e_kfov5, calib_profiler |
| `${NFS_ROOT}/dsv41_vllm_pd_20261119/` | runs/ (s16-v200*, s16-k5{x,a,q}182-*), runs/chain, results/ledger.csv, overlays/, ws/ |
| `${SHARED_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash` | model weights (~476 GB, shared) |
| cluster B `${NFS_ROOT_B}/dsv41_aklr_e2e_20261202/`, `${NFS_ROOT_B}/dsv41_vllm_pd_20261119/runs/s16-n633a{k,b}-*` | 12-02 AKLR e2e; not re-checked at pack time |
