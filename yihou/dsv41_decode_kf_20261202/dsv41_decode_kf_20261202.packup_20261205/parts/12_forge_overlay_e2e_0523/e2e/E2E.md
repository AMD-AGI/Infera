# e2e chain of part 12 (c320 AgentX 2P1D on the AKLR 0.5.23 image, crusoe v3-158, 2026-12-05)

## Hardware / node
- crusoe `crsuse2-m2m-v3-158`, 8x MI355X (gfx950:sramecc+:xnack-), Spur job 385614 (agentx), pool request
  r-1205114453-2d0e, granted 03:49:16Z, cleaned + released 10:38Z (mission.md). Runtime dirs node-local
  `/mnt/m2m_nobackup/yihou/aklr_node` (28T NVMe, `results/nfs_v3158/.../prep/node_state_20261205-035012.txt`).
- RDMA: mooncake over `ionic_2` (`PD_IB=ionic_2`, go_alk12.log `ib=ionic_2 mc_disable_hip=1 host_ionic=1`); P and D on the
  same node (single-node 2P1D). Driver/ROCm host version: not captured in this part (image HIP 7.15.26333; host side unknown).

## Software
| item | value | source |
|---|---|---|
| engine image (P0, P1, D0) | `lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5` | kit env.sh, prep/image_digest.txt |
| image stack | sglang 0.5.23 (297e54fd105e), amd-aiter 0.1.26.dev144+g285579b62, triton 3.8.0+git4cff872c, flydsl 0.4.0, torch 2.11.0+rocm10.0.0, transformers 5.19.0, hip 7.15.26333 | prep/image_stack.txt |
| D additions (overlay arms) | Forge overlay (`../integration/`), alk12 also flydsl 0.4.2 at `/kfov6_flydsl` | aklr_arm.txt of each run |
| router | sgl-router (`python3 -m sglang_router.launch_router`) from `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (PD_RT_IMG=$NIGHTLY), policy sticky, decode power_of_two, dp-aware, sticky fallback round_robin | chain_env.sh, go_alk12.log |
| client | kit `run_point.sh` (InferenceX AgentX via aiperf) in `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`, mode fast (1200 s), conc 320, GPU denominator 8; InferenceX SHA 8f29d8dc12329bb30a0300cd1c31f4e4cc2a19e4 | chain_env.sh, env.sh, point-*.log |
| fastokens | `pip install -q fastokens==0.3.7` in every engine container before launch (image-forced difference 6) | chain_env.sh PRE, d0/cmd.txt |
| GEM overlay | `gem_0523/`: libhip_gem_alloc.so sha256 6caaba89..., overlay/new/utils.py e971c76e..., overlay/new/conn.py 60c95a9b... (= go_alk12.log "gem files") | `gem_0523/`, LARGE_FILES none |
| Engram GTT overlay | `kit_20261205-085319/overlays_0523/engram/engram.py` (SHA256SUMS in that dir) | chain_env.sh OV |
| weights | NFS `/shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` staged by node_prep.sh to `/mnt/m2m_nobackup/yihou/aklr_node/models/DeepSeek-V4.1-Flash` (48 safetensors + .complete) | env.sh, node_prep.sh |
| dataset | HF cache `/shared_nfs/yihou/dsv41_vllm_pd_20261119/hf_home`, dataset `semianalysisai/cc-traces-weka-062126` pinned rev 23f152f6f0f9399a85901b89a6458def0ef16729, offline | client_kit run_point.sh:58-77 |

## Engine flags (alk12; identical in all six arms except D env/mounts) - `../results/run_dirs/s16-*/{p0,p1,d0}/cmd.txt`
- common: `--speculative-algorithm DSPARK --speculative-dspark-block-size 5 --enforce-shared-experts-fusion --fp8-gemm-backend aiter --cuda-graph-backend-prefill disabled --tokenizer-backend fastokens --tokenizer-worker-num 2 --enable-metrics --disaggregation-transfer-backend mooncake --disaggregation-ib-device ionic_2 --enable-decoder-swa-bounded-replay`
- P0 (GPUs 0,1) / P1 (2,3): `--tensor-parallel-size 2 --attn-dp-size 2 --expert-parallel-size 2 --enable-dp-lm-head ... --mem-fraction-static 0.85 --chunked-prefill-size 32768 --swa-prefix-tails 2048 --max-running-requests 512 --enable-hierarchical-cache --hicache-ratio 1.5 --schedule-policy shortest-prefill-first` (+ kv-events, PD_KEV=1)
- D0 (GPUs 4-7): `--tensor-parallel-size 4 --attn-dp-size 4 --expert-parallel-size 4 --enable-dp-lm-head --max-running-requests 1024 --cuda-graph-max-bs-decode 256 --mem-fraction-static 0.84 --swa-prefix-tails 0`
- env all engines: `HSA_NO_SCRATCH_RECLAIM=1 HSA_ENABLE_QUEUE_FAULT_MESSAGE=1 SGLANG_ENGRAM_HOST_GTT=1 HSA_USERPTR_FOR_PAGED_MEM=0 SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank`; D also `SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB=1000` + the arm env (overlay: env.txt; AKLR: `AKLR_SGLANG_PLUGIN=1 AKLR_AITER_PLUGIN=1 AKLR_DISABLE=... AKLR_TRACE=all [AKLR_MEASURED_DIR]`).
(Some flags appear twice in cmd.txt - the later value wins in argparse; e.g. P `--mem-fraction-static 0.85` twice, D 0.85 then 0.84.)

## The six image-forced differences vs the 1.0-nightly c320 control (v226nq) - from `pd/go_cru_aklr.sh` header + `pd/chain_env.sh`
1. Engine image = the AKLR 0.5.23 image (instead of `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`).
2. GEM overlay re-applied to 0.5.23's mooncake conn.py/utils.py (`gem_0523/`).
3. Engram GTT overlay e1 re-applied to 0.5.23's engram.py (`overlays_0523/engram`).
4. PD_SGL10 off: 0.5.23 has no `--engram-config`; host table from env, per_rank layout.
5. PD_KEV=1: prefill `--kv-events-config/--load-publish-endpoint` as v226nq passed them.
6. fastokens 0.3.7 pip-installed in every engine container (missing in the image).
Unchanged: router, client, engine flags. (Same list as packup_20261204b part 9.)

## Arm wiring
| arm | tag | how selected | D gets |
|---|---|---|---|
| native | nax10 | `after_alk9.sh` -> `run_ab.sh <job> native 320 10 native` (07:53Z) | nothing extra |
| AKLR off / on | alf6 / aln6 | `run_ab.sh <job> all 320 6 "off on"` (combined.sh step ab) | AKLR checkout rw at /aklr, install_aklr.sh before launch, measured schemas ro; off: `AKLR_DISABLE=<7 PR contract ids>`; on: `AKLR_DISABLE=0` |
| AKLR main | alm6 | combined.sh runs it when the on arm served non-PR (main) schemas | AKLR main clone, all enabled |
| overlay | alk11 / alk12 | `OVL_DIR=<overlay dir> combined.sh <job> overlay <rid>` -> `run_ab.sh <job> all 320 <rid> overlay` | copy of OVL_DIR node-local, `mounts.txt` entries ro, `env.txt` as env; topk .so built in-arm by `build_topk_0523.sh` if present |

## Kit
`kit_20261205-085319/` = NFS `/shared_nfs/yihou/aklr_node_20261204/kit_20261205-085319` (= `KIT_LATEST` at 11:2xZ), byte-identical to
`/var/tmp/yihou/aklr_node/kit` (`diff -rq` empty). Key files: `launch.sh` (runs a kit script detached on the node via spur exec),
`env.sh`, `node_prep.sh`, `combined.sh`, `after_alk9.sh`, `after_alk11.sh`, `gate_only.sh`, `pd/run_ab.sh`, `pd/go_cru_aklr.sh`,
`pd/chain_env.sh`, `pd/s3_pd_2p1d4_8k.sh` + `pd/s3_pd_lib8k.sh` (engine/router/client launcher), `pd/compare.py`,
`pd/decode_steps_b20.py`, `pd/trace_summary.py`, `pd/aklr_check.sh`, `pd/test_chain_env.sh` (dry test of the env wiring).
Each run dir also carries the launcher copies it used (`results/run_dirs/s16-*/s3_pd_2p1d4_8k.sh`, `s3_pd_lib8k.sh`).
Client kit (`client_kit_nfs_ws_scripts_kit/`) = NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/scripts/kit/{run_point.sh,cru_env.sh,stop.sh,summarize.py,README.md,PD_README.md}`.
