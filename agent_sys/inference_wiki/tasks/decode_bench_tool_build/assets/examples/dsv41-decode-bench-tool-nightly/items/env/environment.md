# Environment (tool runs 2026-12-02; copied from the packup's environment.md and part-1 README; written 2026-12-04)

Captured from the packup, not re-probed: the work ran 2026-12-02 ~08:00Z-19:15Z; this handoff was written 2026-12-04
on a workstation without GPUs.

## Hardware
- Node: node A (cluster A), 8x AMD Instinct MI355X (gfx950), one scheduler job on the GPU partition,
  held 2026-12-02 13:10Z -> 19:15Z.
- GPUs used: tool3 / tool2 GPUs 0-3 (one container `${OWNER_TAG}-dsv41-inproc-nt`); reference PD e2e: P0 GPUs 0-1, P1 2-3, D 4-7.
- GAP: host amdgpu driver, GPU firmware, RDMA NIC driver/firmware and host CPU/RAM were not captured.

## Software (every tool run and the reference e2e)
| item | value |
|---|---|
| Docker image | `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` |
| Image digest | `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d` |
| sglang | 5d521f0d2a (`sglang==1.0.0.dev20261201+g5d521f0d2a`) |
| aiter | 581579ab (`amd-aiter==0.1.29.dev156+g581579ab5.d20261201`; full 581579ab51ca26ddd4a08a6aa6aa983a78aaf276) |
| torch | 2.11.0+rocm10.0.0 |
| triton | 3.8.0+git669b31ac.rocm10.0.0 |
| flydsl (image) | 0.4.2 |
| ROCm | 10.0.0 from TheRock wheels inside the image (`_rocm_sdk_core` / `_rocm_sdk_devel` under /opt/venv/lib/python3.12/site-packages) |
| python | 3.12.3 |
| Engram overlay | `patches/engram_gtt_overlay/engram.py` sha256 d7f00d1b0eb032c9190bcf4520f3ca2174baecc2ac149917b66c6821ac68a8db, bind-mounted ro over `sglang/srt/layers/engram.py` |
| model | DeepSeek-V4.1-Flash, from `${SHARED_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash`, staged to node `${NODE_SCRATCH}/dsv41_ref_repro/models/DeepSeek-V4.1-Flash` (`scripts/nfs_chain/stage_model.sh`), mounted at `/models/DeepSeek-V4.1-Flash` |
| infera repo at run time | branch `historical-dsv41-branch`, HEAD `02a3ff5f880bb4be0e228e682e2f9b6a4557637a` (task workspace untracked then); kit committed later at `626535bab` |

## Tool / engine configuration
- Engine flags: `scripts/presets/t3_nt_d.args`, `scripts/presets/t2_nt_d.args` (= v226nq D `cmd_d0.txt` engine flags,
  last-wins mem 0.84, swa-prefix-tails 0), env `scripts/presets/dsv41_nt_d.env` (node copy named `presets/dsv41.env`).
- Resolved per point (tool3 `config_<SOURCE_SUFFIX>.json`): attention_backend dsv4, attn_dp_size 4, kv_cache_dtype fp8_e4m3,
  page_size 256, speculative_num_draft_tokens 6, moe_a2a_backend none, moe_runner_backend auto, mem_fraction_static 0.84,
  cuda_graph_bs_decode = [B per rank].
- Reference PD stack: 2P1D on one node, P TP2 DPA2 EP2 with HiCache ratio 1.5, D TP4 attn-DP4 EP4, DSPARK block 5, mem
  0.84, MRD 1024, graph max bs 256, sgl-router sticky + power_of_two, Mooncake over ionic_2, GEM allocator `gem_main_r10`,
  `SGLANG_SIMULATE_ACC_LEN=3.51`; workload AgentX c320, dataset `semianalysisai/cc-traces-weka-062126`.

## Access needed (names only, no values)
cluster A scheduler/ssh access (login host `${LOGIN_HOST}` + `${NODE_EXEC} <job>`); anonymous Docker Hub pull of the public image. No secret is used
by the tools themselves.
