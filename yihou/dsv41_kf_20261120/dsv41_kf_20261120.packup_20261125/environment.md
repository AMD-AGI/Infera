# Environment

## Time
2026-11-20 09:10Z research .. 2026-11-25 05:15Z (pack-up). Per-run tags carry MMDDHHMM (e.g. `kfp-a2-...-11220504`).

## Hardware
- crusoe cluster (spur), MI355X (gfx950) x8 per node, compute nodes reached only via `spur exec <job>` from login nodes
  (`spur005`, machine-pool `spur_remote.sh`). Nodes held via the machine-pool skill:
  - profiling 11-22: kfp-a2 on crsuse2-m2m-v3-219, kfp-b on crsuse2-m2m-v3-243 (amdgpu driver 6.16.13, from the run
    launch logs); pool jobs 303767 / 303997
  - workset validation 11-23: job 305442; Forge: 309219 (crsuse2-m2m-v3-012, burst), 309224 (v3-222, oai) on 11-24;
    310683 (v3-246, oai) on 11-25.
- KV transport for PD on crusoe: Mooncake TCP (RDMA container setup crashed at warmup, Triton Code 209 — leader E7).
- Gap: no `collect_env.sh` snapshot (driver/fabric versions) was taken at run time.

## Software (pinned)
| item | value |
|---|---|
| serving + workset + Forge container image | `vllm/vllm-openai-rocm@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32` (tag `nightly-9c1d45c21836370104d4eb51d3b46eda20719c47`) — same image as InferenceX `dsv41flash-fp4-mi355x-vllm-agentic-dspark` |
| vLLM | 0.34.0rc1.dev897+g9c1d45c21 (source read: vLLM commit 9c1d45c2) |
| torch / ROCm | 2.13.0+rocm10.0.0 / ROCm 10 pip SDK (`_rocm_sdk_devel`, no /opt/rocm) |
| aiter | 0.1.29 (Mega-MHC module `module_mega_mhc_stream_h5120`) |
| Infera | wheel `amd_infera-0.3.3` (kit `scripts/pd/`, wheels not copied: `pd/wheels/` in the workspace) |
| profiler | rocprofiler-sdk fork jiejingzhangamd/rocm-systems `diag/rocm72-capture-node-map-v35` @ae7c95f4 (Muse calibrated profiler), built in the image (`scripts/kf/calib/node/`) |
| Forge | Hyperloom `AKLR` branch @7d51b4af (embedded KernelForge), AKLR `main` @766a200e, KB `harness/skills/kb` + `kb/triton` passed with `--skill-dir` |
| Forge agent model | `Claude-Opus-5.5[1m]` via the AMD LLM gateway (`ANTHROPIC_BASE_URL=https://llm-api.amd.com/Anthropic`) |
| repo | `infera.dsv41` branch `dev/yihou/dsv41`, workspace commits up to 96e2cab4e (2026-11-25 05:15Z) |
| model | `/shared_nfs/models/DeepSeek-V4.1-Flash` (crusoe NFS) |

## Paths (outside this pack-up)
- crusoe NFS: `/shared_nfs/yihou/dsv41_kf_20261120/` — `pd/` (staged kit + run logs), `calib-build/` (profiler),
  `forge/` (Forge root: `hyperloom/`, `aklr/`, `home/` incl. Forge experience KB, `ws/` current workset, `runs/` round 3,
  `runs_round2_20261124/`, `runs_invalid_driver_20261124/`, `ws_v1_packed_20261124/`), `verify/` (re-measurements),
  `workset_runs/` (validations).
- node-local scratch: `/mnt/m2m_nobackup/yihou/...` (docker runtime dirs must not be on NFS on crusoe).
- a16-19 NFS: `/perf_apps/yihou/dsv41_kf_20261120/` (openai-side staging, unused at the end), traces under `traces/`.
- Leader kit and AgentX venv/hf_home (read-only reuse): `/shared_nfs/yihou/dsv41_vllm_pd_20261119/`.

## Secrets (names and source only)
- Forge LLM gateway: `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_CUSTOM_HEADERS`, model vars — built from the
  user's `~/.claude/settings.json`, stored 0600 as `~/.yihou_forge.env` on crusoe (NFS home) and `.secrets/forge.env` in
  the workspace (git-excluded). Never printed or copied here.
- `.secrets/hyperloom_api_key` (ak- key) exists but is rejected by the AMD gateway; not used.
- Docker Hub pulls: anonymous; cluster access: crusoe ssh to login nodes + machine-pool skill.
