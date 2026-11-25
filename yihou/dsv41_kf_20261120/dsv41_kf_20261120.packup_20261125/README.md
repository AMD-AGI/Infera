# DSv4.1-Flash on MI355X: PD profile -> hot ops -> mHC operator workset -> KernelForge (pack-up 2026-11-25)

Kernel-teammate work of the DSv4.1-Flash vLLM PD project, 2026-11-20 .. 2026-11-25 (UTC).
Workspace: `infera.dsv41/yihou/dsv41_kf_20261120` (branch `dev/yihou/dsv41`). Spec: `spec/mission.md` (task as revised
by the user 2026-11-20 ~09:45Z), project log `spec/CLAUDE.md`, starting context `spec/HANDOFF.md`.

## Goal (from the spec)
1. Profile an Infera + vLLM PD deployment of DeepSeek-V4.1-Flash on MI355X under AgentX, both roles.
2. Hot-op distribution per role (% GPU time, shapes) -> select ops -> operator workset from the live run -> KernelForge.
3. Optimise mHC (hc pre/post, Sinkhorn, fused seam + RMSNorm) on BOTH prefill and decode; show where mHC ranks.

## Result at a glance
| step | outcome | evidence |
|---|---|---|
| Profile, prefill | PD 2P2D prefill engines (kfp-a2), Mooncake TCP on crusoe. mHC = 4.5% of GPU kernel time (6.4% ex-NCCL), bucket #7 | `results/hot_ops.md`, `results/kfp-a2-*` |
| Profile, decode | Same-node PD decode moved no KV on crusoe (Mooncake TCP -1, RDMA setup crash), so decode = colocated proxy with the PD decode attention path (user choice 11-22). mHC = 2.4% (3.6% ex-NCCL), #6 | `results/hot_ops.md`, `results/kfp-b-*` |
| Answer "is mHC hot?" | No. Hot: NCCL (incl. peer wait), MoE mxfp4, sparse-MLA attention, GEMM, MX quant. End-to-end ceiling of any mHC win ~ its share | `results/hot_ops.md` §0 |
| mHC workset | 4 operators {bf16 FFN seam, MXFP8 attention seam} x {decode T 180-384, prefill T 1280-16384}, live shapes, real layer-20 hc weights, reference = vLLM torch mHC | `workset/`, `results/workset_validation_*` |
| Forge round 1 (11-23/24) | INVALID: workset outside the engine checkout -> driver timed the baseline against itself; KEEPs of 1.01-1.02x were noise | `notes.md` N3 |
| Forge round 2 (11-24, 4.5 h, crusoe oai) | 4 finals, all pass correctness under the workset's own scripts. Ratios vs the v1 workset baseline 2.3-4.2x are mostly the harness pack copy (N4). Kernel-only gain vs the zero-copy baseline (ws4, measured 11-25 on another node, approximate): bf16 decode 1.2-1.3x; mxfp8 decode ~1.3x; mxfp8 prefill 1.45 / 1.69 / 1.03x; bf16 prefill 1.58x at T4121 only | `results/verify_*_20261124/`, `results/workset_validation_zc_ws4-11250530/` |
| Forge round 3 (11-25, running at pack time) | zero-copy workset (ws4), fresh, 5.5 h from 05:13Z on crusoe 310683 | `spec/CLAUDE.md` tail |

Not done: vLLM integration of a winning kernel and an end-to-end A/B (the mission's last step).

## Navigation
- `REPRODUCE.md` ordered commands; `environment.md` hardware/software pins; `notes.md` traps and wrong turns.
- `scripts/pd/` the Infera+vLLM PD kit (port of llying's pd_run_v3 stack, cluster-aware), `scripts/kf/` profiler, staging,
  workset and Forge scripts, `scripts/configs/`, `scripts/debug/`.
- `workset/build/` the workset generator (real hc weights `*.pt` are NOT copied, 2 MB each — see REPRODUCE step 4),
  `workset/mhc_ws4_codes/` the generated zero-copy workset (without `data/`).
- `results/` tables, rollups, live mHC shapes, workset validations, independent Forge re-measurements.
- Logs are not included (ask the owner); raw traces live on NFS (environment.md §Paths).
