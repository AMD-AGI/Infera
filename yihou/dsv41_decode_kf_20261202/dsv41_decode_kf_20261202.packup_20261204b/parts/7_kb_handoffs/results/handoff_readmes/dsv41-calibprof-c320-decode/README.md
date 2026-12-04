# dsv41-calibprof-c320-decode: calibrated rocprofiler window of the DeepSeek-V4.1-Flash SGLang 1.0 PD D engine at AgentX c320 (MI355X)

## Purpose

Kernel-level profile of the decode (D) engine of a live, loaded SGLang PD deployment, taken to decide which decode
ops to optimise (mission `dsv41_decode_kf_20261202`, step 2 "measure: bench + profile, select the top hot ops,
cross-validate three tools"). This handoff is the third of those tools: the team-calibrated rocprofiler-sdk fork
(`${FORK_URL}`, branch `diag/rocm72-capture-node-map-v35` @ `ae7c95f4aa81330c1c5e05a5ee3ebc7977d8496b`, json-tool,
mode `window`) inside the D engine only (TP4 attn-DP4 EP4, 4 scheduler ranks) of the 2P1D AgentX c320 stack,
run tag v200c2, 2026-12-02 (window opened 17:02:13Z).

Success criteria (the bar of this kind, from RUNPLAN S1/S3 and the task readme): every TP x DP rank of the config closes a
window of >= CALIB_STEPS (20) VERIFY steps; causality violations 0; (unattributed + outside-forward) ms <= 5% of VERIFY kernel
ms on every rank; smoke window-mode PASS before the server run.

It also records the fix that made the profiler load at all on SGLang 1.0: a `.pth` boot hook (see Watch out 1), because
SGLang 1.0 execs its scheduler ranks with a reduced environment and a PYTHONPATH `sitecustomize` hook never runs there.

Full reproduction kit (all parts of the mission, e2e baseline, scripts, notes): infera commit `626535bab`, path
`${OWNER_DIR}/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (this handoff copies its
`parts/1_measure/results/calib_v200c2/` and `parts/1_measure/scripts/calibprof/`).

## How to run

`items/command` (bash, executable) runs zero -> result with the variables of "Environment" exported
(`KIT`, `OUT`, `JOB`, `NT`, `NFS_ROOT`, `NODE_SCRATCH`, `REMOTE`, `FORK_URL`, optional `OWNER_TAG`):
1. On a host with GitHub: clone the fork and pack the rocprofiler-sdk source (`items/kit/prep_source.sh`; expect source
   sha256 `cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61`).
2. Stage the kit (without `repo/`) to `${NFS_ROOT}/dsv41_decode_kf/calib_profiler` (= `node/env.sh` CP).
3. Node: `node/step0_build.sh 32` builds in a GPU-less container from the serving image; wait for `build/BUILD_OK`.
4. Node: `node/step1_smoke.sh 7` on an idle GPU; the window probe must PASS. The newest `$LCP/out/smoke-<UTC>/` dir is
   copied to `$OUT/smoke/` (this provides `validate-window.json` for step 6; `items/result/smoke/` holds the 12-02 copy).
5. Node: `setsid nohup bash .../node/step2_profile_pd.sh <JOB> <NT> 320 20 3` launches the PD stack via
   `node/go_cru_nightly_calib.sh` (= go_cru_nightly.sh + read-only mounts of the build and the `.pth` hook), waits for
   AgentX scored minute >= 3 and min D running >= 20/rank for 3 x 10 s, touches `start_window`, waits for 4 closed windows,
   kills only its own driver chain by PID, drains D, finalizes, stops its own containers by exact name. Deletes nothing.
   Mandatory pre-client gate: every D rank has `calib-<pid>.log` in the D container's `/tmp/calib`.
6. CPU: `analysis/calib_table.py <trace_dir> --out <prefix>` -> table.md/json; `analysis/calib_summary.py table.json
   validate-window.json --config config/calibprof-dsv41-d-c320.json --out summary.json` -> gates;
   `OWNER_TAG=<tag> python3 -B analysis/selftest.py <scratch with an OWNER_TAG path component>` -> `selftest OK`.
7. CPU: `family_remap/calib_families_regen.py table.json --families calib_families.md --top-kernels calib_top_kernels.md
   --tag <NT>` -> the family roll-up and per-kernel tops (see Watch out 4 for its provenance).

External dependencies (not in this handoff): PD launch chain on NFS `${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/chain`
(reference copies of `s3_pd_2p1d4_8.sh` / `s3_pd_lib8.sh` / router cmd of v200c2 in `items/kit/pd_chain_v200c2/`); AgentX
client venv `${NFS_ROOT}/dsv41_vllm_pd_20261119/venv-agentx`; model `${SHARED_MODELS}/deepseek-ai/DeepSeek-V4.1-Flash`
staged to `${NODE_SCRATCH}/dsv41_ref_repro/models/DeepSeek-V4.1-Flash`; Engram GTT overlay
`${NFS_ROOT}/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py`. Access needed (names only): cluster login
node + `spur exec` into the held job, GitHub read access to the fork, anonymous Docker Hub pull.

Raw traces are referenced, not copied (each > 4 MB; sha256 also in `items/result/traces.sha256`):

| file (cluster NFS) | bytes | sha256 |
|---|---|---|
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31326.json | 75,763,936 | f9748033110a9b17674c7d454acff2cac036da32716e02d6cfd6458b9e7360d5 |
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31327.json | 76,277,996 | 2dbc315fe7bb40436ef48061b25988a9118e4b006d6afd18f8cf6f19a8ef41be |
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31328.json | 76,359,612 | 113b0449a4a674d9a0368fe440ebbd25f3e683019775a6c38952577d3357cdd7 |
| ${NFS_ROOT}/dsv41_decode_kf/node_v3200_final/calib_traces/trace-31329.json | 76,322,347 | 909124baa74a701fbf850ae262634d830d0e540bf1c60009e39f3d65924c6991 |
| ${NFS_ROOT}/dsv41_decode_kf/calib_profiler/stage/rocprof-sdk-src.tar.gz | 68,698,391 | cf0f8e17ae99a8c841acf6166c91bc3989092e2e1605e49c7b78c99e793baf61 |
| ${NFS_ROOT}/dsv41_decode_kf/calib_profiler/stage/wheels/cmake-3.31.10-...manylinux2014_x86_64.whl | 27,808,794 | 2f766bb46367e5e0559fa33184653754bce044583a06014dcaebf8e6dff8a1f1 |

(`node_v3200_final` is the real directory name, as in commit 626535bab.) The fork clone (~613 MB) is re-clonable at
ae7c95f4. Copy NFS files with `ssh | tar x` streaming, not scp + rm.

## Result

Gates (`items/result/summary.json`; status `kept`), against the bar:

| gate | bar | measured | verdict |
|---|---|---|---|
| ranks with closed window | = TP x DP of config = 4 | 4 of 4 (pids 31326-31329) | pass |
| VERIFY steps per rank | >= 20 | 20 on every rank (window closed reason=steps) | pass |
| causality violations | 0 | 0 | pass |
| worst (unattributed + other) / VERIFY kernel ms | <= 0.05 | 0.0169 (unattributed 0 ms; other 9.7-11.4 ms of ~673 ms) | pass, margin 0.033 |
| smoke window-mode | PASS | PASS (causality 0/170); capture probe PASS too | pass |
| provisional | false | false | - |

VERIFY step (bs median 36-38 per rank, 20 steps x 4 ranks): 33.46 ms summed kernel time per step over the per-kernel rows
(per-rank `verify_kernel_ms_per_step` 33.64-33.67; GPU span 33.51-33.54 ms). Families (`items/result/calib_families.md`,
rank mean ms/step and share of the 33.46 ms):

| family | ms/step | share |
|---|---|---|
| moe_experts | 11.334 | 33.9% |
| collective | 6.794 | 20.3% |
| gemm_fp8_dense | 4.455 | 13.3% |
| sparse_attention | 2.813 | 8.4% |
| mhc_norm | 2.058 | 6.2% |
| elementwise_misc | 1.279 | 3.8% |
| wo_a_batched | 0.945 | 2.8% |
| gemm_bf16_hipblaslt | 0.943 | 2.8% |
| indexer_logits_q + indexer_topk_select | 0.679 + 0.480 | 2.0% + 1.4% |
| rest (act_quant, router, kv write, copy, silu, engram, other) | 1.679 | 5.0% |

DRAFT step: 2.67 ms kernel/step (collective 18.1%, bf16 hipBLASLt GEMM 14.9%, MoE 13.3%, FP8 dense GEMM 12.9%).
Top-4 VERIFY families (MoE, collectives, FP8 dense GEMM, sparse MLA) = 75.9%; compute-only top-4 (MoE, FP8 dense GEMM,
sparse MLA, mHC) = 61.8% here, summed from this table (VERIFY only). The packup part 1 README states, verbatim: "top-4 at
2x incl. collectives: -37% (tool3 B32) / -35% (calib); compute-only top-4 (MoE, GEMM, smla, mHC) 64% -> -32%"; its 64% is
on a different basis than the 61.8% above and was not re-derived here. Per-kernel tops: `items/result/calib_top_kernels.md`;
per-rank per-phase per-kernel: `table.md` / `table.json`; aiter tuned-config shapes logged during the window:
`aiter_tuned_shapes.txt`, `aiter_shapes_summary.md`.

Cross-check (packup part 1): the D-log step for D running 21-40 in the unprofiled baseline repro v200mp was 34.63 ms;
tool3 B32/L128k 33.33 ms. These are context, not gates of this kind.

## Environment

Variables used in this handoff (defined once here; the original values are internal and not reproduced):
- `${OWNER_TAG}`: your own name tag (default `yihou` in the scripts). Prefix of every container (`${OWNER_TAG}-dsv41-*`,
  `${OWNER_TAG}-muse-*`), docker labels, and the scratch-dir guards (`node/env.sh`, `s3_pd_lib8.sh`, `selftest.py`).
- `${NFS_ROOT}`: your own dir on the cluster shared NFS. `${NODE_SCRATCH}`: your own dir on the node's local disk
  (must contain `${OWNER_TAG}`; docker runtime dirs must not be on NFS there). `${NFS_ROOT_B}` / `${LOCAL_ROOT_B}`: the
  same on a second cluster (only in the reference copy `pd_chain_v200c2/s3_pd_lib8.sh`). `${SHARED_MODELS}`: the
  cluster's shared model store.
- `${HOME_REPO}`: an infera checkout; `${OWNER_DIR}`: the owner workspace dir inside it that holds
  `dsv41_decode_kf_20261202/` (find it with `git show --stat 626535bab | grep packup_20261204`).
- `${FORK_URL}`: git URL of the team-calibrated rocm-systems fork (`<fork owner>/rocm-systems`; ask the profiler owner).
- `${LOGIN_HOST}`: the cluster login node; `${REMOTE}`: a command that runs one string on it (ssh wrapper). Nodes are
  labelled node A (this run), node B (the 2026-11-13 Muse run the kit was written for), node C, node D; scheduler job ids
  are `<job>`. The model dir name `dsv41_ref_repro` and the NFS dir `ref_repro` replace a teammate-named dir.

Run facts: node A of the crusoe cluster, 8x MI355X (gfx950), one held burst job, 2026-12-02 13:10Z-19:15Z. Image
`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` @ `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`
(SGLang 5d521f0d2a, aiter 581579ab, torch 2.11.0+rocm10.0.0, ROCm 10.0.0 TheRock wheels, python 3.12.3).
Fork ae7c95f4, BUILD_OK sha256 `f336752c...2ffa` (librocprofiler-sdk.so) and `1126d5c7...2e5e` (json-tool). Stack: 2P1D on one
node, P TP2 DPA2 EP2 x2 on GPUs 0-3, D TP4 attn-DP4 EP4 on GPUs 4-7, DSPARK block 5, simulated accept 3.51, AgentX c320.
Details, BUILD_OK and build.log: `items/env/`. Nothing was re-probed for this handoff (node released 2026-12-02 19:15Z).

## Watch out

1. SGLang 1.0 execs D scheduler ranks without the container's `docker -e` env (no PYTHONPATH / CALIB_* /
   ROCP_TOOL_LIBRARIES in `/proc/<rank>/environ`), so a PYTHONPATH `sitecustomize` hook never loads; first attempt v200cp
   wasted ~35 min x 8 GPUs. Fix: `hook_pth/zz_calib_boot.pth` mounted into site-packages -> `calib_boot.py` sets the env
   from `hook_pth/calib_env.json` before torch import -> `calib_site.py`; gated by `/tmp/calib/ENABLE`, which the driver
   creates only in the D container's `/tmp` (chmod 777 trigger dir; it was root-owned in v200cp). Gate before load:
   every D rank has `calib-<pid>.log`.
2. ROCm 10 TheRock wheels refuse a foreign ROCPROFILER_REGISTER_LIBRARY (glog FATAL registration.cpp:233): bind-mount
   the fork `librocprofiler-sdk.so.1.5.0` read-only over the wheel SDK in `_rocm_sdk_core/lib` and `_rocm_sdk_devel/lib`,
   leave ROCPROFILER_REGISTER_LIBRARY unset.
3. `config/calibprof-dsv41-d-c320.json` still lists ROCPROFILER_REGISTER_LIBRARY and PYTHONPATH; what v200c2 actually
   used is the `.pth` path with `hook_pth/calib_env.json`. The config is the rank-count/CALIB_STEPS reference
   (TP 4 x DP 1 = 4 scheduler ranks with attn-DP 4).
4. GAP (lost script, replaced): the script that wrote `calib_families.md` and `calib_top_kernels.md` on 2026-12-02 was not
   saved (not in the kit, commit 626535bab or this handoff). `family_remap/kernel_table.py` cannot produce them: it reads
   kineto `traceEvents`, while the traces are rocprofiler-sdk json-tool documents, and it has no VERIFY/DRAFT split.
   `family_remap/calib_families_regen.py` was written on 2026-12-04: it reads `table.json`, maps kernel names with
   `kernel_table.py` DEFAULT_RULES (first match wins) and averages over ranks. Run on the saved `items/result/table.json`
   it reproduces both saved files byte-for-byte (`diff` empty), except line 1 of `calib_families.md`, a stray debug line
   (a python list for one MoE kernel) that was removed from the saved file on 2026-12-04. That the 12-02 script used the
   same rules is inferred from this equality, not recorded. The family shares sum kernel rows (33.46 ms/step), not
   `verify_kernel_ms_per_step` (33.64-33.67 ms); the cause of the ~0.2 ms gap was not examined.
5. GAP (not recorded): the exact step-2 command line was not logged; `<JOB> v200c2 320 20 3` is consistent with driver.log
   (THR 20, scored minute >= 3) and with the script defaults - inferred, not recorded. The 12-02 `calib_table.py` /
   `calib_summary.py` command lines were not recorded either; `items/command` step 6 is the scripts' documented CLI, and
   `summary.json` names `calibprof-dsv41-d-c320.json` as its config.
6. `items/result/selftest.log` (12-02) shows an AssertionError at selftest.py:36 (`assert "yihou" in out.parts`) when run
   from container path `/k/analysis`: the guard requires a scratch dir with the owner tag in its path, and `/k/...` has
   none. The guard is now `OWNER_TAG`-configurable; re-run on 2026-12-04 on a CPU host with an owner-tagged scratch dir:
   `selftest OK` (`items/result/selftest_rerun_20261204.log`). The summary gates do not depend on it.
7. The profiler is loaded: do not use this run for a throughput or TPOT score (overhead not measured). Compare kernels
   with in-process tools at equal graph buckets (calib bs 36-38 -> bucket 40, not 32).
8. `table.log` lists 6 skipped steps files (non-forward processes: no closed window) - expected; only the 4 scheduler
   ranks count.
9. `items/result/summary.json`: `status`, `status_note`, `node_id`, `kind`, `title`, `date_utc`, `fields_note` were added
   on 2026-12-04 for parity with the other handoffs; every other key is `calib_summary.py` output, unchanged.
10. Desensitization (2026-12-04): host names, job ids, the fork owner, a teammate's name and owner paths were replaced
   by the variables and labels of "Environment" in every text file, including the logs `driver.log`, `RUNPLAN.md`,
   `STUDY.md`, `stage/SHA256` and `pd_chain_v200c2/` (path substitution only). Kept literally: the in-container mount
   points `/yihou/{runtime,local,run}` (fixed names inside the containers, in scripts, configs, `BUILD_OK`, `build.log`,
   `validate-*.json`, `cmd_d0.txt`), the container names inside `driver.log`, the 12-02 traceback in `selftest.log`, the
   Muse harness env names `YIHOU_MUSE_*` in `node/step2_profile.sh`, and the `OWNER_TAG` default. The node scripts need
   `NFS_ROOT` / `NODE_SCRATCH` exported (`node/env.sh` refuses to start without them); they were edited only for that.
   The raw traces on NFS (referenced, not copied) were not rewritten and may carry original paths.
11. GAP: host amdgpu driver, GPU firmware, RDMA NIC driver/firmware and host CPU/RAM were not captured.
