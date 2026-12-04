# dsv41-decode-kf-campaign: DSv4.1-Flash decode KernelForge rounds 1-2, overlay5q integration, c320 AgentX e2e (MI355X)

## Purpose

Cut the decode TPOT of the SGLang 1.0 nightly PD-disaggregated DeepSeek-V4.1-Flash deployment on MI355X (gfx950) at
medium concurrency (D running requests per rank < 40; bins S = 1-20, M = 21-40; ISL/OSL capped at P90, above it the
original kernels run). Scope (user first principle, 2026-12-02): the D-side decode step only; overlays on the D engine
only; P, TTFT, router and throughput are context. Baseline (fixed): image
`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201` (sglang 5d521f0d2a, aiter 581579ab), 2P1D, D TP4 DPA4 EP4,
DSPARK block 5 with SIMULATED accept length 3.51, AgentX c320 = 187,918 tok/s/GPU, ITL p50 9.8 ms.

Success bars, verbatim from the mission file (items/spec/mission.md): "Target 2x per op inside the shape range";
"TARGET (user 2026-12-03): decode step -30%+ (adjusted from -33%/interactivity +50%); KF on 5 ops: dense FP8 GEMM,
sparse MLA, mHC boundary chain, routed MoE, DSA indexer"; and (2026-12-04 ~01:40Z) "Integrate mHC, smla, GEMM, MoE,
indexer (+ aiter-main topk) into the in-process tool3 overlay (ab_overlay5) and A/B the decode step. If step gain >=
10% -> c320 AgentX e2e. Else stop and report to the user for a decision."

Why these ops (part 1 HOT_OPS, calibrated D profile + tool3, first-hand): the step is GPU-bound (kernel busy = step
within ~1 ms, all in CUDA graphs); VERIFY is 91-92 % of it. Families at B32/L128k (tool3, ms of a 33.3 ms step):
routed MoE 11.82, collectives 5.67, dense FP8 GEMM 4.43, sparse MLA 2.69, mHC/norm 2.09, indexer 0.69. Calibrated e2e
VERIFY shares: MoE 33.9 %, collectives 20.3 %, dense FP8 GEMM 13.3 %, smla 8.4 %, mHC 6.2 %. Ceiling: top-4 at 2x
gives -35..-37 % only if collectives also get 2x; the compute families alone (64 %) at 2x give about -32 %.
Collectives were deferred by the user. Only the indexer depends on context length.

Takeaway: two 8-hour Forge rounds on five ops did not reach 2x on any op (best: mHC 1.78x / 1.76x in bins S / M).
Integrating all five Forge heads plus the aiter-main MoE router top-k gave -5.2..-7.7 % offline (tool3) and an
estimated -10.4 % D step median in the c320 serving e2e (interactivity p50 +14.4 %, tok/s/GPU +2.5 %), single run per
arm. Overall outcome PARTIAL: per-op 2x and step -30 % not met; the e2e >= 10 % gate met on the all-lines and running
21-40 medians. Transferability `[arch:gfx950]` (kernels are gfx950 Triton/FlyDSL/HIP; the overlay mechanics and
traps are engine-generic). The full kit is infera commit `626535bab` (an internal dev branch), path
`yihou/dsv41_decode_kf_20261202/dsv41_decode_kf_20261202.packup_20261204` (slim subset: files < 1 MiB, no .tgz; the
full 101 MB packup is the untracked worktree dir of that path plus NFS
`${NFS_ROOT}/dsv41_decode_kf/packup_backup_20261204/`).

## How to run

`items/command` (executable bash; `print`, `r2_apply <op> <gate>`, `t3_r5`, `e2e <job>`) walks the kit in order. It
needs the variables of "Environment" (`${WORK}`, `${IMAGE}`, `${MODEL_DIR}`, `${INFERA_REPO}` with commit 626535bab,
`${OWNER_TAG}`, `${NODE_SCRATCH}`, `${NFS_ROOT}`, `${SHARED_MODELS}`), a held 8-GPU MI355X node per GPU step, and the
Forge gateway env file (items/env/secrets.md, names only). It is not turnkey: each GPU step first checks the
NFS-staged prerequisites listed in "Watch out" and stops with `MISSING prerequisite` if one is absent. `t3_r5` runs this
handoff's copies of the node scripts (items/code/overlay5/node_n182), whose layout is fixed to
`${NODE_SCRATCH}/dsv41_decode_kf`; the command refuses a different `${WORK}` instead of silently overriding it.
`r2_apply` only prints the two apply routes (see "Watch out" for why neither reaches the recorded commits from this
handoff + the commit alone).

1. Worksets and capture (part 3). Own kit (`make_ws.py`, workset template v2) builds one sealed workset per op from the
   production sources in the image; a real-text capture (`kfcap`, in-process `sglang.Engine` with the D flags) recorded
   MoE routing and 63 DSA indexer chains (56.45 GB, NFS only) so MoE and indexer were scored on real inputs.
2. Forge (primary kernel engine). Hyperloom 7d51b4af (embedded KernelForge), AKLR KB option A (AKLR 3e4ed985,
   `harness/skills/kernel-optimization-book`), model Claude-Opus-5.5[1m] via gateway, input mode = workset, one GPU per
   campaign, five campaigns in parallel, 8 h budget each. Round 1 2026-12-03 05:42-13:36Z; round 2 15:04-23:14Z starting
   from each round-1 best (`BEST_FROM`), with per-op research briefs (DeepSelect for the indexer, aiter/amd-kernels MoE
   references). Gate = min(ceiling, worst incumbent SNR - 3 dB): indexer 20.0, MoE 30.0, smla 25.0, mHC 28.402, GEMM
   45.0 dB. Anchors failed for GEMM and mHC (workset faster than tool2 per-op); the leader accepted overrides.
3. Re-measure outside the search: every KEEP got a sealed independent re-measure (separate container, cumulative vs the
   production incumbent, weights = calls/step); verdicts `>= 2.0x TARGET`, `[1.5, 2.0) E2E-CANDIDATE`,
   `< 1.5x PACK-ONLY`. Forge's own search scores were not used as claims (the prepass once rewrote the MoE driver).
4. Offline step A/B with tool3 (in-process DSPARK spec step in the serving image, CUDA-graph replay, L = 131072, OSL
   256, `--accept-length 3.51`, B/rank 8 / 32 / 40, step p50): round-1 overlay (A/B/C), overlay4 (mHC e1e5921 + smla
   7c59eef + GEMM 950c607), and overlay5 with all six (r5) plus leave-one-out at B32.
5. Integration: `sitecustomize.py` overlay (items/code/overlay5, items/code/overlay5q), one `_ov_<op>.py` shim per op,
   ops chosen by `KFOV_OPS=moe,indexer,smla,mhc,gemm,topk`; each shim gates on its validated envelope and falls back
   to the original (`*_orig_*` counters); per-process state dumps (`KFOV_REPORT`) record activation, patched modules and
   hits. In serving the overlay boots through `zz_kfov5.pth` mounted into site-packages of the D container only (SGLang
   1.0 rank processes get a stripped environment, so PYTHONPATH alone does not reach them). FlyDSL runtime cache is
   isolated per arm (`FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl_kfov5`).
6. e2e A/B: AgentX c320, FAST 1200 s window, 2P1D p2d4 on one node (P0/P1 TP2 DPA2 EP2 on GPUs 0-3, D TP4 DPA4 EP4 on
   GPUs 4-7), Mooncake same node, sgl-router sticky, P HiCache ratio 1.5, MR 1024. Arms A (native) and X2 (overlay5q)
   run sequentially on the same node; engine cmd.txt, router_cmd.txt and benchmark_command.txt are byte-identical after
   tag substitution; the only arm difference is the read-only D mounts (`PD_D_VOLS`; items/code/e2e_patches).
   Mandatory activation check before an X number counts: every D scheduler rank shows `done=[1]` and hits for all six
   ops in its kfov dump. Decision rule (user): tool3 >= 10 % -> e2e; tool3 gave 5.2-7.7 % and the user approved the e2e
   anyway on 2026-12-04 03:40Z ("barely acceptable").

## Result

Status `open` in summary.json (package enum; outcome PARTIAL, see below). Times UTC, 2026-12-02 08:20Z to 2026-12-04
07:15Z.

Per-op, final sealed re-measure, cumulative vs production (round-2 heads; items/result/round2/final_remeasure_r2.csv;
round 1 in items/result/round1/FINAL.log). All re-measures report correctness True. 2x bar: not met by any op.

| op | round-1 head S / M | round-2 head | round-2 S / M | min case S / M | 2x |
|---|---|---|---|---|---|
| mHC boundary | bd6b9b8 1.580 / 1.487 | 9c51a1a (17 patches) | 1.784 / 1.756 | 1.640 / 1.694 | no |
| sparse MLA | 711a545 1.423 / 1.490 | 7c59eef (7) | 1.448 / 1.534 | 1.248 / 1.478 | no |
| DSA indexer | 894edf9 1.146 / 1.201 | 607d64c (4) | 1.224 / 1.316 | 1.035 / 1.097 | no |
| dense MXFP8 GEMM | 264bf67 1.052 / 1.090 | 950c607 (15) | 1.145 / 1.166 | 1.001 / 0.997 | no |
| routed MoE A8W4 | 9b32018 1.065 / 1.076 | 97b6aa9 (9) | 1.156 / 1.140 | 1.116 / 1.115 | no |

Patch 0001 of each round-2 series is the round-1 best squashed; mHC bin-best commits are e1e5921 (M, used in
overlay4) and d472ea3 (S); overlay5 used the HEAD 9c51a1a. The format-patch series and bundles with base trees are in
items/code/forge_r2_patches/PATCHES.md (round 1: items/code/forge_r1_patches/).

Decode step, offline tool3 (ms, A -> X, delta):

| overlay | B8 | B32 | B40 |
|---|---|---|---|
| round-1 B: mHC bd6b9b8 + smla 84a287a + GEMM 264bf67 | 21.150 -> 20.464 (-3.25 %) | 33.284 -> 32.221 (-3.19 %) | 37.223 -> 36.076 (-3.08 %) |
| overlay4: mHC e1e5921 + smla 7c59eef + GEMM 950c607 | 21.143 -> 20.099 (-4.94 %) | 33.315 -> 31.797 (-4.56 %) | 37.074 -> 35.329 (-4.71 %) |
| overlay5 r5: all 5 Forge heads + aiter-main topk | 21.245 -> 19.613 (-7.68 %) | 33.373 -> 31.475 (-5.69 %) | 37.251 -> 35.318 (-5.19 %) |

r5 B32 arm A: 4 runs within 0.122 ms (0.37 %); X: 2 runs; B8/B40: 1 run each. LOO at B32 (ms saved, single runs):
mHC 0.734, smla 0.708, GEMM 0.561, indexer 0.222, MoE 0.189, topk 0.124; sum 2.538 vs measured total 1.898, not
additive. Arm C (aiter main 826369e9a drop-in) gave -0.4..-0.9 %; its only clear family change was the MoE router
top-k (316.8 -> 203.4 us/step), which is why topk joined overlay5.

e2e, c320 AgentX, same node, one run per arm (items/result/e2e_c320/). D step medians are ESTIMATED from D
`Decode batch` log lines (running x accept / gen_tput), not a kernel timer:

| metric | A s16-k5a182 (native) | X2 s16-k5q182 (overlay5q) | delta |
|---|---|---|---|
| D step median, running 1-20 (ms) | 23.46 | 21.32 | -9.1 % |
| D step median, running 21-40 (ms) | 34.93 | 31.06 | -11.1 % |
| D step median, running 41-64 (ms) | 40.07 | 39.91 | -0.4 % (outside overlay coverage) |
| D step median, all (ms) | 32.95 | 29.53 | -10.4 % |
| ITL p50 (ms) | 9.93 | 8.68 | -12.6 % |
| interactivity p50 | 100.73 | 115.27 | +14.4 % |
| tok/s/GPU | 188,194.2 | 192,909.4 | +2.5 % |
| TTFT p50 (s, context) | 1.068 | 1.050 | -1.6 % |
| accept length (simulated) | 3.510 | 3.509 | |

Engagement: all six ops hit in each of the 4 D scheduler ranks of X2 (items/result/e2e_c320/k5q182_kfov_hits_summary.md;
e.g. per rank gemm ~114k, topk 11,760, mhc_boundary 9,324, moe 5,040, smla 4,104 calls, plus fallback counters such as
moe_orig_rows 7,623 and smla_orig_untuned 4,332). A first X run (X1 s16-k5x182) had the overlay mounted but never
active; it serves as a second native run: vs A, tok/s/GPU -0.3 %, ITL p50 +0.9 %, step bins +0.5..+0.7 %.

Against the bars: per-op 2x not met; step -30 % not met (-10.4 % e2e, -5.2..-7.7 % offline); e2e >= 10 % gate met on
the all-lines median (-10.4 %) and the running 21-40 bin (-11.1 %), not in bin 1-20 (-9.1 %). The gate before the e2e
(tool3 >= 10 %) was not met and was waived by the user. No noise band from replicates exists for the e2e, which is why
`status` is `open` rather than `kept` under this package's decision rule.

## Environment

Variables used in this handoff (defined once here; the original values are internal and not reproduced):
`${OWNER_TAG}` your own name tag (container prefix `${OWNER_TAG}-dsv41-*`, `/tmp/${OWNER_TAG}_*`, scratch-dir guard;
scripts default it with `OWNER_TAG=${OWNER_TAG:-yihou}`, the tag used in the original runs); `${NODE_SCRATCH}` your
own dir on the cluster A node local disk (docker runtime dirs must not be on NFS); `${NFS_ROOT}` your own dir on the
cluster A shared NFS; `${SHARED_MODELS}` the cluster A shared model store; `${NFS_ROOT_B}` / `${NODE_SCRATCH_B}` the
same two on cluster B (only the 12-02 AKLR e2e and the cluster-B branch of `s3_pd_lib8_kfov5.sh`); `${LOCAL_SCRATCH}`
your own scratch on the host that assembled the kit; `${HOME_REPO}` the infera checkout that held the untracked full
packup (`${INFERA_REPO}` in items/command; directory names below it, e.g. `yihou/dsv41_decode_kf_20261202/`, are the
real paths in commit 626535bab and are kept); `${HOME_DIR}` that host's home; `${WORK}` node-local scratch;
`${IMAGE}`, `${MODEL_DIR}` as below. Nodes are labelled node A-F (A, B, C, D, E on cluster A; F on cluster B), job and
pool-request ids `<job>` / `<request>`; teammates are "a teammate". Run tags and kit dir names that embed a node
label (`v200mp`, `kfcap_v3121`, `node_v3200_final`, `k5q182`, `n633ab`, `node_n182/`) are kept because they are real
names in commit 626535bab.

Hardware: MI355X (gfx950) 8-GPU nodes of a Slurm-style pool; one node per round (Forge rounds on one node, capture on a
second node for ~1.5 h, overlay5 + e2e on a third). Host kernel driver, GPU firmware, RDMA NIC/firmware, CPU/RAM were
NOT captured (gap). Serving and campaign image `${IMAGE}` = `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`
@ `sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d`: sglang 5d521f0d2a, aiter 581579ab51ca,
torch 2.11.0+rocm10.0.0, triton 3.8.0+git669b31ac, flydsl 0.4.2, ROCm 10.0.0 (TheRock wheels), python 3.12.3. Forge:
Hyperloom 7d51b4af18a34e012e5192b9e4c32a60ff9cf1cd, AKLR 3e4ed985088574601e07766562d7a7a8d1180691 (KB option A), Claude
Code 2.1.335 on the node. topk source: aiter main 826369e9ab3fd2a52a88239122901512c6e6262d. Model `${MODEL_DIR}` =
DeepSeek-V4.1-Flash (48 safetensors, ~476 GB, copied node-local). e2e client: `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`
(digest not recorded), agentx-harness 1.0.14 venv, dataset `semianalysisai/cc-traces-weka-062126` @ 23f152f6f0f9. Repo:
infera, an internal dev branch; work done at HEAD 02a3ff5f8 (workspace untracked then), kit committed as 626535bab.
Details, nodes, NFS paths: items/env/environment.md (kit copy, paths/hosts/ids replaced by the variables and labels
above); credentials by name only: items/env/secrets.md.

Large artefacts are not copied; they are referenced by absolute path + size + sha256 in items/result/LARGE_FILES.md.
The ones a consumer most likely needs:

| path | size | sha256 |
|---|---|---|
| `${NFS_ROOT}/dsv41_decode_kf/kfcap_v3121/` (MoE routing + 63 indexer chains) | 56,452,183,921 B, 71 files | per file in the kit, part 3 LARGE_FILES sec. A2 |
| `${NFS_ROOT}/dsv41_decode_kf/forge_status_campaigns/final_20261203/forge_results.tgz` (round 1) | 36,958,124 B | 57d786bd0865eedc0fda263386aead60169c4374985e401b6d4208282aed1c57 |
| `${NFS_ROOT}/dsv41_decode_kf/forge_status_consolidated/final_r2_20261203/forge_results.tgz` (round 2) | 27,380,019 B | f47a198036891f43a543f497153c1acdc4ea1491470f2325832ff5c3a1056926 |
| `${NFS_ROOT}/dsv41_decode_kf/node/n182_topk_build2.out` (topk build log) | 2,827,695 B | 8e113fc1c25fd69116b0e4edd6cd990178e2c0d5024f33ba9605236415b4237e |
| `${NFS_ROOT}/dsv41_vllm_pd_20261119/runs/s16-k5q182-2p1d4-stickyp2-mr1024-m085d084/` d0/server.log | 3,749,983 B | 38b498b109c29c680691bb83d1585fcf73d0e741a374367e2ce01d18c00a4004 |
| `${NFS_ROOT}/dsv41_decode_kf/round2/kit_t3.tgz` = kit `parts/5_overlay5_ab/scripts/nfs_round2_kit/kit_t3.tgz` (tool3 kit; untracked worktree copy only, not in commit 626535bab) | 239,816 B | cacdbdea962f3dd10a636f92cac4cb4e991c4b0bff27211d8058efe95a0a1085 |

## Watch out

- The namespace-package activation trap. In the D container the cwd is `/sgl-workspace`, so `sys.path[0]=''` and
  `sglang` resolves to the repo root as a namespace package (loader None); the overlay's top-level `sglang` import hook
  never fired. X1 (overlay mounted) ran natively and matched A within ~1 %. Fix: `ab_overlay5q/sitecustomize.py`
  activates on the first `sglang.*` submodule import (wrapped loader that forwards unknown attributes, since runpy calls
  `get_code()` for `-m sglang.launch_server`). tool3 ran from another cwd and was unaffected. Never trust an X number
  without per-rank hit dumps.
- SGLang 1.0 spawns rank processes with a stripped environment (no PYTHONPATH, no custom env): boot hooks through a
  `.pth` in site-packages gated by a file present only in the D container.
- Acceptance is SIMULATED (`SGLANG_SIMULATE_ACC_LEN=3.51`): these are speed numbers only; there is no end-to-end
  correctness evidence. Per-op correctness = sealed SNR / selection gates.
- One run per e2e arm; the D step is estimated from log lines; the running-request mix differs (X2 mean 23.8 vs A 25.4
  per rank), so bin medians include an unseparated composition shift.
- The serving gain (-9.1 / -11.1 %) exceeds tool3's (-5.2..-7.7 %); cause unknown. A per-kernel D trace of X2 vs A, or
  tool3 at serving context lengths, would answer it. LOO savings are not additive.
- kfov hit counters count eager and graph-capture calls, never CUDA-graph replays: they prove routing, not frequency.
- Forge: the prepass can rewrite a campaign driver (MoE rolled copies lost aiter's `is_shuffled`); only sealed
  independent re-measures count. Lanes are full copies: keep large capture data out of the engine git repo.
- Share the FlyDSL disk cache between arms and arm A can pick up overlay-compiled kernels; isolate it.
- An arm that silently falls back to image code (arm C ran image aiter once) is invalid; count imports per arm.
- The built topk `.so` and the node-local X2 kit were deleted at node cleanup; rebuild with the part 5 wrapper scripts
  (bare `build_topk_main.sh` fails: AITER_JIT_DIR triggers a core JIT build; `nm | grep -q` under pipefail exits 6).
- Never re-stage a script on NFS while it runs (Stale file handle killed a profile run, 24 min of idle GPUs).
- Not turnkey; gaps in what this handoff + commit 626535bab can reproduce (each stops `items/command` with
  `MISSING prerequisite`):
  - `t3_r5` needs NFS-staged inputs that are in neither the handoff nor the commit: `round2/ab_overlay5_stage`,
    `round2/ab_overlay5_topk`, `forge_kit/kit/round2/ab_seq_v2.sh`, `refs/aiter_main` under `${NFS_ROOT}/dsv41_decode_kf`,
    plus `kit_t3.tgz` (239,816 B, sha256 in "Environment"), which exists only in the untracked full packup. The node
    scripts fix the layout `${NODE_SCRATCH}/dsv41_decode_kf/{kit_t3,work_t3,cache_t3}`; the earlier version of the
    command exported `KIT_DIR/WORK_DIR` from `${WORK}` and then called scripts that re-exported fixed paths, so `${WORK}`
    was silently ignored. Now the command refuses a `${WORK}` that differs from that layout.
  - `e2e`: the base launch-chain scripts are in the commit (`parts/6_e2e_c320/scripts/nightly_base/`: go_cru_nightly.sh,
    launch_nt1s_yihou.sh, run_point.sh, cru_env.sh, s3_pd_*.sh; an earlier review said they were absent, which a
    `git ls-tree 626535bab` read contradicts), but the client venv (agentx-harness 1.0.14), the dataset copy, the GEM
    allocator build and the NFS directory layout they expect (`${NFS_ROOT}/dsv41_vllm_pd_20261119/{runs/chain,ws,venv-agentx}`)
    are not. Not reproduced off that NFS layout.
  - `r2_apply`: the round-2 base trees are "baseline + SEALED workset" commits; the sealed worksets exist only inside
    the NFS `forge_results.tgz` files (round 1 57d786bd..., round 2 f47a1980..., Environment table); the worksets
    handoff carries pre-seal copies. Applying the series to the recorded base tree, and unbundling (each bundle lists
    the base commit as prerequisite), is therefore UNVERIFIED from this handoff + commit. What overlay5 actually used
    on node D was `git apply` with workset paths excluded onto the unsealed stage engines (`yihou_n182_src.sh`), which
    gives the editable sources, not the recorded commit SHAs.
- Desensitized copies: hosts, job / pool-request ids, teammates' names, a teammate's fork URL and the internal NFS /
  scratch / home paths were replaced in every text file (README Environment lists the variables); scripts now read
  those paths from `${...:?}` variables and `${OWNER_TAG}`. Consequences: the `.diff` / `.patch` files under
  items/code/e2e_patches and the copies under items/code/{e2e_launch,overlay5/node_n182} are no longer byte-identical
  to the commit's originals (apply-exact originals are in commit 626535bab); the container job-id label in
  `s3_pd_lib8_kfov5.sh` is now `${SCHED_JOB_LABEL}=${SCHED_JOB_ID}` (the original used the cluster's own label key);
  commit messages inside the Forge `.patch` headers were edited (paths only), so `git am` reproduces the trees, not the
  SHAs. NOT rewritten (cannot be, or are real names): the author lines `From: <owner> <owner email>` of every Forge
  `.patch` and the objects inside the `.bundle` files (git history); the in-container mount point `/yihou/run` used by
  the launchers, `dbg_args.nul` and `zz_kfov5.pth` (the `.pth` runs in a stripped environment and cannot read
  `${OWNER_TAG}`); file and directory names that exist in commit 626535bab (`yihou_n182_*.sh`, `launch_nt1s_yihou.sh`,
  `dsv41_ref_repro`, `result_yihou.json`, the AKLR wheel local version `+g7ce3f94.yihou`, the `yihou/` workspace dir).
- Incident during the fix pass (2026-12-04): a full home quota truncated 161 files of this content dir to 0 bytes.
  All 161 were restored byte-identical from the sealed v0 copy (checked with uncached reads against v0) before any
  edit; no evidence was lost by that incident.

## Open directions

- Collectives (17-20 % of the step, includes cross-rank wait) were deferred; they are needed for -30 %.
- MoE (34-36 %) reached only 1.14-1.16x; a measured stream ceiling for its access pattern was not established.
- Unresolved: serving-vs-tool3 gain gap; MoE B8 tool2/tool3 disagreement (11.05 vs 7.94 ms); A-vs-C collective
  +263 us/step; GEMM retune B40 regression; e2e replicates.

## Related

handoff:kf-overlay-integration (overlay pattern), pdx:kf-decode-overlay. Sibling dsv41 handoffs from the same task:
dsv41-calibprof-c320-decode, dsv41-decode-bench-tool-nightly, dsv41-gemm-retune-nightly.
