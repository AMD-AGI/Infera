# Decode KF kit: launch checklist (forge2, 2026-12-03)

Five KernelForge campaigns for the DSv4.1-Flash D-engine decode step on one cluster-1 MI355X node, started by ONE
command once the pool has said "granted":

| GPU | container | role |
|---|---|---|
| 0 | `${OWNER_TAG}-dsv41kf-c-mxfp8_gemm` | anchor -> seal -> Forge on 5 dense MXFP8 GEMMs (105 cases: 5 shapes x 21 buckets) |
| 1 | `${OWNER_TAG}-dsv41kf-c-sparse_mla` | anchor -> seal -> Forge on sparse MLA decode (21 cases) |
| 2 | `${OWNER_TAG}-dsv41kf-c-mhc_boundary` | anchor -> seal -> Forge on the full mHC boundary + norm chain (21 cases) |
| 3 | `${OWNER_TAG}-dsv41kf-c-moe_experts` | WAIT_DATA (routing capture, sec. 2b) -> anchor (uniform-routing cases vs ws_baseline) -> seal -> Forge on captured-routing cases (flydsl) |
| 4 | `${OWNER_TAG}-dsv41kf-c-indexer` | WAIT_DATA (indexer chain capture, sec. 2b) -> correctness (recall) + timing, unanchored -> seal -> Forge (flydsl) |
| 5 | `${OWNER_TAG}-dsv41kf-remeasure` (after kfcap DONE) | every new engine commit: correctness + base/cand/base timing with the sealed workset copy |
| - | `${OWNER_TAG}-dsv41kf-monitor` | `$NS/STATUS.md` every 5 min (phases, anchors, Forge rounds/KEEPs, re-measures, rocm-smi) |
| 4-7 first | `${OWNER_TAG}-dsv41kf-kfcap` | capture job #1 (sec. 2b): real-text decode with routing + indexer hooks, then DONE |
| 6,7 | gpu-burn skill | idle-rule cover only (user rule 12-02: at most the last two GPUs); started by the local waiter after kfcap DONE |

Paths: kit `forge/kit` (this dir); shared NFS kit `NK=${NFS_ROOT}/dsv41_decode_kf/forge_kit`; progress
`NS=${NFS_ROOT}/dsv41_decode_kf/forge_status`; node-local runtime `FR=${NODE_SCRATCH}/dsv41_decode_kf/forge`
(never NFS for runtime dirs: exit 139 lesson). All settings: `node/kit.env` (override by env).

## 0. Decide before launch (leader / user)
1. KB source option (skill: a moved KB needs the user's choice). `KB_OPTION=A` (default): AKLR main `3e4ed98` +
   Hyperloom `AKLR` branch head `7d51b4af`, KB `harness/skills/kernel-optimization-book` (renamed in AKLR `7ce3f94`
   #455; the skill's `check_forge.py` only accepts the name `aklr-kb`, so the kit writes `$FR/state/forge_sources.json`
   itself). `KB_OPTION=B`: the skill's suggested fallback pair (AKLR `5d59c935`, Hyperloom `fa94e001`, KB `aklr-kb`),
   checkouts in `kit/local_test/preflight/sources/` (the Hyperloom one shows 2 deleted docs files locally; check first).
2. Budget: `MAX_HOURS` per campaign (default 8; up to 5 paid campaigns in parallel). `FORGE_MODEL` default
   `Claude-Opus-5.5[1m]` (the 11-26 campaigns' gateway name).
3. Secrets: the gateway env file must exist on the shared NFS home, mode 0600, never printed:
   `ssh <login node> 'stat -c "%a %n" ${FORGE_ENV_FILE}'` -> `600 ${FORGE_ENV_FILE}`. Variable names:
   `${INFERA_REPO}/maintainer/dsv41_kf_20261120/dsv41_kf_20261120.packup_20261201/SECRETS.md`. Local source of the values (not copied by the kit):
   `maintainer/dsv41_kf_20261120/.secrets/forge.env` (0600).

## 1. Local checks (CPU, ~2 min)
```bash
cd ${INFERA_REPO}/maintainer/dsv41_decode_kf_20261202/forge/kit
WSK_DEVICE=cpu python3 -P tests/test_kit_cpu.py       # expect "0 failure(s)"
bash tests/test_node_cpu.sh                            # expect "0 failure(s)"
python3 -P tests/test_capture_cpu.py                   # capture hook -> routing/indexer data -> cases -> replay; "0 failure(s)"
bash launch_all.sh 0 --dry-run                         # prints every node command; stages into local_test/
```
Rebuild the worksets only if `build/` changed: `python3 build/make_ws.py build <new dir>` (refuses an existing dir),
then point `stage/` at it.

## 2. Launch (after "granted"; run in the background, each step < 10 min except a first image pull)
```bash
MAX_HOURS=8 KB_OPTION=A bash launch_all.sh <sched_job>          # stage -> setup -> launch -> burn
bash launch_all.sh <sched_job> --only setup                      # any single step: stage|setup|launch|burn
bash status.sh <sched_job>                                       # STATUS.md + phases + docker ps on the node
```
Local log: `kit/local_test/launch_all_<UTC>.log`. Node: `$NS/setup.txt`, `$FR/state/setup.log`.

## 2b. Capture job #1 (automatic): MoE routing + indexer chains from real AgentX text (GPUs 4-7)
`launch_node.sh` starts `${OWNER_TAG}-dsv41kf-kfcap` on GPUs 4-7 together with campaigns 1-3 on GPUs 0-2 (`KFCAP_RUN=0` skips it).
`node/ctr_kfcap.sh`:
1. stages the model to node-local disk if `.complete` does not match (`MODEL_SRC=${SHARED_NFS}/huggingface_models/
   deepseek-ai/DeepSeek-V4.1-Flash` -> `MODEL=${MODEL_DIR}`, 476 GB, same
   rule as a teammate's reference repro kit's stage_model.sh; time on this node unknown);
2. runs `capture/kfcap_engine.py`: in-process `sglang.Engine` (infer_engine.py pattern) with the v226nq D-engine flags
   (TP4, attn-DP4, EP4, DSPARK 5, `--disable-decode-cuda-graph`: hooks must see real tensors) and the D env
   (`capture/dsv41_nt_d.env` = measure/presets/dsv41_nt_d.env) + the Engram GTT overlay; prompts = disjoint windows of
   real AgentX trace text (`$KFCAP_HF_HOME` = ${NFS_ROOT}/dsv41_vllm_pd_20261119/hf_home, cc-traces-weka-062126,
   HF offline; refuses to fall back to random tokens). Waves L:N = 8192:160 (routing; per-rank batch 40 -> 1),
   32768:160, 131072:64, 307200:24 (indexer; 16,384 switch covered); each wave prefills once (max_new_tokens 1), then
   decodes with staggered output lengths so the per-rank batch walks through every size (`KFCAP_WAVES` overrides);
3. writes `$FR/kfcap/DONE` + `$NS/kfcap/DONE`, `$NS/kfcap/routing_stats.md` (touched local experts per bucket vs uniform)
   and `$NS/kfcap/PROVENANCE.md` (waves finished, indexer chains per kind x L, routing row counts). If the engine dies
   in a late (long-L) wave but routing + some indexer chains exist, the job still marks DONE as PARTIAL.
   Fallback for missing 128k/300k indexer shapes (manual): measure's tool3 grid with the same hook
   (`PYTHONPATH=$FR/kit/capture MAINTAINER_KFCAP_DIR=<dir>`, `T3_EXTRA=--disable-cuda-graph`, PROF=0,
   `run_grid_t3.sh "<B>" "131072 307200" kfcapl`); those chains come from random-token prefixes - copy them into the
   indexer ws with a `t3` tag in the file name and record it in PROVENANCE.md. Routing never comes from tool3.
Sources checked (first-hand): model `${SHARED_NFS}/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash` (e2e kit README,
that reference repro kit's env.sh; override `MODEL_SRC=` if the leader's `${SHARED_NFS}/models/...` is the intended copy), dataset cache
`${NFS_ROOT}/dsv41_vllm_pd_20261119/hf_home` revision 23f152f6 (e2e kit `kit/cluster_a_env.sh`, `run_point.sh` l.75).
Then GPU 3 (MoE) and GPU 4 (indexer) leave `WAIT_DATA`, GPU 5 starts re-measuring, and the local waiter
(`burn_after_kfcap.sh`, started by launch_all.sh) starts gpu-burn on 6,7. Progress: `$NS/kfcap/phase.txt`,
`$FR/kfcap/kfcap.log`. Indexer rows recorded: T in `KFCAP_IDX_ROWS` (default 6,12,24,48,72,96,120,144,192,240), one
chain per (kind, rows, L bucket). Not tested on GPU: Engine construction with these flags on the nightly, real-text
batch walk, prefill time of the long waves (~25 M prefill tokens in total), disk use of the chains.

## 3. Expected first outputs (times are estimates, not measured on this kit)
| t after launch | where | expected (GEMM/sparse MLA/mHC; MoE + indexer start after sec. 2b) |
|---|---|---|
| 1-3 min | launch_all log | `stage done`; rsync of ~250 MB (kit + Hyperloom/AKLR git checkouts) |
| 3-8 min | `$NS/setup.txt` | `setup rc=0`; `[ctr_setup] gateway OK`, `forge_sources.json written`, `SETUP DONE` (pull: +10-20 min if image absent) |
| < 1 min after setup | launch log | `started ${OWNER_TAG}-dsv41kf-c-...` x3, `-remeasure`, `-monitor` |
| +1-3 min | `$NS/<op>/phase.txt` | `SRCCHECK` -> `ANCHOR correctness` -> `ANCHOR performance run 1/2` |
| +5-20 min | `$NS/<op>/anchor.json` | `ANCHOR_PASS gate <x> dB ... S: gm ~1.0 M: gm ~1.0` (GEMM slowest: ~40 Triton configs to compile) |
| after all 3 anchors | phase | `ENGINE checkout` -> GEMM `FORGE fresh`; sparse MLA waits for GEMM `baseline_measured`, mHC for sparse MLA |
| +5 min each | `$FR/runs/<op>/engine/forge_experiments/events.jsonl` | `baseline_measured` |
| +5 min | `$NS/STATUS.md` | table with phase/anchor/rounds per op, rocm-smi; GPUs 6,7 busy from the burn |
| first KEEP + <= 10 min | `$NS/remeasure/REMEASURE.log` | `<op> <sha> protected OK | compare: correctness True ... S: <x>x (...)` |

## 4. Gates (what PASS means)
- Anchor (before any agent spend): production baseline on the full case set, timed twice; per bin the geometric mean
  of (workset us / in-model us from `anchor/inmodel_us.json`, tool2 per-op cold replay, `measure/ws_baseline`) within
  `ANCHOR_TOL` 10%; cases beyond 10% are listed (`WARN`, `FAR` > 25%). `ANCHOR_POLICY=all`: any FAIL stops all three.
- Correctness gate per op = min(ceiling, incumbent worst SNR - 3 dB), sealed into `scripts/gate.json` and passed to
  Forge as `--snr-threshold` (N15). Ceilings: GEMM 45, sparse MLA 25, mHC 30 [I] (fp8 grid SNR ~31.5 dB, measured on CPU).
  mHC scores every output (residual_out, y, pre, post, comb, norm, fp8 dequant).
- Timing: one CUDA graph of N calls on N rotated cold copies (N = 2 x 288 MiB / cold bytes, 4..512), >= 10 replays
  x 5 groups; graph guard (poisoned outputs must be rewritten; bit-equal or SNR >= max(gate, 60 dB) vs eager).
- MoE: anchor on the secondary (seeded-uniform, = tool2) cases vs the ws_baseline `mlp.experts` per-call sum; Forge and the
  re-measure use the captured-routing cases. Reference: MXFP8(x) -> aiter torch_moe_stage1/2 on the logical weights
  (weights built with aiter's per_1x32 quant + shuffle_weight_a16w4 / shuffle_scale_a16w4; a wrong layout shows ~0 dB).
  Target: >= 2x where the bandwidth floor allows; bin M >= 1.15x (incumbent ~80-85% of peak there, leader 12-03).
- Indexer: reference = the engine's own outputs on the captured inputs (not independent); gate = worst-row top-k set
  recall >= 0.99 (20 dB); no in-model per-call table at these L -> `PASS-UNANCHORED` (timing realism unchecked).
- Re-measure verdict per bin (weights = calls/step): >= 2.0x TARGET; [1.5, 2.0) E2E-CANDIDATE; < 1.5x PACK-ONLY
  (11-27 rule). Forge's own score is a search score only (N5); only the GPU-3 re-measure is a claim.

## 5. Stop / resume / finish
- Stop one campaign after its round: `touch $FR/runs/<op>/engine/.stop` (Forge-owned, git-excluded). Hard stop: on the node
  `docker stop ${OWNER_TAG}-dsv41kf-c-<short>` (own containers only). Before release: `docker stop` all `${OWNER_TAG}-dsv41kf-*`.
- Resume on the same node: `MODE=resume bash launch_all.sh <job> --only launch` (KB `--skill-dir` is re-passed; no
  fresh-only flags). A new node needs `$FR` copied first (node-local disk); Forge `--resume` needs the baseline measured (N7).
- Finish per skill `references/campaign.md`: forge-ablate / forge-finalize in the same image, `collect_forge_output.py`,
  then the GPU-3 re-measure of the FINAL reviewed bytes; hand-off < 1.5x is not sent to e2e.

## 6. Failure modes (lessons N1-N22 of dsv41_kf_20261120 + this kit)
| symptom | cause / action |
|---|---|
| `ANCHOR_FAIL`, ratio >> 1 | workset not the in-model kernel (N12/N14/N16): check `logs/anchor_perf*.log` kernel names (`--profile-run`), dispatch variant per M; do not launch Forge |
| `SRC_FAIL` | engine sources differ from the image's aiter/sglang (wrong image tag/digest); rebuild `stage/` from the image |
| all campaigns look slow together | N10; this kit passes Forge the PHYSICAL card (`--gpu $HIP_VISIBLE_DEVICES`): Hyperloom `--gpu N` sets HIP_VISIBLE_DEVICES=N for every child; the 11-26 launchers passed `--gpu 0` (code read, not HW-verified) |
| REVERT_VALIDATION at good SNR | Forge default 30 dB threshold (N15): check `campaign_config.json` snr_threshold == sealed gate |
| every candidate REVERT_INTEGRITY | `/forge_experiments/` not excluded (N3): `prep_engine.sh` runs the skill's prepare_forge_workspace.py |
| `PROTECTED-CHANGED` in REMEASURE.log | Forge prepass rewrote the driver (N17): the re-measure already uses the sealed copy; note it in the hand-off |
| KEEP that loses on other buckets | N18: Forge searches all 21 buckets here; the re-measure reports min case and as-dispatched per bin |
| entry-point dispatch moved into harness | N13: dispatch belongs to the editable entry here; the driver is protected |
| burn ops/s collapse ~400x, candidates 300x slow | N9 node fault: stop all containers, exclude the node |
| node cut while idle | cluster-1 idle rule (N7): burn on 6,7 + 4 working GPUs; never leave GPUs idle between steps |
| session stuck on a prompt | N20: no `rm` of fetched files; stream with tar |
| `import inspect` errors | N21: no stray `*.py` named like stdlib modules in kit dirs |
| need to change the brief | N22: fresh campaign only (program md is snapshotted) |
| exit 139 at first GPU alloc | runtime dirs on NFS: `FR` must stay on node-local scratch disk |
| `docker ps` fails | scheduler exec runs as uid `${OWNER_TAG}`; socket must be 0666 on that node (machine-pool cluster-1.md) |
| MoE/indexer stuck in `WAIT_DATA` | sec. 2b not run or `DONE` not written; `DATA_TIMEOUT` after 8 h |
| MoE correctness ~0 dB at the anchor | weight layout differs from the production kernel's expectation: stop; check aiter op_tests a8w4 build vs fused_moe args |
| indexer `captured value is not replayable` | an argument type the hook could not serialise (`__repr__`); extend `host()` in capture/sitecustomize.py |
| gateway check fails | `${FORGE_ENV_FILE}` missing/wrong on cluster-1; setup stops before any campaign |

## 7. Not verified (CPU-only build; first GPU run must confirm)
- Baseline/editable entries import and run in the image (aiter `gemm_a8w8_blockscale` group32 route, sglang
  `aiter_sparse_decode_fwd` / `pa_decode_sparse`, `mhc_boundary_hip`); graph capture of each; Triton compile time.
- `pip install -e hyperloom[forge]` into a `--system-site-packages` venv over the image python; Claude CLI as the scheduler uid.
- MoE: the a8w4 weight layout path (aiter op_tests construction) vs the model loader's; torch_moe_stage1/2 accepting the
  local-id (-1 = other rank) routing; build time of 96 experts (~4.5 GB bf16 temp per process).
- Indexer: replay of captured workspaces (NamedTuples revived by class name), cold-copy rule (>= 1 MiB tensors), timing
  realism; the JIT HIP top-k sources are not in the editable checkout.
- Capture hook on a real engine (only exercised on a CPU fake package: tests/test_capture_cpu.py).
- Workset assumptions [I]: sparse MLA per-row top-512 overlap 3/4 within a request and 8192-slot regions; mHC first-layer
  stats-only boundary and sparse-MLA SWA-only layers 0-1 not modelled; mHC `y` kept as an output (whether the model
  reads y after the norm is not checked); GEMM activations warm (shared), weights cold.
- KB consulted for the kit plan: `gemm/measurement.md` (E11: a co-tenant on the GPU distorts readings -> one GPU per role;
  E38: placement effects up to 8% in Triton -> 10% anchor tolerance, base/cand/base interleave), `cases/INDEX.md`
  (`a8w8_n4096_k_sweep.md`, fp8 block-scaled skinny GEMM, nearest delivered case). Inner agents get the KB via
  `--skill-dir` (KB root + `triton/`); their consultation evidence must be checked in round notes.
