# overlay5 node run plan: tool3 in-process A/B of all five Forge round-2 commits + aiter-main topk

Goal (user 12-04): put every op with progress into the in-process tool3 A/B and measure how much faster each decode
step gets. If the step-time gain is >= 10 %, the next step is the c=320 AgentX e2e check. Otherwise stop and report,
and the user decides. Upstream aiter is used only for the one kernel that showed a local gain, the MoE router top-k
(`topk`). Nothing else from aiter main is used.

Arms: `A` (KFOV_OPS unset, the image) vs `moe,indexer,smla,mhc,gemm,topk` (call it X). Shape: tool3 B = 8 / 32 / 40
per rank (C = 4B), L = 131072, synthetic prefix tail 2048, OSL 256, accept 3.51. This is the same point as the
round-2 overlay4 A/B `abr2`, which measured -4.94 % / -4.56 % / -4.71 % step time for mhc+smla+gemm at 9c51a1a's
predecessors (`final_r2_20261203/forge_status_consolidated/ab_table_abr2.md`).

Nothing in `forge/kit` is edited. `kit/round2/ab_seq_v2.sh` is reused as is with `OVL=ab_overlay5`. It does not set
KFOV_ROOT, so the overlay finds its checkouts at the default `<overlay>/root_r2`.

## 0. What exists already (local, this host, no GPU)
| item | where | status |
|---|---|---|
| sitecustomize (op order, isolation checks, report) | `ab_overlay5/sitecustomize.py` | py_compile OK; `python3 test_sitecustomize5.py`: 0 failures |
| per-op shims | `ab_overlay5/_ov_{moe,indexer,smla,mhc,gemm,topk}.py` | per-shim CPU tests by their authors |
| 5 Forge HEAD checkouts | `ab_overlay5/root_r2/src/<run>/` (+ `COMMIT`, `rebuild_report.json`) | rebuilt by `tools/rebuild_src.py` (below): blob chain OK for all 5 |
| topk build script | `ab_overlay5/build_topk_main.sh` + `topk_main_manifest.sha256` + `ref/aiter_main_826369e9a` | not built (no ROCm here) |
| hit checker / GPU smoke | `ab_overlay5/check_hits.py`, `ab_overlay5/smoke_kfov5.py` | py_compile OK; GPU parts not run |

### (a) Rebuild of the five checkouts at their final commits (done locally; repeatable on the node)
```bash
python3 -I ab_overlay5/tools/rebuild_src.py forge/kit/stage \
    forge/final_r2_20261203/forge_status_consolidated/final_r2_20261203/patches <NEW out dir>
```
Base = `kit/stage/engine_<run>` (the engine sources the campaigns started from). On top of it, the round-2
format-patch series is applied with `git apply`. Every touched file is checked along the blob chain: the base blob
must equal the first pre-image, each patch's pre-image must equal the previous post-image, and the result must
equal the last post-image. Result on 12-04, written to `root_r2`:
mhc 9c51a1a (17 patches), smla 7c59eef (7), gemm 950c607 (15), moe 97b6aa9 (9), indexer 607d64c (4): all OK.
The rebuilt trees are identical to the shim authors' own reconstructions (`src/` for moe and gemm, `_recon_smla`,
`_recon_mhc`, `_ov_indexer_recon`).

The bundles (`.../bundles/*.bundle`) are thin. They need the exact base commit (for example `2625fce` for moe), and
that commit exists only in the old node's engine repos (`$FR/runs/<op>/engine`), not on a fresh node. If such a repo
is still around, `git -C <engine> archive <HEAD>` is an equivalent source: compare it with `diff -r` against
`root_r2/src/<run>`. `kit/node/prep_engine.sh` + `kit/build/make_ws.py` rebuild a base engine with a different commit
SHA (same tree; see the pack README). That path needs the Forge workspace tooling and is not needed for the A/B.

## 1. Stage to the node (after the pool says "granted"; streaming, nothing fetched gets rm'ed)
Use a NEW node-local dir. Never overwrite a dir a running process reads (12-03 rule).
```bash
R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf5      # node-local runtime root (never NFS for runtime dirs)
O=<local>/forge/ab_overlay5
# overlay + checkouts (~2 MB): no ref clones, no test scratch
tar -C $O -cf - sitecustomize.py _ov_moe.py _ov_indexer.py _ov_smla.py _ov_mhc.py _ov_gemm.py _ov_topk.py \
    check_hits.py smoke_kfov5.py smoke_topk_main.py build_topk_main.sh topk_main_manifest.sha256 BUILD_NOTE_topk.md \
    RUNPLAN.md root_r2/src root_r2/rebuild_report.json \
  | ssh <node> "mkdir -p $R/kit_t3/ab_overlay5 && tar -C $R/kit_t3/ab_overlay5 -xf -"
# aiter main 826369e9a: only the 138 manifest files (2.6 MB)
( cd $O/ref/aiter_main_826369e9a && awk '{print $2}' $O/topk_main_manifest.sha256 | tar -cf - -T - ) \
  | ssh <node> "mkdir -p $R/kit_t3/aiter_main_826369e9a_topk && tar -C $R/kit_t3/aiter_main_826369e9a_topk -xf -"
```
The tool3 kit itself goes to the same `KIT_DIR` as in round 2: `measure/scripts/sync_kit_nt.sh <node> $R/kit_t3`
(layout `KIT/{common,sglang_inproc/{tool3_spec_step,tool2_perop,presets}}`). It also needs
`kit/round2/ab_seq_v2.sh` -> `$R/kit_t3/ab_seq_v2.sh` and `forge/t3_abc_20261203/ab_table.py` -> `$R/kit_t3/ab_table.py`
(copies; the originals stay unedited). The model is node-local at
`/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash`, via the kit's stage_model rule (476 GB; the
copy time on a new node is unknown). The image is `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201`.
`kit/node/setup_node.sh` / `ctr_setup.sh` install Forge + the Claude CLI for campaigns and are not needed here. Reuse
only their image check: `docker image inspect` id prefix `sha256:324984b577c0`.

## 2. Container (as in round 2, `r2_end.sh`)
```bash
export KIT_DIR=$R/kit_t3 WORK_DIR=$R/work_t3 CACHE_DIR=$R/cache_t3 \
  MODEL_DIR=/mnt/m2m_nobackup/yihou/dsv41_llying_repro/models/DeepSeek-V4.1-Flash \
  CONTAINER=yihou-dsv41-t3ab5 IMAGE=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 \
  PINNED_DIGEST=sha256:324984b577c05cd944c0c5db085aa0893d54b6f12d24b1a86c9086647930971d \
  GPUS=0,1,2,3 PIDHOST=0 OVL=ab_overlay5 \
  EXTRA_MOUNTS="/shared_nfs/yihou/dsv41_vllm_pd_20261119/overlays/e2_engram_gtt_main/engram.py:/sgl-workspace/sglang/python/sglang/srt/layers/engram.py:ro"
mkdir -p $WORK_DIR $CACHE_DIR
bash $KIT_DIR/sglang_inproc/tool3_spec_step/scripts/create_container.sh
```
Mounts (tool3 kit): host `$KIT_DIR` -> `/kit` (read-only), `$WORK_DIR` -> `/out`, `$CACHE_DIR` -> `/cache`.

## 3. (b) Build the topk main module (inside the container, no GPU for the build; ~5-15 min, unmeasured)
```bash
docker exec $CONTAINER env -u KFOV_OPS MAIN_SRC=/kit/aiter_main_826369e9a_topk OV=/kit/ab_overlay5 \
  DST=/cache/aiter_topk_main OUT=/out/topk_main_build SMOKE=1 SMOKE_GPU=0 bash /kit/ab_overlay5/build_topk_main.sh
```
Pass criteria in `$WORK_DIR/topk_main_build/build_topk_main.log`:
- a `SHIM_LOAD_OK` line (ABI key = image module_aiter_core, gfx950 code);
- `smoke_topk_main.json`: `all_main_vwave`, `all_ids_set`, `all_ids_exact`.

If the compile fails against the image CK, see BUILD_NOTE_topk.md (`CK_DIR_OVERRIDE`, `ENABLE_CK=0`).

If topk cannot be built, run the A/B without it: use the arm `moe,indexer,smla,mhc,gemm` and say so in the report.

The output lands at `/cache/aiter_topk_main/jit/module_moe_topk_kfmain.so`, the shim's default `KFOV_TOPK_SO`.

## 4. (c) Smoke
4.1 GPU unit smoke (1 GPU, ~2-5 min incl. Triton JIT):
```bash
docker exec $CONTAINER bash -lc "cd /out && PYTHONPATH=/kit/ab_overlay5 KFOV_OPS=moe,indexer,smla,mhc,gemm,topk \
  KFOV_REPORT=/out/smoke5/kfov HIP_VISIBLE_DEVICES=0 python3 /kit/ab_overlay5/smoke_kfov5.py" | tee $WORK_DIR/smoke5.log
```
It must pass:
- `order [mhc, indexer, smla, gemm, moe, topk]`, isolation `ok: true`;
- each entry's COMMIT names its HEAD;
- every site is patched;
- mhc SNR >= 28 at M 48/192/240, gemm SNR >= 40;
- the topk .so loads;
- `FAILS: none`.

Any exception here means the overlay must not be used. Stop and fix it; do not run the A/B.

4.2 tool3 hit smoke at B8, B32 and B40 (short OSL; the counters fire at eager warmup and capture). The first run also
JIT-compiles the FlyDSL MoE / indexer and the Triton kernels.
```bash
cd $WORK_DIR
STOP_HHMM=<lease end - 30 min, HHMM UTC> OSL=32 T3_EXTRA="" \
  bash $KIT_DIR/ab_seq_v2.sh sm5 8:1:moe,indexer,smla,mhc,gemm,topk 32:1:moe,indexer,smla,mhc,gemm,topk \
       40:1:moe,indexer,smla,mhc,gemm,topk 2>&1 | tee -a $WORK_DIR/sm5.log
for B in 8 32 40; do
  docker exec $CONTAINER python3 /kit/ab_overlay5/check_hits.py \
    /out/iterations/absm5_b${B}_1_moe-indexer-smla-mhc-gemm-topk/kfov --b $B \
    --json /out/iterations/absm5_b${B}_1_moe-indexer-smla-mhc-gemm-topk/check_hits.json
done
```
Expected route keys (check_hits.py docstring):

| op | B8 | B32 | B40 |
|---|---|---|---|
| gemm | `gemm` > 0 | `gemm` > 0 | `gemm` > 0 |
| smla | `smla_n48` | `smla_gen_n192` | `smla_gen_n240` |
| mhc | `mhc_boundary`, `mhc_norm` | + `mhc_norm_rowxcd` | + `mhc_norm_rowxcd` |
| moe | `moe_R192` | `moe_R768` | `moe_R960` |
| indexer | `idx_source` + `idx_plain`/`idx_page8` | same | same |
| topk | `topk` | `topk` | `topk` |

Also required: `smla_orig_is_commit` and isolation ok in every pid file.

Warnings to read, not to ignore:
- `idx_orig_rows*`: DP padding broke 6*bs;
- `topk_orig_*` other than `e128`;
- `moe_orig_rows`: the row count was not a measured bucket.

A missing key is a FAIL: that op would sit silently on its fallback in the A/B. Fix it before step 5, or drop that op
from the arm and report it.

Also read `runtime.log`. The optional eager numeric checks are KFOV_MOE_CHECK=1 (moe SNR vs the image) and
KFOV_TOPK_CHECK=1 (topk ids/weights vs the image). They cannot go through ab_seq_v2.sh, which builds PREFIX itself.
To run them, call run_decode.sh once by hand with
`PREFIX="PYTHONPATH=/kit/ab_overlay5 KFOV_OPS=moe,topk KFOV_MOE_CHECK=1 KFOV_TOPK_CHECK=1 KFOV_REPORT=/out/iterations/chk5/kfov "`
and the same point args as ab_seq_v2.sh. The results land in `moe_info` / `topk_info` of the kfov json. They are
debug only and never part of a timed arm.

STOP_HHMM caveat (ab_seq_v2.sh compares `date -u +%H%M` with it): if the lease window crosses 00:00 UTC, a stop time
after midnight makes every item skip at once. In that case use `STOP_HHMM=2359` and stop the runner by PID.

## 5. (d) A/B (4 GPUs, 8 runs, ~3.5 min each from the abr2 log = ~30 min)
Interleaved order: A first at B8 and B40, X first at B32, which is run ABBA. Two repeats of each arm at B32.
```bash
X=moe,indexer,smla,mhc,gemm,topk
STOP_HHMM=<lease end - 20 min> bash $KIT_DIR/ab_seq_v2.sh r5 \
  8:1:A 8:2:$X 32:1:$X 32:2:A 32:3:A 32:4:$X 40:1:$X 40:2:A 2>&1 | tee -a $WORK_DIR/ab_r5.log
python3 $KIT_DIR/ab_table.py $WORK_DIR/iterations r5 > $WORK_DIR/ab_table_r5.md
for B in 8 32 40; do for d in $WORK_DIR/iterations/abr5_b${B}_*_moe-*; do
  docker exec $CONTAINER python3 /kit/ab_overlay5/check_hits.py /out/iterations/$(basename $d)/kfov --b $B; done; done
```
The ab_seq_v2.sh guards still apply: arm A must import no aiter main; the log shows `aiter_imports`. Note that topk
loads a separate `.so` and does not import aiter main's python package, so `main=0` is expected for X too.

Report:
- per B, step ms (mean of the arm's p50) and delta vs A;
- the B32 spread across the 2+2 runs (the noise floor for the delta);
- realized accept (must equal A's, 3.569 in abr2);
- check_hits verdicts.

Decision input for the leader: the step-time delta at each B against the user's 10 % bar. Do not round a smaller
number up. Without ablations, the per-op contributions are not known.

## 6. Ablation (only if time allows; B32, one run each, ~3.5 min each)
Leave-one-out from X shows each op's marginal share at the full stack:
```bash
STOP_HHMM=... bash $KIT_DIR/ab_seq_v2.sh r5x 32:1:A \
  32:2:indexer,smla,mhc,gemm,topk 32:3:moe,smla,mhc,gemm,topk 32:4:moe,indexer,mhc,gemm,topk \
  32:5:moe,indexer,smla,gemm,topk 32:6:moe,indexer,smla,mhc,topk 32:7:moe,indexer,smla,mhc,gemm 32:8:A
```
That is 8 runs, about 28 min. Two cheaper single-op arms isolate the two new pieces against A: `32:9:topk` and
`32:10:moe`, about 7 min.

## 7. Wall-time estimate (after "granted"; unmeasured items marked)
| step | estimate |
|---|---|
| stage overlay + kit (streaming, few MB) | 5 min |
| model to node-local disk | unknown on a new node (476 GB); 0 if already staged |
| container create | 2 min |
| topk build (+ GPU smoke) | 5-15 min (not measured), in parallel with 4.1 on another GPU |
| 4.1 GPU unit smoke | 2-5 min |
| 4.2 tool3 hit smoke x3 (OSL 32, first-run JIT) | 15-25 min |
| 5 A/B, 8 runs | ~30 min (abr2: 3.1-3.8 min per run) |
| 6 ablation (optional) | ~28-35 min |
| total without model copy | ~1.0-1.3 h core, ~1.6-1.9 h with ablation |

After the run: copy results to NFS (iterations/*/{result_yihou.json, launch_status.json, steps_yihou.jsonl, kfov/,
check_hits.json}, ab tables, logs). Then stop and remove only our own `yihou-dsv41-t3ab5` container. Delete the
node-local dir only by its literal path, `/mnt/m2m_nobackup/yihou/dsv41_decode_kf5`, as r2_clean.sh does.

## 8. Open risks carried from the shim reports (none verified on GPU)
- Isolation and load order were checked against the image sources statically (`tools/import_closure.py`, module-level
  imports, conditional ones included) and in a CPU fake-package test. The real image may have dynamic imports that
  the analysis misses. Such an import fails the run loudly at activation, through the entry's own check or the
  isolation check. It cannot silently mix checkouts.
- Fallbacks inside smla and indexer are not the image's kernels: their checkouts replace modules by name for the
  whole process. moe is the only op whose fallback is the true image function, because of its dual-module design.
- moe: the `output=` path was never in the Forge workset. The two copies of four aiter modules in one process were
  only tested with fakes. The sys.modules swap during a covered call is not thread-safe. Whether the FlyDSL disk
  cache keys on IR is unknown.
- indexer: the A side gets about 2 % of step kernel time. The verdict is pack-only (1.22x / 1.32x per op). The 6-row
  assumption is only checked via `rows == 6*bs`.
- topk: the build is untested. Main's vwave kernel vs image `_opt`: ids and weights not yet compared on real logits
  (smoke_topk_main / KFOV_TOPK_CHECK). The 317 -> 203 us/step figure came from swapping all of aiter.
- gemm: the Gluon paths have not run in this image. The checkout's gemm_afp8wfp8 serves every caller in the process.
- mhc: the 9c51a1a K2 (RA + ROW_XCD) has not been compiled yet. The shim passes the model's eps (the entry
  hardcodes 1e-20).
- All per-op Forge gains are per-op workset numbers (most 1.1-1.5x). The overlay4 stack of three ops gave about
  4.6-4.9 % step time. Whether six ops reach 10 % is exactly what step 5 measures.

## Lead amendments 2026-12-04 ~02:50Z (after REVIEW_1/REVIEW_2)
- D2 fixed in sitecustomize.py: isolation scan reads `vars(mod)["__file__"]` (no lazy __getattr__), realpath on both sides.
- D1/F1 fixed: overlay runs set FLYDSL_RUNTIME_CACHE_DIR=/cache/flydsl_kfov5 (override KFOV_FLYDSL_CACHE_DIR); arm A keeps
  the default FlyDSL cache. Verified the variable exists in the image flydsl (compiler/jit_function.py:1397-1404).
- topk: already built on v3-182 by forge2 at /cache/aiter_topk_main/jit/module_moe_topk_kfmain.so (SHIM_LOAD_OK, smoke
  pass). build_topk_main.sh has two known bugs (AITER_JIT_DIR makes `import aiter` look in $DST/jit; nm|grep -q under
  pipefail SIGPIPE). Do not rebuild; reuse the built .so.
- D3: ab_seq_v2.sh does not count failed X runs. Check every `rc=` line and run check_hits.py on every X run dir.
- F2/F6 (gemm/mhc route draft rows M=5B and other untuned M to commit code) are kept as in overlay4; the round-2 4.6-4.9%
  already included this. Report it as a caveat.
