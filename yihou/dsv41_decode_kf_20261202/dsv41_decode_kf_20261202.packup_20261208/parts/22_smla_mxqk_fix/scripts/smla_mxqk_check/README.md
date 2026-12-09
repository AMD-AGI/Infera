# smla MX_QK check kit (forge2 2026-12-09) — dsv4_sparse_decode@1.0 rows 180/192/240

Why: AKLR validate rid 6 fails rows 180/192/240 (output SQNR ~5 dB, min 25). Those are exactly the rows on the round-3
scaled-e4m3 Q.K path (MX_QK). A CPU emulation of that path's intended arithmetic gives 36 dB
(research/q20261208/smla_aklr_gap.md). This kit runs M1-M3 of that doc and times F1 (MX off) against MX on.
Not GPU-run yet.

## What runs (one container `yihou-dsv41-mxqk`, 4 GPUs, 4 parallel lanes)
| lane | what | answers |
|---|---|---|
| validate_mx_on | `aklr validate --validators audit,bench` on PR #512 061ebd0e3, its 2 dsv4 schemas (9312457f, 7052455b) | M1, AKLR's own protocol: reproduces the 180/192/240 failure on this node/image |
| validate_mx_off | the same on the F1 tree (`_MX_QK_ROWS = frozenset()`, schemas 8d623d38, c950eccb) | M1: F1 passes at 180-240? F1 speedup vs baseline there (qualification) |
| mxqk_inv_rope / mxqk_plain | `mxqk_check.py`: per row 180/192/240 x 3 trials, the 061ebd0e3 kernel with MX on vs off (one kernel module, `_MX_QK_ROWS` toggled), cases base / q_no384 / q_c0 / q_c1 / q_c2 / kexp127, each vs the contract Reference; timing of base with AKLR's clock | M1 direct; M3 (Q-chunk ablation; q_no384: with no fp8 Q.K, MX on should equal MX off); M2 (kexp127: all K scales 1); F1 cost (off/on time) |

Reading the M2/M3 results:
- If MX on passes in q_no384 but fails in base, the error is in the scaled MFMA contraction.
- The q_c0 / q_c1 / q_c2 results point to the chunk that breaks (c0/c1 = `q8a` slices with `ksc` columns 0-3 / 4-7;
  c2 = `q8b` with columns 8-11).
- If MX on passes in kexp127 but fails in base, the K-scale operand is wrong (scale 1 hides a wrong scale).
- If MX on fails in all cases including q_no384, something outside the contraction is wrong: staging, prefetch 1, or
  the Q tail.

## Files
- `mxqk_check.py`: the per-op tool (GPU), plus `--dry-run` (CPU: small any_size pools, every case transform, reference + bound,
  MX toggle on `_launch_config`, `run()` argument check).
- `run_in_ctr.sh`: lanes and markers (`/out/DONE` with per-lane rc, or `/out/STOP`); `summarize.py` writes `/out/SUMMARY.md`.
- `launch_oai.sh`: node host, detached. `wait_done.sh`: exit-on-marker waiter. `stage_perf_apps.sh`: dev host staging.
- `dryrun.sh`: CPU dry run of the whole kit; last result `DRYRUN rc=0` (12-09, both trees).
- `SOURCES.sha256`: hashes of the 4 files the container runs.

## Staged
`KITN=/perf_apps/yihou/dsv41_decode_kf/mxqk_kit_20261209-094852` contains:
- `kit/`
- `aklr_pr_061ebd0e3.tgz` (git archive of the PR head)
- `aklr_f1.tgz` (F1 worktree files)
- `aklr_f1.diff`
- `archives.sha256` (verified after staging)

## Launch (openai node; only on the user's go)
```bash
# on the node host (direct ssh; held node, GPUs 0-3 free; 6,7 stay for the keep-busy burn)
mkdir -p /data/yihou/dsv41_mxqk && cp /perf_apps/yihou/dsv41_decode_kf/mxqk_kit_20261209-094852/kit/launch_oai.sh /data/yihou/dsv41_mxqk/launch_oai_$(date -u +%H%M%S).sh
TAG=m1 KITN=/perf_apps/yihou/dsv41_decode_kf/mxqk_kit_20261209-094852 GPUS=0,1,2,3 bash /data/yihou/dsv41_mxqk/launch_oai_<x>.sh
nohup bash /data/yihou/dsv41_mxqk/m1/kit/wait_done.sh /data/yihou/dsv41_mxqk/m1 > /data/yihou/dsv41_mxqk/m1.wait.log 2>&1 &   # exit-on-marker
# when the waiter exits:
mkdir -p $KITN/results_m1 && cp -r /data/yihou/dsv41_mxqk/m1/out/. $KITN/results_m1/
```
Expected time (estimate; no GPU run yet):
- Validate lanes: a few minutes each (rid 6 took under a minute per schema on 8 GPUs) plus first-call compiles.
- mxqk lanes: per (row, trial), one 26 GB pool draw, 6 cases x (reference + pool encode + 2 kernel runs), and 2 clocks.
  Estimated 2-4 min each, so 9 x (2-4) = 18-36 min per lane.
- Wall time about 20-40 min with DEADLINE_MIN=60 as the cap. About 80-160 GPU-minutes on 4 GPUs.
- Image `lmsysorg/sglang@sha256:cff45eca...` (0.5.23), pulled by digest. Validate uses the image's aiter. rid 6 ran a
  stack aiter, so baseline ratios may differ from rid 6; the pass/fail of accuracy does not depend on that.

## M4 plan (plan only): overlay smla correctness on real KV, without simulated accept
Goal: does the overlay (idx2, MX on at 180/192/240) compute wrong attention on real KV, and does idx3 (MX off) fix it?
Constraint: D replays CUDA graphs, so Python wrappers only see capture-time dummy data. Real-data checks need eager calls
or an in-graph comparison.

Option A, recommended: live shadow differential, eager D.
1. Add `KFOV_SMLA_SHADOW=1` to a NEW overlay copy (from idx2): `_ov_smla` generic route at n in {180,192,240}.
   - After the shipped call, also run the same entry with `gfx950_mx_qk=False` into a scratch output.
   - Run a torch reference on the gathered slots only: 640 per token, so ~180 x 64 x 640 x 512 MACs, small.
   - Log SQNR(on, ref), SQNR(off, ref) and SQNR(on, off) per call, for the first N calls per row (JSON lines under
     KFOV_REPORT).
2. Run D with `--disable-cuda-graph` only on that arm. Drop `SGLANG_SIMULATE_ACC_LEN` / `_METHOD` / `_TOKEN_MODE`, so draft
   tokens are real and verify rows are real KV.
3. Load: c320 router traffic for about 5 min. Rows 180/192/240 need running 30/32/40 per rank, which c320 over 4 ranks
   reaches; check the shadow log counts.
4. Read-out: per-call SQNR distributions at the three rows. Expect on < 25 dB and off >= 25 dB if the validate failure
   carries over to real data. Throughput numbers from this arm are not comparable (eager).
5. Cost: one 2P1D (or 1P1D) bring-up of about 15 min + 5 min load; no extra node if run on the held openai/crusoe node
   between arms.

Option B: dump real inputs, then replay offline.
- Same hook, but save q, the two index lists, sink, sm_scale, positions/freqs, and the gathered slot rows of both pools
  (re-indexed to a compact pool) for the first K calls at each row.
- Replay with `mxqk_check.py`-style code on one GPU (MX on / off / reference). It needs no second e2e run per kernel
  change, but adds a dump format and about 0.5 GB per call.

Option C, cheapest but weakest: real accept, end to end.
- idx2 vs idx3 arms with real accept (no SIMULATE_ACC_*) at c320; compare accept length and, at temperature 0, output
  text on a fixed prompt set.
- A lower accept or different text on idx2 would point to wrong attention. Equal numbers do not prove correctness,
  because rows 180-240 are only part of the steps.

Deletes nothing; all three options write only to new yihou dirs and use `yihou-dsv41-*` containers.
