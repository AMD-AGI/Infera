# Part 14 - KernelForge round 3 FINAL (closes part 10 of packup_20261204b)

**Ran:** 2026-12-04 09:36Z -> 20:02Z (UTC). Campaigns mHC / smla / GEMM 09:37Z -> ~19:19-19:38Z; MoE / indexer only
16:06Z / 16:08Z -> 19:56-19:57Z (WAIT_DATA incident, below). Final sealed re-measure 19:59-20:01Z, pack 20:01:31Z,
node clean `R3_CLEAN_DONE` 20:02:08Z, pool release 20:03:51Z.
**Node:** crusoe `crsuse2-m2m-v3-194`, Spur job 383145 (pool request r-1204165418-94dd, oai). Driver: teammate forge2.
**Packed:** 2026-12-05 ~11:30Z. **Status:** DONE (Forge). The round-3 in-process tool3 A/B is staged, NOT run (section 5).

Part 10 of `../../../dsv41_decode_kf_20261202.packup_20261204b/parts/10_forge_r3/` was the IN-PROGRESS snapshot at 15:48Z.
It still holds the round-3 kit copy, the round-3 briefs, `ab_overlay6` as of 12-04, the kit r2->r3 diff and the anchors;
they are not repeated here. Rounds 1-2: `../../../dsv41_decode_kf_20261202.packup_20261204/parts/{3_forge_r1,4_forge_r2}/`.

## 1. Goal and bars
Per-op KernelForge campaigns on the five DSv4.1-Flash D-engine decode ops, round 3 starting from the round-2 HEADs
(`BEST_FROM=.../forge_status_consolidated/final_r2_20261203`), `MAX_HOURS=10`, model Claude-Opus-5.5[1m], KB =
AKLR `kernel-optimization-book` (hyperloom 7d51b4af, aklr 3e4ed985; `results/nfs_forge_status_r3/setup.txt`).
Bars: 2x per op (mission.md task line), hand-off to e2e A/B at >= 1.5x per op (user 11-27, memory "kf-handoff-bar-1p5x").

## 2. Result (sealed final re-measure, cumulative vs production = SGLang 1.0 nightly incumbent; full table `results/per_op_final_r3.md`)
| op | r3 HEAD | bin S | bin M | vs round 2 (S / M) | 2x | 1.5x |
|---|---|---|---|---|---|---|
| mHC boundary | 3391e7d | 2.0432 | 2.0309 | 1.145 / 1.157 | **reached both bins** | met |
| sparse MLA | 5385992 | 1.5223 | 1.652 | 1.051 / 1.077 | no | met both bins |
| DSA indexer | 7a52496 | 1.3409 | 1.4068 | 1.096 / 1.069 | no | no |
| dense MXFP8 GEMM | 02f7f9d | 1.1693 | 1.1821 | 1.021 / 1.014 | no | no |
| routed MoE | 43cfc93 | 1.1522 | 1.147 | 0.997 / 1.006 | no | no |
Source: `results/nfs_forge_status_r3/remeasure_final/FINAL.log`; round-2 numbers from the previous kit part 4 README.
All correctness True. These are op-level numbers on the nightly image; no round-3 tool3 decode-step number exists.
E2E use of exactly these HEADs (overlay on the 0.5.23 image, arms alk11/alk12) is in part 12, AKLR ports in part 13.

## 3. What is in this part
| path | what |
|---|---|
| `results/final_r3_20261204/` | the final pack minus `forge_results.tgz`: README (base commit + base tree per engine), `patches/<op>/*.patch` + `LOG.txt` (KEEP series), `bundles/<op>.bundle`, `big_files_not_copied.txt`. sha256 of bundles equal NFS |
| `results/nfs_forge_status_r3/` | NFS `forge_status_r3/` small files at the end: STATUS.md 20:01Z, `remeasure/` (51 JSON + REMEASURE.log), `remeasure_final/`, r3_end.log, pack.log, r3_node_prep.log, brief_say.log, setup.txt, per-op phase.txt / anchor.json / routing_stats.md |
| `results/per_op_final_r3.md` | per-op table (final + in-run re-measures, vs r2, KEEP counts, Forge search state) |
| `results/rebuild_report_ovl0523_root.json` | report of the independent rebuild of the 5 HEADs (forge2, `ab_overlay6/tools/rebuild_src.py`, blob chain OK) |
| `kernel_src_r3_heads/remeasure_final/<op>/<HEAD sha>/src/` | **kernel sources at each round-3 HEAD** = the checkout the sealed final re-measure ran (extracted from `forge_results.tgz`); plus that re-measure's commit.txt / base/cand logs+JSON / compare.json. MoE `data/routing.pt` excluded (data, see LARGE_FILES) |
| `scripts/kit_r3_changed/` | kit_r3 files changed after the 04b copy (launch_all.sh, node/ctr_role.sh, round3/r3_end.sh, round3/r3_t3ab_oai.sh) plus the other round3 scripts for convenience |
| `scripts/ab_overlay6_tools/` | `rebuild_src.py`, `import_closure.py` (rebuild of HEAD trees from base + patches) |
| `patches/kit_r3_04b_to_20261205.diff` | kit_r3 diff vs the copy in 04b part 10 (WAIT_DATA fix, r3_end, openai t3ab) |
| `REPRODUCE.md`, `notes.md`, `LARGE_FILES.md` | |

Cross-check done at packup: every kernel file under `kernel_src_r3_heads/.../src/` (21 files, 5 ops) is byte-identical to
the overlay root rebuilt by forge2 from base + patches (`forge/port0523/ovl_0523/ab_overlay6/root/src/<op>/`).
Part 12 holds an identical copy of `final_r3_20261204/` (`diff -rq` clean) under `kernels/r3_final_pack/`.

## 4. Not ported to the 0.5.23 image / AKLR, and why (sources: `/var/tmp/yihou/aklr_pr/REVIEW_r3.md`, PR bodies under `/var/tmp/yihou/aklr_pr/<op>/PR_BODY*.md`; details in part 13)
- **mHC `kw2` kernel** (`_k2_kernel_kw2`): round 3's kw2 writes pre / post / comb into the tail of its own ysq scratch; in
  the AKLR op these are the caller's tensors, so kw2 M values run `kw` instead (M 144 runs the canonical K2). `W_LATE`
  (M 36/42) was timed only on kw2. The PR states the 2.04/2.03x is Forge's kernel, not the ported one; the ported kernel
  is not measured (mhc PR_BODY.gh.md lines 11-16; REVIEW_r3.md "mhc").
- **GEMM split-K rows**: Forge's split-K configs (wo_b 6-30 and 72-120/240, gate_up 72-108) use a persistent,
  self-re-zeroing arrival-counter buffer kept across calls; AKLR's kernel ABI keeps nothing between calls, so those rows are
  not in PR #511 (gemm PR_BODY.gh.md lines 229-232). Separately, AKLR main #515 turns on MXFP8 aiter preshuffle by default,
  so the GEMM route returned OUT_OF_CONTRACT in the AKLR arms (mission.md 07:44:10Z; part 13).
- **Indexer round-3 top-k**: all round-3 indexer commits change only the selection (text patches over SGLang top-k v2 HIP
  sources built via `load_jit`, in `candidate_blocks_hip.py` / `indexer_decode.py`); the AKLR indexer op calls aiter's
  `top_k_per_row_decode`, so there is no counterpart; carrying it means vendoring HIP sources a `flydsl` schema does not
  declare (indexer PR_BODY.md lines 62-70). On the 0.5.23 overlay the indexer needed flydsl 0.4.2 in D's overlay plus a
  private 1.0 top-k stack (mission.md 04:47-05:15Z; part 12).
- MoE on the 0.5.23 overlay: not portable within the day (aiter 285579b6 lacks presorted_moe / moe_mxfp4_aux / herd;
  estimate >= 1 day; mission.md 04:47:35Z, 04:49:12Z).

## 5. In-process tool3 decode-step A/B of round 3: staged, NOT run
- Plan (`scripts/kit_r3_changed/round3/r3_t3ab_oai.sh`, forge2 12-05): openai smci355 node, nightly image digest
  sha256:324984b5..., A = native vs X = moe,indexer,smla,mhc,gemm,topk via `ab_overlay6` with a PREBUILT round-3 root,
  B8/B32/B40 x L128k, 8 runs `8:1:A 8:2:X 32:1:X 32:2:A 32:3:A 32:4:X 40:1:X 40:2:A`; gates: GPU unit smoke "FAILS: none"
  and check_hits at B8/B32/B40. Output `ab_table_<TAG>.md` under `/perf_apps/yihou/dsv41_decode_kf/round3_oai/t3ab_<TAG>/`.
- Node: pool request r-1205114453-5ed9 (openai batch). Job 37626 failed verification 3x on smci355-ccs-aus-n02-29
  (06:52:59Z, `docker_free=69G`), resubmitted as job 37659 (6.9 h), PENDING at packup (pool ledger
  `/home/yihou/machine-pool/ledger.json`). `/perf_apps` is the openai cluster storage and is not reachable from here:
  its staged contents (`round3_oai/`: kit_stage, final_r3_20261204, ab_overlay6_r3, kit_t3.tgz, ...) are referenced, not copied.
- Crusoe variant `round3/r3_t3ab.sh` (in 04b part 10) was never run either (`t3ab_*` absent in NFS forge_status_r3).

## 6. Incident: WAIT_DATA, 6.5 h lost for MoE + indexer (record; `coordination/team-polls.md` lines 80-90)
Launch 09:21Z with `KFCAP_RUN=0`; the manual step `round3/r3_node_prep.sh` (stage NFS kfcap_v3121 -> node + DONE) was not
run, nor `r3_brief_say.sh` / `r3_reap_rocprof.sh`. MoE + indexer sat in WAIT_DATA 09:36:03Z -> 16:05:47Z
(`results/nfs_forge_status_r3/r3_node_prep.log`: "kfcap staged (53G, 8 s)"); mHC / smla / GEMM ran ~6.5 h without the
round-3 briefs (briefs posted 16:05-16:13Z, consumed 16:07-16:39Z, `brief_say.log`). Found by the leader from the 04b
packup snapshot. No extension (oai wall 12 h). Kit fix in `patches/kit_r3_04b_to_20261205.diff`: launch_all stages the data
itself when KFCAP_RUN=0 and starts brief_say + reaper; ctr_role raises WAIT_DATA_ALERT after 15 min.
MoE got 16 rounds / 1 KEEP, indexer 8 / 7 in their ~3.8 h; whether more time would have helped is not known.

## Sources
crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/` (read 2026-12-05 ~11:15Z via spur_remote.sh, copy only);
local `forge/kit_r3`, `forge/ab_overlay6/tools`, `forge/port0523/ovl_0523/ab_overlay6/root/rebuild_report.json`;
`mission.md` lines 218-256; `coordination/team-polls.md`; `/var/tmp/yihou/aklr_pr/REVIEW_r3.md`; pool ledger.
