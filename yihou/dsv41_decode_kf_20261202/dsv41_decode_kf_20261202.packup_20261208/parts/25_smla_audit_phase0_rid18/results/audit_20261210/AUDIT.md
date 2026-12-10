# smla MX_QK provenance audit of every overlay / forced-smla result (2026-12-10, read-only)

Scope: which reported e2e / tool3 results ran the broken round-3 MX_QK smla path (rows 180/192/240, > 2 GiB compressed
pool, fmt.EXACT off -> unwritten LDS, ~5 dB). Read-only: local packups, mission.md, crusoe NFS via spur005.
Files here: `dlines/<run>.txt` (D "Decode batch" fields + client window line, streamed from NFS run dirs),
`scripts/per_running.py`, `per_running_v3{117,027,158,182}.txt` (per-#running D step medians; reproduces every reported
bin-21-40 KPI median exactly).

## Kernel identities (first-hand, hashes)
| smla tree | sparse_mla.py sha256 (git blob) | MX_QK code | `_MX_QK_ROWS` | used by |
|---|---|---|---|---|
| round-2 7c59eef | c605d03884a1e15b | none (0 matches) | n/a | overlay4 (tool3 r2), overlay5/5q (tool3 r5, e2e k5x182/k5q182) — `forge/ab_overlay5/root_r2/...`, `research/round3_refs/.../7c59eef.../sparse_mla.py` |
| round-3 5385992 | b895aa4425d066d4 (blob 39fab09) | yes | {180,192,240} | overlay6_0523, _notopk, _idx, _idxoff, _idx2 (NFS sha256sum 2026-12-10); nightly tool3 r3o overlay `/perf_apps/yihou/dsv41_decode_kf/round3_oai/ab_overlay6_r3` (same sha256); part 16 `overlay_ref/rebuild_report.json` blob 39fab09 = 0.5.23 port `rebuild_report.json` blob 39fab09 |
| idx3 (F1) | b895aa44 | yes, unused | frozenset() (sparse_mla_decode.py:101) | no e2e run used it (NFS grep of runs/*/aklr_arm.txt) |
| idx4 (c02_exact64) | 2f465c5fb47b0b03 | yes, fixed | {180,192,240} | alk16 only |
| AKLR PR #512 061ebd0e3 | c00_orig 9a8f0082 (= 5385992 kernel apart from imports, part 21 result 2) | yes | {180,192,240} | AKLR on/forces/force arms; served at rows 180/192/240 only when forced |

So: the nightly-image e2e overlay (k5q182) smla is NOT the same kernel as the 0.5.23 overlays; the nightly tool3 r3o smla IS.

## Pool > 2 GiB
- Buffer-load switch: `pa_decode_sparse.py:937-943` (port0523 tree): `extra_use_buffer_load = max_addressable_bytes(extra_cache) < 2**31-1`.
- AKLR measured smla schemas (from the 0.5.23 D export) carry `n_extra_pages=349693`, extra_page_size 128, 584 B/slot -> 26.1 GB
  (validate3 schemas 9312457f/7052455b workloads). Micro bench full pool: `buffer_ok [true, false]` (extra pool not buffer-loadable).
- Every e2e D log shows the same compressed pool order: `DSV4 pool sizes ... c4=22.28-22.43M` (k5q182 22,345,408; alk11-alk16 22,383,936;
  aln13/gn15/gs15 22,430,336; tool3 r3n 22,282,112). Per-run tensor size is not logged -> "yes (inferred)" for every run.

## Per-run table (bin = D step median over running 21-40, ms; single runs)
| run | date / node / image | smla source | MX rows active | broken MX ran | TPOT p50 / bin 21-40 |
|---|---|---|---|---|---|
| v226nq (baseline) | 11-30 / other node / nightly | image | no | no | ITL 9.8 / 34.55 |
| n633ab off / n633ak on | 12-02 / openai n06-33 / nightly | image (AKLR existing assets: compression_metadata, hc_boundary only) | no | no | 9.98 / 9.95 (step all 33.22/33.04) |
| tool3 r2 overlay4 | 12-03 / v3-233 / nightly | round-2 7c59eef, rows <= 120 only | no | no | B32 -4.56% step |
| tool3 r5 overlay5 | 12-04 / v3-182 / nightly | round-2 7c59eef | no MX code | no | B32 -5.69% |
| k5x182 X1 | 12-04 / v3-182 / nightly | overlay5 NOT active (namespace bug) | no | no | 10.02 / 35.18 |
| k5a182 A native | 12-04 / v3-182 / nightly | image | no | no | 9.93 / 34.93 |
| k5q182 X2 | 12-04 / v3-182 / nightly | round-2 7c59eef (hits smla_gen 684 = rows 180/192/240 via generic route of the round-2 kernel) | rows routed, no MX code | **no** | 8.68 / 31.06 (-12.6% TPOT, -11.1% bin) |
| tool3 r3o A/B + LOO r3n | 12-05 / openai n04-29 / nightly | round-3 5385992 (blob 39fab09) | B32/B40 yes (hits smla_gen_n192/n240 = 228), B8 no | **yes at B32/B40** | B32 31.30 vs A 33.66 (-7.0%), B40 -7.2%; LOO X 31.320 |
| alf2/aln2, alf3/aln3/alm3 | 12-04 / v3-136, v3-221 / 0.5.23 | AKLR, smla 0 points served | no | no | on 9.20 / 31.92 |
| aln5 | 12-05 / v3-158 / 0.5.23 | AKLR old heads, smla guard 0 dispatch | no | no | 9.19 / 31.87 |
| alf6 / aln6 / alm6 | 12-05 / v3-158 / 0.5.23 | AKLR #512 head 061ebd0e3; rows 180/192/240 fail validate -> not served (part 21 result 3) | no | no | 9.00 / 8.71 / 9.10; aln6 bin 30.30 |
| nax10 native | 12-05 / v3-158 / 0.5.23 | image | no | no | 9.94 / 34.06 |
| alk11 (3-op) | 12-05 / v3-158 / 0.5.23 | overlay6_0523_notopk = 5385992 | yes (smla kf 19152 = 21 rows x 912) | **yes** | 8.03 / 28.00 (-19.2% TPOT vs nax10) |
| alk12 (5-op) | 12-05 / v3-158 / 0.5.23 | overlay6_0523_idx = 5385992 | yes | **yes** | 8.05 / 28.17 (-19.0%) |
| alk6, alk7, alk9 | 12-05 / v3-158 | died at D startup | - | n/a | - |
| aln13 on | 12-08 / v3-027 / 0.5.23 | AKLR merge 648f7597 (#512 061ebd0e3), measured_rid6 | no | no | 8.67 / 30.11 |
| afs13 forces | 12-08 / v3-027 / 0.5.23 | AKLR + measured_merged (rows 180/192/240 forced) | yes | **yes** | 8.16 / 28.45 |
| afo13 force | 12-08 / v3-027 / 0.5.23 | as afs13 + GEMM b2 (head 7cf8a017) | yes | **yes** | 8.24 / 28.69 |
| alk13 | 12-08 / v3-027 | died at D startup (topk2tab race) | - | n/a | - |
| alk14 | 12-08 / v3-027 / 0.5.23 | overlay6_0523_idx = 5385992 (hits smla_gen_n180/192/240 912 each) | yes | **yes** | 7.97 / 27.88 |
| validate3 | 12-09 / v3-117 / 0.5.23 | PR 061ebd0e3 / F1 / mxfix b5edcc4d9 | per-op | PR yes (8/11) | n/a |
| alk16 | 12-09 13:52Z / v3-117 / 0.5.23 | overlay6_0523_idx4 (c02_exact64), kit kit_force_v2 | yes (smla_gen_n180/192/240 912 each) | **no** (config level; see "Fix active?") | 8.67 / 30.14 |
| gn15 on | 12-09 14:44Z / v3-117 / 0.5.23 | AKLR measured_rid6 | no | no | 8.82 / 30.63 |
| gs15 forces | 12-09 15:42Z / v3-117 / 0.5.23 | AKLR measured_merged | yes | **yes** | 8.28 / 28.84 |
| gk15 | 12-09 16:42Z / v3-117 / 0.5.23 | overlay6_0523_idx2 = 5385992, kit kit_force_v3b, calib window on | yes | **yes** (see cache caveat) | 8.11 / 28.38 |
| Forge r3 re-measures (smla 1.522/1.652) | 12-04 / v3-194 | 5385992 | yes | no: small pools, MX correct (36.7 dB, part 22) — not representative of > 2 GiB | per-op |

Sources: mission.md lines 167-183, 220-279; packup_20261204 part 6 README; packup_20261205 part 12 README; packup_20261206 part 16
README + `results/ab_table_recomputed_20261206.md`; packup_20261208 parts 20-24; NFS `runs/s16-<tag>-.../aklr_arm.txt`, `d0/server.log`.

## Fix active in alk16? (question 1)
Evidence for "configured and routed":
- `runs/s16-alk16-.../aklr_arm.txt`: overlay=/shared_nfs/yihou/aklr_node_20261204/overlay6_0523_idx4, copied with `cp -a` into a fresh
  node-local dir (`kit_force_v3b/pd/chain_env.sh:32`); idx4 differs from idx2 only in sparse_mla.py (manifest diff, 1 line of 415).
- kfov: smla_gen_n180/192/240 = 912 each; `_ov_smla.py` commit_kwargs adds `gfx950_mx_qk=True` for those rows.
- Triton cache `LT=/mnt/m2m_nobackup/yihou/dsv41_sgl/triton_cache` (`pd/go_cru_aklr.sh:27`), node-local; alk16 was the first overlay run on
  v3-117 (first v3-117 entry in mission.md is 12-09); the NFS warm cache (`triton_cache_warm`, 568 dirs, 2026-11-29) predates round 3.
  So alk16 cannot have reused a broken idx2 binary.
Not proven (OPEN): no kernel-level proof in serving (no SQNR probe, no trace of alk16; mounted copy not hashed at run time).
Caveat for gk15: it ran after alk16 with the same node-local Triton cache; whether Triton 3.8 keys the gluon kernel on the
`Fmt.__init__` constexpr_function source (where EXACT is computed) was not checked -> OPEN.

Arithmetic (first-hand inputs) against "the fix made smla slower":
- Per call, full pool: fix 53.3 / broken 54.6 us (row 180 inv_rope; part 22 timing_summary.md). validate3: image->fix speedup 1.52-1.55x at rows 180-240.
- rid 15 window: smla component on 2378.5 us/iteration (gap.r15.md). Even if every smla call of an iteration were an MX row, the
  direct saving is <= 2378.5 x (1 - 1/1.52) ~ 0.8 ms. Observed: forces-vs-on 1.78 ms, idx2-vs-idx4 1.76 ms (bin 21-40).
- So neither the fix (no slower per call) nor the forced MX rows (<= ~0.8 ms ceiling) account by smla kernel time alone for the
  ~1.8 ms differences. Where the rest comes from is OPEN.

Observations (no mechanism claimed):
- On every node, the arms that ran broken MX are 1.7-2.3 ms faster in bin 21-40 than the same-node arm without it
  (v3-027: afs13 -1.66, alk14 -2.23 vs aln13; v3-117: gs15 -1.78, gk15 -2.25 vs gn15), while alk16 (fixed) is -0.49 vs gn15.
- The faster steps appear at every #running value 21-40, not only at running {30,32,36,40} (per_running_v3117.txt: e.g. running 28
  gn15 29.84 / gs15 28.58 / gk15 28.23 / alk16 29.69). DP ranks synchronise per step, so this does not isolate rows by itself.
- rid 15 window: moe component on 9676 / forces 9354 / overlay(idx2) 8281 us/iteration; smla on 2378.5 / forces 2303.5 / overlay 1680.9.
- Run order: on every node the broken-MX arms ran after the comparison arm (v3-158 alk11/12 last; v3-027 alk14 last; v3-117 gk15 last).
- OSL mean and accept (simulated 3.51) match across arms (973-979, 3.505-3.515).

## Remaining gap AKLR-on vs overlay (question 2)
- Against the accuracy-correct overlay: gn15 30.63 vs alk16 30.14 = 0.49 ms (same node, different kit and time, single runs).
- The 2.25 ms (v3-117) / 2.23 ms (v3-027) "gap" and the "smla closes 74-79%" were measured with broken MX in both the overlay and the
  forced arms; per the arithmetic above most of those ~1.8 ms are not smla kernel time.
- Measurements that would answer it: (1) same node, same kit, interleaved repeats: overlay idx2 / idx3 (F1) / idx4, and AKLR on / forces
  with mxfix, >= 2 reps each; (2) in-serving kernel proof for idx4 (one-shot SQNR probe of the row-180 output vs MX-off, or a calib trace
  showing the kernel and its time); (3) per-arm MoE expert token histograms (routing) and multi-window calib per-op attribution;
  (4) Triton cache dir listing of `_sparse_mla` hashes after idx2/idx4 runs (cache-key question).

## Process note
- Outside the audit dir this audit wrote two scratch files: /tmp/claude_dargs_go_alk16.log.txt and /tmp/claude_dargs_go_gk15.log.txt
  (D argument lists; diff empty). Not deleted (outside a yihou dir).
