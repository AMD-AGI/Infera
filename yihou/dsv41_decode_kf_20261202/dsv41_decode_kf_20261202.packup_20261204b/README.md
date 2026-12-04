# DSv4.1-Flash decode KF, incremental packup 20261204b (work after 2026-12-04 ~08:00Z)

**Covers:** 2026-12-04 ~08:00Z to ~15:56Z (UTC). **Packed:** 2026-12-04 ~15:56Z.
**Status: IN PROGRESS.** Two GPU jobs were still running when this was packed (table below). Each running part has a
`STATUS.md` that lists what is pending, where the results will land and how to refresh the part (copy only).

**Everything before 2026-12-04 ~08:00Z is in the previous kit**:
`../dsv41_decode_kf_20261202.packup_20261204/` (committed slim in infera `626535bab`, branch `dev/yihou/dsv41`; full copy
on crusoe NFS `/shared_nfs/yihou/dsv41_decode_kf/packup_backup_20261204/`). It holds parts 1-6: measurement and tool ports,
GEMM retune, Forge rounds 1-2, overlay5 tool3 A/B, and the c320 e2e. The e2e result: X2 (overlay5q active on D) vs A
(native) on v3-182 gave a -10.4% overall D step and +2.5% tok/s/GPU. Its README, REPRODUCE and environment still apply
and are not repeated here.

## What is new since the 20261204 kit
User direction at ~08:00Z (`spec/mission.md`, section "2026-12-04 ~08:00Z"): pack up, ship the KB handoffs as PRs, submit
to AKLR, and run Forge round 3. Later decisions on 12-04:
- ~10:00Z: AKLR draft PRs first, one per op, plus the issue. Then adapt them to the newest AKLR-supported image and test
  there. Only AKLR PRs unless another PR is strictly required.
- 10:34Z: the AKLR e2e uses the exact c320 2P1D AgentX config. Only the image differs.
- 11:15Z: ONE combined pass: all 5 ops merged locally, one validate, one c320 A/B (all off vs all on), plus a per-op
  serving proof.
- 15:28Z: after this batch, at most ONE crusoe node at a time. openai nodes may be used alongside.

| part | content | status |
|---|---|---|
| [`parts/7_kb_handoffs/`](parts/7_kb_handoffs/README.md) | 5 KB handoffs (kf-campaign, bench-tool, calibprof, gemm, worksets): restored after the disk-full truncation, desensitized, sealed (13 seals), released as dorado269/infera_knowledge PRs #16-#20 | done on our side; PRs open, 0 reviews |
| [`parts/8_aklr_submission/`](parts/8_aklr_submission/README.md) | AMD-AGI/AKLR issue #509 and draft PRs #510 mhc, #511 gemm, #512 smla, #513 moe, #514 indexer: patches, PR bodies, review, CPU checks, fix history | IN PROGRESS (drafts; e2e pending) |
| [`parts/9_aklr_node_validation/`](parts/9_aklr_node_validation/README.md) | node kit, GPU `aklr validate` of the 5 merged ops, native smoke on the 0.5.23 AKLR image, c320 A/B off/on | IN PROGRESS (A/B running on v3-221) |
| [`parts/10_forge_r3/`](parts/10_forge_r3/README.md) | Forge round 3 on all 5 ops from the round-2 HEADs (kit_r3, ab_overlay6) | IN PROGRESS (running on v3-194) |
| [`parts/11_ops_incidents/`](parts/11_ops_incidents/README.md) | disk quota incident, approved delete (9 literal paths), assets backup, pool rules, node timeline | done (record) |

## Running work (as of ~15:56Z)
| what | node / Spur job | lease end (UTC) | state | results land in |
|---|---|---|---|---|
| AKLR c320 A/B, run id 3 (arm off `alf3`, then arm on `aln3`) | crusoe v3-221 / 383883 (agentx) | ~23:16Z (pool ledger: start 15:16:35Z + 8.0 h); pool `expected_end` 23:12:51Z | validate PASSED 15:22:16Z; native smoke nax3 OK 15:45:58Z; arm off started 15:50Z. At 15:56Z NFS `.../crsuse2-m2m-v3-221/pd/` holds only `go_nax1.log`, `go_nax3.log` and `native.r3.native.md`, with no `all.r3.off-on.md` yet | `/shared_nfs/yihou/aklr_node_20261204/results/crsuse2-m2m-v3-221/pd/all.r3.off-on.md` (see `parts/9_*/STATUS.md`) |
| Forge round 3 (5 campaigns) | crusoe v3-194 / 383145 (oai) | Slurm wall ~21:15Z (pool ledger: start 09:15:57Z + 11.99 h); pool `expected_end` 21:10:57Z; the 20:54Z in mission.md / part 10 is the request lease | mHC, smla and GEMM have KEEPs. MoE and indexer have been in WAIT_DATA since 09:36Z. NFS `forge_status_r3/STATUS.md` was last written 15:51Z | `/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/` (see `parts/10_*/STATUS.md`) |

Re-check 2026-12-04 16:01Z (read-only, verify pass): NFS `.../crsuse2-m2m-v3-221/pd/` still holds only `go_nax1.log`,
`go_nax3.log`, `native.r3.native.md` (no `all.r3.off-on.md`). Forge r3: `STATUS.md` last written 15:56Z; no new re-measure after
15:41Z; MoE and indexer still `WAIT_DATA`; no `t3ab_*`, `final_*` or `r3_node_prep.log`. Pool ledger util at 15:58Z: v3-194 100,
v3-221 0 (one sample each; not interpreted).

## Results vs bars (only numbers measured after 08:00Z)
Bars: 2x per op (mission). Hand-off bar 1.5x per op (user, 11-27). Decode step -30% (12-03). AKLR acceptance: >= 1.05x per
kernel file in `aklr validate`, plus >= 2% e2e per route off vs on (part 8 notes).

**Forge round 3, best so far** (sealed re-measure, cumulative vs production, bin S / bin M, at 15:48Z; part 10):

| op | round-2 best | round-3 best so far | 2x | 1.5x |
|---|---|---|---|---|
| mHC | 1.784 / 1.756 | 2870e64 1.998 / 1.926 | not reached (S is 0.002 short) | met |
| sparse MLA | 1.448 / 1.534 | 442c518 1.479 / 1.570 | no | met in bin M only |
| GEMM | 1.145 / 1.166 | ddd1583 1.163 / 1.179 | no | no |
| MoE | 1.156 / 1.140 | none (WAIT_DATA) | no | no |
| indexer | 1.224 / 1.316 | none (WAIT_DATA) | no | no |

Round 3 has no tool3 step number and no e2e number yet.

**AKLR `aklr validate`, 5 ops merged** (`c5d8d2ae` on AKLR main `43c6b8b4`), v3-221, 15:22Z, image
`lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca...` (part 9):

| op | passed / workloads | speedup min / median / max | note |
|---|---|---|---|
| mhc | 18 / 21 | 1.69 / 1.84 / 1.98 | 3 numeric_mismatch (n_tokens 84, 144, 180). The 8/11-style accuracy miss has appeared 4 times; cause not investigated |
| gemm | 66 / 73 | 1.00 / 1.20 / 1.73 | 7 not_faster |
| smla | 30 / 42 | 0.87 / 1.11 / 1.44 | 12 not_faster |
| indexer | 63 / 63 | 1.23 / 2.36 / 7.38 | recomposition vs the AKLR baseline; not comparable to the Forge number (part 8 notes) |
| moe | 2 / 21 | 0.97 / 1.02 / 1.12 | 19 not_faster |

**AKLR e2e (>= 2% per route):** no number yet; the A/B is running.
**Decode step -30%:** no new measurement after 08:00Z. The latest is the previous kit's -10.4% (X2 vs A, v3-182).

## Navigation
- `REPRODUCE.md`: how to resume or refresh each running part, and how to re-run each finished piece (pointers into the parts).
- `environment.md`: deltas only (AKLR image and stack, nodes used after 08:00Z).
- `notes.md`: new traps found on 12-04.
- `ASSETS.md`, `LARGE_FILES.md`: where each asset lives, single-copy flags, files not copied.
- `secrets.md`: names and sources of the credentials used after 08:00Z.
- `spec/mission.md`, `spec/team-polls.md`: copies of the narrative (taken 15:56Z; sha256 equal to the originals at copy time).
- The previous kit: `../dsv41_decode_kf_20261202.packup_20261204/README.md`.

## Gaps (top level)
- No A/B, per-op serving proof, round-3 tool3 or round-3 e2e result exists yet.
- Lease ends: reconciled by the verify pass from `/home/yihou/machine-pool/ledger.json` (table above).
- Host driver, firmware and RDMA details were not captured for v3-194, v3-136 or v3-221 (same gap as the previous kit).
- Several packup subagents wrote scratch files outside their part, all under `/tmp/yihou_*` or `/var/tmp/yihou/`. The
  list is in `notes.md`. They were left in place.
