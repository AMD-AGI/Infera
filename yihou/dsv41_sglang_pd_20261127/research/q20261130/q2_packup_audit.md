# Q2 — SGLang packup audit (2026-11-30 ~04:20Z)

Scope: SGLang experiments from 2026-11-27 on (crusoe NFS `/shared_nfs/yihou/dsv41_vllm_pd_20261119/results/ledger.csv` rows with tag `s*`,
plus every non-vLLM dir under `runs/`), checked against
`yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261129/` (abbrev. `PK/`) and the standard
`~/.claude/skills/experiment-result-packup/SKILL.md` + `references/checklist.md`.
Evidence labels: [FH] = I read the file / ran the listing now; [2H] = statement inside the packup that I did not re-verify.
Nothing was modified. Method: ledger rows via awk, `ls runs/`, `grep -rlF <tag> PK/` for every run dir name, md5 of key scripts
locally and on NFS.

## 0. Packup inventory [FH]
| packup | covers SGLang >= 11-27? | note |
|---|---|---|
| `yihou/dsv41_sglang_pd_20261127/dsv41_sglang_pd_20261127.packup_20261129/` (165 files, 1.7 MB, no file > 4 MB) | yes — the only one | git status `??` (untracked, never committed) |
| `yihou/dsv41_sglang_pd_20261127/packup/README.md` | raw delta log only (422 lines; first 400 identical to `PK/notes_delta_log_raw.md`, which has 14 more lines) | not a packup (no README/REPRODUCE/env); non-standard name |
| `yihou/dsv41_vllm_pd_20261119.packup_20261120/_20261124/_20261125` | no: 0 references to any post-11-27 SGLang tag (`grep s2-v3070|s3g-|s6-p16d8|s12-` = 0 files each) | vLLM task; mention only s2-sgl (11-24) |
| `yihou/dsv41_vllm_pd_20261119/*packup*` | none exist | — |

File mtimes [FH]: `PK/README.md` 11-29 04:53, `REPRODUCE.md` 04:57, `environment.md` 04:55, `secrets.md` 04:57, `notes_delta_log_raw.md`
04:48; only `notes.md` keeps being appended (last 11-30 04:14). So the "front" of the packup is frozen at round 5 (2026-11-29 ~04:50).

## (a) Experiment-by-experiment status

Legend: **P** = packed (score + exact cmd/engine args + logs or log pointers + analysis in the packup);
**part** = partially (what is missing is listed); **N** = not packed (tag never appears in `PK/`, grep 0 hits).
Scores are ledger `score_raw` tok/s/GPU [FH ledger.csv].

### Round 1 / 1b (2026-11-27, v3-070, v3-066, v3-215)
| run tag(s) | score | status | evidence / missing |
|---|---|---|---|
| s2-v3070-1127 (colocated #5034 c256 official) | 248,996.8 | part | row in `PK/results/ledger_milestones_task.csv`, README table; missing engine cmd/server args, point.log, s2_ix5034_c256.sh not in `PK/scripts/` |
| s2-v3066-g03 | 244,870.3 | part | ledger_milestones row + raw log; same gaps |
| s2b-v3070-1127-g47, s2p-v3066-g47, s2p-v3070-1127-g47pid, s2r-v3070-1127-keep | unscored (2nd-container RCCL failures / pid test) | part | only in `notes_delta_log_raw.md` narrative; no logs/excerpts |
| s2c-v3070-1127-g47hip | unscored | N | 0 hits |
| s3o-v3070-p4d4-c256, s3m/s3m2-v3070-p4d4-c256f, s3a/s3a2-v3066, s3a-v3070 | unscored (PD bring-up failures) | part | narrative in raw log + `PK/patches/pd_decode_209.md`; launcher `s3_pd_onectr.sh` NOT in `PK/scripts/` |
| s3o-v3070-p4d4-c256f | unscored | N | 0 hits |
| s3f-v3215-p4d4-c256f, s3h-v3215-p4d4-c512f | no score ("no input_config") | part | raw log only |
| s3h2-v3215-p4d4-c512f, s3k-v3215-p4d4-c768f, s3k2-v3215-p4d4-c768f | no score | N | 0 hits |
| s3g-v3215-p4d4-c256f (first working PD) | 144,161.5 | part | milestone row + `results_log_s3g_to_s6.md`; no cmd/server args |
| s3m-v3215b-p4d4-multi c768 / c512 | 76,330.8 / 152,444.9 | part | milestone rows; c1024 point (aborted) N |
| s3i-v3215b-hipipc-c768f | hung (py-spy dump on NFS) | part | raw log mention only; `hang_pyspy_1809.txt` not referenced |
| s3c-v3215b-rdma-d060 c768 / c512 | 94,581.2 / aborted | part / N | c768 in milestone CSV only; c512 0 hits |
| s3n-v3215b-gem85-c768f | 107,109.3 | part | milestone row; GEM patch packed in `PK/patches/` (this is the best-documented fix) |
| s3r2-v3215b-gem85-br-c768f | 175,109.6 | part | milestone row |
| s3p-v3215b-p6d2-gem-br1c c768 / c512 | 145,419.5 / no score | part | rows; launcher `s3_pd_b_p6d2.sh` NOT in `PK/scripts/`; br1 / br1b attempts: br1 part, br1b N |
| s3q-v3215b-gem85-br-pmr512 c768 / c1024 | 185,483.9 / 182,299.0 | part | rows |

### Round 2 (2026-11-28, v3-073)
| run | score | status | missing |
|---|---|---|---|
| s3v-v3073-best-c768-off (official) | 196,113.9 | part | row; launcher script for round 2 (go_r2/go_r3a/x/y on NFS `runs/chain/`) not in `PK/scripts/` |
| s3w-v3073-cp131k-c768f | aborted (P prefill collapse) | N by tag | only "cp131k" in raw log / plan |
| s3x-v3073-cp32k, s3y-v3073-a4w4p, s3z-v3073-a8w4tuned | 150,847.6 / 190,661.4 / 178,581.1 | part | rows only |
| s3r-v3073-a4w4p-tuned-c768-off (official) | 195,322.9 | part | row |
| moetune-v3073 (aiter MoE tune CSVs) | n/a | part | mentioned in raw log/plan; CSVs not copied |

### Round 3-5 (2026-11-28, v3-219/021, then 3-node)
| run | score | status | missing |
|---|---|---|---|
| s4a/s4b-v3219/v3021 (a8w4ref / a4w4p) | 183,690.8 / 186,197.7 / 176,342.1 / 187,875.3 | part | rows only |
| s4x-p12d4-c768f | 170,837.0 | part | row; node-B dir `s4x-p12d4-c768f-b` N |
| s4y-p8d4-c768c1024f (c768 / c1024) | no score | part | only inside `PK/scripts/launch/go_r3z.sh`; failure not described in a results file |
| s4z-v3219-best-c768-off (official) | 200,519.4 | **P** (single-node) | `PK/REPRODUCE.md` §9 gives the exact env + command; no per-run cmd.txt/server log head copied |
| s5f1-v3136-best-c768f, s5f1-v3219b-best-c768f | aborted fillers | N | 0 hits (only "s5f1" in raw log) |
| s5-p16d8 c1024 / c1536 | 177,301.0 / 203,533.8 | part→P | rows in `ledger_s5_s6_p16d8.csv`, `go_r4*.sh`; no engine cmd copies for round 4; `s5-p16d8-b` N |
| **s6-p16d8 c1536 / c2048 (official)** | **223,694.9** / 222,254.9 | **P** | `PK/results/s6-p16d8-c1536/`, `-c2048/`, `s6-p16d8-engines/` (cmd_*.txt, s3_*.log, p0/d0 server heads, router cmd, NIC counters), REPRODUCE §1-8, environment.md |
| s6-p16d8-c.hang1 / .hang2 | hang | part / N | hang1 in notes; hang2 0 hits |
| s6f1..s6f5 (11 dirs: v3027b/v3136b/v3219c fillers from go_r5a.sh) | crash-looped, unscored | N by tag | only "s6f" in `go_r5a.sh` / raw log; scripts README says go_r5a "crash-looped (notes I6)" |

### Round 7-9 (2026-11-29 early, v3-055/158/036/138/190/168/193)
| run | score | status | missing |
|---|---|---|---|
| s8f1-v3055-best-c768f (the default-config baseline used in every round-8 delta) | 185,335.3 | part | number only in `PK/notes.md` 07:47Z table; **row absent from every `PK/results/*.csv`** |
| s8f1-v3158-best-c768f | unscored | N | 0 hits |
| s8-p24d8 (4-node P24D8; c2048 / c2560; dirs -b/-c/-d) | aborted (burst cancels) | part | narrative in notes.md 07:47Z + WHY_HALF; c2560, -b, -d dirs N |
| s9-v3055-hrrn, s9-v3138-lpm, s9-v3158b-hicr15 | 60,341.3 / 58,706.0 / 197,292.0 | part | `ledger_round8_ab.csv`, `ledger_round8_9.csv`, notes table; no cmd/server args, no point logs |
| s9-v3055-hicr15, s9-v3158c-base, s9-v3190-base2 | 186,916.1 / 190,086.7 / 168,598.7 | part | same |
| s9-v3190-hrrn-hicr15 | hung while serving | part | notes incident; dir name only in `relaunch_v3190.sh` |
| s9-v3036-lpm (+ .hang1) | unscored (HSA startup hang x2) | N | 0 hits ("v3036" absent from PK) |
| s9-v3190-base (first try), s9-v3190-hrrn-hic200, s9-v3158b-hic200 | unscored | N / N / part | hic200 only in `after_v3158.sh` + WHY_HALF |
| s9-v3168-hicr15, s9-v3168b-hicr15, s9-v3168b-hicr3, s9-v3168c-hicr15, s9-v3193-hicr15 | unscored (point logs 673-676 B = no score) | N | 0 hits; notes 09:15Z/10:17Z describe ratio-3 / 2x1.5 host-register failures without naming these dirs; TP2 A/B on v3-193/168 "armed" per notes, outcome not recorded |
| s9-v3055k-keep, s9-v3158k-keep, s9-v3190k-keep (keepalive loads) | unscored | N | only `keep_now.sh` in PK; user later ruled keepalive wrong (notes 11:15Z) |
| s10-p16d8-hic-c1536 (3-node + HiCache, FAST) | 197,641.7 | part | `ledger_round8_9.csv` row + notes 10:17Z; no engine cmd copies; `-b` and `-c.fail1` dirs N |

### Round 12-22 (2026-11-29 11:00Z -> 2026-11-30, single-node P4D4 A/B pairs; current stack)
| run | score | status | missing |
|---|---|---|---|
| s12-v3222-base, s12-v3248-base | 198,077.3 / 182,244.3 | part | `ledger_round12_s12.csv`, GSM8K in `acc_gsm8k_s12.txt`; note: v3248-base server.log/cmd.txt overwritten by the tag collision (notes 12:05Z) |
| s12-v3248b-base, s12-v3248b-a4w4, s12-v3248b-rsv | 207,539.2 / 193,164.5 / 199,242.4 | part | rows (free-text format), GSM8K; P trace verdicts in notes/research; no cmd/server args, no point logs, P traces (`prof_p0/`) only by NFS pointer |
| s12-v3184-base, s12-v3184-p0nopus, s13-v3184-tp2p | 197,254.2 / 185,636.2 / 174,301.3 | part | same |
| p3_opbench_v3184, p3_vs_opus_v3059r16 (op benches) | n/a | **P** | JSONs in `PK/results/p3/`, scripts `p3_opbench.py`, `p3_vs_opus*.py`, analysis in `research/sparse_mla.md` |
| s12-v3059r16-base / -p3 | 203,116.5 / 202,077.3 | part | rows, GSM8K, notes; overlay p3_fp8 packed |
| s12-v3059r16-rsvchk (r17, unscored diagnostic, client SIGTERM 18:25:13Z) | — | part | tag 0 hits; covered as "r17 rsv branch diagnostic" in notes 18:15Z + `go_r17rsvchk.sh`; the overlay log line proving the branch is not excerpted |
| s12-v3037r18-base / -hrrn | 194,136.4 / 69,332.7 | part | rows, GSM8K, notes (TTFT tail, hit 0.713 vs 0.115 quoted in text) |
| s12-v3037r19-base / -mw | 193,042.4 / 58,446.3 | part | same (hit 0.683 vs 0.097 in text only) |
| s12-v3037r20-base / -p3 (current best FAST single-node 208,814.0) | 205,711.8 / 208,814.0 | part | rows, GSM8K, notes; **no REPRODUCE for this stack** |
| s12-v3028r21-h3-c768f + r21_limits_v3028r21 (host-tier A/B, stopped, no score) | — | N by tag | notes 02:15Z/02:35Z describe it (RAM 2,751 GiB, GTT 1.34 TiB, RSS 418/652 GB) but neither dir name nor `limits.txt` is in PK |
| s12-v3120r22-p3log-c768f (r22, request-log affinity run) | in flight at audit time (point started 03:25:59Z, no score yet) | part | `go_r22log.sh`, `affinity*.py`, GSM8K 0.895 in PK; result pending |

Summary of (a): 1 experiment family is fully packed (s6-p16d8 c1536/c2048) plus s4z (command-level) and the two op benches.
All other scored runs (~50 ledger rows) are "part": score row + narrative, but no per-run engine command/server_args, no point.log /
aiperf summary, no TTFT/cache-hit tables as data. ~45 run dirs (aborted/diagnostic/filler) are N (tag never appears).

## (b) Standard compliance of `PK/` (checklist items)

| # | item | status | concrete gap |
|---|---|---|---|
| 1 | Time | partial | README states "Task window 2026-11-27 04:00Z -> 2026-11-29 04:47Z (rounds 1-5 run)" (`PK/README.md:3`) — stale; rounds 7-22 (to 11-30 04:15Z) only in `notes.md` |
| 2 | Purpose + spec | partial | `PK/spec/mission.md` md5 32db30c2, 74 lines vs live `mission.md` b070b013, 85 lines → stale copy (live has later decisions, e.g. HiCache mandatory 11-29 08:45Z). README result-vs-criterion still "best 223,694.9 = 44.5% of 503,150"; current single-node best (s12-v3037r20-p3 208,814.0 FAST, s12-v3248b-base 207,539.2) and P3/HiCache/SPF decisions absent from README |
| 3 | Env — hardware | partial | `environment.md` is "round 5" only (`:1`); nodes of rounds 7-22 (v3-055/158/036/138/190/168/193/222/248/184/059/037/028/120) not listed; "CPU / RAM / ROCm userspace on host: not captured" (`environment.md:15`) although r21 captured RAM/GTT/memlock (notes 02:15Z) — not folded in; collect_env.sh never run |
| 4 | Env — software | partial | image digest prefix only (`sha256:190c60d49255`, "full digest not recorded"); later rounds ran `s3_pd_lib.sh` md5 7814b92e (= NFS `ws/scripts/sgl/s3_pd_lib.sh` and `runs/s12-v3184-base-c768f/s3_pd_lib.sh`, FH) but environment/REPRODUCE/scripts README document 6bc2fe19 only; no git SHA of the workspace repo recorded for the packup |
| 5 | Reproduction commands | **major gap** | `REPRODUCE.md` reproduces only s6-p16d8 (no HiCache, no P3) and s4z (§9). Missing: any command sequence for the round 8-22 stack (go_r8ab, go_r9/_run, go_r10ab2/3, go_r12ab/pair, go_r14rsv, go_r15p0, go_r16p3, go_r17rsvchk, go_r18sched, go_r19/r19b, go_r21host, go_r22log, go_pair, `s3_pd_a_p4d4_acc.sh`), the warm Triton cache seeding step (notes 19:20Z), overlay application for p3_fp8 / spf_maxwait / rsv / hicache_rc, GSM8K step (`acc_wait.sh`, `gsm8k_acc.py`) |
| 5b | scripts/ verbatim | mostly OK, undocumented | copies match NFS [FH md5]: go_r19b faf420b2, go_r21host 673d6a44, go_r22log e5afcfc3, go_pair 0d97494e, go_r12ab 4ca25bda, s3_pd_a_p4d4_acc d559f668, launch/s3_pd_lib 7814b92e. But `PK/scripts/README.md` lists only up to round 7 (19 rows); ~35 later files (all go_r8ab..go_r22log, chain_r7/r7d/r9c, after_v3158, relaunch_v3190, warm3_v3190, keep_now, prof_one, p3_wait, p3v2_wait, acc_wait, analysis/gq,hwin,ttft,tail,gmean,affinity,affinity2,moecmp,ncclcmp,mlacmp,p3_opbench, acc/gsm8k_acc) have no role/NFS-path/md5 row; go_r9.sh, go_r9_run.sh, chain_r7.sh, chain_r9c.sh, after_v3158.sh, relaunch_v3190.sh, s3_pd_a_p4d4_acc.sh are referenced by no .md at all. Two different `s3_pd_lib.sh` (sgl/ 6bc2fe19 vs launch/ 7814b92e) with no note. Not copied at all: `s2_ix5034_c256.sh`, `s3_pd_onectr.sh`, `s3_pd_b_p6d2.sh`, go_r2/go_r3a/go_r3x/go_r3y/go_r3y_b/go_r4a (round 1-3 launchers on NFS `runs/chain/`), `runs/chain/scrape.sh` |
| 6 | Patches / overlays with what/why/how | partial | `PK/patches/README.md` covers GEM only (P1). `PK/overlays/` (hicache_rc, p3_fp8, rsv_equal, rsv_equal_v2, spf_maxwait) has **no README**: no what/why/how/context per overlay, no stated diff base, no apply command, no env gate list (SGLANG_DSV4_P3_FP8_SPARSE_PREFILL=1, SGLANG_SPF_MAX_WAIT_S=60); md5s exist only inline in notes.md (p3_fp8 687f8eb5, rsv_equal_v2 2da781d3, spf_maxwait 49ef9b07, hicache_rc f75c3910 — all match the packed files [FH]); rsv_equal v1 is a diff only, md5 never recorded; which overlays are IN the current stack (P3 yes per 02:02Z decision; rsv/spf_maxwait rejected; hicache_rc diagnostic) is only in notes prose |
| 7 | Dependency paths | partial | model, hf_home, venv, GEM dir listed (`scripts/README.md` tail, REPRODUCE §2). Missing: NFS `triton_cache_warm/` (used from round 18), `runs/chain/r6.ips`/`r7.ips`/`r7.pextra` (read by go_r6/r7_run.sh), PD_TRITON_CACHE path |
| 8 | Secrets | OK | `PK/secrets.md` names credentials and sources; grep for token/key patterns in PK = 0 hits [FH]. Minor: openai cluster access not listed (not used by any run) |
| 9 | Notes (what/why/how) | partial | `notes.md` §7 "Durable lessons" and §8 "Open questions" stop at round 5; rounds 7-22 are an hourly append log (`## Update ... (packup trigger)`), not distilled; superseded claims left in place (00:10Z host-capacity item corrected at 02:35Z by "off by 4x", both kept); scheduler/hit-rate findings (SPF 0.68-0.71 vs hrrn/mw ~0.10; vLLM 0.76-0.82) only in prose |
| 10 | Results / evidence | **major gap** | machine-readable per-run artefacts only for s6-p16d8 (2 points). `results/README.md` table stops at s6. `ledger_round12_s12.csv` is not parseable: header 39 cols, 3 rows with 39 fields, 11 rows with 7 free-text fields ("qps 14.87..., ... (cut columns; full row in NFS ...)"), 1 with 8, 2 with 3 [FH awk NF]. No per-run TTFT p50/p90/p99/max table, no P cache_hit_rate table, no gauges (P queue / D transfer queue) table, no KV MB/req table, no vLLM-reference comparison table as data, no point logs / aiperf summaries for any s9/s10/s12/s13 run, P traces only as NFS pointers. s8f1-v3055 baseline (185,335.3) row missing. Ledger `hit_*` / `al` columns are empty for all SGLang rows (`ledger.csv` header vs rows) — the hit numbers in notes come from gq/gmean scripts, not saved as outputs |
| 11 | Hygiene | partial | no original deleted (not verifiable beyond PK, no evidence otherwise); 1.7 MB, no file > 4 MB; logs: only heads included; not committed to git (`??`); stray non-standard `packup/README.md` duplicate of the raw log; cold-read self-containment fails for anything after round 5 (README/REPRODUCE point to s6 only) |

## Not established
- Whether the packed `overlays/*.diff` were generated against the image source 6be0d75 (no header/README states the base; not diffed by me).
- Why the s9-v3168*/v3193 runs produced no score beyond the host-register failure class described in notes (their s3.log not read).
- Outcome of r22 (still running at audit time).
