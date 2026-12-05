# VERIFY_REPORT - packup 20261205 (cold-read pass, phase 4 of experiment-result-packup)

Verified 2026-12-05 ~11:35-11:50Z by the top-level assembler (it did not build parts 12-15). Scope: the top level plus the
REPRODUCE/README/notes/LARGE_FILES/INTEGRATION/E2E/KERNELS/STATUS files of parts 12-15. Helpers: `scripts/check_refs.py`
(backticked relative paths that resolve nowhere), `scripts/secret_scan.sh`, `scripts/make_git_slim.py`, plus `find`/`diff -rq`.

## Verdict: PASS with findings (fixed where possible inside the kit; the rest need the lead/user)

| # | checklist item | result | finding / action |
|---|---|---|---|
| 1 | Time (absolute UTC, window, per-run stamps) | PASS | README window 12-04 15:56Z -> 12-05 ~11:40Z; arm windows in part 12 table; node grant/release times in part 15 |
| 2 | Purpose + spec copied, bars restated, result vs bars | PASS | `spec/` sha256 equal to originals at copy time (mission 17c571cd..., PLAN cc7a8f81..., CLAUDE.root 55292f11..., team-polls b2512774...); bars (2x/op, intvty +50%) vs result in README |
| 3 | Environment hardware | PASS, gap declared | host driver/firmware/RDMA/CPU/RAM not captured for any node; environment.md names the commands that would capture them |
| 4 | Environment software | PASS | image digests (0.5.23 cff45eca..., nightly 324984b5...), sglang/aiter/flydsl/triton/torch/HIP, AKLR main/merge/PR heads, Forge stack; client image digest not recorded (gap noted) |
| 5a | Every referenced script exists | PASS after fix | checked: part 12 `scripts/{kfov_hits_table,arm_deltas}.py`, kit `launch.sh, node_prep.sh, combined.sh, after_alk9.sh, after_alk11.sh, gate_only.sh, pd/{run_ab,go_cru_aklr,chain_env,s3_pd_2p1d4_8k,s3_pd_lib8k}.sh, pd/{compare,decode_steps_b20,trace_summary}.py`, overlay `smoke_idx_0523_run.sh, build_topk_0523.sh, ab_overlay6/tools/rebuild_src.py`, `local_sources/port0523/idx_port/{port_idx_checkout,vendor_topk10}.py`; part 13 `scripts/tools/summarize_validate.py`, kit `merge_all.sh, stage_src.sh`; part 14 `scripts/ab_overlay6_tools/rebuild_src.py`, `scripts/kit_r3_changed/round3/{r3_end,r3_t3ab_oai}.sh`, `patches/kit_r3_04b_to_20261205.diff`. All present. Fix: top-level REPRODUCE step 4 said arm_deltas.py takes input from its header; it has the values hard-coded - text corrected |
| 5b | Every path concrete | PASS after fix | `check_refs.py` candidates were reviewed by hand; all part-level ones resolve with their stated prefix (e.g. `.../pd/go_alk9.log` = `parts/13_*/results/nfs_results/results/crsuse2-m2m-v3-158/pd/go_alk9.log`, `r3/README.md` = `parts/13_*/patches/<op>/porting/r3/README.md`, gpuburn globs exist). Fixed at top level: REPRODUCE short form now prefixes every part-12 path with `$P12`; environment.md `.../` abbreviations replaced by full in-kit paths; notes.md OVERLAY_FILES path made absolute-in-kit |
| 6 | Dangling pointers into scratch | FINDING, partly fixed | (a) part 13 REPRODUCE section 2 runs `merge_all.sh` / `stage_src.sh`, which need the workstation scratch mirror `/var/tmp/yihou/aklr_node/mirror` and a venv python (`merge_all.sh` line 11). Fixed: a prerequisite paragraph added there (how to recreate the mirror from GitHub, or `git am` the in-kit patches). (b) part 12 REPRODUCE step 2 says `cd <kit dir, e.g. /var/tmp/yihou/aklr_node/kit>`; the same files are in-kit (`e2e/kit_20261205-085319`, `diff -rq` clean vs part 13's copy). (c) part 14 REPRODUCE D needs openai `/perf_apps/yihou/dsv41_decode_kf/round3_oai/` (not reachable from here; listed in part 14 LARGE_FILES). (d) part 12 REPRODUCE step 1 needs the flydsl 0.4.2 wheel from PyPI (sha256 given) - external, not scratch |
| 7 | Patches with what/why/how | PASS | part 13 `patches/<op>/` + COMMITS.txt + README section 3 (what each commit fixed); part 14 KEEP series + LOG.txt; part 12 notes (fix timeline) |
| 8 | Secrets: names only | PASS | brief regex (`grep -rIlE` with the GitHub-classic/HF/private-key/AWS pattern): **0 files**; wider set (Anthropic key, GitHub fine-grained/OAuth, Slack, ANTHROPIC_API_KEY assignments with a value, any private key, `ak-` keys): **0 files**; no `*.env` / `.secrets` in the kit; no unreadable/0600 files. First run of the brief regex hit `secrets.md` itself (it quoted the regex literally); reworded, and `scripts/secret_scan.sh` assembles the prefixes from pieces |
| 9 | notes.md what/why/how/context | PASS | top-level `notes.md` (16 traps + scratch list) and each part |
| 10 | Results machine-readable and tied to bars | PASS | pd tables, validate reports, FINAL.log, kfov hits; README result vs bars |
| 11a | Size rule (> 4 MB referenced, logs > 1 MB referenced) | FINDING | only one file > 4 MB, inside the accidental `parts/12_*/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/` (266,167,798 B, 175 files). Five ~2.9 MB aiter top-k build logs and one 1.06 MB trace file sit in parts 12/13 `results/` (logs > 1 MB kept against the rule; both parts list them). All excluded from the git slim set. Deleting the flydsl042 copy needs the user's OK; nothing was deleted |
| 11b | Running work marked | PASS | nothing running except the pending openai request (stated in README and part 15) |
| 12 | Cross-part consistency | PASS with notes | 6-arm numbers identical in README, part 12, part 13 (transcribed from the same pd tables). Release times: v3-158 "10:38Z" (mission.md, clean) vs "10:39:26Z" (pool ledger, release) - both are kept with their sources. Duplicates (kit, r3 final pack) verified identical with `diff -rq` |
| 13 | 04b IN-PROGRESS items closed | PASS with leftovers | part 8 -> part 13 (A/B, serving proof, re-port of r3 kernels, PR heads); part 9 -> part 13 (rid 3 A/B result); part 10 -> part 14 (final); part 11 -> part 15 (release times, pool events re-extract). Not done from the 04b part 11 STATUS list: re-copy of `/home/yihou/machine-pool/util-scan.json` and the `df` record (step 3, 4). Still open by nature: GSM8K on 0.5.23, maintainer answers, leaving draft |
| 14 | Scratch written outside the kit | RECORDED | `/tmp/yihou_p12_big.txt` (5,186 B, part 12), `/var/tmp/yihou/r3final_src_3548397.tar` (2,375,680 B, part 14); content of both is in the kit. **This pass also wrote `/tmp/yihou_dummy_ignore` (289 B, 11:41Z)**: stdout of a generator warm-up run redirected there by mistake, against the brief's write-scope rule; it holds only the slim-count lines repeated below. None of the three was deleted (no-delete rule) |

## Inventory (final generator run, see the numbers below)
Numbers from `python3 -I scripts/make_git_slim.py <kit root>` and `find -type f` (2026-12-05 ~11:42Z; the slim byte count
moves by a few hundred bytes when these top-level text files are edited):

| set | files | bytes |
|---|---|---|
| full kit | 5,590 | 397,130,220 (378.7 MiB) |
| full kit without the accidental flydsl042 copy | 5,415 | 130,962,422 (124.9 MiB) |
| **slim (`GIT_SLIM_FILES.txt`)** | **4,482** | **56,123,127 (53.5 MiB)** |
| excluded: binaries | 214 | 1.17 MiB |
| excluded: `parts/*/results/` rule (logs, gz, >= 200 KiB, non-text ext.) | 719 | 70.20 MiB |
| excluded: accidental flydsl042 copy | 175 | 253.84 MiB |
| excluded: `.tgz` / > 1 MiB outside results / rank duplicates | 0 | 0 |

Per part (du): part 12 303 MB (49 MB without flydsl042), part 13 73 MB, part 14 3.7 MB, part 15 7.5 KB.
Largest slim contributors: part 13 `results/run_dirs` 8.4 MB, part 12 `integration/nfs_overlays` 7.7 MB, part 13
`results/nfs_results` 7.2 MB, part 12 `integration/local_sources` 6.1 MB (2,193 files, of which 1,883 are ab_overlay6 `_it/`
integration-test outputs, 0.55 MB), part 12 `results/run_dirs` 5.2 MB.

## Open for the lead / user
1. Decide on the accidental `parts/12_*/integration/nfs_overlays/overlay6_0523_idxoff/flydsl042/` copy (keep untracked or delete; delete needs the user's OK).
2. Decide whether to drop the in-kit duplicates at commit time (kit copy in part 12 vs part 13; r3 final pack in part 12 vs part 14).
3. Optional NFS backup of the full kit (04b had one; none made here).
4. `git add` exactly `GIT_SLIM_FILES.txt` (this pass did not run git).
