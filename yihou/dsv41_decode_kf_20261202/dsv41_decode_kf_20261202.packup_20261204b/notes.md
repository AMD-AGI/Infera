# Notes: new traps on 2026-12-04 (what / why / how / context)

Earlier traps are in `../dsv41_decode_kf_20261202.packup_20261204/notes.md`. Each entry below names its evidence.

1. **Overlay activation when `sglang` is a namespace package. Fixed earlier; it matters again for AKLR.**
   - What: in the D container, cwd `/sgl-workspace` puts `''` on `sys.path`, so `sglang` resolves to the repo root as a
     namespace package (loader None). A top-level `sglang` import hook never fires.
   - How it was fixed: `ab_overlay5q` activates on the first `sglang.*` submodule.
   - Lesson: prove activation in the serving ranks (hit dumps, `/proc/<pid>/maps`) before trusting an e2e arm. The AKLR
     A/B uses `AKLR_TRACE=all` for the same purpose.
   - Context: mission.md ~05:58Z and 06:10Z; previous kit part 6.
2. **Env-block comment bug.**
   - What: a comment plus an assignment were inserted between backslash-continued env-prefix lines in `go_cru_aklr.sh`.
     That made `PD_IMG` and the other prefix values plain shell variables, so the chain ran the library defaults: the
     11-11 image and the gateway router.
   - Symptom: P0 died with `ImportError: DisaggregationMode`. The lead first misread this as an overlay mismatch
     (team-polls 15:04Z) and corrected it at 15:11Z.
   - How it was fixed: the env moved to `pd/chain_env.sh`, a CPU dry-run test was added, and the chain now stops on a
     startup death.
   - Check: the `img=` line in every engine's `s3.log`.
   - Context: part 9 notes and timeline.
3. **Run-tag reuse across nodes.**
   - What: the smoke on v3-221 reused tag `nax1`. Its NFS run dir was the 13:39Z v3-136 one, so a stale `s3.log` was read
     as "died during startup". The run stopped and the GPUs sat idle 15:23-15:41Z.
   - How it was fixed: `combined.sh` preflight refuses a run id whose NFS run dirs exist, and the relaunch used run id 3.
   - Context: part 9.
4. **`aklr validate` does not write measurements back into the checkout.**
   - What: the measured schemas exist only in the validate report.
   - How it is handled: they are mounted on D via `AKLR_MEASURED_DIR`.
   - Context: mission.md 14:45Z; part 9 kit `env.sh` / `val_in_ctr`.
5. **Root-owned checkout and `git safe.directory`.**
   - What: the in-container checkout is root-owned. git refused it as "dubious ownership", `origin/main...HEAD` was
     unreadable, and both A/B arms reported "no contract ids".
   - How it was fixed: `GIT_CONFIG_*` safe.directory in `env.sh`.
   - Related: Forge `forge_experiments` files are root 0600 on NFS and could not be read as yihou (part 10).
6. **fastokens.**
   - What: the 0.5.23 AKLR image has no fastokens, so `--tokenizer-backend fastokens` raised ImportError in every engine
     (nax1).
   - How it was fixed: `pip install fastokens==0.3.7` through PD_PRE, with the flag kept. This is forced difference #6.
   - Context: part 9; team-polls 13:49Z.
7. **Image plugins.**
   - What: in the AKLR image, AKLR loads through sglang's plugin entry point (`sglang.srt.plugins`, `aklr.plugins.sglang:register`)
     in every engine process (part 8 `research/sglang_need.md`).
   - Consequence: arm off is `AKLR_DISABLE=<all PR contract ids>`, not "plugin absent". If arm on serves non-PR (main)
     schemas on D, `combined.sh` adds a third arm `alm3` (part 9 STATUS).
   - Open: the r2 trace printed a hook line "...outside their version policy". Its effect on serving is unknown.
8. **A burn whose only purpose is to clear the idle counter is not allowed** (pool, from 13:51Z; part 11).
   - Context: the pool's 15/30-minute idle auto-release fired warnings on v3-136 (13:50Z, 15:02Z) and v3-221 (15:40Z).
   - Lesson: keep real work queued; do not rely on gpu-burn alone.
9. **Agent status reports must be `docker ps` / log facts.**
   - What: at 13:49Z aklr-node reported "burn + validate running" while v3-136 was idle. The burn had exited ~13:37Z and
     validate had returned rc=1 at 13:38Z. The agent was then unresponsive for 16 min, and the lead took over
     (team-polls 13:49Z, 14:08Z).
   - Lesson: a status claim must quote `docker ps`, `rocm-smi` or a log line, with a timestamp.
10. **Disk-full in-place rewrites truncate files.**
    - What: the KB handoff fix rewrote files in place on a full `/home/yihou` and emptied 227 files (kf-campaign 161,
      bench-tool 37, calibprof 29).
    - How it was fixed: restore from the sealed v0 copies, then write via temp file + rename.
    - Context: parts 7 and 11.
11. **One crusoe node at a time** (user 15:28Z), and the oai QOS allows one running job per user (part 11).

## Scratch written outside the kit by packup subagents (left in place; no-delete rule)
- `/tmp/yihou_body_510.md` .. `/tmp/yihou_body_514.md`: public PR bodies (part 8).
- `/tmp/yihou_pk11_del_review.txt`: 8,183 B; its content is in part 11 results.
- `/var/tmp/yihou/r3pull.b64`, `/var/tmp/yihou/r3pull2.b64`, `/var/tmp/yihou/r3pull2.tgz`: NFS pull staging (part 10).
- On the spur login node, part 10's pull wrote `/tmp/.yl<pid>` and removed it in the same command (a delete outside a
  yihou dir, of a file that command had just created).
- Older leftovers: `/tmp/yihou_g2_files.txt` and `/tmp/yihou_dq.txt` (part 7), plus the overlay5 integrator logs
  `/tmp/yihou_ov5_test_ov_*.log` and `/tmp/yihou_gd.diff` (mission 02:50Z).

## Open observations (recorded, not explained)
- mhc numeric mismatch at n_tokens 84, 144 and 180 in validate; similar accuracy misses have appeared 4 times. Not investigated.
- About 23 GB were freed on `/home/yihou` between 10:40Z and 15:48Z by something unknown (part 11).
- Forge r3: MoE and indexer have been in WAIT_DATA since 09:36Z (no `r3_node_prep.log` on NFS; the wait times out ~17:36Z).
  Whether the round-3 briefs reached the campaigns is unknown (part 10).
- The previous kit's open question still stands: the serving step gain (-10.4%) is larger than tool3's (-5.7% to -7.7%),
  cause unknown.
