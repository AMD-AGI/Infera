# Notes (packup 20261208)

## N1. The incumbent on 0.5.23 is aiter's PRESHUFFLED GEMM, not plain aiter
- What: with #515, sglang 0.5.23 preshuffles every aiter-route MXFP8 weight at load; AKLR's baseline
  (`Mxfp8LinearBaseline`) is plain aiter. Part 18 g2: plain is slower than preshuffled on 174/181 rows (0.851,
  `parts/18_gemm_preshuffle_bench/results/results_oai_20261208/results_g2/SUMMARY.md` l.145).
- Why it matters: a schema "speedup 1.05 vs aiter" measured against plain aiter does not mean faster than what 0.5.23
  runs. Forge vs plain 1.108 shrinks to 0.943 vs preshuffled (l.147-148).
- Context: this is also why the b2 opt-out (part 19) costs time on every M it moves to plain aiter without serving it
  (N3).

## N2. Pool records (copied, no secrets)
- openai r-1208130528-df9f: submitted 05:05:36Z (job 37811, Compute-DCPT, batch 4.0 h), granted 05:07:10Z on
  smci355-ccs-aus-n04-29, released 05:39:41Z (`/home/yihou/machine-pool/grants/r-1208130528-df9f.json` history).
  `mission.md` l.265 notes 24 min idle between grant and launch.
- crusoe r-1208175347-7a1e: submitted 09:55:12Z (job 395795, amd-spur-v2, agentx 6.0 h, `until` 15:53:47Z), granted
  10:07:37Z on crsuse2-m2m-v3-027 (`grants/r-1208175347-7a1e.json`). Pool policy text in the grant: a node idle (all
  GPUs <= 10% busy) 15 min gets a warning, 30 min is released automatically.

## N3. Reviewer HIGH: b2 opt-out confound (part 20)
- What: the per-(N,K) opt-out keeps ALL M of the 5 schema (N,K) unshuffled, including M with no GEMM workload, which then
  run plain aiter (~15% slower per N1).
- Why: arm "force" mixes "our GEMM served" with "uncovered M slowed down". v2 adds arm `forces` (smla only, one
  difference from `on`) so that force - forces isolates the GEMM change (still including the confound) and forces - on
  isolates smla. Source: `parts/20_aklr_force_dispatch/aklr_force_20261208/RUNPLAN.md` l.3-7.
- How to remove the confound later (not done): option a (serve the shuffled weight; currently 15% slower, part 19) or
  GEMM workloads for every served M.

## N4. g1 failure mode (part 18)
`RuntimeError: cannot attribute the replays of a graph with queues rocprofiler-sdk does not intercept`: the AKLR kernel
tracer (`aklr.core.utils.testing`) has to be imported before the process creates its first HIP queue. Every arm of every
row failed (g1 SUMMARY.md has an empty aggregate table). Fix = import at the top of `main()`; g2 ran 3 min later.
The tracer also prints a FutureWarning: torch 2.11 + rocprofiler-sdk 1.3.5 support is deprecated
(`results_g1/lanes/n1792_k5120.log` first line).

## N5. aklr_port / forge_ps have fewer rows (129 vs 181)
PR #511 has configs only for schema M; the 52 other M values record `KeyError: <M>` for both arms (g2 SUMMARY.md per-row
table, e.g. l.212, l.353). Geomeans of those pairs are over 129 rows, forge / aiter pairs over 181.

## N6. Accept length is simulated in part 20
D runs `SGLANG_SIMULATE_ACC_LEN=3.51` with `match-expected` / `real-draft-token`
(`parts/20_aklr_force_dispatch/aklr_force_20261208/kit_force_v2/pd/s3_pd_lib8k.sh` l.112-113): arm differences measure
step time at a fixed accept, not acceptance effects of forced inaccurate smla rows. The 4-way summary still compares
accept per arm (ACCEPT_DIFFERS if > 0.02 from on).

## N7. Option-a slowdown: what is and is not known
Known (part 19 README): same memory/MFMA/LDS instruction counts, small ALU/nop/waitcnt differences, ~15% slower on GPU.
Not known: why. Do not read the ISA comparison as an explanation. Needed: hardware counters per arm at one shape.

## N8. Scratch created by this packup outside the kit (not deleted, per the no-rm rule)
`/tmp/yihou_chk_4db.diff` (a `git diff 600448ee5 4db3492a` written while checking b2 vs 4db3492a). Delete only with
the user's OK. Inside the kit: `parts/20_aklr_force_dispatch/results/nfs_snapshot_20261208/.raw_stream.txt` (transport
file; payload replaced by a one-line note after extraction).

## N9. The workspace kit README of part 18 is ahead of the commit
`yihou/dsv41_decode_kf_20261202/forge/gemm_preshuffle_bench/` has 4 modified tracked files and 2 untracked paths
(`parts/18_gemm_preshuffle_bench/patches/kit_git_status_at_pack.txt`); this packup copies them, it does not commit them.
