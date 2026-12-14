# 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-isl-500k-fraction-c48` from the original `kernel_profiling` task package (draft, historical).

## Purpose

Question: in a decode batch of fixed size, what does raising the share of very long (500K-token) requests do to
TPOT? Seven points sweep the 500K share of a C=48 batch from 0 % to 100 % (rest at 70K), GLM-5.2-MXFP4,
TP8 / EP1 / DP-attention, 8 GPUs, OSL 10000, EAGLE 5/6/1 with simulated acceptance 3.61, FP8 KV, CUDA graph on.
Tool: the internal (scheduler-free) decode bench, `--input-len-spec list:` heterogeneous batches
(handoff:tool-inprocess-step-bench, handoff:sweep-heterogeneous-isl-batch).

Transferability: [agnostic] for the design (shuffled order, deterministic gate, exact-grid batch, capacity
arithmetic, tenancy/JIT-lock guards, discarded worst-case warm-up); [arch:DSA/MLA+MTP] for the numbers.

Takeaway for a new model:
- TPOT rose monotonically with the 500K share, +11.04 % from 0 % to 100 % (10.4832 -> 11.6401 ms), and the run
  order was shuffled (50, 0, 83.3, 33.3, 100, 16.7, 66.7), so the ordering is the strong claim (1/5040 by chance).
- Magnitudes rest on one unplanned repeat (+0.124 %); no slope may be quoted; the cost is not attributed to a
  kernel (no profile was taken).
- This is a different node, batch size and long ISL from the C=64 / 300K table (handoff:sweep-isl-300k-fraction-c64);
  do not difference the two tables.
- Pick C so that every share is an exact whole number of requests per attention-DP rank (here 6 per rank, 1/6 grid).

## How to run

`items/command` is the desensitized driver (warm-up + series + per-point checks + table). Order of work:

1. Cheap checks before any GPU time (no GPU needed):
   - the bench has `--input-len-spec` (repo commit `bce29162` or later); run its unit tests
     (`python3 -m pytest tests -q`) and realize one spec offline:
     `parse_isl_spec('list:500000,500000,500000,70000,70000,70000').generate(6, 0)` -> the same list back.
   - capacity arithmetic (below) against the KV pool the bench reports (`#tokens:` in the log).
   - the model's `max_position_embeddings` (GLM-5.2: 1048576, which is why ISL 500000 is legal) and attention
     head count vs the requested attention kernel's gate (GLM-5.2: 64 heads per rank under DPA; FlyDSL sparse MLA
     needs 8 or 16 -> declines; the fallback, TileLang, is inferred from the dispatch code, proven only at TP8/DPA
     C256 by with_stack, handoff:profile-ep8-c256-decode).
2. Same image on the new node: transfer the image (`docker save | ssh | docker load`) and verify the digest equals
   the digest on the reference node. A rebuild re-clones and re-resolves pip and gives a different digest.
3. Per series start: no stale torch JIT lock (`find ${CONTAINER_HOME}/.cache/sglang/dsa_gfx950 -name lock` prints
   nothing); GPUs free (`rocm-smi --showpids` -> `No KFD PIDs currently running`).
4. Discarded warm-up at the worst-case point (100 %: longest ISL, largest reservation) on a fresh container: pays the
   cold AITER JIT cache (0 -> 1228 files) and fails capacity early. Never put it in the table.
5. The seven points in the shuffled order, one contiguous window, 60 s gap, before every point: wait for clean
   GPUs (poll up to 20 min, then stop the series), capture `rocm-smi --showpids` before/after.
6. After every point: ARG CHECK (read `config_<tag>.json` / `server_cli` back: batch 48, warmup 10, OSL 10000, both
   fusion flags, mem 0.85, max-running 48), acceptance gate, kernel identity grep, ISL-mix grep
   (`context_min` / `context_max` on iteration 1).
7. Build the table from `result_<tag>.json` (`effective_token_latency_ms_per_user`), check `monotone: True`.

Per-point spec (`local_batch_size` = 48 / dp 8 = 6; the spec describes one attention-DP rank; every rank gets the
same multiset in the same order):

| share | bench args |
|---|---|
| 0 % | `--input-len 70000` |
| 16.7 % | `--input-len-spec list:500000,70000,70000,70000,70000,70000` |
| 33.3 % | `--input-len-spec list:500000,500000,70000,70000,70000,70000` |
| 50 % | `--input-len-spec list:500000,500000,500000,70000,70000,70000` |
| 66.7 % | `--input-len-spec list:500000,500000,500000,500000,70000,70000` |
| 83.3 % | `--input-len-spec list:500000,500000,500000,500000,500000,70000` |
| 100 % | `--input-len 500000` |

Common args (keep on ONE line when interpolated into `ssh "..."`; see Watch out):
`--tp-size 8 --ep-size 1 --enable-dp-attention --batch-size 48 --max-running-requests 48 --output-len 10000 --accept-length 3.61 --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope --mem-fraction-static 0.85`

Validity gate (a point that misses it is a different run, not a slow run): `complete == True`,
`useful_output_tokens == C*OSL == 480000`, `verify_iterations == 2768`,
`realized_accept_length == 3.6134393063583814` bit-exact, resolved tp/ep/dp/dpa/local batch as requested,
driver exit 0. The gate is ISL-independent: acceptance is one scalar per iteration broadcast to the batch and all
requests share OSL, so every request finishes on the same iteration whatever its prefix (pack-up code read of the
bench's `spec_utils.py`; consistent with 2768 iterations at every ISL mix here).

Capacity math (per attention-DP rank, from `result_<tag>.json` `memory`):
`reserved_tokens_per_request = ceil64(ISL + OSL + speculative_reserve 12)` -> 500K: 510,016; 70K: 80,064.
Allocation is uniform-max (rows sized for `max(ISL)` of the rank batch; code read: `allocate_batch()` in
`bench/profile_decode.py` at `4676ec90` sizes every row with `max(args.input_lens)` before per-request truncation), so any point with one 500K request
reserves 6 x 510,016 = 3,060,096 tokens; the 0 % point reserves 6 x 80,064 = 480,384. KV pool = 3,471,936 tokens
at `--mem-fraction-static 0.85` (identical at all points) -> 88.1 % occupancy at the worst case; fits.
Decision rule before launching: worst-case reservation <= pool, else lower C or raise the memory fraction.

Decision rule on results: report ordering if the shuffled series is monotone; quote magnitudes only after a
3-4x repeat of one point in one window gives the noise floor on that host.

## Result

GLM-5.2-MXFP4, TP8 / EP1 / DPA, C=48 (6 per rank), OSL 10000, 2026-09-16, one node (<node-B>), single runs.
Evidence: experiment (copied from the pack-up result files). TPOT = `effective_token_latency_ms_per_user`;
tok/s = C*1000/TPOT is an identity, not a second measurement.

| 500K share | run order | 500K/rank | TPOT ms | vs 0 % | vs 16.7 % | step ms | tok/s | tok/s/GPU | reserved tok/rank | decode s | launch wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 % | 2nd | 0/6 | 10.4832 | — | -2.26 % | — | 4578.74 | 572.34 | 480,384 | 104.83 | 199 |
| 16.7 % | 6th | 1/6 | 10.7262 | +2.32 % | — | +0.2429 | 4475.04 | 559.38 | 3,060,096 | 107.26 | 202 |
| 33.3 % | 4th | 2/6 | 10.8161 | +3.18 % | +0.84 % | +0.0900 | 4437.81 | 554.73 | 3,060,096 | 108.16 | 202 |
| 50 % | 1st | 3/6 | 11.0756 | +5.65 % | +3.26 % | +0.2595 | 4333.85 | 541.73 | 3,060,096 | 110.76 | 206 |
| 66.7 % | 7th | 4/6 | 11.2255 | +7.08 % | +4.66 % | +0.1499 | 4275.96 | 534.50 | 3,060,096 | 112.26 | 207 |
| 83.3 % | 3rd | 5/6 | 11.3175 | +7.96 % | +5.51 % | +0.0920 | 4241.20 | 530.15 | 3,060,096 | 113.18 | 209 |
| 100 % | 5th | 6/6 | 11.6401 | +11.04 % | +8.52 % | +0.3226 | 4123.67 | 515.46 | 3,060,096 | 116.40 | 211 |

All seven: `complete=True`, 2768 verify iterations, accept 3.6134393063583814 exact, ARG CHECK ok, 14/14 tenancy
captures `No KFD PIDs currently running`, KV pool `#tokens: 3471936`, peak allocated 253,355,502,592 bytes
(236.0 GiB), FlyDSL declined x16 (the executed fallback is not logged; TileLang by the dispatch code; `Loading tilelang libs`
x8 is printed by every rank in every run and is not a marker), `target_graph_iterations` 2768.

Status per claim:

| claim | status | basis |
|---|---|---|
| TPOT monotone in the 500K share | established (ordering) | shuffled order, 7/7 in factor order; 1/5040 by chance |
| +11.04 % at 100 % vs 0 % | single-shot magnitude | one run per point |
| run-to-run spread on this host ~0.1 % | one datum | discarded warm-up (cold JIT) 11.6257 vs series 11.6401 ms, +0.124 %, zero differing config keys |
| trend among the six points with equal reservation (16.7-100 %) | monotone, +8.52 % | same `reserved_tokens` 3,060,096 |
| the mix really landed | verified 3 ways | `context_min/max` 70004/500004 on mixed points (min==max on uniform); elementwise reconciliation vs worker `new_seq_lens` every iteration; order-sensitive lens digest all-gathered across 8 ranks every iteration |
| where the cost goes | open | not profiled |
| step shape / slope | not established | steps alternate large/small (+0.243, +0.090, +0.260, +0.150, +0.092, +0.323) |

Correction to the pack-up README: it says the 0 % point reserves the same KV as the rest; the result files say the
pool size is the same (3,471,936) but the 0 % reservation is 480,384 vs 3,060,096 at the other six (the
pack-up's mission book names this as a known structural confound). The six equal-reservation points still form a
monotone trend (+8.52 %), which is the control.

Cost: launch wall 199-211 s per point (`load_pool_capture` ~59-60 s; decode 104.8-116.4 s) plus the 60 s gap;
the whole series ran 10:35:38-11:05:41 UTC (~30 min, driver console timestamps). Warm-up on the cold container
635 s. Getting to the first valid run on the new node took ~1 h 45 min (three failed warm-up attempts, 08:49-10:10
UTC: tenancy kill + stale JIT lock, see Watch out). Tables: `items/result/series_table.md`.

Not comparable: the C=64 / 300K series (handoff:sweep-isl-300k-fraction-c64) ran on another node at another C and
long ISL; its byte-identical repeat gap was 4.75 % vs 0.124 % here.

## Environment

See `items/env/environment.md`. Summary: one node, 8x MI355X, ROCm driver 6.14.14, ${IMAGE} (base SGLang
v0.5.18-rocm720-mi35x; team SGLang fork branch at `56fae0a51` + fork PRs #51 and #50, installed head `51f33fafb`;
aiter `2c71811b` unpatched; torch 2.9.1+rocm7.2.0; python 3.10.12). Bench harness bind-mounted from the bench repo
at `4676ec90` (has `--input-len-spec` from `bce29162`); result files record the bench's expected-commit field `pinned_sglang 402df1e1` (a harness pin, not the installed
head `51f33fafb`; their relation is not established here).
Model ${MODEL_DIR} (GLM-5.2-MXFP4, 408 GB, 282 shards, `index_topk` 2048, 64 attention heads).

## Watch out

- Simulated acceptance: the gate proves the same logical work ran, not output correctness. Synthetic KV prefix,
  no scheduler, no PD path: this is a decode-loop measurement, not serving.
- Requested != ran: `--dsa-decode-backend flydsl` declines with 64 local q heads (`q shape (6, 64, 576)` decode,
  `(36, 64, 576)` draft). Which fallback ran is not logged (TileLang inferred from the dispatch code; proven at
  TP8/DPA C256 by with_stack, handoff:profile-ep8-c256-decode). Grep every point for the decline.
- Shared host ignores Slurm: another user's TP8 job started on the GPUs in the same minute as the first warm-up and
  killed it (`The memory capacity is unbalanced. Some GPUs may be occupied by other processes`). The before-capture
  already showed a foreign PID; it was logged but not acted on. Block on tenancy before every point; a contended
  point still completes and passes the gate, so it is silently incomparable.
- Stale torch FileBaton lock: a run killed mid-JIT-compile left `.../dsa_gfx950/sglang_dsa_gfx950_gemv/lock`;
  `torch/utils/file_baton.py:50` waits with no timeout. Two runs hung ~28 min each after `Load weight begin`
  (8 ranks, CPU 0.3 %, VRAM summed over ranks frozen at 110.7 GiB in both runs, log frozen at 28675 bytes). Tell vs a slow silent graph capture:
  hang before capture, flat CPU. Diagnose with py-spy from a throwaway container sharing the PID namespace with
  `--cap-add SYS_PTRACE`. Remove only the exact printed path.
- `COMMON` across several lines inside `ssh "..."` turns newlines into remote command separators; in the earlier
  C=64 series four flags silently vanished and runs still came back complete and gate-passing. ARG CHECK catches it.
- `run_decode.sh` refuses an existing iteration dir: write tenancy captures to `logs/`, never pre-create it.
- `--max-running-requests 48` is mandatory with DPA: otherwise the per-rank ReqToTokenPool is undersized and the
  failure message talks about KV bytes.
- Never `tail` `runtime.log` (multi-MB single-line tqdm); monitor with `stat -c%s` and targeted `grep -ao`.
  `pkill -f` self-matches; kill by exact PID after checking `/proc/<pid>/cgroup`. Zombies under a `sleep infinity`
  PID 1 hold no GPU; `rocm-smi --showpids` is the cleanup check.
- The ratio column is reconciled bookkeeping, not a print of the GPU `seq_lens` array (only min/max/digest are
  logged). Residual risk: plan and worker wrong identically on all 8 ranks for 2768 iterations.

## Open directions

- Noise floor first (cheapest upgrade of every magnitude): 3-4 repeats of one point in one contiguous window.
- Attribution: profile (graph on) the 0 % and 100 % points; a profiled run is not a performance measurement. Before
  that, read the DSA decode path: the log line `[dense-decode] DSA dual-graph enabled ... dispatch on max_kv_len vs
  index_topk=2048` — both 70K and 500K are above 2048 so both should take the sparse path (code read pending: the
  source is in the image, not in a local checkout; `docker exec <c> grep -rn 'DSA dual-graph enabled'
  <site-packages>/sglang` locates the dispatch, then follow it with LSP/serena). Which kernel carries the cost is
  not established.
- Isolate reservation at the 0 % end: the bench has no knob to allocate 500K-sized rows while attending 70K; adding
  one (or a per-request allocation mode) would separate allocation size from attended length. The six
  equal-reservation points already show the trend without this confound.
- Flip conditions for a new model: a different attention kernel (FlyDSL engaging with attn-TP > 1, i.e. no DPA),
  a smaller `index_topk`-like window, or a model whose context cost is in dense attention could make the long-ISL
  cost much larger or ~0. A per-request allocator removes the uniform-max confound.
- Structural alternative if long-ISL requests dominate cost: route long requests to separate decode instances
  (length-aware routing) or DCP for long contexts (pdx:decode-dpa-vs-dcp).
- Searches: upstream sglang issues/PRs on DSA long-context decode and heterogeneous batch KV allocation; the team
  fork PRs #50/#51 baked into this image.

## Related

- handoff:sweep-isl-300k-fraction-c64 (sibling; not comparable), handoff:sweep-heterogeneous-isl-batch (the
  `--input-len-spec` feature and its F1-F4 findings), handoff:tool-inprocess-step-bench (the bench),
  handoff:decode-bench-tools-overview, handoff:kernel-profiling-overview, handoff:sweep-tp8-ep8-vs-ep1 (same TP8
  EP1 DPA layout, EP comparison).
- pdx:measurement-discipline, pdx:jit-cache-warmup, pdx:image-provenance, pdx:decode-kv-capacity,
  pdx:decode-step-anatomy, pdx:tools.

## Sources

- Pack-up "500K-fraction C48" (2026-09-16): README, REPRODUCE, environment, notes §1-8, mission book (capacity
  arithmetic), results/500k_fraction_series, results/isl_realization, evidence/key_log_lines,
  evidence/jit_baton_hang, scripts (series driver, warm-up), results/points/*/result + launch_status.
- Research group T7 atoms: T7-sweeps-500k-fraction-c48, -validity-gate, -shuffled-order, -tenancy-gate,
  -jit-baton-hang, -discarded-warmup, -flydsl-64head-fallback, -noise-floor, -long-isl-cost-unprofiled, -ops-traps.
