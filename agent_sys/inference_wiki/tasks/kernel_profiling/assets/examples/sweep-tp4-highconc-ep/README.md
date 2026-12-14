# TP4 / DP-attention high-concurrency decode sweep: EP off (ep1) vs EP on (ep4), C = 64 / 96 / 128 (+ C >= 160 infeasibility)

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `sweep-tp4-highconc-ep` from the original `kernel_profiling` task package (draft, historical).

## Purpose

An example `decode_bench_sweep`: extend a TP4 / DP-attention decode sweep from C=48 to high global
concurrency and measure **both** MoE layouts — expert parallelism off (`--ep-size 1`, plain TP MoE)
and on (`--ep-size 4`) — with the in-process, scheduler-free decode bench (tool 3,
`bench/profile_decode.py`, drives SGLang `TpModelWorker` + `EAGLEWorkerV2`; no HTTP server, no
Scheduler, no PD fake-input path). Model GLM-5.2-MXFP4 (MoE + DSA sparse attention + MLA + EAGLE MTP),
4x MI355X on one node, ISL 70000, OSL 10000, simulated acceptance 3.61.

Transferability: [arch:MoE] [arch:MTP] for the EP question; [agnostic] for the method (same-node
single-variable pairs, deterministic validity gate, pool-size model, measured infeasibility).

Takeaways for a new model (priors, not rules):

1. **A hidden 48-request cap, not memory, ends a speculative-decoding sweep at C=48.** The pinned SGLang
   resets `max_running_requests` to 48 when speculative decoding is on; the per-rank request pool is
   `max_running_requests // attn_dp_size` (12 slots at dp4). Pass `--max-running-requests <C>`
   (global) for every point above 48. A CPU-only probe of `ServerArgs` shows the resolved value in
   seconds.
2. **EP off was faster in every same-node pair, but the gap decays with concurrency**: -2.2/-2.5 % at
   C=64, -1.0/-1.7 % at C=96, -1.0/-0.5 % at C=128 (two nodes), after -13.3 % at C=4 and -6.1 % at
   C=48 in the prior sweep. At C=128 the delta is the same size as the measured node-to-node spread,
   so the C=128 magnitude is not resolved.
3. **TP4 cannot reach C >= 160 at ISL 70000** — every C=160 attempt failed (23 attempt dirs, 17 of them
   with `--max-running-requests`; KV check -> graph capture OOM -> NCCL calloc), and C >= 192 fails by arithmetic. Higher concurrency needs a different
   parallelism (e.g. TP8, see handoff:sweep-tp8-ep8-vs-ep1), which is a different curve.

What this sweep does not measure: serving behaviour (no scheduler), output correctness (simulated
acceptance), or *why* EP off is faster (no per-stage profile was taken).

## How to run

`items/command` is the full driver (placeholders, faithful to what ran). Ordered procedure:

**0. Cheap analysis before any GPU time (seconds to minutes, no GPU).**

| Question | Cheap check | What makes the GPU run unnecessary / decisive |
|---|---|---|
| Will the engine actually admit C requests? | CPU-only `ServerArgs.from_cli_args(...)` probe (see `items/command`, `probe_reqpool`) printing `max_running_requests`; read the per-rank pool sizing in the pinned `kv_cache_configurator.py` (`max_running_requests // attn_dp_size`) with LSP/serena | If it prints 48 with spec decoding on, every point > 48 will die in `alloc_req_slots` no matter the KV pool |
| Does C fit at all? | Arithmetic per rank: device bytes - target weights - draft weights = free; per-request KV = (ISL + OSL + slack) x KV bytes/token; local batch = C / attn_dp_size | If local_batch x KV/request > free, do not run it (here C >= 192) |
| Which mem-fraction gives the needed pool? | Two-point linear fit of pool tokens vs `--mem-fraction-static` from two `#tokens` log lines; write the prediction down before the run | A prediction that matches to the token (it did here) turns a later failure into a result, not a mis-sizing |
| Graph capture headroom | Read the draft-extend graph runner (`eagle_draft_extend_cuda_graph_runner.py`) and the indexer workspace (`aiter_paged_mqa_logits`) allocation size | A ~1 GiB contiguous workspace on top of a near-full pool predicts capture OOM |
| Prior art | `gh search issues/prs` in sgl-project/sglang for "max running requests reset speculative", "ep-size dp-attention decode" | An upstream change to the reset would remove step 1's trap |

**1. Node preflight.** Hold an allocation; confirm the node is free of foreign GPU work
(`docker ps` and `ls /sys/class/kfd/kfd/proc | wc -l` = 0); check no peer allocation shares the node.
Record versions from the container itself (`git -C /sglang rev-parse HEAD`, `git -C /aiter rev-parse HEAD`;
not the image `AITER_COMMIT` env var).

**2. Container.** Image pinned by digest (`${IMAGE}`), 4 GPUs (`HIP_VISIBLE_DEVICES=0,1,2,3`), persistent
`AITER_JIT_DIR` keyed to the image, env listed in `items/env/environment.md`.

**3. One arm, then the other, on the SAME node** (the single variable is `--ep-size`):

```
EP_SIZE=1 run_highconc 64:0.85 96:0.85 128:0.88   # EP off
EP_SIZE=4 run_highconc 64:0.85 96:0.85 128:0.88   # EP on
```

Points are `C:MEM_FRACTION`; mem-fraction is given per point on purpose (0.85 at C=64/96; 0.88 at
C=128 because 0.85 gives 2,436,864 pool tokens < 2,562,048 required). Per point the bench runs:

```
python3 bench/profile_decode.py --model-path ${MODEL_DIR} --result-dir <OUT> \
  --tp-size 4 --ep-size <1|4> --enable-dp-attention --batch-size <C> \
  --input-len 70000 --output-len 10000 --accept-length 3.61 \
  --warmup-steps 10 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope \
  --mem-fraction-static <MF> --max-running-requests <C>
```

EAGLE steps 5 / draft tokens 6 / topk 1, `--kv-cache-dtype fp8_e4m3`, DSA backends flydsl/flydsl/aiter
and `--moe-a2a-backend none` are fixed inside the harness's server CLI; the harness also derives
`--cuda-graph-bs-decode <C/4> --cuda-graph-max-bs-decode <C/4>` per point (one captured decode batch size
= the local batch). `--batch-size` and
`--max-running-requests` are GLOBAL (SGLang divides by attn_dp_size); C must divide by 4.
Each point goes through the per-point launcher (`run_decode.sh`), which refuses an existing
iteration dir, re-asserts allocation/image digest, snapshots git HEAD + diff + sha256 of bench code,
and writes `launch_status.json`.

**4. Replicate on a second node** (both arms again) to measure node-to-node spread.

**5. Collect with a gate, not a formatter** (`collect_highconc` in `items/command`): a row counts only
if `complete: true`, `useful_output_tokens == C x 10000`, `(batch, ISL, OSL)` as requested,
`(ep, tp, dp, dpa) == (ep, 4, 4, True)`, `launch_status.exit_code == 0`; plus the deterministic
`verify_iterations == 2768` and `realized_accept_length == 3.6134393063583814` (bit-exact). Exit
non-zero on any non-pass row.

**Measurement to read:** `effective_token_latency_ms_per_user` (TPOT) per point; EP delta =
(ep1 - ep4) / ep4 per same-node pair. `tok/s = C x 1000 / TPOT` is an identity — do not report it as
a second finding.

**Decision rule (guidance):** treat a same-node delta below the measured node-to-node spread (~1 %
here) as unresolved; a consistent sign across many pairs is the claimable part.

## Result

12/12 measured points pass the gate (41 attempt dirs in total: 14 pass incl. 2 allocator controls,
27 failures kept as evidence). Single runs per node; 2026-09-14; evidence class: experiment
(first-hand).

TP4 / DP-attention / ISL 70000 / OSL 10000 / accept 3.61:

| C | local batch | node | EP off TPOT ms | EP on TPOT ms | EP off tok/s | EP on tok/s | delta (off vs on) |
|---:|---:|---|---:|---:|---:|---:|---:|
| 64 | 16 | node-A | 17.5528 | 17.9472 | 3646.1 | 3566.0 | -2.198 % |
| 64 | 16 | node-B | 17.5190 | 17.9769 | 3653.2 | 3560.1 | -2.547 % |
| 96 | 24 | node-A | 21.9358 | 22.1619 | 4376.4 | 4331.8 | -1.020 % |
| 96 | 24 | node-B | 21.9994 | 22.3749 | 4363.7 | 4290.5 | -1.678 % |
| 128 | 32 | node-A | 25.5301 | 25.7811 | 5013.7 | 4964.9 | -0.973 % |
| 128 | 32 | node-B | 25.7918 | 25.9187 | 4962.8 | 4938.5 | -0.490 % |

Negative = EP off faster. Joined to the prior sweep (same method and node type, different node;
handoff:sweep-tp4-noep-dpa):

| C | 4 | 16 | 24 | 32 | 40 | 48 | 64 | 96 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EP off vs EP on | -13.32 % | -10.46 % | -7.79 % | -4.78 % | -5.82 % | -6.09 % | -2.2/-2.5 % | -1.0/-1.7 % | -1.0/-0.5 % |

**Noise floor measured by this sweep:**

| C | EP off node-to-node spread | EP on node-to-node spread |
|---:|---:|---:|
| 64 | 0.193 % | 0.165 % |
| 96 | 0.290 % | 0.961 % |
| 128 | 1.025 % | 0.534 % |

Within-node near-repeat (C=128 with vs without `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):
-0.265 % (node-A, ep1: 25.4625 vs 25.5301 ms) and +0.205 % (node-B, ep4: 25.9719 vs 25.9187 ms),
opposite signs — the allocator flag does not move the measurement; one-node repeatability ~0.2 %.

**KV tokens reserved per rank (both arms; `memory.reserved_tokens` = local batch x 80064, the requirement,
not the pool):** 1,281,024 (C=64), 1,921,536 (C=96), 2,562,048 (C=128). Pools actually allocated: 2,436,864
tokens at mf 0.85; 2,622,144 (ep1) / 2,602,432 (ep4) at mf 0.88. The `kv_pool_tokens` column in
`items/result/summary.csv` keeps the source's name but holds the reserved tokens.
Launch wall per point 261-397 s warm (decode window 175-260 s).

**Infeasible points (negative results):**

| C | how established | outcome |
|---:|---|---|
| 160 | 23 attempt dirs (17 with `--max-running-requests`, 6 pre-fix capped at 48), both arms, both nodes, mem-fraction 0.97 / 0.9735 / 0.974 / 0.9772 / 0.978 / 0.98 (+/- expandable_segments) | all failed (table below) |
| 192 / 224 / 256 / 288 | arithmetic: KV 170.7 / 199.2 / 227.6 / 256.1 GiB per rank vs 151.66 GiB free as stated (161.22 GiB by plain subtraction) | not run |

Per rank (as written in the pack-up): device 287.98 GiB, target weights 119.84 GiB, draft weights
6.92 GiB, "leaving 151.66 GiB". Note: the plain subtraction gives 161.22 GiB; the pack-up does not
itemize the ~9.56 GiB difference (not re-derived here). C >= 192 is over either figure;
KV 46.58 KiB/token; each request reserves 80064 tokens = 3.556 GiB; C=160 needs 3,202,560 tokens =
142.3 GiB (fits the KV alone, but not KV + capture + NCCL).

| mem-fraction | pool tokens (ep1 / ep4) | failure |
|---|---|---|
| 0.9700 | 3,177,984 / 3,158,336 | `KV capacity insufficient` (needs 3,202,560) |
| 0.9735 | below requirement | `KV capacity insufficient` |
| 0.9740 | 3,202,688 (margin 128 tokens) | node-B: capture OOM on a 22 MiB alloc; node-A: capture and bootstrap succeeded, then warmup died with NCCL `Failed to CUDA calloc 6291456 bytes` |
| 0.9772 | ~3,202,700 (ep4) | capture OOM |
| 0.9780 | 3,227,392 / 3,207,744 | capture OOM, 962 MiB block |
| 0.9800 (+/- expandable_segments) | 3,239,744 / 3,220,096 | capture OOM, 962 MiB block |

Attempt count: the pack-up text says "twelve attempts"; its own row table (`items/result/summary.csv`) has
23 C=160 attempt dirs — 6 pre-fix (no `--max-running-requests`, killed by the 48 cap or the KV check)
and 17 with the flag. The failure-mode table above is the pack-up's summary, not re-derived per dir.

The failure walks down the pipeline as the pool shrinks: KV check -> CUDA-graph capture
(`eagle_draft_extend_cuda_graph_runner.py:270` -> `aiter_paged_mqa_logits`, a 962 MiB contiguous
workspace) -> NCCL buffers. With expandable_segments, `reserved but unallocated` stayed at 1.36 GiB
and grew to 2.41 GiB at 0.978 (free memory 798 -> 698 MiB).

**Pool-size model:** a two-point linear fit (~6.18M tokens per 1.0 mem-fraction on a 287.98 GiB
device) predicted every later pool to the token: 2,622,144 / 3,177,984 / 3,220,096 / 3,239,744 /
3,202,688 — predictions were written before each run.

**What is claimable:** sign of the EP effect (EP off faster in 6/6 same-node pairs here and every
point of the prior sweep) and its decay with C. **Not claimable:** the C=128 magnitude (within node
spread), or any mechanism for the decay.

Full rows: `items/result/summary.csv`, `items/result/ep_delta_same_node.csv`,
`items/result/node_replication.csv`, machine-readable `items/result/summary.json`.

## Environment

See `items/env/environment.md`. In short: one node per run, 4 of 8 MI355X (gfx950, 287.98 GiB each),
image `${IMAGE}` pinned by digest (SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER checkout
`2c71811b32c8ce2e1266aedaec199df7d90f597d`, torch 2.9.1+rocm7.2.0, triton 3.7.0+amd.rocm7.2.0,
flydsl 0.3.2), model `${MODEL_DIR}` = GLM-5.2-MXFP4. No benchmark code was modified (one bench-code
hash across all 41 attempts).

## Watch out

- **`--max-running-requests` is mandatory above C=48 with speculative decoding.** Without it the run
  dies with `alloc_req_slots runs out of memory ... req_to_token_pool.available_size()=12, num_reqs=32`
  — the error text talks about memory, but the cause is the 48-request reset. The flag is global
  (pass C, not C/4). This retro-explains why the prior TP4 sweep stopped at C=48.
- **Same-node pairs only.** The arms were first launched one per node to overlap the cold JIT cost;
  that is a cross-node confound and was re-chained (`chain_opposite_arm`: wait for the running driver,
  then run the other arm on the same node).
- **Single runs.** Differences below ~1 % are within the measured node-to-node spread.
- **`tok/s = C x 1000 / TPOT` is an identity** in this harness — one number in two units.
- **Simulated acceptance, synthetic prefix, no scheduler** (`scheduler_used: false`,
  `synthetic_prefix: true`, `simulated_acceptance: true`; real weights, real MoE routing). Not a
  serving benchmark, not a correctness statement.
- **Cold first point:** ~14 min in `load_pool_capture` on a new node (AITER JIT cache per node, keyed
  to the image digest); capture is silent — do not kill a quiet point before ~30 min.
- **Never `tail` runtime.log** — multi-MB single-line tqdm bars killed a driver shell via host memory.
  Use `grep -c` / `wc -c`.
- **Capture success at a small request pool does not carry over.** A pre-fix C=160 point at mf 0.98
  (no `--max-running-requests`, so 12 request slots per rank) reached `allocate_batch` after graph
  capture with `avail mem=5.5 GB`; with `--max-running-requests 160` the same mf hit capture OOM on the
  962 MiB block. Observation from the raw log; the cause of the difference was not isolated.
- **`expandable_segments:True` is not a fix for the C=160 capture OOM** (fragmentation grew). If you try
  it, tag such points and run a control both ways (done here: `_xs` points).
- **`AITER_COMMIT` image env var is wrong** (says `d9e5ef7c...`, actual `/aiter` checkout `2c71811b...`).
- **Foreign GPU work on shared nodes**: a foreign container with a live multi-node training job was found
  on one node at setup; it was cleared only after the owner situation was confirmed (`docker stop`,
  never `rm`). Check `docker ps` and the KFD process count before the first point.
- **Do not edit a driver script that waiting shells are still executing** (bash reads scripts
  incrementally) — the allocator variant was a separate copy of the launcher with a `DOCKER_ENV`
  injection, validated per entry and recorded per run.
- `nproc` inside a job-cgroup shell returns 1; it is not the core count.
- Verification in this sweep was single-reviewer (the monitoring teammate agents died).

## Open directions

- **Not isolated: why the EP-off advantage decays.** "A fixed per-step expert-dispatch cost amortised
  over a larger local batch" is a hypothesis only. Cheap analysis first: a kernel profile of one ep1
  and one ep4 point at C=16 and C=128 (handoff:profile-ep8-c256-decode shows the method), splitting
  MoE GEMM, dispatch/combine/all-reduce and attention per phase (draft / verify / extend). If the
  ep4 overhead is a constant per-step communication term, the curves should converge further at larger
  local batch — testable at TP8 (handoff:sweep-tp8-ep8-vs-ep1, where EP1 also won 9/10 points with a
  sign flip at C=224).
- **Not done: repeats at C=96/128.** 3-4 repeats per arm on one node (ABBA order) would separate
  "EP off ~1 % faster" from "no difference".
- **Flip conditions on a new model:** more experts per token / larger expert count (EP's memory and
  per-GPU expert-weight benefit grows), a real all-to-all backend (`--moe-a2a-backend` other than
  none, e.g. DeepEP/MoRI) instead of the TP-style EP here, shorter ISL (KV no longer the limit, so the
  memory freed by EP could buy concurrency), or a different MoE kernel (MXFP4 here) could all change
  the sign. GLM-5.2 numbers are priors.
- **Structural alternatives when TP4 runs out of memory:** TP8 / DPA (halves per-rank weights and
  local batch), DCP for decode (shards KV across ranks; see pdx:decode-dpa-vs-dcp), FP8 / smaller
  draft weights, or reducing the ~1 GiB `aiter_paged_mqa_logits` capture workspace / fewer captured
  graph batch sizes (pdx:decode-max-running-graph-bs) to open a C=160 window.
- **Serving check:** the bench excludes scheduling; confirm the EP choice on the live PD server at the
  production concurrency (pdx:concurrency-sweep, pdx:deployment-shape) before adopting it.
- **Upstream searches:** sglang issues/PRs on the speculative-decoding `max_running_requests` reset and
  on `--ep-size` with `--enable-dp-attention` decode performance.

## Related

- handoff:tool-inprocess-step-bench — the bench used here (tool 3).
- handoff:decode-bench-tools-overview — which tool answers which question.
- handoff:sweep-tp4-noep-dpa — the prior TP4 EP1/DPA sweep (C=4..48) joined above.
- handoff:sweep-tp4-ep4-dpa — TP4 EP4 DPA off vs on (C=4..24).
- handoff:sweep-tp8-ep8-vs-ep1 — the TP8 continuation (C=48..320).
- handoff:profile-ep8-c256-decode — kernel-profile method for attributing the EP delta.
- pdx:decode-max-running-graph-bs, pdx:decode-kv-capacity, pdx:memory — admission cap, KV capacity.
- pdx:measurement-discipline, pdx:sim-acceptance-waiver — single variable, noise, simulated acceptance.
- pdx:jit-cache-warmup, pdx:node-preflight, pdx:shell-harness-traps, pdx:image-provenance — operational traps.
- pdx:tools, pdx:kernels.

## Sources

- Pack-up "TP4 high-concurrency EP sweep" (2026-09-14): README, REPRODUCE, environment, notes,
  results/report, results CSVs, scripts (run_highconc, run_highconc_xs, chain_opposite_arm,
  chain_runner, probe_reqpool, collect_highconc), patches/README + launcher env diff.
- Pack-up "TP4 no-EP DPA sweep" (2026-09-11): prior C=4..48 deltas.
- Research group T7 notes and atoms (T7-sweeps-tp4-highconc-ep, -max-running-requests-cap,
  -tp4-c160-infeasible, -pool-size-model, -expandable-segments-control, -noise-floor,
  -same-node-pairs, -cold-first-point, -ops-traps, -aiter-commit-env-lies, -validity-gate,
  -run-decode-launcher).
