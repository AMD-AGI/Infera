# 500K-ISL fraction sweep at C=48 (TP8 / EP1 / DP-attention) with the in-process decode bench

Completed diagnostic/reproduction procedure and selected observed outputs.

Question: in a decode batch of fixed size, what does raising the share of very long (500K-token) requests do to TPOT? Seven points sweep the 500K share of a C=48 batch from 0 % to 100 % (rest at 70K), GLM-5.2-MXFP4, TP8 / EP1 / DP-attention, 8 GPUs, OSL 10000, EAGLE 5/6/1 with simulated acceptance 3.61, FP8 KV, CUDA graph on. Tool: the internal (scheduler-free) decode bench, `--input-len-spec list:` heterogeneous batches (handoff:tool-inprocess-step-bench, handoff:sweep-heterogeneous-isl-batch).

Transferability: [agnostic] for the design (shuffled order, deterministic gate, exact-grid batch, capacity arithmetic, tenancy/JIT-lock guards, discarded worst-case warm-up); [arch:DSA/MLA+MTP] for the numbers.

Takeaway for a new model: - TPOT rose monotonically with the 500K share, +11.04 % from 0 % to 100 % (10.4832 -> 11.6401 ms), and the run order was shuffled (50, 0, 83.3, 33.3, 100, 16.7, 66.7), so the ordering is the strong claim (1/5040 by chance). - Magnitudes rest on one unplanned repeat (+0.124 %); no slope may be quoted; the cost is not attributed to a kernel (no profile was taken). - This is a different node, batch size and long ISL from the C=64 / 300K table (handoff:sweep-isl-300k-fraction-c64); do not difference the two tables. - Pick C so that every share is an exact whole number of requests per attention-DP rank (here 6 per rank, 1/6 grid).

## Source and conditions

Original recorded handoff: `sweep-isl-500k-fraction-c48`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| 0 % (order 2) | 10.4832 | 10.4832 |
| 16.7 % (order 6) | 10.7262 | 10.4832 |
| 33.3 % (order 4) | 10.8161 | 10.4832 |
| 50 % (order 1) | 11.0756 | 10.4832 |
| 66.7 % (order 7) | 11.2255 | 10.4832 |
| 83.3 % (order 3) | 11.3175 | 10.4832 |
| 100 % (order 5) | 11.6401 | 10.4832 |
| warm-up repeat of 100 % (discarded, cold JIT) | 11.6257 | 11.6401 |

## Procedure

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

## Watch out

1. Keep COMMON on one line inside a quoted SSH command. Verify the resolved server arguments and realized acceptance before comparing points.
2. Confirm the sparse backend accepted the local head count and reserve KV for the 500K tail. Use an idle node and isolate compile caches for the sweep.
