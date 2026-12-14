# Tool 3: in-process whole-step decode bench (TpModelWorker + EAGLEWorkerV2, synthetic KV, simulated acceptance)

## Purpose

A scheduler-free benchmark and profiler for **steady-state speculative decode** of one model. A plain
Python driver (`bench/profile_decode.py`) builds the engine's own target `TpModelWorker` and MTP
`EAGLEWorkerV2` on every TP rank (it spawns its own ranks with `torch.multiprocessing.spawn`), fills
the KV pools with physically valid random data, and calls `worker.forward_batch_generation(batch)` in
a loop on one fixed `ScheduleBatch`. No Scheduler, no HTTP server, no PD transfer path. The tool's
README states ~6 min per data point instead of a full server bring-up; the measured fixed cost depends
on the JIT cache (TP4 C4 `load_pool_capture` 823.9 s cold vs 62.2 s warm, decode 62.46 s).

It answers: **"what does one full speculative decode iteration (draft -> target verify -> draft
extend) cost at batch C and context L on this topology, and which kernels make it up?"** It does not
answer serving throughput, TTFT, scheduling, KV transfer, or output correctness.

Transferability: [arch:MTP] [arch:MLA] [arch:DSA] for the code as written (GLM-5.2-MXFP4, SGLang
402df1e1); the method (drive the engine's worker objects, make every synthetic part explicit, gate on a
deterministic quantity, count the fast path) is [agnostic].

What is real vs synthetic (code read of `profile_decode.py`, recorded in every rank JSON as
`synthetic_prefix`, `simulated_acceptance`, `real_model_weights`, `real_moe_routing`, `scheduler_used`):

| real | synthetic |
|---|---|
| model weights (dummy load format is not used; the run asserts non-dummy weights) | prefix KV contents: random finite FP8 bytes, not a real prefill |
| MoE routing (the uniform-router override of the teammate's per-op tool was deliberately NOT copied) | DSA index keys (random bytes) and FP32 scales (uniform [0.5, 2.0]) |
| attention / MoE / GEMM / comm kernels and their backend selection | acceptance length (`SGLANG_SIMULATE_ACC_LEN`, one broadcast scalar per iteration) |
| EAGLE draft, target verify, draft extend; CUDA-graph capture and replay | request arrival / batching policy: none, the batch is fixed for the whole run |

Takeaway for a new model: if the model uses speculative decoding, benchmark the **whole speculative
iteration** through the engine's own worker objects. Multiplying plain-decode throughput by the
acceptance length was explicitly rejected in the 09-09 design (3.61 is bonus-inclusive accepted tokens
per iteration, and a plain-decode replay executes no draft or draft-extend). The later C256 EP8 profile
of this tool measured the share that shortcut would drop: draft + draft-extend ~10 % of DeviceTimer GPU
time (target_verify 90.1 % / eagle_draft 6.0 % / eagle_draft_extend 4.0 %; one GLM-5.2 point, not a
transferable constant).

## Interface

Code: `items/codes/sglang_decode_internal_bench/` (desensitized copy of the tool at commit `bce29162`,
2026-09-15) and `items/codes/patches/port_sglang_a9fb1c3238.patch` (the 2026-10-08 port). Repository
pointer, file map and renames: `items/codes/POINTER.md`.

### Entry point and CLI (`bench/profile_decode.py`)

Run with plain `python3` inside the pinned container; `main()` raises if `WORLD_SIZE != 1` (never
torchrun). `--help` needs only the standard library. Any flag not listed passes through to SGLang
`ServerArgs`.

| flag | default | meaning |
|---|---|---|
| `--model-path`, `--result-dir` | required | weights; output dir (one per point) |
| `--batch-size` | 16 | GLOBAL concurrency C. With DPA, local batch = C / dp and must divide |
| `--input-len` | 70000 | uniform ISL; mutually exclusive with `--input-len-spec` |
| `--input-len-spec` | none | `uniform:N`, `bimodal:A,B,ratio`, `normal:mean,std[,lo,hi]`, `list:a,b,...` / `list:@file`; describes ONE DP rank's local batch |
| `--output-len` | 10000 | useful emitted tokens per request |
| `--accept-length` | 3.61 | expected bonus-inclusive accepted tokens per iteration, bounded to [1, 6] for draft=6 |
| `--accept-method` | match-expected | or `multinomial` |
| `--accept-token-mode` | real-draft-token | or `fixed` |
| `--tp-size` / `--ep-size` / `--enable-dp-attention` | 8 / 1 / off | DPA on => dp = tp, attn_tp = 1; EP must divide TP |
| `--warmup-steps` | 3 (10 in every published sweep) | untimed full speculative iterations |
| `--max-steps` | 0 | 0 = full OSL; N > 0 = smoke run (`complete=false`, not representative) |
| `--disable-cuda-graph` | off | eager diagnosis |
| `--seed` | 1234 | drives KV init, acceptance coins, ISL generator |
| `--profile`, `--profile-start-step`, `--profile-num-steps`, `--profile-ranks` | off | torch.profiler window over measured iterations + DeviceTimer |
| `--enable-profile-cuda-graph` (+ `--profile-graph-capture-trace`) | off | capture-time kernel inventory (not timing) |

Flags the bench OWNS (`server_cli` raises if the user passes them): `--dp-size --ep-size --tp-size
--enable-dp-attention --moe-a2a-backend --cuda-graph-bs-decode --cuda-graph-max-bs-decode`. Defaults
it injects unless overridden: EAGLE steps 5 / draft tokens 6 / topk 1, `--kv-cache-dtype fp8_e4m3`,
`--dsa-decode-backend flydsl --dsa-prefill-backend flydsl --dsa-topk-backend aiter`,
`--cuda-graph-bs-decode = --cuda-graph-max-bs-decode = local batch` (exactly one graph per runner),
`--moe-a2a-backend none`, `--disable-radix-cache --skip-tokenizer-init --disable-overlap-schedule
--trust-remote-code`, `--random-seed`.

### Runners (`scripts/`)

| script | what it does |
|---|---|
| `create_container.sh` | pinned image by digest, `owner` label, read-only model mount, four host fixes (see Bugs), image-keyed `AITER_JIT_DIR`, container env `SGLANG_OPT_USE_TOPK_V2=false AITER_USE_FLYDSL_MOE_SORTING=1 SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1 SGLANG_TIMEOUT_KEEP_ALIVE=900` |
| `run_decode.sh [--dry-run] NAME <bench args>` | one point; asserts container image digest + owner; refuses an existing iteration dir; snapshots `command.txt source_provenance.txt code_hashes.sha256 bench_snapshot/ container-inspect.json`; writes `launch_status.json` (exit code, wall s) |
| `run_profile.sh [--dry-run] NAME` | one profiled point; env knobs `CONC ISL OSL ACCEPT MEMFRAC WARMUP EP_SIZE MAX_STEPS PROFILE_START PROFILE_NUM PROFILE_RANKS GRAPH=on|off CAPTURE_PROFILE`; writes `launch_started.json` BEFORE launch and `is_performance_measurement:false` |
| `verify_point.py <iter dir>` / `collect_sweep.py <iterations> --output summary.csv` | gates (exit non-zero on any failure): complete, `useful == C*OSL`, OSL, ISL (or `--expect-heterogeneous`), realized accept == expected constant, topology, exit code |
| `sweeps/run_tp8_ep8_dpa.sh C...`, `sweeps/run_tp8_ep1_dpa.sh C...` | the published EP8 / EP1 sweeps (single-variable pair) |
| `graph_visibility_probe.py --mode eager|graph` | model-free 3-kernel hipGraph probe: does torch.profiler see kernels inside a replayed graph (seconds, one GPU) |
| `equivalence_smoke.sh` | proves `--profile` absent => byte-compatible with a pristine pre-feature copy (`PRISTINE=...`) |

Tests: `tests/` (CPU only, `python3 -m pytest tests -q`): 60 passed + 40 subtests at `bce29162`
(re-run on the desensitized copy for this handoff: `60 passed, 40 subtests passed in 0.43s`).

### Outputs per point (`<WS>/iterations/<name>/`)

`result_kb.json` (global aggregate, rank 0), `rank_N_kb.json`, `steps_kb.jsonl` (per-iteration
seconds, accept lens, `target_graph`), `config_kb.json` (resolved bench args + full `server_cli`),
provenance files above, `runtime.log`, and with `--profile`: `profile/*.trace.json.gz`,
`top_ops_rank_N_kb.{json,txt}`, `device_timer_rank_N_kb.json`, `profile_meta_kb.json`. (The
original files carry a personal suffix instead of `_kb`; renamed in this copy only.)

Key result fields: `tpot_ms`, `output_tokens_per_second(_per_gpu)`, `realized_accept_length`,
`verify_iterations`, `useful_output_tokens`, `terminal_extra_tokens`, `graph_execution_counts`
(target / draft / draft_extend), `target_graph_iterations`, `phase_seconds`
(`load_pool_capture`, `physical_initialization`, `bootstrap`, `warmup_and_reset`, `decode`),
`memory` (reserved tokens, initialized bytes), `target_backend` / `draft_backend`.

### Typical commands (placeholders for paths)

Set `WS` before creating the container. The creator binds the resolved
`$WS/iterations` path (or `OUTPUT_ROOT` if set) at the same path in the
container, unless the existing tool bind already covers it. Keep the same
output setting for the runners. Both runners check the writable bind and
reserve the iteration directory with a single exclusive `mkdir`. Use a fresh
iteration name for each retry.

Both launchers require host Python 3 for exclusive directory creation.
Both launchers run the benchmark from the reserved iteration’s `bench_snapshot/`
and hash that copy. `BENCH_ROOT` can select another local source without an
additional container mount. Staged and standalone copies work without Git. Set `TOOL3_SOURCE_CHECKOUT` to the root of the checkout that
tracks the selected `bench/profile_decode.py` to also emit `git_head.txt`
and `code.diff`. The diff is scoped to the selected `bench/` and compares
staged and working-tree changes with HEAD. Use the bench snapshot as the
actual code record in both modes.

The default AITER table cache uses the full local Docker image ID and a
completion stamp. Extraction requires `flock` on the host and reuses a
completed cache for that image. `AITER_CONFIGS` may point to an existing
prepared table directory when intentionally comparing custom configs. Record
that override with the run. The launch fixes preserve the measured archive.

```bash
mkdir -p "$WORK/my_sweep"
cd "$WORK/my_sweep"
export WS="$(pwd -P)"
bash "$TOOL/scripts/create_container.sh"                 # once: CONTAINER=kb-... IMAGE=sha256:... MODEL_DIR=... HOST_SCRATCH=...
bash ${TOOL}/scripts/run_decode.sh --dry-run tp8_ep1_c256 --tp-size 8 --ep-size 1 \
  --enable-dp-attention --batch-size 256 --max-running-requests 256 \
  --input-len 70000 --output-len 10000 --accept-length 3.61 --warmup-steps 10 \
  --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope --mem-fraction-static 0.85
# drop --dry-run to run; then gate it:
python3 ${TOOL}/scripts/verify_point.py iterations/tp8_ep1_c256 --expect-ep 1
MAX_STEPS=0 PROFILE_START=1384 PROFILE_NUM=10 bash ${TOOL}/scripts/run_profile.sh p_ep8_c256_graphon
python3 ${TOOL}/scripts/collect_sweep.py iterations --output summary.csv; echo exit=$?
setsid nohup bash ${TOOL}/scripts/sweeps/run_tp8_ep8_dpa.sh 48 64 96 128 > logs/sweep.log 2>&1 &
```

Metric identities (state them in every report): `TPOT_ms = elapsed * 1000 * C / useful_tokens`,
`tok/s = useful / elapsed`, so `tok/s = C * 1000 / TPOT` (one measurement in two units). `elapsed` is
the max over ranks; under DPA one representative rank per DP replica is summed. Internal TPOT
(full-loop amortized) is not the client TPOT `(latency - TTFT) / (OSL - 1)` of a serving benchmark.

## Boundary

| covered | not covered (by design or not built) |
|---|---|
| target verify + draft + draft-extend kernels, CUDA graphs, real routing, TP/EP/DPA collectives within one node | Scheduler, overlap schedule, admission, retraction, request churn, HTTP / tokenizer / detokenizer |
| fixed batch C, uniform or heterogeneous ISL (same multiset per DP rank) | prefill cost (bootstrap is ONE token), KV transfer, PD, HiCache / offload (all synthetic KV resident) |
| simulated acceptance (one broadcast scalar per iteration: every request progresses identically) | per-request acceptance heterogeneity; real acceptance; output correctness |
| torch.profiler kernel table (graph ON and OFF), DeviceTimer stage split, capture inventory | multi-node, PP, DCP, CP, MoE-DP, deepep / a2a backends (`main()` asserts PP/CP/DCP/MoE-DP = 1, single node, `moe-a2a none`) |
| one SGLang tree per copy (402df1e1; a9fb1c3238 via the port patch) | statistically realistic KV values: DSA top-k selection on random keys may differ from real prompts |

Timing boundary (verbatim from the rank JSON): "complete internal speculative loop + synchronization
+ bookkeeping; excludes bootstrap/warmup/load/capture". The per-iteration cross-rank progress
all_gather is INSIDE the timed loop. Terminal over-compute is paid but not counted (`terminal_extra_tokens`).

### Equivalence evidence against the real server

| check | setup | result | status |
|---|---|---|---|
| Reverse validation vs a fake-input decode SERVER (the real SGLang decode server with fake KV handoff, see handoff:tool-fake-input-decode) | TP4 / EP4 / DP1 DPA-off, ISL 70000 / OSL 10000, sim accept 3.61; server: 128 measured requests after 16 warmups, native client TPOT; internal: one fixed batch | mean TPOT server vs internal: C4 7.6103 vs 6.1505 ms (+23.74 %), C8 9.8014 vs 7.9991 (+22.53 %), C16 10.3368 vs 10.2861 (+0.49 %), C20 11.5842 vs 11.6671 (-0.71 %), C24 12.5123 vs 12.6322 (-0.95 %) | within 1 % at C16-C24; C4/C8 gap root cause OPEN |
| Server throughput at C20/C24 | same | -6.93 % / -7.40 % aggregate tok/s; server effective concurrency 18.50 / 22.03 (128 requests do not divide by 20/24) | tail/occupancy contribution is evidenced, not a controlled decomposition |
| Forward check vs the fake server (C16/C32, ISL 10000 / OSL 500, TP4/EP4/DP1) | internal one wave: C16 9.274666 ms, C32 11.940066 ms (realized accept 3.683824); fake server: C16 mean decode TPOT 9.58088 ms (wave median 8.88165), C32 13.00737 (wave median 11.73330) | not an aligned comparison (waves vs one batch); superseded by the reverse sweep above | info |
| Numerical path check (`bench/check_compare_paths.py`) | graph / graph_repeat / eager / eager_repeat, 2 steps from identical fake initial state | accept and seq lengths match; bonus/topk IDs differ; hidden rel-L2 ~0.807 / 1.049; repeated graph and repeated eager also differ | OPEN (stopped by user); execution success != numerical equivalence |
| DPA-on server comparison | server stalled at warmup | never completed | OPEN (paused by user) |

Confounds recorded with the reverse validation: server and internal runs were on different nodes
(between-node noise up to ~1.0 % measured later), and the C20 server start overlapped an unrelated
workload that was then stopped (server KV capacity 3,246,912 tokens vs 2,860,160 in the other points).
Prefix KV, proposal state and page history differ between the two sides by construction.
Both sides of the reverse validation configured FlyDSL; logs at C20/C24 showed FlyDSL sparse MLA
declining verify rows 120/144 (supported 1..96), the same fallback the internal bench takes.

## Build history (2026-09-09 .. 2026-10-08)

| date | step | evidence class |
|---|---|---|
| 09-09 | Design: wrapper around the pinned `TpModelWorker` + `EAGLEWorkerV2`, inspired by the teammate's per-op tool (fixed-context, no MTP) plus the optimized serving stack of a prior pack-up. SGLang `402df1e1e453e1e85ec0f5ac4052d36598cc691a`, AITER `2c71811b32c8ce2e1266aedaec199df7d90f597d`, torch 2.9.1+rocm7.2.0, triton 3.7.0, FlyDSL 0.3.2. Built by our own agent team: the session leader owned environment and GPU runs, an agent teammate in the same session owned bench code + CPU tests (our work, first-hand). | design doc |
| 09-09 | Bring-up ladder: 000 research -> 001 environment (image archive hash, zstd test, load; containerd storage measured from a read-only host mount, not the namespace df) -> 002 eager smoke (bs16 / ISL1024 / OSL16 / 2 steps, PASS, 99.52 s incl. first-use JIT) -> 003 graph smoke (ISL1024 / OSL32 / warmup 3 / 4 steps, graph executes 4/4/4) -> 004 long-context smoke (ISL 70000, 16 steps, 1,281,024 slots, 16/16/16) -> 005 full target -> 006 bounded repeat. Sources frozen and hashed during each GPU run. | experiment |
| 09-09 | **Full target 005**: TP8, C16, ISL 70000, OSL 10000: 160000 useful tokens, 2768 iterations, 78.174991 s, 2046.690351 tok/s, 7.817499 ms/user, mean iteration 28.239905 ms, realized accept 3.613439306, graph executes 2768/2768/2768, 32 terminal extra tokens excluded, peak allocated ~237.65 GiB/rank. Repeat 006 (256 steps): -0.034756 % vs the matched first-256-step segment of 005. | experiment |
| 09-10 | Code into git ("fast script backup", `4d982fa0`). The agent teammate added the DPA + EP topology module (`bench/topology.py`: DPA => dp = tp, local batch = C/dp, per-rank `ParallelState` kwargs, replica-aware aggregation). TP4/EP4 DPA sweep. | code-read |
| 09-10 | Forward validation vs fake-input server (C16/C32, 10k/500) via `bench/compare_server.py` (fixed waves, optional fake-server-style zero KV + one-hot draft state); then reverse validation at 70k/10k C4-C24 DPA-off (table above). | experiment |
| 09-11 | EP1 + DPA ran first attempt with no source change (C4 complete, accept 3.6134393063583814). | experiment |
| 09-14 | High concurrency: found the 48-request speculative cap (`--max-running-requests` mandatory), the TP4 memory wall at C=160. TP8 EP8 vs EP1 sweep C48-C320. | experiment |
| 09-14/15 | Profiling added (`bench/profiling_ext.py`, commit `23f472d2`): torch.profiler window + DeviceTimer + capture inventory; model-free graph visibility probe; C256 EP8 graph ON/OFF profiles. | experiment |
| 09-15 | Consolidated three divergent copies into one tool dir (`fd063cab`; copies differed by 85 / 61 / 119 lines in create_container / run_decode / collect_sweep, the oldest lacked the host fixes). Workspace 695 MB -> 27 MB by moving caches and per-step traces off-repo. 26 tests. | code-read |
| 09-15 | Used to evaluate fork PRs #51 / #50 / #54 of the team's GLM-5.2 SGLang fork (not sgl-project/sglang) at TP8 / EP1 / C256 (see handoff:profile-pr51-50-54-c256). | experiment |
| 09-15 | Heterogeneous ISL (`--input-len-spec`, `bench/isl_spec.py`, commit `bce29162`); 60 tests + 40 subtests; uniform run still bit-identical (3.6134393063583814, 2768). | experiment |
| 09-16 | ISL-share sweeps: 300K share at C64 (+6.61 % TPOT 0 -> 100 %), 500K share at C48 (+11.04 %). | experiment |
| 10-08 | Forked at `bce29162` and ported to SGLang `a9fb1c3238` (v0.5.19-based) for the decode-side shape study: API hunks + replay-gate rename (patch in items/codes/patches), opt-in shape capture, DeviceTimer per-call samples, `--eager-window` (the last two untested). | read from that study's handoff and diff; not re-run for this handoff |

## Design decisions (and why)

1. **Drive the worker objects, in the scheduler's order.** `create_workers()` mirrors the pinned
   `scheduler.py:956-991`: `set_global_server_args_for_scheduler`, `initialize_moe/fp8/fp4` configs,
   `ParallelState` from the topology, `TpModelWorker`, `EAGLEWorkerV2(target)`,
   `target.alloc_memory_pool()`, draft `alloc_memory_pool` sharing the target's `req_to_token_pool` and
   allocator, `init_attention_backends` on both, `init_cuda_graphs` on both, optional startup
   weight-load overlap. Read the pinned source, not latest main.
2. **`ScheduleBatch` as a data container only.** `prepare_synthetic_inputs_for_latency_test` +
   `ScheduleBatch.init_new` + `prepare_for_extend()` for allocation and page mapping only (no model
   prefill). Every row reserves `ceil_page(ISL + OSL + reserve)` ONCE; reserve =
   `get_alloc_reserve_per_decode()` = `2 * max(topk * steps, draft_tokens)` = 12 for EAGLE 5/6/1 (80064
   tokens/request at 70000/10000), so speculative `prepare_for_decode` never allocates or recycles a
   live page. Checks allocator capacity, `req_to_token` row width and model `context_len` up front.
3. **Synthetic but physical KV.** `initialize_kv()` writes every target and draft `kv_buffer` (1-byte
   buffers: uint8 uniform in [0, 0x7C), i.e. finite e4m3; others uniform [-1, 1]) and every DSA
   `index_k_with_scale_buffer` (`page_size * index_head_dim` key bytes random, trailing FP32 scales
   uniform [0.5, 2.0]); it refuses a pool without index buffers ("metadata-only KV").
   `validate_kv_layout` asserts the raw MLA nope+rope layout (`kv_cache_dim == kv_lora_rank +
   qk_rope_head_dim`). TP4 initialized 108.26 GB per rank at every C (pool sized by mem fraction).
4. **One-token untimed bootstrap** (target + draft EXTEND of the last prompt token over the populated
   prefix, per-row `out_cache_loc` gather) to obtain a valid draft recurrent state
   (`hidden_states / topk_p / topk_index / bonus_tokens`, asserted finite and shaped [local batch]).
   Zero-request idle input was rejected as a substitute.
5. **Warmup, then reset.** N warmup speculative iterations, then bootstrap again so the measured loop
   starts at exactly ISL; then `torch.manual_seed(seed)` + barrier.
6. **Simulated acceptance via the engine's own hook, set before import.**
   `envs.SGLANG_SIMULATE_ACC_LEN / _METHOD / _TOKEN_MODE .set()` before `spec_utils` is imported (its
   constants are import-time), in the parent and in each rank. Upstream draws ONE scalar per iteration
   and broadcasts it; at 3.61 `match-expected` picks 3 or 4 with p 0.39 / 0.61 (C16 full run: 17120
   request-iterations of 3 and 27168 of 4).
7. **Determinism is the product.** Because of (6) and a reseeded CPU RNG, `realized_accept_length` and
   `verify_iterations` are pure functions of (accept, OSL, seed): **3.6134393063583814 with 2768
   iterations** at OSL 10000 / accept 3.61 on all 20 TP8 sweep points and both full profiling runs.
   Every point is gated on bit-equality; a mismatch means a different run, not a slow one.
8. **Cross-rank progress check every iteration.** Each rank all-gathers a 7-int signature
   `[valid, iteration, n, digest(prev_lens), accept0, digest(new_lens), complete]` (order-sensitive
   rolling digest mod 2^61-1; replaced an element-0 comparison when ISL became heterogeneous) and all
   must agree; locally `new = prev + accept` elementwise and committed <= allocated. Invalid local
   state is ENCODED, never raised before the collective (a raise would hang the other ranks).
9. **Count the fast path.** `count_graph_executions` wraps `runner.execute` of the target
   `decode_cuda_graph_runner`, draft `cuda_graph_runner` and `cuda_graph_runner_for_draft_extend`
   after capture; counts go into every rank JSON. Availability of a captured graph is not evidence of
   replay (this caught the silent eager fallback in the 10-08 port).
10. **Topology in a CPU-only, unit-tested module.** `DecodeTopology(tp, ep, C, dpa)`: dp = tp if DPA;
    local = C/dp; attn_tp = tp/dp; `moe_ep_rank = rank // (tp/ep)`; request ids offset by attn-dp rank.
    `prepare_dp_metadata` sets `global_num_tokens = [local] * dp` in BASE request counts (ForwardBatch
    scales them for draft / verify / extend itself). `main()` re-asserts the resolved topology.
11. **Heterogeneous ISL, Plan 1 (user choice).** Every DP rank gets the SAME ISL multiset in the SAME
    order, resolved once in the parent and pickled to the ranks, so the cross-rank check survives
    (Plan 2, an uneven global split, would have required deleting it). Private `random.Random(seed)` so
    the acceptance coin stream is untouched (a test asserts `random.getstate()` unchanged); bimodal
    ratio is an exact `Fraction` (IEEE `ceil(70*0.1)` = 8). KV stays uniform-max.
12. **Profiling opt-in and byte-compatible when off** (new keys omitted from the config JSON; proven by
    `equivalence_smoke.sh`). `_ProfilerTorch` not reused: its `stop()` ends in a CPU-group barrier that
    deadlocks when only rank 0 profiles. One `DeviceTimer` per runner (its `wrap` is not re-entrant),
    attached after warmup so no event is recorded inside a capture (the Scheduler normally populates
    `model_runner.device_timer`; here the bench does it).
13. **Provenance and gates per run** (see Interface): digest + owner assertion, no-clobber, code
    snapshot + diff + hashes, start marker, exit status; `verify_point.py` / `collect_sweep.py` exit
    non-zero on any failure.

## Results the tool produced on GLM-5.2 (all single runs unless stated)

Every number below is specific to GLM-5.2-MXFP4 on MI355X with the pinned stack above (SGLang
402df1e1, AITER 2c71811b, EAGLE 5/6/1, simulated accept 3.61, ISL 70000 / OSL 10000 unless stated).
None is a constant for a new model; use them only as an order-of-magnitude sanity check of a port
(e.g. graph counters == iterations, GPU share of wall near 100 % at high C) and re-measure everything.

| run | setting | value | reference / note |
|---|---|---|---|
| bring-up 005 | TP8 DPA-off C16, 70000/10000 | 2046.690351 tok/s, 7.817499 ms/user | repeat -0.034756 % on matched 256 steps |
| TP4 DPA EP1 vs EP4 | C4 .. C128, 12 same-node pairs | EP off faster 12/12: C4 6.2456 vs 7.2058 ms (-13.33 %) .. C128 25.5301 vs 25.7811 (-0.97 %) and 25.7918 vs 25.9187 (-0.49 %) | noise ~0.2 % within node, up to ~1.0 % between nodes; handoff:sweep-tp4-noep-dpa |
| TP8 DPA EP8 vs EP1 | C48 .. C320 | EP1 faster 9/10: C48 -12.62 %, C256 25.6740 vs 26.2519 ms (-2.20 %), C224 +0.19 %, C320 -1.17 % | handoff:sweep-tp8-ep8-vs-ep1 |
| TP4 capacity | ISL 70000 | max feasible C = 128 (mem 0.88); C=160 KV fits at mf 0.978-0.98 but capture OOMs on a contiguous 962 MiB `aiter_paged_mqa_logits` block (12 failed attempts) | handoff:sweep-tp4-highconc-ep |
| C256 EP8 profile, graph ON | rank 0, iterations 1384-1394 | wall 95.070 ms/iter, DeviceTimer GPU 92.856 (97.7 %), kernel self 88.779 ms; DSA attention 31.0 %, comm 23.6 %, MoE 14.2 %, dense GEMM 8.0 % | handoff:profile-ep8-c256-decode |
| graph ON vs OFF | same point | wall 95.070 vs 135.306 ms (+42.3 %); kernel time 88.779 vs 86.685 ms (-2.4 %); `cuda_runtime` host calls 205 vs 5392 | graphs save launch overhead, not kernel time |
| context scaling | profile windows at context 70072 vs 75000 | only `_gluon_deepgemm_fp8_paged_mqa_logits` grew (+7.0 % for +7.0 % context); others within +/-0.7 % | |
| PR #51 | TP8 EP1 C256, ABBA n=3/arm | -0.96 % TPOT, 95 % CI [0.49 %, 1.43 %] (25.7468 vs 25.5004 ms) | #50 ceiling 0.31 % of device-kernel time; #54 aborts at graph capture |
| ISL share | TP8 EP1 DPA, OSL 10000 | C64 300K share 0 -> 100 %: 11.9839 -> 12.7757 ms (+6.61 %); C48 500K share: 10.4832 -> 11.6401 ms (+11.04 %) | shuffled order; ordering claimed, not slope; handoff:sweep-heterogeneous-isl-batch |

## Bugs and traps found while building and using it

| # | trap | symptom | fix / guard |
|---|---|---|---|
| 1 | `--max-running-requests` not passed | spec decoding resets it to 48; per-rank `ReqToTokenPool` = 48 / attn_dp = 12 slots at dp4, 6 at dp8; `alloc_req_slots` fails (`available_size()=12, num_reqs=32`); the earlier TP4 sweep silently stopped at C=48. SGLang's error text (lower mem fraction) is wrong: it is a slot count | always pass `--max-running-requests <global C>`; found with a CPU-only resolver probe in the pinned container |
| 2 | requested backend != executed backend | `--dsa-decode-backend flydsl` is try-then-fallback: with DPA every rank holds 64 q heads (gate 8/16) and declines; the fallback is not logged (TileLang `main_kernel` shown by with_stack only at TP8/DPA C256, handoff:profile-ep8-c256-decode); with DPA off, verify rows > 96 also decline and that fallback kernel is unidentified | grep `FlyDSL sparse MLA decode declined/engaged`, `reason=triton_shape_gate` in every run log (`Loading tilelang libs` is printed by every rank in every run: not a marker); bring-up 005 (TP8 DPA-off, 8 heads/rank) logged 8 "engaged" |
| 3 | TP4 memory wall | C=160 capture OOM on a 962 MiB contiguous block; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` did not help | compute the budget per rank first: 287.98 GiB - 119.84 GiB target weights - 6.92 GiB draft = 151.66 GiB; KV 46.58 KiB/token; 3.556 GiB per 80064-token request |
| 4 | profiler table mixes annotations and kernels | `step[TARGET_VERIFY bs=32]` ranks first at 838.93 ms / 10 iterations | read `top_by_self_device_time_device_kernels_only`; a profiled run is not a perf number (`is_performance_measurement:false`) |
| 5 | profiler double stop | `RuntimeError: Can't disable Kineto profiler when it's not running` | latch `stopped_at_step`; close an open window in `finish()` |
| 6 | shell guard mis-mirrored the Python validator | `run_profile.sh` rejected `MAX_STEPS=0` (= full OSL); a chain stalled ~25 min with no output | fixed guard; `launch_started.json` written before launch so "no news" is unambiguous |
| 7 | DeviceTimer names depend on graph mode | graph-OFF `decode` = the draft's 4 eager forwards per iteration (n = 11072 = 4 x 2768), not the target | map categories per mode; check which runner owns each `device_timer_ctx` call site |
| 8 | `--enable-profile-cuda-graph` writes a pickle into CWD | EPERM under `-w /` as non-root kills capture | `run_profile.sh` cds into a writable dir |
| 9 | host: NFS root_squash; root-owned `/tmp/aiter_configs`; LDAP-only uid (`getpwuid` KeyError in torch inductor); unreadable `/root/.cargo/bin` on PATH | each cost one failed run | `create_container.sh`: run as host uid/gid + video/render groups; bind a host-owned copy of the image's tuned CSVs; synthesized passwd/group; explicit PATH |
| 10 | multi-line `COMMON` inside `ssh "..."` | newlines became command separators: `--warmup-steps 10 --mem-fraction-static 0.85 --enable-aiter-allreduce-fusion --enable-fused-qk-norm-rope` never reached the binary while every gate passed (effect 0.24 % / 0.39 %) | one-line arg strings; after every run read back `config_kb.json` + `server_cli` and print `ARG CHECK: ok` |
| 11 | logs | `runtime.log` has multi-MB single-line tqdm bars; piping it through `tail` killed the local driver | write to a file; `grep -a` / `tail -c` |
| 12 | process control | a `docker exec` killed by an outer timeout leaves the in-container process running; `pgrep -f` self-matches; graph capture prints nothing for minutes (measured `load_pool_capture` 823.9 s cold vs 62.2 s warm, TP4 C4; the profiling mission allowed ~30 min before calling a capture hung) | run detached (`setsid nohup ... > log 2>&1 &`), check the full process tree after timeouts, decide hung-vs-compiling from progress evidence |
| 13 | short runs | `--max-steps` runs give a different realized accept; eager 002 vs graph 003 smoke timings give a ~2000x artefact (first-use JIT) | compare only complete runs; never use smoke timings |
| 14 | sweep order | ascending order makes drift collinear with the effect | shuffle order; state the noise floor next to every delta |
| 15 | pre-created iteration dir | `run_decode.sh` refuses it (cost a run) | let the runner create it |
| 16 | port to a9fb1c3238 | graphs captured but never replayed: the replay gate was renamed to `can_run_decode_cuda_graph` | set it in `prepare_dp_metadata`; the graph-execution counters are the detector |
| 17 | consolidated copy at `bce29162` | `collect_sweep.py` imports the pre-rename module name of `verify_point.py` (ImportError as committed; code read) | fixed in this handoff's copy; note it if you use the repo directly |

## Adapting it to a NEW model

Model- or version-coupled code points (code read; only the v0519 port was actually executed):

| where | coupling | what to do |
|---|---|---|
| `profile_decode.py::server_cli` defaults | `--dsa-*-backend flydsl/aiter`, `fp8_e4m3`, EAGLE 5/6/1 | replace with the new model's attention backend and spec config; keep "bench owns topology + graph flags" |
| `main()` / `validate_args` asserts | EAGLE (5, 6, 1), accept in [1, 6], moe-a2a none, PP/CP/DCP/MoE-DP = 1 | relax deliberately and record it; accept bound = draft tokens |
| `initialize_kv` + `batch_state.validate_kv_layout` | MLA raw nope+rope FP8 layout, DSA `index_k_with_scale_buffer` | read the new model's KV pool class; fill EVERY physical buffer with finite values in its storage dtype; fail on unknown layouts instead of skipping |
| `create_workers` | `initialize_*_config(server_args)`, `server_args.is_startup_weight_load_overlap`, `ParallelState` kwargs | copy the new tree's scheduler construction order (the v0519 port needed no-arg configs and `get_model().is_startup_weight_load_overlap`) |
| `topology.prepare_dp_metadata` | ScheduleBatch field names for DP and graph gating | re-locate every flag the replay / DP-gather path reads (`can_run_decode_cuda_graph` in a9fb1c3238) |
| `batch_state.count_graph_executions` targets | `decode_cuda_graph_runner`, `cuda_graph_runner`, `cuda_graph_runner_for_draft_extend` | re-locate in the new tree; assert all counters == iterations |
| `bootstrap` | draft state fields `hidden_states / topk_p / topk_index / bonus_tokens` | re-derive from the new spec worker's `next_draft_input` |
| profiling DeviceTimer categories | categories of the pinned tree | re-enumerate `device_timer_ctx` call sites |
| `PINNED_SGLANG`; `verify_point.py` `EXPECTED_ACCEPT`, fixed tp=8 / dp=8 / dpa=True | per stack and per sweep | re-derive the accept constant from a first clean full run, then require bit-equality; parameterize the topology gate |
| `create_container.sh` | image digest, model path, env opts | re-pin |

Bring-up order that worked (one dimension per rung, invariant check at each): research the pinned
APIs -> environment probe in an own container -> eager smoke (tiny ISL, 2 steps) -> graph smoke
(assert all three graph counters advance) -> long-context smoke (full capacity, 16 steps) -> full
target -> bounded repeat. Then a backend-engagement grep per run and a reverse validation against the
real server at 3+ batch sizes.

Shipped code for workset work: this copy (bce29162) has no `--shape-capture-step`, no `--eager-window` and no
DeviceTimer per-call `samples`. Shape capture ships in `handoff:profile-decode-side-prefill-shapes` items/code
(`shape_capture.py` + `profile_decode.port-and-shapes.patch`, applied on top of this copy). `--eager-window` and the
per-call `samples` were never shipped: take the eager twin from a separate `--disable-cuda-graph --profile` run at the
same (B, context) and put its trace under `profile/eager/`; add per-call samples to `ProfileSession` or change
`analyze_sweep.py` (`handoff:workset-glm52-decode`) to use the DeviceTimer aggregate. Smoke one point first.

Cheap analysis before GPU time: read the new tree's `scheduler.py` worker construction,
`eagle_worker_v2.py` (or the model's spec worker) `forward_batch_generation`, `spec_utils.py`
simulation hooks, the KV pool class in `memory_pool.py`, and `kv_cache_configurator.py` pool sizing
(LSP/serena). Search upstream issues/PRs for renamed ScheduleBatch fields and simulate-acceptance
changes. Read the memory budget (weights, KV/token, reservation, capture workspace) per rank before
choosing C.

These hooks move between trees. Code read of a later v0.5.22-based SGLang tree (overlay `93034eba91`,
not run with this tool): the simulate-acceptance constants are imported and applied in
`python/sglang/srt/speculative/eagle_utils.py` (not `spec_utils.py`); `get_alloc_reserve_per_decode()`
is in `python/sglang/srt/mem_cache/allocation_sizing.py`; it still gives 12 for EAGLE 5/6/1 (topk 1),
but becomes page-aligned per topk branch when topk > 1 and the allocation page (page size x attn DCP
size) > 1, and has a separate rule for the UNO algorithm; `can_run_decode_cuda_graph` is a field of both `ScheduleBatch`
(`managers/schedule_batch.py`) and `ForwardBatch` (`model_executor/forward_batch_info.py`). Starting
greps for any tree:

```bash
grep -rn "SIMULATE_ACC_LEN" python/sglang/srt/speculative/
grep -rn "def get_alloc_reserve_per_decode\|can_run_decode_cuda_graph\|can_run_dp_cuda_graph" python/sglang/srt/
grep -rn "def init_cuda_graphs\|cuda_graph_runner_for_draft_extend\|decode_cuda_graph_runner" python/sglang/srt/
gh search prs --repo sgl-project/sglang "SGLANG_SIMULATE_ACC_LEN" --limit 20
gh search prs --repo sgl-project/sglang "can_run_decode_cuda_graph" --limit 20
```

## Open directions

- **C4/C8 +22-24 % server-vs-internal TPOT gap** at TP4/EP4 DPA-off: root cause open; effective
  concurrency and acceptance do not explain it. A per-iteration server trace (scheduler + overlap
  timing) at C4 vs the internal steps JSONL would localize it before any further GPU sweep.
- **DPA-on server equivalence never completed** (server warmup stall, paused). Every DPA result of
  this tool is therefore validated only indirectly.
- **Graph vs eager numerical divergence** (hidden rel-L2 ~0.807/1.049; repeats also differ): unknown
  whether reset, nondeterminism or kernel path. Matters only if the tool is ever used for correctness.
- **Synthetic KV realism**: DSA top-k over random keys may select differently from real prompts;
  untested. A run with KV dumped from a real prefill (or with the fake server's zero-KV mode in
  `compare_server.py`) is the A/B that would bound it.
- **Per-request acceptance heterogeneity** is not modelled (one broadcast scalar). If a new model's
  acceptance varies strongly per request, the `multinomial` method or a per-row hook is the next step.
- **Unbuilt topologies**: PP, DCP, multi-node, deepep a2a. For a DCP decode leg the KV pool layout and
  the cross-rank check both change; prefer extending the topology module (CPU-tested) first. Cheap
  first read: `main()`'s `pp_size/nnodes/attn_cp_size/dcp_size/moe_dp_size` assert in
  `bench/profile_decode.py`, then the target tree's `allocation_sizing.get_alloc_page_size()` (page x
  attn DCP size in the v0.5.22-based tree) and its DCP KV pool class, before any GPU run.
- **Other speculative algorithms** (non-EAGLE MTP variants, frozen-KV MTP, DFlash): the bench hard-codes
  EAGLE 5/6/1 and `EAGLEWorkerV2`; the later tree has separate workers/graph runners
  (`speculative/frozen_kv_mtp_worker_v2.py`, `speculative/eagle_draft_extend_cuda_graph_runner.py`,
  `speculative/multi_layer_eagle_draft_extend_cuda_graph_runner.py`). Which runner attributes the
  counters must wrap for those is not established.
- Noise floor: a 4.75 % gap between byte-identical C64 runs on one node vs +0.124 % on another is
  unexplained; measure a same-node repeat pair before trusting deltas < 1 %.
- The 4.9 % gap between kernel sum and DeviceTimer, and graph-OFF 48.62 ms non-kernel composition, are
  unexplained; only rank 0 was traced; the `idle` DeviceTimer category never fired.
- Structural alternative if this tool stalls on a new model: the fake-input server path
  (handoff:tool-fake-input-decode) keeps the scheduler and costs a server bring-up per point; the
  per-op micro-bench (handoff:tool-perop-microbench) gives shapes and per-op cost without MTP.

## Related

- handoff:decode-bench-tools-overview (parent: which tool answers which question)
- handoff:tool-fake-input-decode, handoff:tool-perop-microbench (sibling tools)
- handoff:profile-ep8-c256-decode, handoff:profile-pr51-50-54-c256, handoff:profile-decode-side-prefill-shapes (profiles made with this tool / its port)
- handoff:sweep-tp4-ep4-dpa, handoff:sweep-tp4-noep-dpa, handoff:sweep-tp4-highconc-ep, handoff:sweep-tp8-ep8-vs-ep1, handoff:sweep-heterogeneous-isl-batch, handoff:sweep-isl-300k-fraction-c64, handoff:sweep-isl-500k-fraction-c48
- handoff:workset-glm52-decode (operator workset extracted from these profiles)
- pdx:tools, pdx:decode-step-anatomy, pdx:sim-acceptance-waiver, pdx:spec-decoding, pdx:measurement-discipline, pdx:shell-harness-traps, pdx:version-migration, pdx:kernels

## Sources

- Tool README and code at `bce29162` (`bench/{profile_decode,batch_state,topology,isl_spec,profiling,compare_server,check_compare_paths}.py`, `scripts/*`), commits `4d982fa0`, `23f472d2`, `fd063cab`, `bce29162`.
- Bring-up workspace 2026-09-09: design, implementation plan, working process, report (005/006), KV layout notes.
- Sweep workspaces 2026-09-10..14 (TP4 EP4 DPA, TP4 no-EP DPA, TP4 high concurrency) and comparison workspaces (fake server 10k/500 working process; reverse fake-server DPA-off report).
- Profiling workspace 2026-09-14 (design, working process, implementation notes); repo-root reports "TP8 DPA EP8 vs EP1 C48-320 + C256 profiling" and "TP4 DPA EP1 vs EP4 C4-C128" (2026-09-15); PR #51/#50/#54 evaluation report (2026-09-15).
- Pack-ups: heterogeneous ISL batch (2026-09-15), 300K fraction C64 and 500K fraction C48 (2026-09-16), TP8 EP8 DPA C256 decode profiling (2026-09-15).
- Decode-side prefill-shapes study handoff §7-8 and its bench diff (2026-10-08 port).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/codes/patches/port_sglang_a9fb1c3238.patch` (unreleased historical overlay, diff or raw log).
