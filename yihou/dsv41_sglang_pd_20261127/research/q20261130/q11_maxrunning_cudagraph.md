# q11 - `--max-running-requests` and `--cuda-graph-max-bs-decode` under PD + DPA + DSPARK (decode engine)

Source: SGLang image commit `6be0d75ae` (`git -C /home/yihou/dev/git.16-19/sglang show 6be0d75ae:<path>`; paths below are
relative to `python/sglang/srt/` unless noted). Runs on crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/runs/`.
Tags: [FH] = code line / log line read; [2H] = arithmetic or inference (formula given).

## 1. Answer in one table

| knob | unit | divided by | consumed at |
|---|---|---|---|
| `--max-running-requests N` | requests, server-wide (all attention-DP ranks) | `attn_dp_size` (floor), never by `tp_size`, not by `dp_size` replicas | per-scheduler cap = `min(N // attn_dp_size, token_capacity // 2)` |
| `--cuda-graph-max-bs-decode B` / `--cuda-graph-bs-decode [..]` | requests per DP rank (graph key) | nothing | capture list clipped to the per-rank req pool size; replay iff max-over-DP-ranks request count <= B |
| `--disaggregation-decode-extra-slots E` | req slots per DP rank | nothing | extra req_to_token rows for preallocated / in-transfer requests |

TP size enters only through `attn_tp_size = tp_size / attn_dp_size / attn_cp_size`, which sets the capture-bs alignment
(multiple of `attn_tp_size` when a gathered buffer is required); for our TP4 DPA4 and TP2 DPA2, `attn_tp_size = 1`, so
there is no alignment effect [FH `layers/dp_attention.py:1433-1453`; 2H 4/4 = 2/2 = 1].

## 2. Code path, end to end

### 2.1 Flag spelling: `--dp-size N --enable-dp-attention` becomes `attn_dp_size = N, dp_size = 1`
- [FH `arg_groups/parallel_hook.py:40-62`] `handle_deprecated_dp_attention`: when `enable_dp_attention` and `attn_dp_size == 1`,
  declares `attn_dp_size=cfg.dp_size, dp_size=1`.
- [FH r20 D `server.log:23` server_args] `'dp_size': 1, 'attn_dp_size': 4, 'tp_size': 4`; r24 D: `'dp_size': 1, 'attn_dp_size': 2, 'tp_size': 2`.
- [FH `runtime_context.py:202-207`] `num_dp_ranks = dp_size * attn_dp_size` (one scheduler each).

### 2.2 `--max-running-requests` -> per-rank cap
- [FH `arg_groups/fields/schedule.py:31-34`] help text is only "The maximum number of running requests." (no unit stated).
- [FH `mem_cache/kv_cache_configurator.py:3141-3154`] `resolve_max_num_reqs`: docstring "max concurrent requests (per dp worker)";
  `requested_per_worker = max(1, max_num_reqs // self.attn_dp_size)`; `max_num_reqs = min(requested_per_worker, token_capacity // 2)`.
  The unified-memory path divides the same way [FH same file `:3296-3300`, `max(1, requested // self.attn_dp_size)`].
  A warning "max_running_requests was reduced from the requested ..." is logged if KV capacity cuts it [FH `:3185-3194`];
  not present in r20 / r24 D logs [FH grep].
- [FH `model_executor/model_runner.py:1040`] `self.max_running_requests = result.max_running_requests`; returned to the
  scheduler by [FH `managers/tp_worker.py:579`] and stored at [FH `managers/scheduler.py:1278-1283`].
- [FH `managers/scheduler.py:1336-1343`] printed once, only on `tp_rank == 0`: `max_running_requests={self.max_running_requests}`
  -> this is the PER-DP-RANK value. r20 D [FH `server.log:929`] `DP0 TP0 ... max_running_requests=256` (1024 // 4);
  r24 D [FH `server.log:564`] `max_running_requests=320` (640 // 2).
- Official doc agrees [FH `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4.mdx:1000`]: "`--max-running-requests` is server-wide
  and floor-divided by `attn_dp_size`"; [`:993`] "`--cuda-graph-bs-decode` covers 1 to `--max-running-requests / attn_dp_size`".
- Handbook pd-agentx-tuning `case-best-stack-llr37/items/command:110` states the same ("256 ... effective per-DP-rank bound 64") [2H, handbook].
- Default when unset for DeepSeek-V4: 256 global [FH `arg_groups/deepseek_v4_hook.py:221-229`] -> only 64 per rank at DPA4.

### 2.3 Decode PD: what the per-rank cap actually limits
- Req pool [FH `disaggregation/decode.py:242-262`] `DecodeReqToTokenPool(size, ..., pre_alloc_size)`: `self.size = size`,
  `_alloc_size = size + pre_alloc_size + 1`, `free_slots = range(1, _alloc_size)`. Built with `size=max_num_reqs` (per rank) and
  `pre_alloc_size = disaggregation_decode_extra_slots` [FH `mem_cache/kv_cache_configurator.py:1495-1515, 1565-1581`].
  Row width = `max_context_len` int32 [FH `decode.py:259-263`, `req_to_token = torch.zeros((_alloc_size, max_context_len), dtype=torch.int32)`] -> about 4 MiB per slot at ctx 1,048,576 [2H 1048576 x 4 B].
- Prealloc admission (bootstrap done -> KV slots) stops when `self.req_to_token_pool.available_size() <= 0` [FH `decode.py:1778-1779`]
  and when the metadata-buffer allocator is empty [FH `:1754-1755`]; metadata buffer size = `req_to_token_pool.size * 2` [FH `managers/scheduler.py:1662-1669`].
  So per rank: `#running + #transfer + (allocated prealloc) <= size + extra_slots` [2H from the two lines above].
- Running admission (transfer done -> running) [FH `decode.py:4364-4368`]: `batch_size = min(self.req_to_token_pool.size, self.max_running_requests)`;
  only `batch_size - curr_batch_size` requests are popped from `waiting_queue` (`#queue-req`).
- Extra-slot default [FH `arg_groups/pd_disaggregation_hook.py:128-145`]: `per_worker = N // num_dp_ranks`; extra = `2*per_worker` only if
  `per_worker <= 32`, else 0. r20 / r24: `'disaggregation_decode_extra_slots': 0` [FH server_args].

### 2.4 Decode CUDA graph sizes
- Flag -> config [FH `arg_groups/cuda_graph_hook.py:72-73`] `cuda_graph_max_bs_decode` -> `decode.max_bs`; [`:78-79`] `cuda_graph_bs_decode` -> `decode.bs`.
- List generation [FH `arg_groups/memory_hook.py:203-209`] -> [FH `arg_groups/cuda_graph_hook.py:534-566`] spec branch:
  `1..8, 10..32 step 2, 40..64 step 4, 72..256 step 8, 272..max_bs step 16`, plus `max_bs`. Not divided by anything.
- Default-only cap [FH `arg_groups/memory_hook.py:85, 184-190`]: if `--cuda-graph-max-bs-decode` is NOT given, `max_bs` is capped at the
  GLOBAL `max_running_requests` (not per rank) in this commit. (Upstream main now divides it by `attn_dp_size`, per `gh search code`
  hit `arg_groups/memory_hook.py: 1, cfg.max_running_requests // cfg.attn_dp_size` [2H, not in our image].)
- Runtime clip [FH `model_executor/runner/base_cuda_graph_runner.py:71-124`]: `num_max_requests = req_to_token_pool.size` (per rank, excludes
  extra slots), padded to the alignment; `capture_bs = [bs for bs in capture_bs if bs <= num_max_requests]` (and `num_max_requests` appended
  if smaller than max). So B larger than `N // attn_dp_size` is silently clipped to it.
- Graph key under DPA [FH `model_executor/runner/decode_cuda_graph_runner.py:991-1013`]: `if self.require_mlp_tp_gather: cuda_graph_bs =
  self._max_dp_batch_size(forward_batch)` (= max of per-rank request counts, [FH `:942-947`]); runnable iff `cuda_graph_bs <= self.max_bs`;
  padding [FH `:1680-1686`] `bs = _pad_to_bucket(max_batch_size, capture_bs)`, `padded_num_tokens = bs * captured_req_width`.
  `require_mlp_tp_gather()` is True for us: DPA on and `moe_dense_tp_size is None` [FH `layers/dp_attention.py:1344-1358`;
  server_args `'moe_dense_tp_size': None`, `'moe_a2a_backend': 'none'`].
- Tokens per request with DSPARK block 5 [FH r20 D `server.log:343,491`]: "Capture target verify CUDA graph begin. ... num_tokens_per_req=6"
  and "Capture draft verify ... num_tokens_per_req=5"; server_args `'speculative_num_draft_tokens': 6`. So bs B -> 6B target-verify tokens
  per rank, and the MLP sees `attn_dp_size x 6B` gathered rows [2H].
- The MoE sizing hook reads it the same way [FH `arg_groups/moe_hook.py:756-772`]: "largest decode/verify CUDA graph on one DP rank":
  `graph_bs = min(decode.max_bs, max_running_requests // attn_dp_size)`, `tokens_per_req = speculative draft tokens`.
- Captured lists in our logs [FH]: r20 D `server.log:488` target verify `bs=[1 ... 248, 256]`, 13.85 GB; r24 D `server.log:339`
  `bs=[1 ... 304, 320]`, 19.54 GB.

### 2.5 The log columns used below
[FH `managers/scheduler_components/metrics_reporter.py:894-1034`]: emitted every `decode_log_interval` decode forwards (default 40
[FH `arg_groups/fields/observability.py:140-143`], r20 `'decode_log_interval': 40`); `#running-req = len(batch.reqs)` [`:940`];
`#prealloc-req = len(disagg_decode_prealloc_queue.queue)`, `#transfer-req = len(disagg_decode_transfer_queue.queue)` [`:1018-1019`];
`cuda graph: {can_run_cuda_graph}` of that sampled batch [`:1033`]; `#queue-req = len(scheduler.waiting_queue)`. Per-DP-rank (each DP rank logs).

## 3. Our configs, what happened

Helper: `research/q20261130/scratch/q11_decode_batch_stats.py` (NFS copy `analysis/q11_decode_batch_stats_v1.py`), window = aiperf
profiling phase from `profile_export.jsonl`. Sampled lines (1 in 40 forwards).

| run (D) | flags | per-rank cap (running / slots) | graph max | running p50 / p90 / max per rank | running+transfer p90 / max | eager samples | prealloc / queue max |
|---|---|---|---|---|---|---|---|
| r20-p3 TP4 DPA4 c768 | 1024 / 256 | 256 / 256 | 256 | 37-40 / 47-51 / 82 | 163-183 / 193 | 0 of 3301 | 0 / 0 |
| r22 TP4 DPA4 c768 | 1024 / 256 | 256 / 256 | 256 | 33-37 / 48-51 / 140 | 226-244 / 247 | 0 of 2012 | 0 / 0 |
| r24-base TP2 DPA2 c640 (in progress) | 640 / 320 | 320 / 320 | 320 | 1-3 (19 lines, ramp only) | 209 | 0 of 19 | prealloc 49-53, full token usage 0.99 |

[FH helper output on `s12-v3037r20-p3-c768f/d0/server.log`, `s12-v3120r22-p3log-c768f/d0/server.log`, `s14-v3228r24-base-p2d2/d0/server.log`.]
- r20 / r22: running never approached 256 per rank and every sampled batch replayed a graph; `#prealloc-req` and `#queue-req` were 0 at
  every sample, so neither the slot gate (decode.py:1778) nor the running gate (decode.py:4366) held a request at those instants.
  r22 slot occupancy (running + transfer) reached 247 of 256 per rank (p90 up to 244): headroom about 9 slots [2H 256-247].
  Most D-resident requests sit in `#transfer-req` (p50 107-145 per rank) rather than running (p50 33-40) [FH]; cause not established here.
- r24 (ramp only): 53 requests waiting in prealloc per rank with `pre-allocated usage: 0.99` and running+transfer 178-209 < 320 slots
  [FH `server.log` first Decode batch lines] -> at those samples the KV token pool, not the 320 slot cap, is what is full. Too few lines to conclude.

## 4. Can these flags cap D below client concurrency?
- c768 on 4 ranks = 192 per rank on average [2H 768/4]; c640 on 2 ranks = 320 per rank [2H 640/2]. The decode slot budget must cover
  running + transfer + allocated prealloc on that rank, and `follow_bootstrap_room` routing is not guaranteed balanced.
- P4D4 1024/256: running cap 256 > observed 140; graph 256 = cap so no eager path exists (max-over-ranks <= 256 always) [2H].
  Slot budget 256 vs observed 247: close to binding in r22.
- P2D2 640/320: running cap 320 = average share; slots 320 with extra_slots 0 means a rank with more than 320 of the 640 in-flight
  requests (imbalance) would block on slots [2H]. Graph 320 = cap so no eager path.

## 5. Recommendation
Keep graph max = per-rank running cap (no eager fallback possible; larger is clipped anyway), and give the transfer/prealloc stage its own
per-rank slots via `--disaggregation-decode-extra-slots` (does not raise the running cap, does not change graph capture, which uses
`req_to_token_pool.size`; cost about 4 MiB per slot per rank [2H]).
- P4D4 c768 (TP4 DPA4): `--max-running-requests 1024 --cuda-graph-max-bs-decode 256 --disaggregation-decode-extra-slots 128`
  (slots 384 per rank = 2x the 192 average; +0.5 GiB per rank [2H 128 x 4 MiB]). Metadata buffer = 2 x 256 = 512 >= 384 [2H].
- P2D2 c640 (TP2 DPA2): `--max-running-requests 640 --cuda-graph-max-bs-decode 320 --disaggregation-decode-extra-slots 160`
  (slots 480 per rank = 1.5x the 320 average; metadata buffer 640 >= 480 [2H]). Note the r24 ramp shows the KV token pool full first;
  extra slots do not add KV tokens.
- Do not write per-rank values into `--max-running-requests` (it is divided again by `attn_dp_size`); do not raise
  `--cuda-graph-max-bs-decode` above `N // attn_dp_size` (clipped, base_cuda_graph_runner.py:111-120). Running caps were not binding
  in r20 / r22, so no throughput change from these flags is predicted; the extra-slot change needs an A/B.
