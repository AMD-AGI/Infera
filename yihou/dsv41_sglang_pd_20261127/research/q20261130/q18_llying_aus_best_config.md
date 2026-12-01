# q18: llying's current best vLLM PD config (AUS/openai) and the diff to our SGLang main line, 2026-12-01 03:55Z

Source (first-hand, git): origin/dev/pd_opt/vllm_dsv41_agentx, llying/vllm-1p1d-dsv41-aus-20261129/ (LOG.zh-CN.md;
raw/d04-c17-k4-c832-n04/{prefill.cmd,decode.cmd,agentx/benchmark_command.txt}); commits fb2b25774, 1cc7cf005 (12-01 02:14Z), 7a7281095.

## llying best: 626,934 tok/s/GPU, 1P1D on 4 GPUs (P GPUs 0,1 / D GPUs 4,5), c832, n04-29, agentx 3600 s scoring
- P: vLLM TP1 DP2, aiter MoE (a4w4 FP4 dispatch, runtime-M mxfp4 quant fix), MoE chunk K=3, P cudagraph NONE (c11: +15% P KV),
  max-num-batched-tokens 16384, GMU 0.95, fp8_e4m3 KV, block 128, indexer KV mxfp4 + sparse logits, Engram cpu_offload (HIP VMM).
- P host tier: UMBPStoreConnector, UMBP 800 GB, in a MultiConnector with Mooncake (GEM). P token sources at c832 (b04):
  GPU 74.50% / UMBP 21.77% / computed 3.73%.
- D: TP1 DP2, FULL_DECODE_ONLY graphs to 1728, prefix caching off, prefill-schedule-interval 2, D shared expert on an aux stream,
  D FP8 dispatch + FP8 combine inside the graph (+7.2%), classic graph executor removed (+1.9%; deadlocks under study in d05/d06).
  D step fit 20.3 ms + 0.287 ms x reqs; D runs ~204-237 reqs per rank.
- Spec: DSpark k=4, synthetic AL 3.26 (+4.6% over k=5 on the same node).
- Mooncake: num_workers 10, D lists several ionic devices; MC_IB_TIMEOUT=18; MC_CUSTOM_TOPO_JSON.
- Conc: peak near c832 (c864 -1.0%; c768 lower). Latest experiments at c896.

## Diff to our r52 (SGLang 2P1D: P TP2 DPA2 x2, D TP4 DPA4, c1498/1664/1830, 1200 s fast scoring)
| item | llying | ours | measured gap? |
|---|---|---|---|
| P computed share | 3.73% | 12.2% (r47 crusoe 1P1D) | yes, ~3.3x (q17) |
| P host tier | UMBP 800 GB per P instance | HiCache ratio 1.5, ~130 GB per P rank, 100% full | yes (capacity) |
| P uncached tok/s per GPU | 48.0k/rank (a01) | 39.3k (r47) | ~-18% |
| D running per rank | 204-237 | r47 84/23; r48m 9-34 | yes |
| D step | 20.3 + 0.287 x reqs ms | not fitted yet | open |
| spec | DSpark k=4 AL 3.26 | DSpark accept len ~3.5 (k not checked here) | open |
| scoring window | 3600 s | 1200 s (fast) | comparability caveat |
Next change chosen by the largest measured gap: P cache capacity (host tier size), then D running per rank.

## Host-tier sizing for the next main-line run (04:00Z, first-hand numbers from r52 on n04-33)
- Our P host pools at --hicache-ratio 1.5: 129.64 GB per P DP rank (p0 DP0 "Allocating ... host memory" lines sum); 4 P ranks = 519 GB.
- Engram host table (GTT): 23.6 GiB per rank x 8 ranks = 189 GiB. GTT total (mem_info_gtt_total) = 1.62 TB.
- llying: UMBP 800 GB for ONE P instance (2 ranks) serving all sessions = 400 GB per rank-equivalent of session working set.
  Ours: two P instances, each serves about half the sessions (cache_aware affinity) -> per-session-equivalent target 400 GB per P
  instance = 200 GB per P rank -> ratio ~2.3. Plan: --hicache-ratio 2.5 (216 GB per rank; P host 864 GB + Engram 189 GB = ~1.05 TB,
  under the 1.62 TB GTT total). Assumes host pools scale linearly with the ratio (to be checked in the log of that run).

## P per-token cost (04:45Z, first-hand from logs)
- llying a01 (LOG.zh-CN.md "a01 组件数据"): P full step 16,384 tokens, cadence mean 271.6 ms (p50 264), 48.0k tok/s computed per rank,
  ~3.1 requests per step.
- Ours r47 (crusoe 1P1D, p0 Prefill batch lines 00:00-00:20Z): per DP rank 2,902 batches in 1,200 s = 413 ms per batch;
  47.2M new tokens / 2,902 = 16.3k new tokens per batch; 39.3k new tok/s per rank.
- Computed-token cost: ours 1,200 s / 47.2M = 25.4 us per new token per rank; llying 1 / 48.0k = 20.8 us -> ours +22%.
  (Caveat: llying's 271.6 ms cadence is per full 16,384-token step incl. cached-token work; our batch also carries cached tokens.)
- Gap list by size: (1) P computed share 3.3x (cache capacity), (2) D running per rank ~3-9x lower (downstream of P backlog +
  early allocation), (3) P per-token cost +22%.

## r52 c1498 measurement, +10 min (05:27:56Z, watchdog first-hand, d0 log)
- D per rank: running 6/6/8/10, KV 0.56-0.61, prealloc 189-190, transfer 246-250. running + transfer = 256 per rank = D max-running
  rows per rank (MRD 1024 / DP4). P queues 227-260 per DP rank. At measurement start (05:18Z): running 32-41, transfer 65-72, prealloc 0.
- Reading: D request rows are held by transfer-queue requests whose prefill has not happened yet (P backlog), so D decodes only
  6-10 per rank while KV is 60% used. llying's vLLM dispatches the D leg only after the P reply (serial; BASELINE row "router leg
  dispatch" [FH VC §0.3]), so its D rows are not held by requests still queued at P.
- The binding stage is P (queue ~250 per rank, all P GPUs 100%). The first lever is unchanged: P computed share (cache capacity, r53).
  Second lever, now with direct evidence: D allocation timing (SGLang early allocation vs vLLM's post-prefill dispatch).

## r52 c1498 scored (05:40:34Z): 99,790.7 tok/s/GPU over 8 GPUs (16% of llying 626,934)
- qps 8.67, ISL 91,443, OSL 926, TTFT p50 12.5 s / p90 176 s, ITL p50 7.66 ms; ok 10,629, errors 25.
- P (measurement window, Prefill batch lines): computed share 20.6-21.9% per DP rank (llying 3.73%, r47 1P1D 12.2%);
  new tok/s per rank 41.7-42.4k (llying 48.0k); 385-391 ms per batch.
- D: running+transfer = 256 per rank throughout; running 6-13; ITL p50 7.66 ms.
- Conclusion (measured): P compute rate is within ~12% of llying; the cache-miss share (5.6x llying) dominates.
