# Run data and queue time split: SGLang (colocated #5034, PD-A) vs vLLM PD (llying R4)

Written 2026-11-27 (lens e+f). DeepSeek-V4.1-Flash, MI355X, InferenceX AgentX (`semianalysis_cc_traces_weka_062126`).
Evidence tags: **[FH]** read by me from the named file / code line; **[D]** arithmetic I derived from [FH] numbers
(formula given); **[2H]** second-hand or unverified. Nothing here was re-run; all runs are historical.

## 0. Sources (all copied read-only; nothing deleted)

| run | raw data (local copy under `debug/raw/`) | origin |
|---|---|---|
| vLLM PD R4 1P1D c640, crusoe v3-033, 11-24 17:07:35-18:08:15Z | `crusoe/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/` (aiperf json + server_metrics csv, steplog-p/-d, prefill/decode.log, *.cmd) | crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/...` |
| SGLang #5034 CI c256 (TP4 DPA4 EP4), 11-18 11:01:49-12:02:29 | `/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_vllm_pd_20261119/notes/ix/pr5034/art/14426021305/x/t/logs/` (mia1-p01-g37_agg_w0.out, agentic/aiperf_artifacts) | IX CI artefact |
| SGLang #5034 repro crusoe c256, 11-24 18:39:03-19:39:43 | `crusoe/runs/s2-sgl-tp4dpa4ep4-c256/` | crusoe runs |
| SGLang #5034 repro openai c256, 11-24 19:41:56-20:42:36 | `openai/s2o-sgl-tp4dpa4ep4-c256/` | openai `/perf_apps/yihou/.../runs/` (reachable via `ssh openai-login`) |
| SGLang PD-A P4D4 c256, FAST 1200 s, 11-25 01:23:34-01:44:14 | servers `openai/s3a10-p4d4-c256/{p0,d0}/server.log`, client `openai/s3a10f-p4d4-c256/bench/` | openai runs (s3a10 = servers + killed official client; s3a10f = FAST client on the same servers) |

Windows are the aiperf `start_time`/`end_time` of the profiling phase [FH, `profile_export_aiperf.json` of each run].
PD-A is a 1200 s FAST screen, not a 3600 s official run.

Scripts (`scripts/analysis/`): `side_by_side.py` (client table), `smx.py` (server_metrics csv reader),
`stage_split.py` (per-stage latency histograms), `sgl_log_ts.py` (SGLang scheduler-log time split + per-minute series),
`sgl_prefill_busy_rate.py` (SGLang back-to-back prefill rate), `vllm_steplog_ts.py` (vLLM steplog time split).
Outputs: `research/data/*` (json/csv/txt), incl. the bottleneck-finder skill's own extraction `pda_skill_extract_*.json`.

## 1. Side-by-side (client, per GPU and per role) [FH: profile_export_aiperf.json; per-GPU = total / GPUs, D]

| metric | vLLM PD R4 c640 | SGLang #5034 CI c256 | #5034 repro crusoe | #5034 repro openai | SGLang PD-A P4D4 c256 (FAST) |
|---|---|---|---|---|---|
| GPUs (P / D) | 4 (2 / 2) | 4 colocated | 4 colocated | 4 colocated | 8 (4 / 4) |
| total tok/s/GPU | **489,954** | 249,096 | 250,044 | 245,355 | **136,868** |
| input / output tok/s/GPU | 486,273 / 3,681 | 247,323 / 1,774 | 248,292 / 1,752 | 243,606 / 1,749 | 135,841 / 1,027 |
| output tok/s per D GPU | 7,362 | 1,774 | 1,752 | 1,749 | 2,053 |
| qps (per GPU) | 15.44 (3.86) | 7.29 (1.82) | 7.33 (1.83) | 7.22 (1.81) | 8.53 (1.07) |
| ISL / OSL mean | 125,991 / 954 | 135,700 / 973 | 135,590 / 957 | 134,937 / 969 | 127,399 / 963 |
| TTFT p50 / p90 s | 3.21 / 11.68 | 1.55 / 3.57 | 1.57 / 3.67 | 1.58 / 3.73 | 3.17 / 4.80 |
| ITL p50 / p90 ms | 29.1 / 31.3 | 11.8 / 12.9 | 11.8 / 13.0 | 11.9 / 13.1 | 7.0 / 9.1 |
| e2e latency mean s | 31.9 | 19.4 | 20.8 | 20.2 | 13.1 |
| effective concurrency (decode / prefill) | 491 (409 / 82) | 141 (86 / 55) | 152 (86 / 67) | 145 (86 / 59) | 112 (70 / 41) |
| errors | 0 % | 0 % | 0 % | 0 % | 3.25 % (357) |
| theoretical prefix hit | 96.67 % | 97.14 % | 97.20 % | 97.14 % | 96.49 % |

- Input tokens are 99.2-99.3 % of the score in every run [D]; the score is ~ qps x ISL / GPUs, so per-GPU qps
  carries the gap: 3.86 (vLLM) vs 1.82 (colocated) vs 1.07 (PD-A) [D].
- Little's law holds on the client numbers: in-flight = qps x mean latency: vLLM 15.44 x 31.9 = 492; PD-A 8.53 x 13.1 = 112;
  colocated crusoe 7.33 x 20.8 = 152 [D]. Lanes are not all in flight: 491/640 (77 %) for vLLM, 112/256 (44 %) for PD-A,
  141-152/256 (55-59 %) colocated [FH effective_concurrency]. **Open:** what holds the idle lanes (trace inter-turn delay,
  client ramp, or errors) - answer from per-lane credit/start timestamps in `profile_export.jsonl` (not copied; 62-361 MB).

## 2. Server-side time split per role

### 2a. vLLM PD R4 (P DP2 GPUs 0,1 a4w4 MoE; D DP2 GPUs 2,3; Mooncake ionic_2; UMBP) [FH]

| quantity | P rank0 / rank1 | D rank0 / rank1 | source |
|---|---|---|---|
| computed (uncached) prefill tok/s per GPU | 38,871 / 40,012 | - | steplog-p, `research/data/vllm_p_steplog_ts.json` |
| busy fraction (sum step dt / window) | 0.918 / 0.921 | 0.999 / 0.999 | steplog |
| tokens per step mean (p50) | 13,225 / 13,593 (16,384) | 1,126 / 1,124 | steplog |
| step dt p50 | 331 ms (full 16,384-tok chunks: 346 ms p50, 445 ms p90, ctx_sum p50 252k) | 99 ms | steplog |
| running reqs per rank avg (p50 / p90 / max) | 3.4 / 3.3 | 208.6 / 208.1 (225 / 254 / 282) | server_metrics gauge `vllm:num_requests_running` |
| waiting per rank avg (p90 / max) | capacity 27.4 / 29.1 (75 / 225-237); deferred 1.1 | capacity 0.73; deferred (KV in) 3.0-3.1 | `vllm:num_requests_waiting_by_reason` |
| KV-fetch stage gauges | in_progress 0.5-0.6 | in_progress 2.3, waiting_to_start 0.73 | `vllm:num_requests_kv_fetch_by_stage` |
| KV usage avg (p90) | 3.4 % / 3.3 % | 59.6 % / 59.3 % (72.5 %) | gauge; D pool 40.7 M tokens/rank (decode.log `GPU KV cache size`) |
| queue time mean (p50) | 3.46 / 3.88 s (1.46-1.56) | 0.44 s | `vllm:request_queue_time_seconds` |
| prefill (inference) time mean | 0.754 / 0.763 s | - | `vllm:request_prefill_time_seconds` |
| KV transfer (mooncake xfer) | mean 27 ms, p50 ~20 ms; 4.1-4.3e8 B mean per xfer; n=25,016 | - | `vllm:mooncake_xfer_time_seconds`, `_bytes_transferred` |
| decode step model | - | dt = 19.6 ms + 0.359 ms x reqs (decode-only steps) | `analysis/steplog.txt` (llying_repro run dir) |
| accept length | - | synthetic 3.51 (`rejection_sample_method: synthetic`) | decode.cmd |
| prefix cache | overall 0.980 = GPU 0.412 + UMBP CPU/ext 0.568; computed 279.9 M of 7.06 B client input tokens | | `agentx_conc640_conc640.json` server_metrics.cache/tokens |

Per-minute series: `research/data/vllm_{p,d}_steplog_per_minute.csv` (P ~38-47k tok/s/rank every minute; D 210-258
reqs/rank from minute ~10 on).

### 2b. SGLang PD-A (P TP4 DPA4 EP4 GPUs 0-3; D TP4 DPA4 EP4 GPUs 4-7; MoRI ionic_0..3; c256) [FH]

Per-DP-rank cap: `max_running_requests=64` on both P and D (log line `max_total_num_tokens=..., max_running_requests=64`,
p0/d0 server.log; 256 passed / dp 4). D `--cuda-graph-max-bs-decode 64`, D pool 27.68 M tokens/rank [FH d0 server.log:717].

Whole 1240 s window (`research/data/pda_log_ts.json`, `pda_stage_split.json`, server_metrics gauges):

| quantity | DP0 | DP1 | DP2 | DP3 | source |
|---|---|---|---|---|---|
| P uncached tok/s | 12,575 | 13,856 | 10,113 | 12,291 | sum `#new-token` / window |
| P cached tok/s | 282,139 | 257,869 | 299,690 | 228,303 | sum `#cached-token` / window |
| P batch-level hit | 95.7 % | 94.9 % | 96.7 % | 94.9 % | cached/(new+cached) |
| P seconds with >=1 prefill batch | 0.82 | 0.82 | 0.80 | 0.79 | log timestamps |
| P back-to-back batch rate (lines with `#queue-req`>=1) | 17,518 tok/s, gap p50 922 ms | 17,757, 913 ms | 17,224, 932 ms | 17,478, 925 ms | logged `input throughput`, `pda_prefill_busy_rate.txt` |
| P `#queue-req` mean (p95 / max) | 1.7 (7 / 27) | 3.0 (8 / 19) | 0.6 (3 / 18) | 3.0 (10 / 24) | skill extractor |
| P `#inflight-req` mean (p95 / max) | 4.1 (8 / 26) | 3.4 (7 / 19) | 4.4 (9 / 19) | 3.8 (8 / 21) | skill extractor |
| D `#running-req` mean of all log lines (p90 / max) | 18.8 (29 / 36) | 15.4 (26 / 34) | 19.2 (30 / 39) | 18.3 (28 / 37) | `sgl_log_ts.py` |
| D `#transfer-req` mean | 8.1 | 7.3 | 7.5 | 7.3 | log |
| D `#prealloc-req`, `#retracted-req`, `#queue-req` | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | log + gauges |
| D gen tok/s | 2,232 | 1,850 | 2,274 | 2,190 | log `gen throughput` |
| D step time est. p50 (= running x accept_len / gen tok/s) [D] | 29.5 ms | 29.3 ms | 29.6 ms | 29.5 ms | log |
| D accept length | 3.50 | 3.50 | 3.50 | 3.50 | gauge `sglang:spec_accept_length` |
| D KV usage avg (p90) | 18.1 % (28 %) | 17.4 % | 18.1 % | 17.1 % | gauge `sglang:token_usage` |

Steady minutes only (bench minutes 5-9 and 12-19; 0-4 = ramp, 10-11 = KV-transfer failure stall, 20 = tail;
`research/data/pda_steady_minutes.txt`): P uncached tok/s per rank 15,871 / 16,937 / 12,520 / 16,322 (= 72-97 % of the
back-to-back rate of ~17.5k, mean 88 % [D]); P queue 0.9-4.1; P inflight 4.2-5.3; D running 19.4-24.8 (30-39 % of 64);
D transfer 9.7-11.0; D gen 2.2-2.8k tok/s per rank.

Per-request stage latencies (server_metrics histograms, all 4 ranks pooled; `research/data/pda_stage_split.json`) [FH]:

| stage (SGLang `RequestStage`) | mean | p50 (rank range) | p90 (rank range) |
|---|---|---|---|
| P `queue_time_seconds` | 0.92 s | 7-10 ms | 25-880 ms |
| P `prefill_bootstrap` | 0.12 s | 0.7-0.8 ms | 3.9-4.2 ms |
| P `prefill_forward` (first forward entry -> prefill finished, all chunks) | 2.02 s | 1.73-1.76 s | 2.20-2.59 s |
| P `chunked_prefill` (per non-final chunk; n=3,293) | 1.24 s | 0.93-1.00 s | 1.85-1.95 s |
| P `prefill_transfer_kv_cache` (transfer-queue entry -> transfer done) | 0.78 s | 0.86-0.87 s | 1.07-1.12 s |
| P `kv_transfer_total_mb` / `kv_transfer_speed_gb_s` | 220.5 MB | 146-171 MB / 0.22-0.28 GB/s | 375-500 MB / 4.1-5.9 GB/s |
| D `decode_transferred` (D-side wait until KV arrived) | 3.64 s | 2.26-2.35 s | 3.77-4.08 s |
| D `decode_waiting` / `decode_prepare` / `decode_bootstrap` | 0.2 ms / 0.14 ms / 1.1 ms | | |
| D TTFT (server) | 4.15 s | 2.32 s | 3.39 s |
| D ITL (server) | 9.3 ms | 7.9 ms | 13.5 ms |

Stage definitions [FH, sglang 6be0d75 `python/sglang/srt/observability/req_time_stats.py`]: `prefill_forward` observed in
`set_prefill_finished_time` as `ts - last_forward_entry_time` (l. 916-922); `prefill_transfer_kv_cache` = `ts -
prefill_transfer_queue_entry_time` (l. 1108-1115); transfer latency falls back to `completion_time -
prefill_transfer_queue_entry_time`, "only capture the last chunk" (l. 1028-1036). Decode stat lines are emitted every
`decode_log_interval`=40 decode forwards (`metrics_reporter.py:927`, 6be0d75); decode stat lines in d0/server.log appear
only from 01:23:37 (= start of profiling) although decode ran from 00:52 [FH; cause not read].

KV-transfer failures [FH d0/p0 server.log]: 376 `Decode transfer failed ... KV transfer failed: Work Request Flushed Error`,
359 of them on DP1, continuous from 01:33:24 to 01:44 (plus 24 at 01:05 in the warmup). The D histogram
`decode_deferred_kv_release_seconds` has n=351 at ~30 s ("Deferred KV release ... timed out after 30.0s"), equal to the 351
`InvalidInferenceResultError` rows of the aiperf console error table (inferencex_result.json counts 357). P DP1 kept
prefilling at ~17k tok/s during that period (per-minute csv), so its output was discarded. The 136,868 score therefore
includes ~10 min with one of four DP pairs failing transfers.

### 2c. SGLang #5034 colocated c256 (CI, crusoe repro, openai repro) [FH]

| quantity | CI | crusoe repro | openai repro | source |
|---|---|---|---|---|
| uncached prefill tok/s per GPU (rank range) | 8,946-9,249 | 8,842-9,075 | 8,821-9,057 | `s2{ci,cru,oai}_log_ts.json` |
| seconds with >=1 prefill batch | 0.58 | 0.58 | 0.57 | log |
| new tokens per prefill batch mean | 15.5-15.9k | 15.4-15.7k | 15.5-15.8k | log (chunk 16,384) |
| running per rank avg (gauge) | 20.6-24.1 | 19.9-22.0 | 20.1-21.9 | `sglang:num_running_reqs` (cap 64) |
| waiting `num_queue_reqs` per rank avg | 14.9-19.6 | 18.2-19.7 | 16.2-16.9 | gauge |
| token usage avg | 14.6-16.3 % | 13.5-15.7 % | 13.0-16.1 % | gauge |
| queue time mean (p50) | 7.25 s (0.81-0.96) | 8.47 s (0.92-0.96) | 7.56 s (0.91-0.97) | `sglang:queue_time_seconds` |
| `prefill_forward` mean (p50) | 1.06 s (0.50-0.51) | 1.07 s (0.50-0.51) | 1.08 s (0.50-0.51) | stage histogram |
| decode step est p50 | 41-46 ms | 41-43 ms | 40-43 ms | log [D formula as above] |
| gen tok/s per rank | 1,568-1,992 | 1,657-1,817 | 1,719-1,820 | log |
| server prefix hit | 0.964 | 0.964 | - | inferencex_result / IX json |

## 3. Bottleneck reads (llm-pd-bottleneck-finder method)

### vLLM PD R4 c640 - prefill-bound [FH counters]
1. State 1 (P input): waiting(capacity) 27-29/rank avg, p90 ~75, max 225-237; P queue time mean 3.5-3.9 s. **Deep.**
2. State 2 (P outbound / KV send): P kv_fetch in_progress 0.5-0.6, completed_waiting 0.5-0.6; mooncake xfer 27 ms mean. **Shallow.**
3. State 3 (D admission): D waiting(capacity) 0.73. **Shallow.**
4. State 4 (D KV-in): deferred 3.0, kv_fetch in_progress 2.3. Shallow.
5. State 5 (D running): 208/rank (p90 254, max 282); KV 59.6 % (p90 72.5 %). D max_num_seqs not found in decode.log
   (open), so occupancy vs cap is not computed.
- P steps are busy 92 % of wall time at 13.2-13.6k tokens/step. Verdict: **prefill-bound** (state 1 deep, state 2 shallow,
  D not backed up). Transfer exonerated (state 2 shallow).

### SGLang PD-A c256 - no queue backed up; P is the most utilised stage [FH counters, D utilisation]
1. State 1 `#queue-req` (P): mean 0.6-3.0, p95 3-10. Not deep.
2. State 2 `#inflight-req` (P): mean 3.4-4.4, p95 7-9. Not deep (but deeper than state 1).
3. State 3 `#prealloc-req` (D): 0 everywhere. Empty.
4. State 4 `#transfer-req` (D): 7.3-8.1 mean (9.7-11 in steady minutes).
5. State 5 `#running-req` (D): 15-19 mean (19-25 steady) of a per-rank cap of 64 = 24-39 %. D has headroom.
- No state is deep, so by the skill's rule the counters name no saturated stage at c256: the run is load-limited
  (112 requests in flight on 8 GPUs). Of the three stages, P is the closest to saturation: steady-minute P throughput is
  72-97 % (mean 88 %) of its back-to-back batch rate [D], D runs at 30-39 % of its running cap.
- The earlier "P-bound" reading is consistent with P utilisation but not with the queue counters (no P backlog). The
  control that would settle it is a concurrency step (c256 -> c384/c512) with the same servers: a P-bound pipeline grows
  `#queue-req` on P and keeps D running flat; a load-limited one raises both P and D throughput.
- Transfer: state 2 shallow, D transfer-in 7-11, `prefill_transfer_kv_cache` 0.78 s mean per request. Transfer is not
  shown to be the bound, but it carried the run's only failure (DP1 Work Request Flushed from 01:33:24).
- Inconsistency left open: Little's law on P inflight (3.8/rank at 2.14 req/s/rank [D]) gives ~1.8 s residence, while the
  measured `prefill_transfer_kv_cache` mean is 0.78 s. What the inflight list holds between forward finish and
  transfer-queue entry is unread; answer by reading `disagg_prefill_transfer_queue` insertion in prefill.py (6be0d75).

### SGLang #5034 colocated (not PD; skill rule not applicable) [FH]
- Waiting queue 15-20/rank while running is ~21/rank (33 % of 64) and token usage ~15 %; prefill batches in 57-58 % of
  seconds; queue time mean 7-8.5 s with p50 ~0.9 s. Which admission limit keeps 15-20 requests waiting with KV and
  running seats free is not measured; answer with SGLang's PrefillAdder / batch-admission decision per iteration
  (scheduler status logger or a per-iteration trace).

## 4. Cross-engine per-GPU comparisons [D from FH numbers above]

| per-GPU quantity | vLLM PD | SGLang PD-A | SGLang colocated |
|---|---|---|---|
| uncached prefill tok/s per P GPU, window avg | 38.9-40.0k | 10.1-13.9k (steady 12.5-16.9k) | 8.8-9.2k (shared with decode) |
| back-to-back prefill rate per GPU at 16k-token chunks | 16,384 / 346 ms = 47k (ctx_sum p50 252k) | ~17.5k (gap ~0.92 s, cached p50 148-292k per batch) | - |
| decode running reqs per D rank | 208 | 15-19 (steady 19-25) | ~21 |
| decode step | 99 ms p50 at reqs p50 219 | ~29.5 ms at ~20 reqs | ~41-46 ms at ~21 reqs (mixed with prefill) |
| output tok/s per D GPU | 7,362 | 2,053 | 1,774 |
| request rate per P GPU | 7.7 req/s | 2.1 req/s | - |
| KV transfer per request | 27 ms mean (mooncake op, ~0.42 GB) | 0.78 s (stage, 0.22 GB) | - |
| server prefix-cache hit | 0.980 (GPU+UMBP) | 0.940 (GPU radix) | 0.964 |

- vLLM's per-step decode model predicts 19.6 + 0.359 x 20 = 26.8 ms at 20 reqs, next to SGLang D's ~29.5 ms at ~20 reqs
  [D; different engines, step definitions differ]. The decode-side gap in the table is batch size (208 vs ~20), not the
  per-step time at equal batch.
- At equal 16k-token chunks with comparable cached context, the SGLang P DP rank completes a batch every ~0.92 s vs
  vLLM's 346 ms step: ~2.7x [D]. Differences that are on record and could contribute (not measured individually): vLLM P
  MoE a4w4 (`VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`, arm.sh) vs SGLang P defaults; SGLang P is DP-attention + EP4 across 4
  GPUs (all four ranks show the same ~0.92 s gap) vs vLLM DP2 TP1; the two gap/dt definitions are not identical.
- Ceiling arithmetic [D]: at ~17.5k tok/s back-to-back and 5,581 uncached tokens/request, one SGLang P rank sustains
  <= ~3.1 req/s, so 4 P GPUs cap PD-A at ~12.5 qps = ~200k tok/s/GPU over 8 GPUs (if D and transfer keep up). Matching
  vLLM's 3.86 qps/GPU needs a higher per-GPU prefill rate, a lower uncached-token count per request, or both.
- Uncached work vs theory [D]: PD-A computed 60.5 M tokens vs (1-0.9649) x 1.333 B = 46.8 M theoretical (+29 %); vLLM
  279.9 M vs (1-0.9667) x 7.06 B = 235 M (+19 %).

## 5. Open questions (with the measurement that answers each)
1. Why only 44 % of PD-A lanes are in flight (55-59 % colocated, 77 % vLLM): per-lane timelines from `profile_export.jsonl`.
2. Is PD-A P-bound or load-bound at c256: concurrency step on the same PD-A servers, read P `#queue-req` and D running.
3. Where SGLang P spends ~0.92 s per 16k chunk: torch/rocprof trace of one P batch (attention vs MoE vs DP-attn sync),
   then an a4w4 P arm (vLLM R4 used a4w4).
4. Cause of DP1 `Work Request Flushed Error` from 01:33:24 (rail/NIC for rank 1): MoRI/ionic counters on that rail.
5. vLLM D max_num_seqs (running-cap occupancy): engine config dump of the decode leg.
6. Why decode stat lines in PD-A appear only from profiling start: read the D-side `forward_ct_decode` update path.
7. What the P inflight list holds before transfer-queue entry (Little's-law mismatch, section 3).
8. Colocated admission limit (waiting 15-20 with free seats): per-iteration admission decision log.

## 6. Second pass (2026-11-27 ~05:10): cross-check, scheduler-loop split, answers to Q6 / part of Q7

New scripts: `scripts/analysis/sgl_batch_stats.py` (independent parser of `Prefill batch` / `Decode batch` lines over an
explicit window, per rank + per-minute series), `aiperf_server_metrics.py` (generic reader of aiperf
`server_metrics_export.csv`, all three sections), `ef_sched_stage.py` (scheduler-loop split). Outputs:
`research/data/sgl_{pdA_s3a10f_profiling,s2_crusoe_colo,s2o_openai_colo,ci5034_colo}.json`,
`aiperf_srvmetrics_{pdA_s3a10f,vllm_pd_1124T1544}.{json,txt}`, `ef_srvmetrics_*.json`, `ef_sched_stage_*_split.txt`.

### 6a. Independent re-extraction agrees with sections 2b/2c [FH logs, exact 1200 s profiling window 01:23:35-01:43:35]

| PD-A, per DP rank | DP0 | DP1 | DP2 | DP3 | total |
|---|---|---|---|---|---|
| P uncached tok/s (sum `#new-token`/1200 s) | 12,863 | 13,608 | 10,417 | 12,646 | 49,534 |
| P batch hit (cached/(new+cached)) | 95.8 % | 95.1 % | 96.7 % | 94.9 % | 95.7 % |
| P `#queue-req` mean / p90 / max | 1.7 / 5 / 27 | 3.0 / 7 / 19 | 0.6 / 2 / 18 | 3.0 / 8 / 24 | |
| P `#inflight-req` mean / p90 / max | 4.1 / 7 / 26 | 3.5 / 6 / 19 | 4.4 / 8 / 19 | 3.7 / 6 / 21 | |
| P lines (prefill batches) in 1200 s | 1,265 | 1,176 | 1,213 | 1,177 | |
| D `#running-req` mean / p90 / max (cap 64) | 19.1 / 29 / 36 | 15.6 / 26 / 34 | 19.5 / 30 / 39 | 18.5 / 29 / 37 | |
| D `#transfer-req` mean / p90 | 8.3 / 15 | 7.5 / 13 | 7.7 / 13 | 7.5 / 13 | |
| D `#prealloc-req`, `#queue-req`, `#retracted-req` | 0 | 0 | 0 | 0 | |
| D gen tok/s (logged) | 2,267 | 1,871 | 2,302 | 2,193 | 8,633 |

The server counter `sglang:uncached_prompt_tokens_histogram` on P gives 60.48 M uncached tokens = 48.8k tok/s over its
window [FH `aiperf_srvmetrics_pdA_s3a10f.txt`], matching the log sum (49.5k). Colocated runs (same parser, 3600 s
windows): uncached 35.6-36.1k tok/s per 4 GPUs, P-side `#queue-req` 15-19/rank, running ~20-24/rank [FH
`sgl_*_colo.json`]; i.e. sections 2b/2c reproduce.

### 6b. Scheduler-loop wall-time split [FH counter `sglang:scheduler_stage_seconds`, profiling window]

| run / role (per rank, 4 ranks alike) | process_batch_result | run_batch | get_next_batch_to_run | idle | loop passes/s |
|---|---|---|---|---|---|
| PD-A P | 67.0-67.9 % | 15.2-18.0 % | 13.0-15.0 % | 39-40 s of 1240 (3.2 %) | 101 |
| PD-A D | 86.4-87.1 % | 7.6-8.3 % | 4.1-4.3 % | 0-10 s of 1240 | 65 |
| #5034 colocated crusoe | 74.0-74.6 % | 13.0-14.0 % | 11.6-12.1 % | 5 s of 3640 | 25 |
| #5034 colocated CI | 76.0-76.7 % | 12.5-13.5 % | 9.7-11.2 % | 6 s of 3640 | 25 |

`forward_overlap` label is `none` on every row (the metric's help text: "including unavailable timing"), so these
numbers do not say how much CPU time is hidden under GPU work. They do say the PD-A P scheduler is non-idle 97 % of the
window, so P has work almost all the time; what fraction of that is GPU-busy is not measured here (needs a P trace).

### 6c. Answer to Q6 (decode stat lines only from profiling start) [FH]
aiperf `warmup_metrics.output_sequence_length` = 1 token for all 535 warmup requests
(`s3a10f/bench/aiperf_artifacts/profile_export_aiperf.json`). Decode stat lines are emitted every 40 decode forwards
(`metrics_reporter.py:927`, 6be0d75). With 1-token warmup outputs the D stage histogram shows `fake_output` and
`decode_transferred` counts equal (e.g. 70/70 on DP0 in `metrics_before_1.txt`); that D ran no decode forwards in warmup
is the reading consistent with both facts [2H: not traced]. Same pattern in the #5034 CI log (first decode line 11:01:52,
profiling start 11:01:49) [FH].

### 6d. Q7 (P inflight list) - what the code says [FH sglang 6be0d75 `disaggregation/prefill.py`, fetched with gh]
- A finished request is moved into `disagg_prefill_transfer_queue` inside `process_batch_result` right after
  `set_prefill_finished_time` (l. 1153, 1214-1218); `#inflight-req` = `len(disagg_prefill_transfer_queue)`
  (`metrics_reporter.py:772`).
- In the overlap loop (`event_loop_overlap_disagg_prefill`, l. 892) finished transfers are retired by
  `process_disagg_prefill_transfer_queue()` once per loop pass (l. 1034). Polling transfers *while* a forward result is
  pending needs env `SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING` and `_supports_result_wait_polling()`, which is
  False whenever a speculative algorithm is set (l. 824-836, 852-862). PD-A runs DSPARK, and the P log has no warning line
  from that path (env unset).
- The loop makes ~101 passes/s (6b), but 67 % of loop time is in `process_batch_result`, which blocks on the oldest
  forward. Whether retirement of finished transfers is delayed by those blocking waits (which would inflate both
  `#inflight-req` and the measured `prefill_transfer_kv_cache` ~0.8 s, independent of size: p50 0.86 s for 146-171 MB
  p50 payloads, speed p50 0.22-0.28 GB/s) is **open**. Measurement: MoRI-side per-transfer completion timestamps vs the
  P-side retire timestamp for the same rooms (or the D-side `decode_transferred` end vs P `prefill_finished` per rid
  from a request trace).

### 6e. KV-transfer and host-tier volumes [FH counters, D = division by window]

| quantity | SGLang PD-A (MoRI, 4 rails ionic_0..3) | vLLM PD R4 (Mooncake, ionic_2; UMBP) |
|---|---|---|
| bytes sent P->D in profiling window | 2.31 TB in 1240 s = 1.86 GB/s (14.9 Gb/s) | 10.57 TB in 3630 s = 2.91 GB/s (23.3 Gb/s) |
| transfers / mean size | 10,486 / 220 MB | 25,016 / 423 MB (56,038 requests: fewer transfers than requests) |
| per-transfer time | stage `prefill_transfer_kv_cache` mean 0.78 s (definition: queue entry -> retire) | `mooncake_xfer_time` mean 27 ms, p50 ~20 ms (op time) |
| failures | 352 `Work Request Flushed` on D DP1 (d0 server.log) | `mooncake_num_failed_transfers` = 0 |
| host-DRAM tier | none | UMBP store 2.43 GB/s, load 0.39 GB/s (P side) |

The two per-transfer times are not the same measurement (stage residence vs transport op), so the 0.78 s vs 27 ms gap
is not a like-for-like bandwidth comparison.

### 6f. Remaining open (added)
9. vLLM decode `max_num_seqs`: not in decode.cmd nor decode.log (grep), observed max 282 running/rank; needs
   `vllm serve` config dump of the decode leg.
10. P GPU busy vs scheduler busy on SGLang PD-A: rocm-smi/rocprof on P during a run (scheduler non-idle 97 % is CPU-side).
