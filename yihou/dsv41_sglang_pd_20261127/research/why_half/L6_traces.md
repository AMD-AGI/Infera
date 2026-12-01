# L6 - Existing traces and profiles: SGLang vs vLLM, DeepSeek-V4.1-Flash, MI355X

Written 2026-11-29 (lens 6 of the "why half" analysis). Tags: [FH] = read by me in the named file/log/code line or
computed by a command I ran on that file; [2H] = arithmetic/inference on [FH] numbers, or someone else's statement.
All per-GPU numbers: SGLang engine = TP4 DPA4 EP4 on 4 GPUs (1 DP rank = 1 GPU); vLLM leg = DP2 x TP1 on 2 GPUs
(1 DP rank = 1 GPU), MoE TP2 across the 2 GPUs (AgRs).

## 0. Short answer

1. **No kernel-level trace of SGLang serving (P or D) exists for this model.** [FH: `find` over crusoe
   `/shared_nfs/yihou/{dsv41_vllm_pd_20261119,dsv41_kf_20261120,inproc_bench_20261125,dsv41_sglang_pd_20261127}`
   (maxdepth 10) and the local workspaces for `*.trace.json*`, `*profiler_out*`, `*.topk.json`, `top_ops*`: every hit
   is vLLM (inproc decode, llying repro P/D), or other models (muse = GLM, kimik3).] The only SGLang per-op data are
   synthetic in-process runs (`inproc_bench_20261125/sglang_inproc/tool2_perop/results_20261125/`, 2026-11-25).
2. What exists for SGLang P: a per-op (module-level, graph-replay timed) split of one synthetic 16,384-token-per-rank
   forward at shallow context (prefix 0 / 16k): **436 ms per forward**, of which the residual
   "mHC boundary + row transport + collectives" is 185.6 ms (42.5 %), routed experts 106.7 ms (24.5 %),
   attention block 83.3 ms (19.1 %). No kernel split of the 42.5 % row. [FH, section 2]
3. What exists for vLLM P: serving torch-profiler traces of our repro (2 ranks, at ~3300 s). Per full 16,384-token step
   (per GPU): **317-343 ms wall, kernel sum 309-316 ms**: comm 124 ms (~40 %), dense GEMM 58 ms, routed MoE 52-53 ms,
   sparse MLA 23 ms, mHC 18 ms, indexer 9-16 ms, engram 4.7 ms, other 18-19 ms. [FH, my script over the traces, section 3]
4. Serving-log cadence of SGLang P in the s6 c1536 scored window: every DP rank runs ~1.92 prefill batches/s
   (mean 520 ms per batch), mean 15.56k new tokens per batch (83-88 % of batches full 16k), **29.9k computed tok/s
   per GPU**, vs vLLM R14 42.8k (repro 39.2-40.2k) computed tok/s per P GPU. [FH log counts, section 4]
5. The single largest per-op difference visible in data that exists: routed MoE 106.7 ms (SGLang synthetic, a8w4 untuned)
   vs 52-53 ms (vLLM serving, a4w4) per 16k-token step per GPU [2H: cross-method comparison, see caveats]. The 42 % comm
   row is similar in share on both sides but SGLang's is not split into transfer / peer-wait / mHC compute.
   Whether these explain the serving gap cannot be settled without the capture in section 6.

## 1. Inventory: what timing data exists, per engine and phase

| # | engine | phase | kind | shape | path | status |
|---|---|---|---|---|---|---|
| A | SGLang 6be0d75 | P | tool2 per-op, graph-replay per module, synthetic | ISL 32,768, chunk 65,536 -> 16,384/rank, hit 0, 1 req/rank, balanced routing | `yihou/inproc_bench_20261125/sglang_inproc/tool2_perop/results_20261125/t2_p1d__DeepSeek-V41-Flash_prefill_isl32768_chunk65536_hit0_tp4_dp4_ep4_fp8_e4m3_20261125.md` | [FH] exists, no kernel table |
| B | SGLang | P | same | ISL 16,384, chunk 16,384 -> 4,096/rank, hit 0 | `.../t2_p1b__..._prefill_isl16384_chunk16384_hit0_...md` | [FH] |
| C | SGLang | P | same | ISL 16,384, 4,096/rank, hit 50 % | `.../t2_p2b__..._prefill_isl16384_chunk16384_hit50_...md` | [FH] |
| D | SGLang | D | tool2 per-op + Kineto kernel table, one graph | decode ISL 1,024 / 8,192, CONC 16/64 (4-16 req/rank), no spec | `.../t2_d2__*, t2_d3__*, t2_d8k__*` | [FH] |
| E | SGLang | D (spec) | tool2 DSPARK forward sum | ISL 1,024, CONC 16, sim accept 3.51 | `.../t2_mtp2__*` | [FH] |
| F | vLLM (llying repro, R5 config c640) | P serving | torch profiler chrome trace, 2 ranks, ~5.3 s window, 2026-11-24 ~18:02 | real AgentX traffic | crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544/trace-p/*.pt.trace.json.gz`, summary `analysis/trace-trace-p-*.txt`, `trace-p/*profiler_out.txt` | [FH] |
| G | vLLM repro | D serving | same, ~3.1 s window | real traffic | `.../trace-d/*`, `analysis/trace-trace-d-*.txt` | [FH] |
| H | vLLM repro | P and D | steplog (per-step dt, tokens, graph mode), 3600 s | real traffic | `.../analysis/steplog.txt` | [FH] |
| I | vLLM (llying R14 c704) | P serving | rank-0 profile 5.38 s at ~3300 s | real traffic | llying repo `raw/pd1p1d-c704-r4-hipvmm-1125T1617/`; local copy of his text only: `yihou/dsv41_sglang_pd_20261127/debug/llying_fb00ff0/EXPERIMENT.zh-CN.md:570-573` | [2H] (his numbers; no trace copied locally) |
| J | vLLM 9c1d45c2 (KF kfp-a2) | P serving, cold warm-up, Mooncake TCP | Muse calibrated rocprofiler-sdk, 4 ranks x 20 MIXED 16k steps | 2 req x 8,192 per step | `yihou/dsv41_kf_20261120/results/kfp-a2-prefill-rollup.md`, `kfp-a2-prefill-table.md`, `hot_ops.md` | [FH] |
| K | vLLM (KF kfp-b) | D, colocated proxy | same profiler, 8 ranks, 571 decode steps | 29-64 req/rank x 6 | `yihou/dsv41_kf_20261120/results/kfp-b-decode-rollup.md`, `hot_ops.md` section 3 | [FH] |
| L | vLLM inproc tool3 | D (spec step) | torch profiler, 2 ranks x 5 steps + unprofiled twin | shape A: 224 req/rank, ISL 173k, DSpark K=5, acc 3.51 | `yihou/inproc_bench_20261125/vllm_inproc/tool3_spec_step/results_20261125/shapeA_top_kernels.md` (+ `results_20261126_*` overlay A/Bs) | [FH] |
| M | SGLang | P or D serving | any kernel trace | - | - | **missing** |
| N | SGLang | P | kernel split of the 42 % "boundary + collectives" row; deep-context (>16k prefix) per-op | - | - | **missing** |
| O | SGLang | D | per-op at serving shape (~85-90 req/rank, ctx ~120k, 6 tok/req) | - | - | **missing** |

Not relevant here: `muse_agentx_opt_20261027/profiles/*` (GLM-5.2), `kimik3/sgl/prof/r2` (Kimi), `muse_vllm_20261118/runs/*/prof`.

## 2. SGLang P: synthetic per-op split (A, B, C) [FH unless tagged]

Method (file header of A): sglang `0.5.23.dev20261111+g6be0d75ae0` (+dirty), aiter 285579b62, torch 2.11.0+rocm10;
each op timed by 3 graph replays; full forward run eager "the way the server runs a chunk"; max over ranks.
Roll-up / TTFT ratio 0.995-0.998. Routing is seeded-balanced, so EP imbalance is absent by construction.

Per forward, per rank (= per GPU), A (16,384 new tokens/rank; chunks at prefix 0 and 16,384):

| op (tool2 row) | prefix 0 (ms) | prefix 16,384 (ms) | share |
|---|---|---|---|
| `layer.<rest>` = mHC boundary (hc_post+hc_pre+norms, fused) + row transport + collectives | 186.02 | 185.14 | 42.5 % |
| `mlp.experts` (routed) | 106.86 | 106.63 | 24.5 % |
| `attn.<rest>` = q/kv norm+rope+wo_a (fused) + kv write + sparse attn kernel | 82.06 | 84.55 | 19.1 % |
| `attn.wq_b` | 18.77 | 18.78 | 4.3 % |
| `attn.wo_b` | 16.29 | 15.93 | 3.7 % |
| `mlp.shared_experts` | 14.60 | 15.19 | 3.4 % |
| engram gate | 10.96 | 10.93 | 2.5 % |
| `attn.sources` (compressor + indexer) | 4.16 | 5.78 | 1.1 % |
| `mlp.gate` / `attn.wqkv_a` / `mlp.topk` | 4.84 / 4.12 / 2.58 | 4.88 / 3.42 / 1.89 | 1.1 / 0.9 / 0.5 % |
| `mlp.<rest>` (shared+routed add, post-expert collective) | -16.28 | -16.43 | -3.7 % (negative residual: per-op replays sum to more than the parent; cause not read) |
| **forward** | **436.05** | **438.59** | rate 37.5k new tok/s per GPU (file: "prompt rate 37,465 tok/s") |

- B (4,096 new tokens/rank): 121.9-123.4 ms per forward = 33.4k tok/s per GPU; same shares (41.6 / 25.1 / 19.0 %).
  C (hit 50 %): 123.0-123.6 ms per 4,096-token chunk; compute rate 33.2k tok/s.
- Late layers (>= 20, 20 of 40 layers) run only on 128 tail rows under decoder SWA bounded replay; per-layer cost
  ~0.64-0.70 ms vs ~5.3-5.8 ms for early layers at 4,096 tokens (B, "Per layer kind"). So the P cost is concentrated in
  layers 0-19.
- The 42.5 % row is a residual: it mixes mHC compute kernels, DP-attention token gather/scatter ("row transport") and
  the collectives. Prefill tool2 has no Kineto kernel table (`grep -c "nccl|allgather"` on A = 0). In the decode runs
  (D) the same row is split: `ncclDevKernel_Generic_1` 50-54 % and `aiter::allgather_vec` 35-44 % of the row's GPU
  time, mHC kernels (`_hc_boundary_partial_kernel`, `_rmsnorm_sinkhorn_kernel`) 2-5 % (`t2_d3__*conc64*`, `t2_d8k__*`,
  `t2_mtp2__*`, Hotspots). Whether prefill has the same mix is not measured.
- Effective chunk in serving is the same as A: s6 P command passes `--chunked-prefill-size 65536`
  (crusoe `runs/s6-p16d8/p0/cmd.txt`), the server log records `chunked_prefill_size: 16384, max_prefill_tokens: 16384`
  (`runs/s6-p16d8/p0/server.log`, server_args line), because DP attention divides by `attn_dp_size`
  (`debug/sglang_6be0d75/python/sglang/srt/arg_groups/parallel_hook.py:344-352`). So A is the per-rank shape the s6 P
  runs, except context depth, batch composition and routing.

## 3. vLLM P: serving traces (F, H, I, J)

### 3a. Our repro (F), per full 16,384-token step [FH: python over `trace-p/*.pt.trace.json.gz`, run on the crusoe login node]

Step window = GPU annotation `execute_context_N(T)_generation_0(0)` with T >= 16,000; kernels bucketed by name with the
same regex I propose for SGLang in section 6 (comm = `nccl`; moe_routed = `gemm[12]_a4w4|mfma_moe|moe_sort*|topkGating|
dynamic_per_group_scaled_quant`; sparse_mla; indexer = `pa_mqa_logits|radix_topk`; mhc; engram; dense_gemm =
`flydsl|bmm_a8w8|gemm_a8w8|Cijk|bpreshuffle` - includes wq_b/wo_b/shared expert/wqkv; other = rest).

| rank | full-16k steps in window | wall per step | kernel sum | comm | dense GEMM | MoE routed | sparse MLA | other | mHC | indexer | engram |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DP0 | 3 | 342.6 ms | 316.1 ms | 124.0 (39 %) | 58.9 | 52.4 | 23.2 | 18.9 | 18.1 | 15.9 | 4.7 |
| DP1 | 10 | 317.2 ms | 308.6 ms | 124.6 (40 %) | 58.1 | 53.3 | 22.6 | 18.4 | 18.2 | 8.8 | 4.7 |

- Whole window (analysis summary, `analysis/trace-trace-p-dp0*.txt`): 5,342 ms window, GPU busy 4,994 ms (93 %);
  comm 2,772 ms; `ncclDevKernel_Generic_1` 1,464 calls, mean 1.89 ms. In that window 16 steps > 20 ms carried
  134,083 (DP0) / 205,123 (DP1) tokens in 4,629 / 4,674 ms of step wall time.
- Comm contains peer-rank wait (one stream, AgRs collectives across the 2 DP ranks); not separated in the trace.
- Steplog over 3600 s (H): P cadence mean 273.6 / 275.4 ms, p50 314 / 318 ms; tokens/step p50 16,384; 39.2k / 40.2k
  computed tok/s per rank; 1,301 / 1,317 dummy steps.

### 3b. llying R14 (I) [2H: his text, `debug/llying_fb00ff0/EXPERIMENT.zh-CN.md:570-573`]

Rank 0, 5.38 s at ~3300 s: comm (`ncclDevKernel_Generic_1`) 2,281 ms = 42 %; routed MoE a4w4 GEMM ~830 ms; sparse MLA
256 ms; shared expert ~250 ms (4.7 %). R1 c768 profile: RCCL 32 % / 38 % (rank 0/1), MoE GEMM 26 %, other 17 %,
dense GEMM 8 %, indexer 3-6 %, sparse MLA 5 %; "GPU 100 % busy, no overlap" (`EXPERIMENT.zh-CN.md` 5.3, quoted in
`research/llying_latest.md:100-103`). Two P GPUs share one xGMI link; 168 MB AG/RS at 53.9 / 52.9 GB/s per direction
(his `raw/rccl-bench-307619/`).

### 3c. KF kfp-a2 (J) [FH `dsv41_kf_20261120/results/kfp-a2-prefill-rollup.md`]

vLLM 9c1d45c2, 2P2D, cold warm-up traffic, Mooncake TCP, 16,384 tok/step (2 x 8,192), 4 ranks x 20 MIXED steps,
36,690 kernel-ms total -> ~459 kernel-ms per step [2H]. Buckets: comm 29.0 %, MoE 15.4 % (`mfma_moe1...afp8_wfp4`
14.2 % = a8w4 gemm1), attention 15.3 % (`opus_mla_v4_prefill_a16w16`), quant 13.6 %, GEMM 11.1 % (incl. `gemm2_a4w4`
7.9 %), mHC 4.5 %. This is an older, a8w4-prefill, cold configuration; it shows the vLLM P step was ~459 ms of kernels
before the R4/R5 changes (a4w4 prefill MoE etc.) vs ~310 ms in F [2H, different runs/configs].

## 4. SGLang P serving cadence from logs (no trace) [FH: awk over `Prefill batch` lines, c1536 window 21:40:18-22:40:58Z]

Source: crusoe `runs/s6-p16d8/{p0,p1}/server.log`, `runs/s6-p16d8-b/p2/server.log`, `runs/s6-p16d8-c/p3/server.log`;
window from `runs/s6-p16d8-c1536/bench/aiperf_artifacts/profile_export_aiperf.json` start/end_time. Log timestamps have
1 s resolution, so only counts/means are usable, not per-batch gaps.

| per DP rank (16 ranks) | min - max over ranks |
|---|---|
| prefill batches | 6,913 - 7,063 in 3,640 s = 1.90 - 1.94 /s (mean 515 - 527 ms per batch) |
| new tokens per batch (mean) | 15,292 - 15,659; full 16k batches 80.5 - 88.3 % |
| new seqs per batch | 2.23 - 2.52 |
| computed (new) tok/s | 29,043 - 30,261 |
| `#cached-token` per s | 280,938 - 340,113 |

[2H] comparisons:
- Per GPU computed prefill rate: SGLang ~29.9k vs vLLM R14 42.8k (repro 39.2-40.2k): 0.70x (0.75x vs repro).
- Per 16k-token forward: SGLang synthetic 436 ms (A) vs serving mean 520 ms per ~15.6k-token batch -> ~84+ ms per
  batch is not in the synthetic forward (deeper context, real routing imbalance, DP-rank skew, scheduler/CPU gaps,
  KV send). vLLM: kernel sum 309-316 ms vs step wall 317-343 ms vs steplog cadence mean 274 ms (incl. dummy steps).
- Computed fraction of input: SGLang (30k) / (30k + ~300k cached) ~ 9 % vs vLLM 4.3 % (R14, `llying_latest.md` table).
  Cross-check: client input per P GPU = 223,695 x 24 / 16 ~ 335k tok/s ~ 30k + 300k, consistent [2H]. Caveat: SGLang
  `#cached-token` also counts earlier chunks of a chunked request as prefix; not separated here.
- The score gap decomposes as (computed rate ratio 0.70) x (inverse computed-fraction ratio 4.3/9 ~ 0.48) x (P-GPU share
  16/24 vs 2/4 = 1.33) ~ 0.45, against the measured 223,695 / 503,150 = 0.445 [2H; the hit-rate factor belongs to the
  cache lenses, the computed-rate factor is what kernel traces can explain].

## 5. Decode: what exists [FH unless tagged]

| source | shape | step | top items |
|---|---|---|---|
| SGLang tool2 `t2_d8k__` | ISL 8,192, CONC 64 (16 req/rank), no spec, one graph | 15.93 ms forward | experts 8.02 ms (50.9 %), boundary+collectives 3.87 ms (24.6 %; NCCL ~51 %, allgather_vec ~44 % of it) |
| SGLang tool2 `t2_mtp2__` | ISL 1,024, CONC 16, DSPARK sim accept 3.51 | 19.27 ms sum of forwards | experts 9.49 ms (49.6 %), boundary 4.28 ms (22.4 %) |
| vLLM inproc shape A (L) | 224 req/rank, ISL 173k, DSpark K=5 | 104.30 ms p50 (unprofiled twin) | NCCL 25.9 ms/step, moe1 20.6, engram lookup 12.3 (overlapped 97 % by other streams), gemm2 11.9, sparse MLA 4.5 |
| vLLM repro serving (G) | ~188 req/rank | ~90 ms/step (35 steps in 3,141 ms) | other 31.9 ms/step (incl. engram 4.48 ms x 2), moe GEMM 29.6, comm 21.7, sparse MLA 3.7, indexer 3.2 |
| vLLM KF kfp-b (K) | 29-64 req/rank proxy | 42-48 ms | NCCL 33.5 %, MoE 22.0 %, GEMM 16.3 %, sparse decode attn 13.1 % |

SGLang D at serving shape (s6: D running 339-360 per engine = ~85-90 per rank [2H], 6 tokens/req, ctx ~120k) has no
per-op or kernel data.

## 6. Missing for SGLang P, and the capture plan for the next node grant

Missing (each settles a specific question):
1. M: a serving kernel trace of SGLang P -> where the ~520 ms per 16k batch goes (kernel buckets vs GPU idle between
   forwards), comparable bucket-for-bucket with section 3a.
2. N: kernel split of the 42 % `layer.<rest>` row -> NCCL vs `allgather_vec` vs mHC compute, and transfer vs peer wait.
3. Deep-context synthetic per-op (prefix ~100k+) -> whether attention/indexer grow with depth on SGLang as on vLLM.
4. Routed-MoE kernel names/timings in SGLang P serving (a8w4 untuned) next to vLLM a4w4 at the same tokens/GPU.

### 6a. Serving capture (P primary, D secondary) - API read in 6be0d75

- Endpoint: `POST /start_profile` on the engine HTTP port (`entrypoints/http_server.py:1256`); body = `ProfileReq`
  (`managers/io_struct.py:2615-2641`: `output_dir, start_step, num_steps, activities ["CPU","GPU","MEM","RPD"],
  profile_by_stage, with_stack, record_shapes, profile_id, merge_profiles, profile_prefix, profile_stages,
  detailed_annotations`). Default output dir `SGLANG_TORCH_PROFILER_DIR=/tmp` (`environ.py:480`); in our containers
  `/tmp` is the local `$L/tmp` on /mnt/m2m_nobackup (`scripts/s3_pd_lib.sh:152`), not NFS - good for trace size.
  `with_stack`/`record_shapes` default true via env (`environ.py:465-466`, `tokenizer_control_mixin.py:414-421`);
  pass `false` in the body to turn them off.
- Counting: with `profile_by_stage=true` the scheduler starts at the first prefill batch and stops after
  `num_steps` prefill batches; IDLE (DP-attention idle) and PREBUILT batches are not counted
  (`scheduler_components/profiler_manager.py:413-445`). Use it on P so idle forwards do not consume the step budget.
- Step spans: each forward is wrapped in `record_function("step[EXTEND bs=<n> toks=<extend tokens> ...]")`
  (`model_executor/model_runner.py:1907-1913`, `observability/profile_utils.py:463-505`); with
  `detailed_annotations=true` the label also carries `c_sq/c_sk/...` context aggregates
  (`model_executor/step_span_utils.py:75+`), i.e. the context depth of each captured step - needed to compare with
  vLLM's ctx_sum.
- Ports (s6 layout, `scripts/go_r5.sh`): p0 6100, p1 6300 (node A), p2 6500 (B), p3 6700 (C), d0 6200 (B), d1 6400 (C).

Commands (run inside node A for p0 and node B for p2/d0, in a FAST/screen run, at >= 1,200 s of steady state when each P
engine waiting is ~150; profiling stalls the engine - llying saw an 18.9 s P stall at capture - so never inside an
OFFICIAL scored window):

```
curl -s -X POST http://127.0.0.1:6100/start_profile -H 'Content-Type: application/json' -d '{
  "output_dir": "/tmp/l6prof_p0", "num_steps": 8, "profile_by_stage": true,
  "activities": ["CPU","GPU"], "with_stack": false, "record_shapes": false,
  "detailed_annotations": true, "profile_prefix": "p0"}'
# same on p2 (6500, other node, same moment) -> cross-node consistency and per-engine spread
# D, after P captures finished:
curl -s -X POST http://127.0.0.1:6200/start_profile -H 'Content-Type: application/json' -d '{
  "output_dir": "/tmp/l6prof_d0", "num_steps": 20, "profile_by_stage": true,
  "activities": ["CPU","GPU"], "with_stack": false, "record_shapes": false,
  "detailed_annotations": true, "profile_prefix": "d0"}'
```
Expect one trace per DP rank (4 per engine). Bring back per-rank summaries (JSON tables) by streaming
(`ssh ... | tar x`), not whole traces, unless needed.

Attribution (same script for both engines, extending the one used in 3a):
- Step = GPU annotation `step[EXTEND ...]` (SGLang) / `execute_context_N(T)` (vLLM); keep steps with toks >= 16,000.
- Buckets by kernel name: comm = `nccl|allgather_vec|reduce_scatter|cross_device_reduce|all_reduce`; moe_routed =
  `mfma_moe|gemm[12]_a4w4|moe_sort|fused_mx_quant_moe_sort|topk`; sparse_mla = `sparse_mla|opus_mla|flash_mla`;
  indexer = `pa_mqa_logits|radix_topk|topk_transform`; mhc = `mhc|hc_boundary|sinkhorn`; engram; dense_gemm =
  `flydsl|bmm_a8w8|gemm_a8w8|Cijk|bpreshuffle`; other. Print the top-30 unbucketed names so the regex is checked, not
  assumed.
- Per step report: wall, kernel sum per bucket, GPU-busy union, GPU idle inside the step and between consecutive steps
  (scheduler/CPU gap), and context aggregate from the label.
- Peer wait: align collectives across the 4 ranks by per-step call index; min over ranks ~ transfer time, excess = skew
  wait. Same for vLLM's 2 ranks.

### 6b. Shape-matched synthetic runs (no serving needed; same node, both engines)

- SGLang tool2 prefill at the serving shape and deep context: `profile_prefill.py` with chunk 65,536 (16,384/rank)
  and e.g. `--ISL 131072 --prefix-cache-hit 0.875` (114,688 cached + 16,384 new) and ISL 65,536 / hit 0.75; flag
  exists (`tool2_perop/dsv41/profile_prefill.py:295`). Prefill tool2 has no kernel table: add a Kineto pass (as decode
  has) or run `sglang_inproc/bench/step_bench.py --profile --profile-start-step S --profile-num-steps N
  --profile-ranks all` (`sglang_inproc/README.md`) for the kernel split of the boundary row.
- vLLM counterpart at the same tokens/GPU and context with `vllm_inproc/tool2_perop` -> per-op difference without
  serving noise (routing balanced on both).
- SGLang D at the decode reference shape (~85-90 req/rank, ctx ~120k, DSPARK 6 tok/req) with tool2 `profile_decode.py
  --speculative-algorithm DSPARK` -> fills row O.

## 7. Open questions (and the measurement that answers each)

1. Is SGLang's 106.7 ms routed MoE per 16k-token step (synthetic, a8w4, EP4 with 2,304 intermediate per expert) vs
   vLLM's 52-53 ms (serving, a4w4, TP2 with 1,152) a kernel-efficiency gap at equal FLOPs? -> kernel names/durations from
   6a + 6b at the same tokens/GPU; the aiter MoE tuning lens owns the fix side.
2. What is inside the 185 ms "boundary + row transport + collectives" per SGLang 16k forward vs vLLM's 124 ms comm +
   18 ms mHC? (4-way DP-attention gather/scatter vs 2-way AgRs; transfer vs skew wait) -> 6a peer-wait split, 6b
   kernel pass.
3. Where do the ~84 ms per batch between the synthetic forward (436 ms) and the serving cadence (~520 ms) go? -> 6a
   GPU idle between `step[...]` spans + context labels.
4. Does SGLang P attention/indexer cost grow with context like vLLM's (vLLM steps at ctx_sum p50 ~252k)? -> 6b deep
   context sweep.
5. SGLang D kernel profile at serving shape: none exists -> 6a D capture and 6b decode shape.
