# OffloaderV2: stream MoE expert weights from host to buy prefill KV

## Purpose

What it is: SGLang OffloaderV2 (upstream PR #8034, `cpu` mode) keeps the routed-expert weights (`w13`/`w2`) of every
G-th MoE layer of the PREFILL leg in pinned host memory and streams them back host-to-device (H2D) on every forward,
prefetching one offloaded layer ahead. With `--mem-fraction-static`-based KV sizing, the HBM those weights occupied
goes into the prefill KV / prefix-cache pool. The decode leg is untouched.

When it applies: a PD-disaggregated deployment whose prefill leg is bound by device KV / prefix-cache capacity (high
prefix reuse, AgentX-style multi-turn traffic; see the parent `prefill-kv-capacity`), whose MoE weights are a large
share of HBM, and whose prefill compute per layer is long enough to hide a per-layer weight copy over PCIe.

Transferability: **[arch:MoE]** (the mechanism needs a hookable MoE layer with separately offloadable expert tensors);
the `is_shuffled` pitfall is **[arch:MoE, aiter specific]**; the ratio/H2D-gate method is model-agnostic.

Takeaway for a new model: weight offload is a config-only way to convert host-link bandwidth into prefill KV. On GLM-5.2
it freed ~1.0-1.15 GB per offloaded layer per rank and all of it reached the KV pool (+6.9 % KV at 1/8 offload,
+32.9 % at 1/2). It never produced a throughput gain that we could separate from node noise against a no-offload run:
at C48 the offload A2 scores (22,825-23,771 tok/s/chip) bracket the no-offload 23,127; cross-node, 1/3 offload beat 1/4
by 2-4 % (25,524 / 25,376 vs 24,976 / 24,398 A1, 24,362 / 24,896 A2). It was carried in the cross-node best stack of
10-21 (`g3x1`) and then dropped when the prefill moved to PP4 x TP1 (no paired A/B for that drop). Treat it as a
capacity lever to sweep (ratio x concurrency) against a same-node, same-concurrency control, after checking that the
offload path preserves every tensor attribute your MoE kernels dispatch on.

## Tree position

- Parent handoff: `prefill-kv-capacity` (Prefill device KV / prefix-cache capacity as the lever).
- Ancestors: `prefill` (Prefill leg) -> `root`.
- Child handoffs: none (leaf).
- Sub-items covered inline (see `## Sub-items`):
  - `offload-is-shuffled` - Weight re-materialization drops kernel-dispatch attributes (is_shuffled) (pitfall).
  - `offload-ratio-h2d` - Offload ratio, H2D bandwidth gate and constraints (knob).
- Cross-links:
  - `related -> memory-accounting` (how freed weight bytes turn into KV tokens; verify in the startup log).
  - `superseded-by -> prefill-pp4-tp1` (the PP4 x TP1 prefill that replaced the TP4/DP4-attention prefill ran without OffloaderV2).
- Siblings worth reading with it: `prefill-mem-fraction`, `hicache` (shares the PCIe link with the weight copies).

## How to run

Knobs (SGLang server args, prefill leg only; see `items/command`):

| knob | value used | meaning |
|---|---|---|
| `--offload-group-size G` | 8, 4, 3, 2 (default -1 = off) | > 0 enables OffloaderV2; layers grouped by G |
| `--offload-num-in-group K` | 1 | module i is offloaded when `i % G >= G - K` (index over ALL decoder layers, dense ones included) |
| `--offload-prefetch-step S` | 1 (2 tried once, neutral) | the hook of offloaded module idx starts onloading offloaded module idx+S |
| `--offload-mode` | `cpu` | only mode allowed at TP > 1 (`shm_cpu`, `sharded_gpu` assert tp_size == 1) |
| `--cpu-offload-gb` | must stay 0 | OffloaderV1 takes precedence and V2 asserts it is 0 |
| patch | `create_device_tensor` carries `is_shuffled` (PR #45484) | needed with aiter preshuffled MXFP4/FP8 MoE weights |

Procedure (a suggested order, not a checklist to complete; steps 3, 4 and 6 protect correctness, the rest are
guidance to save GPU hours - skip what your evidence already answers):
0. Before any GPU run, do the cheap analysis in `## Open directions` (code read, upstream search, the prefill log /
   bottleneck read). A ratio sweep is several multi-hour runs; run it only if prefill KV capacity is shown to bind and
   the run can discriminate "capacity binds" from "copy cost eats the gain".
1. Check the feature in your exact image (file `srt/utils/offloader.py`, flags in the server-args definitions) against
   upstream main; on GLM-5.2 the image copy was byte-identical to upstream main, so only a patch mount was needed.
2. Read which tensors move for your model family (DeepSeek-V2-family: `mlp.experts` `w13_weight`/`w2_weight`; scales,
   attention, dense MLP and the MTP/NextN layer stay resident). Compute bytes per offloaded layer per rank from the
   safetensors headers (GLM-5.2: 257 experts x 18.87 MB / TP4 = 1.21 GB = 1.129 GiB).
3. Audit kernel dispatch for attributes on the weight tensors (`grep -n "is_shuffled\|getattr(w" ` in the MoE
   quantization and kernel files). Apply the attribute-carry patch if your kernels read one (sub-item `offload-is-shuffled`).
4. Audit alternate execution paths that bypass the forward hook: two-batch overlap (`run_moe_core` called directly)
   must stay off.
5. Run the H2D gate microbenchmark (`items/code/h2d_bench.py`) on all prefill GPUs at once: alone, concurrent,
   concurrent with D2H, and with a large extra pinned pool. Compare one-layer copy time with per-layer prefill time
   from your prefill log (cost model in sub-item `offload-ratio-h2d`).
6. Start at a small ratio (G8 K1) on the SAME node as the no-offload reference; check correctness with real acceptance
   and a loss <= 2 % gate before raising the ratio.
7. Raise the ratio through G with K = 1 (G4, G3, G2). Read the startup log for each: offloaded-module count, weights
   after load, `max_total_num_tokens`, avail mem after the pool.
8. Measure end-to-end at the target concurrency AND one step above it, with a no-offload control at the same
   concurrency, node class and config. Read score, qps, TTFT, GPU/CPU prefix-hit and ISL mean, not the score alone.
9. Re-sweep the ratio after any change that moves the bottleneck (transfer fix, cross-node, prefill parallelism).

Decision rule: keep the smallest ratio whose same-node, same-concurrency A/B beats the control by more than the
measured run-to-run spread (GLM-5.2: same-config spread across nodes up to ~9-10 %; same-node same-day band about
+-3 %). If the KV grows but the score does not, capacity was not binding there or the copy cost ate it; do not keep it
on the strength of KV tokens alone. The GLM-5.2 bands and gates are priors; if two or three ratio steps in a row land
inside the noise band, stop polishing the ratio and step back to the structural options in `## Open directions`.

## Result

Score = AgentX 3600 s `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/chip, 8 GPUs). A1 = fresh stack,
A2 = warm stack (scored point), A3/A4 = further benches on the same live stack. All perf runs use MTP EAGLE 5/1/6 with
simulated acceptance 3.61: correctness is waived by construction. Every row n = 1 unless stated. Node labels are
placeholders: `<node-A>` hosts the no-offload reference pf90 (pf90 = prefill mem 0.90, HiCache 450 GB/rank, the best
same-node no-offload config then); other letters are other 8-GPU nodes.

Memory accounting (same-node 1P1D P4D4, prefill per rank, mem 0.90; experiment, startup logs):

| offload | MoE modules offloaded / rank | weights after load (GB) | prefill KV tokens / rank | vs no offload | avail after pool (GB) |
|---|---|---|---|---|---|
| none (pf90) | 0 | 119.84 | 2,541,376 | - | 27.67 |
| G8 K1 (1/8) | 9 | 110.77 | 2,717,696 | +6.9 % | 27.72 |
| G4 K1 (1/4) | 19 | 99.40 | 2,938,752 | +15.6 % | 27.72 |
| G3 K1 (1/3) | 26 | 91.50 | 3,092,288 | +21.7 % | 27.70 |
| G2 K1 (1/2) | 39 | 76.78 | 3,378,496 | +32.9 % | 27.79 |

Throughput runs (same-node 1P1D P4D4 unless noted; 2026-10-14 .. 10-21). "Different node than ref" = the PD pair
still shares one node, but that node is not the reference's node; "cross-node" = prefill and decode on two nodes:

| run | offload | node | C | value (A1 / A2) | reference | delta | status | evidence |
|---|---|---|---|---|---|---|---|---|
| ofs0 (S0) | G8K1 | `<node-A>` (same as ref) | 48 | 22,380 / 22,825 | pf90 21,859 / 23,127 | A1 +2.4 %, A2 -1.3 % | neutral | experiment |
| ofg4b | G4K1 | `<node-B>` | 48 | 22,506 / **23,771** | pf90 A2 23,127 | A2 +2.8 % (different node than ref) | kept (phase best; +2.8 % is single-run on a different node than ref, inside node-to-node spread) | experiment |
| ofg3b | G3K1 | `<node-C>` | 48 | 22,484 / 23,200 | pf90 A2 23,127 | A2 +0.3 % (different node than ref) | neutral | experiment |
| ofg2 | G2K1 | `<node-D>` | 48 | 21,157 / (aborted) | pf90 A1 21,859 | A1 -3.2 % (different node than ref) | neutral | experiment |
| ofg4b A3 | G4K1 | `<node-B>` | 56 | - / 21,744 (3rd use of stack) | no like-for-like | - | info | experiment |
| ofg3h2 | G3K1 | `<node-E>` | 56 | 20,559 / 21,310 | no like-for-like | - | info | experiment |
| ofg2h21 | G2K1 | `<node-F>` | 56 | 19,650 / 21,780 | no like-for-like | - | info | experiment |
| ofg2h5 / ofg2h17 | G2K1 | `<node-G>` / `<node-F>` | 56 | 21,766 / 19,746 (A1 only) | each other | -9.3 % same config | info (node effect) | experiment |
| ofg4h5 | G4K1 | `<node-F>` | 64 | 18,192 / 18,535 | G2 C56 same node 21,780 | - | info | experiment |
| ofg3h14 | G3K1 | `<node-F>` | 64 | 17,669 / 18,333 | same | - | info | experiment |
| ofg2h22 | G2K1 | `<node-F>` | 64 | 17,605 / 18,392 | G2 C56 A2 21,780 | -15.6 % | info | experiment |
| g4p1 | G4K1 + prefetch step 2 | `<node-K>` | 56 | 21,247 / 21,342 | same-node G4 band mean 21,289 (3 nodes, 20,516-21,814) | +0.2 % | neutral | experiment |
| g4x1 / g4x2 | G4K1, cross-node | `<prefill-node>` -> `<decode-node>` | 56 | 24,976 / 24,362 ; 24,398 / 24,896 | - | - | reference for g3x1 | experiment |
| **g3x1** | G3K1, cross-node | `<prefill-node>` -> `<decode-node>` | 56 | **25,524 / 25,376** | g4x1/g4x2 | +2 to +4 % | kept (in the 10-21 best stack) | experiment |
| g3x1 A3 / A4 | G3K1, cross-node | same stack | 60 / 64 | 23,905 / 22,860 | g4x2 23,056 / 22,670 | +3.7 % / +0.8 % | info | experiment |
| PP4 prefill (ppdc1 and all later 37-48k stacks) | none | cross-node | 56+ | - | - | not paired | dropped | experiment (config) + second-hand ("S3 -19 % with it", other session, not paired) |

Details per row (TTFT mean/p95 s, TPOT ms, GPU/CPU prefix hit; same sources):
- C48 A2: pf90 9.30/28.76, 13.1, 0.860/0.071; ofs0 9.75/30.51, 12.9, 0.887/0.049; ofg4b 9.71/28.77, 12.1, 0.925/0.018;
  ofg3b 10.78/29.35, 12.0, 0.936/0.010. ofg2 A1 12.32/29.13, 14.5, 0.960/0.003. GPU prefix hit rises with the ratio.
- C64 A2: G4 35.10/80.49, 0.737/0.165; G3 35.57/88.68, 0.773/0.131; G2 37.26/81.33, 0.837/0.073 (all within 1.1 %).
- Cross-node C56 A2 TTFT p50/p90: g3x1 4.53/27.22 s, TPOT 15.4 ms, transfer_kv stage p50 1.09 s; G3 raises prefill KV
  2,938,752 -> 3,092,288 (+5.2 %) vs G4.

Correctness (23-test suite: greedy/sampled smoke, needle 8k-256k x 3 depths, 5-fact 100k; real acceptance; patch
applied in every offload round): G8, G3, G2 23/23; G4 22/23; no-offload reference 22/23 (the miss hit max_tokens
while reasoning). This is a functional suite, not a logit diff.

Noise and replicates: every offload score is n = 1. The C48 ratio rows each ran on a different node (one on a
different image build), so a few-% spread is not attributable. Same config on two nodes differed by 9.3 %
(ofg2h5 vs ofg2h17). Same-node G4 baseline band at C56 (3 nodes): 20,516-21,814. The g3x1 vs G4 margin is about the
G4 run-to-run spread and rests on one G3 bring-up.

What was never measured: a like-for-like no-offload run at C56/C64 (the only no-offload C56/C64 points, 18,016 and
15,108, used HiCache ~154 GB and prefill mem 0.88; the user ruled out a new control), and a no-offload cross-node
control for g3x1. So the gain of offload over no offload is **not isolated** on GLM-5.2.

## Environment

- Hardware: 8 x AMD Instinct MI355X (gfx950, 287.98 GiB HBM) per node, 2 x AMD EPYC 9575F, ~2.7 TiB (2751 GiB) host RAM,
  8 x RoCE NICs (ionic). Same-node runs: prefill GPU0-3, decode GPU4-7 (KV over Mooncake HIP/IPC). Cross-node runs:
  `<prefill-node>` GPU0-3 -> `<decode-node>` GPU0-3, Mooncake RDMA rail i <-> rail i.
- Software: `${IMAGE}` (SGLang v0.5.21-based ROCm image + local patches), sglang `0.5.21.dev20261008+g11b1fb21de`;
  OffloaderV2 from upstream PR #8034 already in the image (`srt/utils/offloader.py`, identical to upstream main at the
  time, includes #41818); attribute patch = upstream PR #45484 mounted over that file on the prefill leg.
- Model: GLM-5.2 MXFP4 (`GlmMoeDsaForCausalLM`, DeepSeek-V2 family, 78 decoder layers of which 75 MoE, quark W4A8
  MXFP4 MoE, aiter backend), `${MODEL_DIR}`.
- Serving shape: 1P1D P4D4, both legs TP4 / DP4 DP-attention, fp8_e4m3 KV; prefill mem 0.90, chunked prefill 32768
  global (8192 per DP rank), HiCache 450 GB/rank write_through (10-21 runs: GTT HiCache 260 GB/rank, PR #42553);
  decode mem 0.95, max_running 96, EAGLE 5/1/6, `SGLANG_SIMULATE_ACC_LEN=3.61`; router kv-aware.
- Client: InferenceX AgentX (`inferencex-agentx-mvp`, 3600 s). Full placeholder environment in `items/env/environment.md`.

## Watch out

- No isolated gain: KV grew up to +32.9 % but no throughput gain over no offload was shown outside node noise. The
  "kept" status of G3 is relative to G4 only.
- Missing control: an earlier baseline at another concurrency, HiCache size or node is not a control. Schedule the
  no-offload run at the same concurrency and node class as the offload run.
- Node effect: same config up to 9.3 % apart on two nodes; one image build differed. Replicate on the reference node.
- `is_shuffled` (aiter): `.to('cuda')` drops Python attributes; without the patch offloaded layers would dispatch the
  non-preshuffled MoE kernel family on preshuffled data. No unpatched offload run was made, so the failure itself
  (wrong output vs slow kernel) was never shown; the evidence is code read + unit test.
- Bypassed hook: two-batch overlap calls `run_moe_core` directly and would never onload the weights (code read; not run).
- Per-rank pinned copies: only `cpu` mode works at TP > 1, each rank pins its own shard; budget host RAM with HiCache
  (1.8 TB HiCache + ~92 / ~182-184 / ~364 GB pinned experts for 25 / 50 / 100 % offload, inference).
- Transient memory: each forward allocates (step+1) x ~1.13 GiB through the caching allocator outside the
  mem-fraction sizing; no OOM was seen at mem 0.90 with G2 but offload-round VRAM peaks were not sampled.
- PCIe sharing: HiCache host-hit load-back is H2D and competes with the expert copies; concurrent H2D+D2H measured
  17.8-19.0 GB/s per direction.
- Per-forward cost: the copy is paid on every forward regardless of tokens; 38 % of prefill steps were partial chunks
  and 21 % under 2048 tokens (no cover).
- Bring-up: one G4 correctness bring-up spent 20 min 45 s in PD warm-up (others 60-85 s); cause unknown.
- Simulated acceptance (3.61) waives correctness in all perf rows; never read them as accuracy.
- Mechanism of any throughput effect: not established (no per-layer attention vs MoE profile, no in-situ copy timing).

## Open directions

GLM-5.2 results here are priors, not rules. Not tried or not isolated on GLM-5.2:
- Offload vs no offload at the same node, concurrency and config (C56/C64, cross-node g3x1): never run, so the gain over
  no offload is unknown. G3 "kept" is relative to G4 on one bring-up.
- Offload on the PP4 x TP1 prefill: dropped without a paired A/B (second-hand -19 % in another session, not paired).
- No in-situ copy timing or per-layer profile; prefetch step 2 only at G4 (neutral), never G2 K1 step 2; chunk x offload
  open (65536 crashed, HSA OOR); post-shuffle pinning disputed; never run: `shm_cpu`/`sharded_gpu`, `*_weight_scale`
  offload, an unpatched `is_shuffled` run, VRAM peak sampling of the onload buffers.
Where the conclusion could flip (inference): a faster host link (the GB200 recipe used ~900 GB/s vs 17.8-46 GB/s
measured here), a prefill that is clearly KV-capacity bound (here it was not shown), longer per-layer compute (larger
chunks / fewer partial steps), or less H2D contention from the HiCache tier. A slow link can also make it a large loss
(#25786: 2707 -> 422 tok/s).
If this lever stalls, consider structurally: `prefill-pp4-tp1` (prefill parallelism that replaced it), `hicache` and its
async CPU tier item, `shape-pd-ratio-instances` (P:D ratio / instance count, DEP decode), `prefill-kv-capacity`
siblings such as prefill mem fraction; re-locate the binding stage first with `bottleneck-localization`.
Cheap analysis before a GPU run on a new model:
- Code (LSP/serena): `srt/utils/offloader.py` (`_CpuParamOffloader.create_device_tensor`, the forward hook / prefetch
  ring), the model's MoE whitelist (DeepSeek-V2: `mlp.experts` `w13_weight`/`w2_weight`), `getattr`-based dispatch in
  the MoE quant/kernel files (`is_shuffled`), and paths that call `run_moe_core` directly (TBO).
- Upstream: search sglang issues/PRs for OffloaderV2 + your model/hardware; GLM-5.2 ones: #8034, #41818, #45484,
  #23550, #25786, #32507/#32769, #20126.
- Logs/metrics: startup log (weights after load, `max_total_num_tokens`), prefill step-time quantiles and partial-chunk
  share, GPU/CPU prefix hit and the queue states; `items/code/h2d_bench.py` for concurrent H2D.
- Decision: if the prefill is not KV-capacity bound (queues not upstream of prefill, prefix hit already high), the sweep
  is likely unnecessary (inference); if one-layer copy time far exceeds per-layer prefill time at p50, expect a loss;
  if capacity binds and the copy fits the window, a same-node no-offload vs G-ratio A/B is decisive.

## Mechanism (evidenced)

- Freed weight HBM flows into the KV pool: post-pool free = pre-load available x (1 - mem_fraction) (code read of the
  KV-pool sizing), and avail-after-pool stayed 27.67-27.79 GB in every round while the KV pool grew (experiment).
- Prefetch ring (code read): the forward hook of offloaded module idx starts the onload of `offloaders[(idx+step) % n]`
  on an alternate stream gated by `wait_stream(current)`; a copy can start only after the previous offloaded layer's
  experts finish and must finish before the next offloaded layer's experts start. With K > 1 adjacent offloaded layers
  leave ~0 ms of hiding window at step 1; K = 1 with smaller G leaves G-1 resident layers between copies.
- Whether the copies were fully hidden in production: not measured.

## Sub-items

### offload-is-shuffled - Weight re-materialization drops kernel-dispatch attributes (pitfall)

[arch:MoE, aiter specific; lesson agnostic]
- What (code read): `_CpuParamOffloader.create_device_tensor` returned `self._param.to("cuda", non_blocking=True)`, a
  fresh tensor that carries no Python attributes of the host `Parameter`. At forward, `functional_call` substitutes it
  for `layer.w13_weight` / `layer.w2_weight`. Several MoE weight-processing paths tag preshuffled weights with
  `is_shuffled = True` (mxfp4, fp8, quark W4A8 MXFP4 MoE), apply paths re-tag only `if hasattr(..., "is_shuffled")`,
  and aiter `fused_moe` picks its preshuffled kernel family by `getattr(w, "is_shuffled")`. So offloaded layers reach
  dispatch without the tag while resident layers keep it.
- Fix: copy the flag onto the device tensor (6 effective lines; `items/code/0001-offloader-keep-is_shuffled.patch`).
  Deployed as a bind mount over `srt/utils/offloader.py` on the prefill leg in every offload round; upstreamed as
  sglang PR #45484 with a CPU-only unit test that fakes the H2D copy (fails on upstream main, passes with the fix) and
  an MI355X regression (1 passed + 3 subtests: real pinned copies, stream use, forward, two onload cycles). PR open,
  not merged as of 10-27; it was ported to a v0.5.22 overlay as well.
- Scope: `cpu` mode only; `shm_cpu` / `sharded_gpu` move params to `meta` and also lose the flag (not fixed, not run).
- Evidence limits: no unpatched offload round, so the failure mode (garbage vs slow) is not demonstrated.
- Disputed side issue (open): one reviewer read that the post-load shuffle leaves unpinned CPU tensors (so
  `non_blocking` H2D would not overlap); the assessment read that post-load stages each module to GPU, shuffles there
  and restores into pinned buffers. Never probed; the cheap settle is `param.is_pinned()` at runtime.
- Lesson: any path that re-materializes weights (offload, reload, `.view()`, resharding, `functional_call`) must carry
  the attributes kernels dispatch on; grep for `getattr`-based dispatch before enabling it and add a CPU-only test.

### offload-ratio-h2d - Offload ratio, H2D bandwidth gate and constraints (knob)

[arch:MoE; method agnostic]
- Layer selection (code read + startup log): module i is offloaded when `i % G >= G - K`, counted over all 78 decoder
  layers including the 3 dense ones (which offload nothing): G8 9, G4 19, G3 26, G2 39 modules per rank (S0 indices
  7, 15, ..., 71). Raise the ratio by lowering G with K = 1, not by K > 1.
- H2D microbenchmark (experiment, pinned 1.21 GB buffer = one layer per GPU, 8 reps, 4 prefill GPUs, inside the image):

  | case | per-GPU GB/s |
  |---|---|
  | each GPU alone | 45.2 / 46.0 / 45.8 / 45.4 |
  | 4 GPUs concurrent | 37.3 / 36.4 / 46.3 / 34.6 |
  | 4 concurrent H2D + D2H | 18.3 / 17.8 / 19.0 / 19.0 (per direction) |
  | 4 concurrent, 64 GiB extra pinned host memory allocated | 29.9 / 30.3 / 30.0 / 31.2 |

- Cost model (inference, equal per-layer cost assumed): one layer copy 24.3 ms at 50 GB/s (19.0 ms at 64, 48.5 ms at
  25). Full 8192-token prefill step without cache hit: p5 0.64 s, p25 0.99, p50 1.27, p95 2.10 s = ~16.3 ms/layer at
  p50, 8.2 ms at p5. Bandwidth floor per forward = offloaded layers x 1.21 GB / BW (G2: 46 GB -> 0.92 s at 50 GB/s).
- Gate set before the sweep: >= 40 GB/s -> up to 50 %; 25-40 -> cap 25 %; < 25 -> abort. Concurrent H2D fell in
  25-40, so the gate said cap at 25 %. The ratio was raised anyway on user request: G3 C48 A2 23,200 and G2 C48 A1
  21,157 (-3.2 % vs pf90 A1, on a different node than the reference) - no collapse. The gate was conservative; how much copy was hidden is unknown.
- Prefetch step 2 (G2 K1 step 2 was the assessment's recommended 50 % pattern) was tried only at G4: neutral (+0.2 %).
- Constraints (code read): only `cpu` mode at TP > 1; under DP-attention every rank (including DP-idle ranks) runs
  the TP-sharded MoE and pays the copy; two-batch / single-batch overlap must stay off; transient onload buffers
  ((step+1) x ~1.13 GiB per forward) are outside mem-fraction sizing; V1 `--cpu-offload-gb` is synchronous, has no
  prefetch and forces CUDA graphs off (unsuitable).
- Chunk size interaction (hypothesis, open): small chunks give the copy less compute to hide behind (user hypothesis
  10-19). The one test on the G4 same-node stack, chunk 65536 (global) vs 32768, gave A1 21,092 and an A2 prefill crash
  (HSA_STATUS_ERROR_OUT_OF_RESOURCES), so it is not concluded. (Chunk 16384 at -2.2 % later was measured on the PP4
  stack without offload and says nothing about offload.)
- Upstream maturity (official sources, as of 10-14): no functional CI for OffloaderV2 on CUDA/ROCm (NPU test only), no
  ROCm / MI3xx / MXFP4 report found; #25786 reports Qwen3-8B 2707 -> 422 tok/s with offload on a slow link; #23550
  skips `post_init` on draft workers for GLM-5.1 expert offload. A public GB200 recipe used weight offload over a
  900 GB/s CPU-GPU link (that it is OffloaderV2 is inferred). On PCIe-class links, treat it as experimental and gate
  on measured bandwidth.
- Concurrency: every C56 point was below every C48 A2 point and C64 was ~15 % below C56; more offload did not move the
  concurrency knee in that same-node setup. Cross-node, both G4 and G3 peaked at C56.
- Alternatives listed but not run: offloading `*_weight_scale` too (~+5.3 GiB/GPU), sharding the ~24 GiB/GPU of
  attention weights replicated under DP-attention (inferred), changing the P:D split, raising the HiCache hit rate,
  UVM resident-expert offload (#20126, stale, CUDA).

## Sources

- pack-up v0521-offloaderv2 (2026-10-15): README "Result at a glance", notes 1-6, REPRODUCE 2/5/6, research notes
  (assessment A-E, cost, implementation, upstream), patch README + diff, results.csv.
- pack-up v0521-offloaderv2-highconc (2026-10-15): README "Results", results.csv.
- pack-up v0521-offloaderv2-burst-c56c64 (2026-10-19): README "Result", notes 6, results.csv.
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): README "Headline", notes 5, results/summary.tsv, env g3x1,
  patches 0002 (PR #45484) + PR body.
- pack-up ppdc-pp4-dcp4 (2026-10-23): opt.readme row 4 (no OffloaderV2 on the PP prefill), environment.
- patch inventory (2026-10-27): config_findings section B, PR_STATUS S06.
- llrepro audit of our stack vs the teammate kit (2026-10-25): OffloaderV2 absent from the 4+4 stack.
- session ledgers (2026-10-14 .. 10-21): OffloaderV2 feasibility, ratio sweep, burst campaign, prefetch step 2.
- Upstream: sglang PR #8034 (OffloaderV2), #41818, #45484, #23550, #25786, #32507/#32769, #20126.

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/0001-offloader-keep-is_shuffled.patch` (unreleased historical overlay, diff or raw log).
