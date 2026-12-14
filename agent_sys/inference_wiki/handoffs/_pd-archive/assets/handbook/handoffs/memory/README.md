# GPU memory budget and KV capacity

## Purpose

**What this node is.** The branch overview for **device memory on both PD legs**: where every GiB of a GPU goes
(weights, KV pool, CUDA graphs, collectives buffers, runtime/eager allocations, allocator cache, out-of-allocator
scratch), how the KV pool is sized from `--mem-fraction-static`, how far that fraction can be pushed before the server
aborts, and which levers trade KV capacity against step time. It holds two child handoffs (decode KV capacity, the
all-rank `empty_cache` patch) and two inline sub-nodes (the HSA out-of-resources pitfall, memory accounting).

**Bottleneck it addresses.** (a) A leg whose throughput is limited by KV capacity: decode admission waits for KV
(`#prealloc-req > 0`, usage near 1.0) or prefill loses prefix hits for lack of device KV; (b) a server that dies
mid-run when the static fraction is raised (on ROCm, in every abort we logged: `HSA_STATUS_ERROR_OUT_OF_RESOURCES`, not
a torch OOM).

**Transferability.** [agnostic] for the accounting method (budget formula, startup-log read-out, decode-only probes),
the decision order and the guard rules. [specific ROCm] for the abort signature and `HSA_NO_SCRATCH_RECLAIM`.
[arch:MLA/DSA/MTP] for the cell composition and the DCP-specific overheads. [specific] for every GLM-5.2 number.

**Takeaway for a new model.** KV pool per leg ~= (free memory before weights load) x fraction - (everything resident
before KV sizing: weights, draft weights, buffers allocated before weights such as custom-AR); allocations made after
sizing (q-replication, CUDA graphs, `req_to_token`, runtime/eager peaks) do not shrink the pool, they consume the
remaining (1 - fraction) headroom (code read of SGLang's budget, see Mechanism). In SGLang the pool is linear in the
fraction: each 0.01 is ~1 % of the pre-load free memory (~2.8 GiB on a 288 GB GPU) of KV (measured on the prefill leg).
The hard part is the headroom outside the pool, which is load- and kernel-set-dependent. So:
1. do the accounting before any run (safetensors bytes, per-token KV cell, startup log lines; `memory-accounting`);
2. prove KV binds from the decode log counters before buying capacity (`decode-kv-capacity`);
3. raise the fraction one notch per run and keep it only if it completes the heaviest load you will run and beats the
   noise band (`decode-mem-fraction` under `decode-kv-capacity`);
4. watch free memory after graph capture and the low-free warnings, but do not treat any fixed threshold as safe
   (`hsa-oor-headroom`: aborts happened at 11.11 GB free and survival at 2.65 GB free, depending on load and kernels);
5. if the abort comes with flat live tensors and a growing allocator reserve, release the cache on every rank
   (`allocator-empty-cache`);
6. buy headroom elsewhere (smaller MTP verify graph, collectives buffers, graph set, weight offload) and re-test.
On GLM-5.2 the memory levers were small but real on the best stack (+1.1 % for decode 0.93 -> 0.95, kept; +1.2 % for
0.96, unreplicated) and larger on the DCP4 decode (+6.7 % for 0.85 -> 0.88 with the empty_cache patch, single run);
their main cost was voided runs (llr8, llr17, llr25 on the 4+4 stack; dcpx3, dcpx4 and ten S2-series load runs at
0.87-0.92 on the DCP4 decode before the all-rank patch: S2g092, S2a, S2b, S2d, S2e, S2f, S2h, S2i, S2j, S2k).

## Tree position

- Parent handoff: `root` (PD-disaggregated AgentX throughput tuning knowledge tree, distilled from GLM-5.2 on MI355X,
  SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- Child handoffs:
  - `decode-kv-capacity` (Decode KV capacity: sizing and what binds it); it has its own child `decode-mem-fraction`
    (Decode --mem-fraction-static) and inline `decode-capacity-closed-doors`.
  - `allocator-empty-cache` (Caching-allocator reserve growth and the all-rank empty_cache patch).
- Sub-items covered inline (`## Sub-items`): `hsa-oor-headroom` (HSA_STATUS_ERROR_OUT_OF_RESOURCES: runtime headroom
  outside the KV pool), `memory-accounting` (Memory and capacity accounting before running).
- Cross-links (edges from the tree): this node has none of its own. Inline `hsa-oor-headroom`:
  `related -> decode-max-running-graph-bs`. Children: `decode-kv-capacity` `traded-off-by -> mtp-depth`,
  `traded-off-by -> decode-collectives`; `allocator-empty-cache` `related -> hsa-oor-headroom`. Incoming edges onto this
  branch: `decode-mem-fraction` `bounded-by -> hsa-oor-headroom`; `dcp-memory-overheads` `related -> hsa-oor-headroom`;
  `prefill-mem-fraction` and `offloaderv2` `related -> memory-accounting`; `model-intake` `feeds -> memory-accounting`.
- Related nodes in other branches (not children): `prefill-kv-capacity` and its `prefill-mem-fraction` and
  `offloaderv2` (prefill-side capacity), `dcp-memory-overheads` (DCP decode memory), `capacity-probe-truncation`
  (synthetic expert truncation to free weight HBM), `model-intake` (KV cell), `vram-teardown` (VRAM release lag),
  `concurrency-sweep` (re-sweep after every capacity change).

## How to run

`items/command` holds the accounting and guard commands (placeholders). The steps below are guidance and a minimum
bar, not a checklist to complete verbatim: skip what does not apply, and do not spend tokens polishing trivia. The
safety items (step 5 guards, whole-log abort grep) are the exception. Suggested order on a new model:

**0. Analyze before spending GPU hours (see `## Open directions`).** Memory runs are costly mostly through voided
hour-long runs. First read the decode counters of a run you already have (token usage, `#prealloc-req`,
prealloc-wait fraction): if KV does not bind (as in e2g, usage 0.32-0.42, or dcpx12, -2.2 % for +4 % KV), a fraction
run is unnecessary. Then read the sizing code and the startup log (steps 1-2, minutes, no load) so the run tests a
named hypothesis ("KV binds and +X % tokens raises qps"), not "try a higher number".

**1. Account before running (`memory-accounting`, inline below).**
- Bytes per weight category from safetensors headers (no GPU needed): routed experts, shared experts, attention,
  dense MLP, embedding/head, draft. Divide per rank by the role's TP/EP layout.
- Per-token KV cell from the model config (every KV-bearing tensor per layer x layers x dtype bytes, plus a separate
  draft pool). See `decode-kv-capacity` step 1.
- Predict the pool: SGLang sizes it as `rest = avail_now - pre * (1 - mfs)` (code read), so free memory after the
  pool is ~`pre * (1 - mfs)`, where `pre` = free memory before weights load.

**2. Confirm from the startup log, one probe per knob.** Start the leg alone (a decode-only probe takes minutes, no
prefill needed; the decode-solo pool equals the 1P1D pool). Read, on rank 0 and per DP rank:
`Load weight begin/end` (avail before/after weights), `KV Cache is allocated` (`#tokens`, `KV size`),
`Memory pool end` (avail), each `Capture ... end` line (graph cost), and
`max_total_num_tokens=... max_running_requests=... available_gpu_mem=...` (free after capture). All SGLang "GB" are
GiB (it divides by 2^30).

**3. Decide which leg binds** (decode: `decode-kv-capacity` step 3; prefill: `prefill-kv-capacity`). If neither
binds, memory runs are unlikely to pay; spend the budget elsewhere.

**4. Raise the fraction on the binding leg, one notch per run** (decode: `decode-mem-fraction`; prefill:
`prefill-mem-fraction`). Keeping the rest of the config fixed makes the result attributable; run the full duration at
the operating concurrency (or the heaviest you will run), since aborts came 28-46 min in (llr25, llr17).

**5. Guard every run (`hsa-oor-headroom`; safety, keep this).** Record free-after-capture; sample per-GPU VRAM every 5-15 s; count the
low-free warnings; grep the **whole** decode/prefill log for `HSA_STATUS_ERROR_OUT_OF_RESOURCES` and
`Fatal Python error` (a patrol that read only the last 5000 lines let a client run 55 min against a dead decode).
Stop the client when the decode stops batching.

**6. If it aborts:** classify with a per-step memlog (`allocator-empty-cache`):
- live tensors (`memory_allocated`) grow -> buffers/graphs/KV sizing; free memory elsewhere or step back;
- reserved minus allocated grows by many GiB -> allocator cache; all-rank conditional `empty_cache()`;
- device free falls with neither moving -> out-of-allocator allocations (late kernel loads, ROCr/AITER scratch);
  step back, or free graph/collectives memory.

**7. Buy headroom without shrinking KV** (each one variable, each re-tested under load):

| lever | node | GLM-5.2 effect |
|---|---|---|
| smaller MTP verify graph (K5 -> K3) | `mtp-depth` | verify graph 10.5 -> 7.46 GB; final `available_gpu_mem` at 0.93: 7.66 GB (llr24/llr10, K5) vs 11.74 GB (llr27, K3; other changes in between) (after verify capture only: 10.42 vs 13.47 GB); 0.95 then completed and was kept (llr33, after an FP8-draft change too; attributing it to the verify graph is inference) |
| custom all-reduce off | `decode-collectives` | DCP4 probe: custom AR = 14.03 GiB allocated before weights, KV +9.2 % with it off; DPA4 at 0.95: +148,096 tokens/rank, free 5.80 -> 6.27 GB; costs step time (+7 % step p50 in llr45) |
| graph capture set / max bs | `decode-max-running-graph-bs` | does not change the pool (sized before capture); changes free-after-capture (DCP4 0.92 probes: max bs 64 11.98, single bs 96 11.12, no draft-extend graph 12.34 GiB) |
| context length | (inline, `memory-accounting`) | DCP4 graph page tables sized by 1M context: 0.92 startup probe with 262144 -> 15.06 GiB free (plain 0.92 projected ~8.3, inference); unusable: 11.7 % of AgentX inputs exceed 256K |
| weight offload / fewer resident weights | `offloaderv2`, `capacity-probe-truncation` | ~1.0-1.15 GB per offloaded MoE layer per rank went to KV (prefill) |

**Decision rule (guidance).** A higher fraction is worth keeping when (a) it completes the full run at the heaviest
load you will use without any OOR line (a stability requirement), (b) the score gain exceeds the noise band and qps /
TTFT / prealloc-wait move the same way, and (c) it is re-checked when the kernel set, MTP depth, graph set,
collectives or concurrency change. Otherwise step back one notch. If two or three notches in a row land inside the
noise band, stop notching and re-diagnose the binding stage (`## Open directions`). More KV is not monotonic in throughput (DCP4 0.92 + patch was 18.6 % slower than 0.88 + patch).

## Result

All throughput numbers are AgentX tok/s per GPU (total / 8 GPUs) with **simulated MTP acceptance**
(`SGLANG_SIMULATE_ACC_LEN` 3.61 at K5, 2.99 at K3); none is a correctness result. Run labels: `llrN` = runs of the
4+4 reproduction-and-tuning series (prefill PP4 x TP1 on `<prefill-node>` -> decode TP4/DP4 DP-attention on
`<decode-node>`, 3600 s); `llr37` = the best stack (mean of 3 = 48,204 at C104); `S2*` = same-node P4D4 DCP4-decode
runs (1800 s); `dcpx*` = cross-node DCP4-decode runs; `pf*` = same-node prefill-fraction rounds; `e2g` = a v0.5.21
same-node run. Noise band: ±1 % at C104 (3 runs, llr37), 2.0 % between two DCP4 0.85 runs on different nodes; the
closed-loop mix varies > 3 % between runs, so qps and ISL are read next to the score.

**Children's headline results.**

| handoff | lever | reference | value | delta | C | shape | status | evidence |
|---|---|---|---|---|---|---|---|---|
| `decode-kv-capacity` / `decode-mem-fraction` | decode mem 0.93 -> 0.95 (llr33), KV +4.2 % (2,920,512 -> 3,043,840 tokens/rank) | llr32 47,447 | 47,957 | +1.1 % | 96 | 4+4 PP4 -> DPA4, K3 + FP8 draft | kept | experiment |
| `decode-mem-fraction` | decode mem 0.95 -> 0.96 at C104 (llr51) | llr37 x3 mean 48,204 | 48,806 | +1.2 % | 104 | same | open (single run, qps flat) | experiment |
| `decode-mem-fraction` | decode mem 0.95 -> 0.96 at C96 (llr36) | llr35 47,843 | 47,861 | +0.04 % | 96 | same | neutral | experiment |
| `decode-mem-fraction` | decode mem 0.92 -> 0.95 at K5 + custom AR + fused kernels (llr8) | llr7 41,679 | void | - | 80 | 4+4, K5 | void (HSA OOR, 2.22 GB free) | experiment |
| `allocator-empty-cache` | DCP4 decode 0.85 -> 0.88 + all-rank `empty_cache` (S2n) | S2 25,941 (S2r 25,433) | 27,685 | +6.7 % (+8.9 %) | 80 | same-node P4D4, PP4 prefill -> TP4 EP4 DCP4 decode, K5 | kept (single run, different node) | experiment |
| `allocator-empty-cache` | same patch at 0.92 (S2m) | S2n 27,685 | 22,540 | -18.6 % | 80 | same | open (stable, slower, cause unmeasured) | experiment |
| `decode-kv-capacity` | binding test: C104 -> C112 on the best stack (llr39) | llr37 48,713 | 45,668 | -6.3 % | 112 | 4+4, K3, mem 0.95 | rejected (decode KV saturated: usage 0.92 -> 0.95, prealloc-wait 0.58 -> 0.90) | experiment |

**Other memory-branch runs (this node and inline sub-nodes).**

| run | change | reference | value | delta | C | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| llr10 | decode mem 0.92 -> 0.93 (7.66 GB free after capture, KV +2.2 %) | llr7 41,679 | 41,453 | -0.5 % | 80 | 2026-10-24 | neutral (kept as base: TTFT p90 -8 %) | experiment |
| llr17 | llr14 + prefill chunk 4096 at decode mem 0.93 | llr14 43,043 | void | - | 80 | 2026-10-25 | void: decode OOR after 46 min (DP3 running 33, usage 0.98); back to 0.92 | experiment |
| llr25 | decode per-rank graph cap 80, max-running 320, K5, mem 0.93 | llr24 44,432 | void | - | 96 | 2026-10-26 | void: OOR 28 min in, 5.85 GB free after capture | experiment |
| llr31 | same graph cap 80 at K3 | llr27 46,565 | 46,406 | -0.3 % | 96 | 2026-10-26 | neutral (9.53 GB free; cap never bound) | experiment |
| llr45 | decode custom AR off at 0.95 (garble-free setting) | llr44 41,457 | 42,186 | +1.8 % | 104 | 2026-10-27 | info: KV +148,096 tokens/rank (3,043,840 -> 3,191,936), free 5.80 -> 6.27 GB, decode step p50 +7 %; inside spread; replicate llr45r 37,919 (-10 %): this garble-free setting is unstable run-to-run | experiment |
| llr2 | decode mem 0.92 -> 0.95, no custom AR / no fused kernels | llr1 37,392 | 35,997 | -3.7 % | 80 | 2026-10-23 | neutral: qps +2.4 %, ISL -6 %, 2.65 GB free, completed | experiment |
| dcpx3 | cross-node DCP4 decode 0.92 + max-running 128 + graph bs 128 + index_share on | dcpx2 (0.85) | void | - | 56 | 2026-10-22 | void: OOR 7 min into profiling, 5.87 GB free after init | experiment |
| dcpx4 | same at 0.90 | dcpx2 | void | - | 56 | 2026-10-22 | void: OOR 12 min in, 11.11 GB free after init | experiment |
| dcpx12 | cross-node DCP4 decode 0.85 -> 0.87 (KV 8.87 M -> 9.26 M) | dcpx11 25,197 | 24,651 | -2.2 % | 56 | 2026-10-23 | neutral (KV not binding) | experiment |
| pf88 / pf90 / pf92 | prefill mem 0.88 / 0.90 / 0.92 (2,433,088 / 2,541,376 / 2,649,600 tokens per DP rank) | - | 22,306 (q1 A3) / 21,859 A1, 23,127 A2 / 23,003 A1 | - | 48 | 2026-10-14 | 0.90 kept on that line (see `prefill-mem-fraction`) | experiment |
| e2g | v0.5.21 same-node decode at 0.95 | - | 10.89 GB free after capture | - | 40 / 44 | 2026-10-12 | completed; decode usage 0.32-0.42 (KV not binding) | experiment |
| older campaign (teammate) | prefill GC treatment: `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8` + per-process fraction hook + role-scoped `HSA_NO_SCRATCH_RECLAIM` | prefill HBM peak 99 % (OOR) | 93 % | - | C8-C192 | before 2026-09-18 | info (our baseline kept only the `HSA_NO_SCRATCH_RECLAIM` part) | second-hand |

## Environment

- Hardware: 8 x AMD Instinct MI355X per node (gfx950, 287.98 GiB HBM by rocm-smi). Shapes: 4+4 cross-node
  (`<prefill-node>` GPU4-7 -> `<decode-node>` GPU4-7, Mooncake over RDMA), same-node P4D4 (prefill GPU0-3, decode
  GPU4-7, KV over HIP IPC), decode-only probes on 4 GPUs.
- Software: `${IMAGE}` = SGLang v0.5.19-, v0.5.21- and v0.5.22-based ROCm images + local patches (sglang
  `0.5.19.dev20260917+ga9fb1c3238`, `11b1fb21de`, `ab7a898b77` (DCP4 decode), `0.5.22.dev20261018+g8dee3f6bdb` (4+4
  stack), port target `e9b22a0818`), PyTorch 2.9.1+rocm7.2.0 on the DCP4 image, Mooncake transfer engine.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`): 78 layers, MLA + DSA sparse attention, 256 routed experts (MXFP4) + 1 shared,
  NextN MTP draft; KV fp8_e4m3, page 64.
- Bench: InferenceX AgentX, closed loop, 1800-3600 s.
- Full placeholder environment: `items/env/environment.md`.

## Watch out

- **No fixed free-memory threshold is safe.** The upstream SGLang rule (keep `available_gpu_mem` ~5-8 GB after
  capture) is a starting point only. Measured: dcpx4 aborted with 11.11 GB free after init; llr2 completed with 2.65 GB;
  llr10 survived C80 at 7.66 GB and the same fraction aborted 46 min into a heavier-load run (llr17). The runtime
  growth depends on load, kernel set and late kernel loads.
- **The usable fraction changes with the kernel set.** 0.95 aborted at K5 + custom AR + fused kernels (llr8), completed
  without them (llr2), and was kept after K3 shrank the verify graph (llr33). Re-validate after every kernel, MTP, graph
  or collectives change.
- **The abort is a HIP runtime error, not a torch OOM.** Grep `HSA_STATUS_ERROR_OUT_OF_RESOURCES` and
  `Fatal Python error` over the whole log; the client keeps running against a dead leg.
- **Abort under load is not "KV full".** S2a (DCP4 0.92) aborted at 17 % KV usage; the S2e memlog showed live tensors
  +0.8 GiB and allocator reserve +15.7 GiB. KV-usage metrics do not show reserve creep.
- **Per-rank memory actions must run on every rank.** A release placed in a TP0-only log path kept TP0 alive while ranks
  1-2 aborted (S2k). Memlogs on TP0 only can look fine while other ranks are full.
- **Allocator env knobs are not a fix here.** `expandable_segments:True` and `garbage_collection_threshold:0.9` did
  not stop the DCP4 aborts (second-hand prefill data says GC 0.8 helped an older prefill OOR; different leg, not
  reproduced by us).
- **Total VRAM hides weight savings.** The pool is sized from the fraction after weights load, so rocm-smi totals stay
  high after a weight reduction; read the weight / KV split and `max_total_num_tokens` from the startup log.
- **`--max-running-requests` sizes request slots, not KV.** Under DP attention the per-worker `ReqToTokenPool` is
  `max_running_requests // attn_dp_size`; left at the auto value (48) at dp=8 it is 6 slots and `alloc_req_slots`
  fails with a misleading "lower mem fraction" message.
- **More KV is not monotonic in throughput.** DCP4 0.92 + patch: 22,540 vs 27,685 at 0.88 (single run, cause
  unmeasured); teammate 3P1D 0.85 -> 0.92 was flat at C176 (30,291 vs 30,562) and its 0.92 best at C192 (31,829) is +4.1 % over the
  0.85 best at C176, i.e. the gain needed higher concurrency (second-hand, single runs). Re-sweep concurrency.
- **Single runs and cross-node comparisons.** Most memory rows are one run; S2n vs S2 compares different nodes.
- **Simulated acceptance** in every score; the 48k stack garbles under real acceptance (see the `correctness` branch).
  Real acceptance changes batch sizes and the memory profile.
- **Carry-over caps.** A `--max-total-tokens 3670016` cap was introduced on v0.5.19 for an int32 triton store bound and
  Mooncake registration failures; v0.5.21 loads the index as int64 (code read), and whether the cap is still needed was
  not tested. Re-check old caps after upgrades instead of carrying them.

## Open directions

GLM-5.2 numbers here are priors, not rules. **Not tried or not isolated:** decode 0.96 at C104 (llr51 +1.2 %, single
run, qps flat) needs a replicate; why DCP4 0.92 + patch was 18.6 % slower than 0.88 (S2m) and why llr17 / llr25 aborted
(no allocator trace on the 4+4 stack) are unmeasured; the late-Triton-load aborts (dcpx3/dcpx4, index_share on) have
no mechanism; prefill 0.93/0.94 never ran (ceiling ~0.92-0.93 is inference); the GC 0.8 prefill treatment and
`HSA_NO_SCRATCH_RECLAIM` have no A/B; whether `--max-total-tokens 3670016` is still needed on v0.5.21 is untested; the
draft pool budgeted x dcp but never allocated (~3.57 GiB) and the 0.57 GiB q-rep gap were never acted on.
**Could flip on another model/hardware:** if KV does not bind (e2g usage 0.32-0.42; dcpx12 -2.2 % for +4 % KV), the
lever is worth ~0; a different kernel set, MTP depth or graph set moves the usable fraction (llr8 vs llr2 vs llr33);
real acceptance changes batch sizes and memory; on non-ROCm stacks the HSA abort signature and scratch knobs do not
apply (inference); a larger HBM or smaller weights shifts both pool and headroom (inference).
**If this lever stalls (structural alternatives):** decode layout (`decode-dpa-vs-dcp`), P:D ratio / more decode
instances (`shape-pd-ratio-instances`), fewer resident weights (`offloaderv2`, `capacity-probe-truncation`), a host KV
tier on the prefill (`hicache`), decode prefix reuse instead of re-holding the full input KV
(`context-resend-decode-radix`), or a smaller verify graph / collectives buffer (`mtp-depth`, `decode-collectives`).
**Cheap analysis before a GPU run (new model).** Code (open with LSP/serena): `kv_cache_configurator.py` pool sizing
(`rest = avail - pre*(1-mfs)`), `get_available_gpu_memory`, `pool_configurator.py` draft charge,
`kv_pool_runtime.py` `compute_post_capture_kv_resize`, the `ReqToTokenPool` / `alloc_req_slots` path,
`triton_store_cache.py` (loc dtype, for old caps). Upstream: the SGLang hyperparameter_tuning doc (5-8 GB rule, the
only official source cited here) and Infera commit `a325c0f` (prefill GC treatment); search `gh` issues/PRs for
`HSA_STATUS_ERROR_OUT_OF_RESOURCES`, `mem-fraction-static`, `empty_cache` on the engine version in use. Logs/metrics:
decode token usage, `#prealloc-req`, prealloc-wait fraction, startup memory lines, a decode-only probe. Unnecessary if
usage stays well below 1 with low prealloc-wait; decisive if a concurrency step saturates KV (llr39: usage 0.92 -> 0.95,
prealloc-wait 0.58 -> 0.90). After an abort, a per-step allocated / reserved / device-free memlog on every rank decides
between KV sizing, allocator reserve and out-of-allocator scratch before any re-run.

## Mechanism (evidenced)

- **Pool sizing (code read, sglang `ab7a898b77` and `11b1fb21de`).** `get_available_gpu_memory` calls `empty_cache`,
  reads `mem_get_info`, takes the MIN across ranks and returns GiB. `pre_model_load_memory` is measured after parallel
  init and before weights. Budget `rest = avail_now - pre * (1 - mfs)`; tokens = (rest - fixed overhead) // cell,
  floored to the page. Everything resident before sizing (weights, draft weights, custom-AR buffers allocated before
  weights load, a 581 MiB indexer workspace) is inside the budget; q-projection replication, graph capture and
  `req_to_token` come after it and eat the headroom.
- **Prefill experiment.** Post-pool free = 278.42 x (1 - frac) within 0.25 GiB at 0.88 / 0.90 / 0.92.
- **Decode DCP4 experiment.** S2e memlog: dev_free 16.36 -> 0.92 GiB, alloc +0.8 GiB, reserved +15.7 GiB, abort 2 s
  later. The device-full -> HIP-abort link is inferred from timing (S2f aborted with 2.9 GiB still free 3 s before).
- **Late kernel loads (observation).** dcpx3/dcpx4 aborted right after Triton kernels were device-loaded after serving
  started, with 0.01-0.67 GiB free; seen only with index_share on in that series. Mechanism not established.
- **Prefill OOR (second-hand, older campaign).** The PyTorch allocator holds inactive cached segments while ROCr/AITER
  allocate scratch outside PyTorch; an external allocation failure does not trigger the PyTorch cache release.
- **Not established.** Why llr17 and llr25 aborted (no allocator trace was taken on the 4+4 stack); why 0.92 + patch was
  slower than 0.88 + patch.

## Sub-items

### hsa-oor-headroom — HSA_STATUS_ERROR_OUT_OF_RESOURCES: runtime headroom outside the KV pool
[specific ROCm, agnostic rule] Related: `related -> decode-max-running-graph-bs`.

Signature: `rocdevice.cpp:3582 ... Aborting with error : HSA_STATUS_ERROR_OUT_OF_RESOURCES ... Available Free mem :
0 MB` followed by `Fatal Python error: Aborted` on one or more ranks, minutes to tens of minutes into the measured
window, with no torch OOM and often no retraction (llr8: usage <= 0.81, no retractions; the last decode line before the
abort showed `token usage: 0.68`).

Free memory after capture/init vs outcome (experiments; "free" = `available_gpu_mem` after capture unless noted):

| run | leg / config | fraction | free (GB) | load | outcome |
|---|---|---|---|---|---|
| e2g | v0.5.21 same-node DPA4 decode, K5 | 0.95 | 10.89 | C40/C44 | completed |
| llr7 | 4+4 DPA4 decode, K5 + custom AR + fused kernels | 0.92 | 10.46 | C80 | completed |
| llr8 | same | 0.95 | 2.22 | C80 | **abort** ~7 min after the first decode batch; 144 low-free warnings (0 in llr7), lowest 0.07 GiB |
| llr2 | 4+4, K5, no custom AR / fused kernels | 0.95 | 2.65 | C80 | completed |
| llr10 | llr7 stack | 0.93 | 7.66 | C80 | completed |
| llr17 | llr14 + prefill chunk 4096 (heavier decode load) | 0.93 | 7.66 | C80 | **abort** after 46 min (DP3 running 33, usage 0.98) |
| llr25 | K5 + per-rank graph cap 80, max-running 320 | 0.93 | 5.85 | C96 | **abort** 28 min in |
| llr27 | K3 | 0.93 | 11.74 | C96 | completed |
| llr31 | K3 + graph cap 80 | 0.93 | 9.53 | C96 | completed |
| llr33 | K3 + FP8 draft | 0.95 | 5.83 | C96 | completed (kept) |
| llr36 | same | 0.96 | 3.16 | C96 | completed |
| dcpx3 | cross-node DCP4 decode, max-running 128, graph bs 128, index_share on | 0.92 | 5.87 (after init) | C56 | **abort** 7 min in |
| dcpx4 | same | 0.90 | 11.11 (after init) | C56 | **abort** 12 min in |
| dcpx6 | same, 0.85 | 0.85 | 24.12 (after init) | C56 | clean (15 min of profiling observed) |
| S2 / S2r | same-node DCP4 decode | 0.85 | 27.20 | C80 | completed (VRAM +16.7 GiB under load, fit) |
| S2g092 / S2a / S2b / S2d / S2j | same, 0.92 / 0.92 no draft-extend graph / + graph max bs 64 / 0.88 / 0.87 | 0.87-0.92 | plain 0.92 projected ~8.3; trimmed graph sets 11.12-12.34 in 0.92 startup probes | C80 | **abort** under load (S2a at 17 % KV usage) |

Reading: free-after-capture is a necessary guard, not a sufficient one. On the DPA4 stack every abort had <= 7.66 GB
free and the kept points ran at 3.16-5.83 GB at K3; on the DCP4 decode aborts happened at 5.87-12 GB (allocator reserve
growth and late kernel loads, see `allocator-empty-cache`). The upstream SGLang tuning doc says to keep
`available_gpu_mem` at 5-8 GB and to raise the fraction at 10-20 GB (official source); our data show the safe value
moves with the kernel set and load.

Prefill side (second-hand, a teammate's older campaign at C8-C192): one DPA prefill scheduler aborted during dynamic
extend with `Available Free mem: 0 MB`. Lowering the static fraction only delayed it; an 8 GiB scratch limit did not
lower the worst peak. Infera commit `a325c0f`: prefill `HSA_NO_SCRATCH_RECLAIM=0`, decode `HSA_NO_SCRATCH_RECLAIM=1`,
`PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8`, `PREFILL_PYTORCH_MEMORY_FRACTION=1.0` with a
`set_per_process_memory_fraction` hook: prefill HBM peak 99 % -> 93 %. Our harness carried only the role-scoped
`HSA_NO_SCRATCH_RECLAIM` (code read; no A/B), and our prefill sat at 90-91 % with no OOR across a 3600 s C40 run.

Rules for a new model:
1. Read free-after-capture and the low-free warnings on every rank at every fraction change.
2. Size the margin to the heaviest load you will run (prefill chunk, concurrency, graph cap), not to the first test.
3. Re-validate after kernel, MTP, graph-set or collectives changes.
4. Sample VRAM continuously during runs (pre-launch snapshots miss gradual growth).
5. On ROCm, leave room for scratch allocated outside the framework allocator.

### memory-accounting — Memory and capacity accounting before running
[agnostic method]

**Weights from safetensors headers (no GPU).** GLM-5.2-MXFP4, 282 shards, read from JSON headers only:

| category | GiB (target) |
|---|---|
| routed experts | 358.59 |
| router gate/bias | 0.22 |
| shared experts | 1.40 |
| attention | 24.34 |
| dense MLP | 1.27 |
| embedding / norm / head / other | 3.55 |
| draft (MTP) | 18.54 |

Per expert (MXFP4 U8 gate/up/down 6,291,456 B each + 3 scales of 393,216 B each) = 20,054,016 B; routed per layer per GPU at
TP4 1.195 GiB; offloadable per layer per GPU 1,212,678,144 B (1.129 GiB); routed per GPU (TP4) 89.65 GiB, ~75 % of the
measured 119.84 GiB resident weights; 2-4 GiB of that footprint is unexplained. Measured offload deltas were 1.0-1.15
GB per layer, so header arithmetic predicted the KV gain within a few %.

**Prefill startup accounting (experiment, DP0 TP0, v0.5.21).** Avail before weights 278.42 GiB (287.98 device, 9.56
already used), weights 119.84, avail after weights 158.58:

| fraction | KV pool GiB | tokens / DP rank | Memory pool end (free) | 278.42 x (1 - f) |
|---|---|---|---|---|
| 0.88 | 125.14 | 2,433,088 | 33.18 | 33.41 |
| 0.90 | 130.71 | 2,541,376 | 27.70 | 27.84 |
| 0.92 | 136.28 | 2,649,600 | 22.21 | 22.27 |

Cell 125.14 GiB / 2,433,088 = 55,226 B per token per rank. Runtime use above the pool (rocm-smi 5 s, pc64 = 0.88,
C64): prefill GPU peaks 277.44 / 276.98 / 274.98 / 276.30 GiB -> 20.2-22.6 GiB above the pool, 10.5-13.0 GiB never used;
allocator-cached vs required memory not separated. Ceiling estimate ~0.92-0.93 is inference; 0.93/0.94 never ran.

**Decode DCP4 budget (TP rank 0, mem 0.85, sglang `ab7a898b77`; log + code read).**

| consumer | GiB | before / after KV sizing |
|---|---|---|
| free before weights (`pre`) | 270.13 | baseline |
| target weights (incl. bf16 kv_b, 581 MiB indexer workspace) | 102.57 | before |
| draft weights | 5.46 | before |
| target KV pool (56,016 B/row) | 115.68 | sizing |
| draft KV pool | 2.28 | sizing |
| draft over-charge (budgeted x dcp, never allocated) | ~3.57 (inference) | ends as free memory |
| reserve (1 - mfs) x pre | 40.5 | - |
| free after pool sizing | 43.56 | - |
| q-projection replication + backend init | 5.29 | after |
| target-verify graph (incl. 2.25 page table) | 5.75 | after |
| draft-decode graph (incl. 1.50 page table) | 1.92 | after |
| draft-extend graph (incl. 2.25 page table) | 3.40 | after |
| `available_gpu_mem` after capture | 27.20 | - |

Graph page tables are sized by context length (1M here, ~6.0 of 11.07 GiB of graphs). Custom AR (14.03 GiB) is
allocated before weights load, so it reduces KV, not post-capture headroom. Index-K is replicated per DCP rank
(see `dcp-memory-overheads`).

**Startup read-out recipe.** grep on rank 0 (and each DP rank): offloader lines, `Load weight end`, `KV Cache is
allocated`, `max_total_num_tokens`, `Memory pool end`, each `Capture ... end mem usage`, `available_gpu_mem`,
`Engine startup timings`, `Start/End of disaggregation warmup` (normal 55-85 s). Verify every capacity knob here before
an hour-long bench.

**Decode-only startup probe.** Run the decode argv alone via `sglang.launch_server`, one variable per probe, and record
post-pool avail, per-graph capture deltas and `available_gpu_mem`. Answers startup-memory questions in minutes; it did
not predict the runtime aborts (S2a, DCP4 0.92 without the draft-extend graph, probed at 12.34 GiB after capture, still aborted under load). Two probes started
together on one node hit an RCCL init `HIP failure: invalid argument` on one slot (cause not confirmed); stagger them.

**Other accounting facts.**
- v0.5.19 same-node DPA4 decode at 0.85: KV 117.39 GB per rank, ~2.23-2.28 M tokens per DP rank (logged
  `max_total_num_tokens=2226368`); a same-node C40 run peaked at 98 % KV usage.
- Decode pool per fraction (v0.5.21, per DP rank): 0.85 2,226,368; 0.95 2,762,176 (2,773,376 with the fused indexer
  off); 0.96 2,816,896. Prefill 0.85 2,270,656.
- `--max-running-requests` sizes request slots (`max_running_requests // attn_dp_size` per worker), not KV.
- Auto KV preallocation hides weight savings in total VRAM; measure from the weight/KV split.
- Host side (for host KV tiers): record host RAM, local scratch and shared-FS headroom before sizing a host cache
  (one prefill node had ~2.7 TB RAM and a shared FS at 100 % use; artifacts were staged on local scratch).

## Sources

- pack-up llrepro-kf-ar-topk (2026-10-24): README addendum, results llr8 decode abort lines.
- tuning ledger (2026-10-24..27): llr10, llr17, llr25, llr27, llr31 entries; optimization ledger rows 45-48.
- pack-up dcp4-decode-gmu (2026-10-23): PROCESS.md steps 0-3, results/memory_map.md (synthesis + accounting reader),
  OPTIMIZATION.md §5.
- DCP cross-node ledger (2026-10-22): dcpx3, dcpx4, dcpx6 entries.
- pack-up v0521-prefill-mem-hicache-policy (2026-10-14): analysis/memory_accounting.md §1-§3.
- v0.5.21 conclusions (2026-10-14): §4 prefill memory headroom.
- pack-up v0521-offloaderv2 (2026-10-15): analysis/research/offv2_cost.md §1; REPRODUCE read-out.
- pack-up expert8-pd (2026-09-24): results/component/memory-accounting.md; plan "Experiment gates".
- pack-up v0521-hicache-sensitivity (2026-10-14): summary table of pool sizes, research res_expert8 "VERIFY".
- pack-up v0521-cap-c44c48 (2026-10-13): research R5 (upstream decode memory guidance), R3 §2.
- decode-side bench tools README (2026-10-08): "Two traps".
- bench-harness issue register §3.4 (prefill OOR, teammate campaign); pack-up p8d8 agentx-sweep environment §8.
- child handoffs `decode-kv-capacity`, `decode-mem-fraction`, `allocator-empty-cache`.
