# Decode KV capacity: sizing and what binds it

## Purpose

**What this node is.** The branch overview for the **decode leg's device KV pool** in PD-disaggregated serving: how big
it is (per-token cell x tokens per rank), how many requests it really holds under an agentic long-context mix, how to
tell whether it is the binding limit, which lever buys more of it, and which apparent levers are closed in PD mode. It
is a method/direction node; the one cheap lever that was kept (`--mem-fraction-static` on decode) has its own child
handoff `decode-mem-fraction`.

**Bottleneck it addresses.** A decode leg that is **KV-capacity bound** at the operating concurrency: token usage near
0.9-1.0 for a large part of the run, requests waiting in decode pre-allocation (`#prealloc-req > 0`), and fewer running
requests per rank than the decode step could serve. On long-context agentic workloads (AgentX ISL mean ~110-130k
tokens) this is the usual regime at high concurrency: on GLM-5.2 a ~3 M-token decode rank held only ~10-11 running
requests.

**Transferability.** [agnostic method] for the sizing arithmetic, the capacity model, the binding test and the
"prealloc holds full input KV" mechanism (SGLang PD decode). [arch:MLA/DSA/MTP] for the cell composition (MLA latent +
sparse-attention index-K + MTP draft pool) and for the closed doors (index-K elision, FP4 KV, page size). [specific]
for all GLM-5.2 numbers (cell 55,224 B, pool sizes, request counts).

**Takeaway for a new model.**
1. Compute the per-token KV cell from the model config (all KV-bearing tensors per layer x layers, incl. sparse-attention
   index keys and a separate draft pool), and confirm it from the `KV Cache is allocated` startup lines.
2. Size with the **step-weighted KV per running request**, not the mean input length: long inputs also decode longer
   and stay longer. On GLM-5.2 it was ~180-207k tokens per running request against a ~125k mean input.
3. Subtract the KV held by requests that are only **receiving** KV (decode preallocates the full input at admission and
   holds it while prefill runs; prefill cache hits do not shrink it), the reserve, and rank imbalance.
4. Measure capacity **decode-solo** (equals 1P1D) and decide whether KV binds from the decode log counters before
   touching any capacity knob.
5. If it binds: raise decode `--mem-fraction-static` step by step (child `decode-mem-fraction`), recover graph/runtime
   memory elsewhere (MTP depth, collectives), and shorten the time requests hold KV before generating (faster prefill,
   rank balance). Check the closed doors first: on GLM-5.2 most other capacity knobs were no-ops or gated in PD.

## Tree position

- Parent handoff: `memory` (GPU memory budget and KV capacity).
- Child handoffs: `decode-mem-fraction` (Decode --mem-fraction-static).
- Sub-items covered inline (`## Sub-items`): `decode-capacity-closed-doors` (Decode KV capacity: closed doors in PD).
- Cross-links (edges from the tree): `traded-off-by -> mtp-depth`, `traded-off-by -> decode-collectives`.
  Incoming: `model-intake` feeds this node (KV cell), `decode-admission-policy` interacts with it.
- Related nodes referenced in the text (not children): `hsa-oor-headroom`, `allocator-empty-cache`, `memory-accounting`,
  `prefill-complete-policy`, `router-r2-decode-demand`, `context-resend-decode-radix`, `decode-max-running-graph-bs`,
  `concurrency-sweep`, `judge-beyond-score`.

## How to run

`items/command` holds the diagnostic and probe commands (placeholders). The steps below are guidance, not a gate: skip
any whose answer you already have, and do not polish trivia. Steps 0-1 cost no GPU time; do them before a capacity run.

**0. Cheap analysis first (no GPU).** Read the decode admission and pool-sizing code of your engine version
(`## Open directions` lists the functions), search upstream issues/PRs for the PD capacity gates of your attention type,
and read the per-rank `Decode batch` lines of a run you already have. If those lines show prealloc-wait ~0 or the pool
mostly held by `#transfer-req`, a capacity experiment is unlikely to pay; go to the upstream cause instead.

**1. Cell and capacity arithmetic (before any run).**
- Cell = sum over KV-bearing tensors per layer x layers, at the KV dtype. GLM-5.2 (78 layers, fp8_e4m3): MLA latent
  576 B (`kv_lora_rank` 512 + `qk_rope_head_dim` 64) + DSA index-K 132 B (128 + per-128 scale) per layer = 55,224
  B/token; MTP draft pool 708 B/token on decode only. Measured 114.51 GB / 2,226,368 tokens = 55,228 B.
  Divide the logged `KV size` by `#tokens` to confirm it: the cell depends on the engine version (on the v0.5.22-based stack
  the same model logged 47,700 B/token, the index-K-elided cell).
- Tokens per rank ~ (HBM x fraction - weights/rank - graphs/workspace) / cell. Before changing a role's TP, redo this per
  rank: weights double per GPU when TP halves (teammate estimate for TP8 -> TP4 decode: ~2.01 M tokens/rank; measured
  2,111,808).
- Requests per rank ~ (usable fraction of the pool - share held by in-flight transfers) / (step-weighted KV per running
  request).

**2. Capacity probe, decode-solo.** Start only the decode server at 2-3 fractions and read `KV Cache is allocated`
(`#tokens`, `KV size`) and `max_total_num_tokens=... available_gpu_mem=...`. Decode-solo gives the same pool as 1P1D
(pools are sized before any peer object exists; verified twice).

**3. Is KV binding? (real workload, operating concurrency).** From the per-rank `Decode batch` log lines (not from
`/metrics`: decode-side gauges were found frozen on one image), compute per rank:
- `token usage` mean and the share of samples >= 0.95; `pre-allocated usage`;
- prealloc-wait = share of samples with `#prealloc-req > 0`;
- KV-holding set = `#transfer-req + #queue-req + #running-req`, and the running share of it;
- step-weighted KV per running request = sum(`#token`) / sum(`#running-req`).

Reading the counters (code read of SGLang `disaggregation/decode.py`): rising `#prealloc-req` = decode KV pool too small;
rising `#transfer-req` = transfer or upstream prefill slow; rising decode `#queue-req` = decode compute; `#running-req`
at `max_running_requests` = genuine compute saturation.

**4. Decision rule.**
- KV binds (usage >= 0.95 a large share of the time, prealloc-wait high, running per rank below what the step can
  serve) -> apply the levers below in order, one variable per run.
- Usage low or prealloc-wait ~0 -> capacity is not the limit at this concurrency; capacity runs are unlikely to pay. Re-check
  after the concurrency moves (`concurrency-sweep`).
- High usage but most of it held by `#transfer-req` -> the cure is upstream (prefill speed, transfer, admission policy),
  not a bigger pool.

**5. Levers, in the order to try (measured effect on GLM-5.2).**

| order | lever | where | GLM-5.2 effect | status |
|---|---|---|---|---|
| 1 | decode `--mem-fraction-static` step (child `decode-mem-fraction`) | decode | ~54,700 tokens per 0.01 (v0.5.19), ~61,600 per 0.01 (v0.5.22 stack); 0.93 -> 0.95: KV +4.2 %, 47,447 -> 47,957 (+1.1 %) at C96 | kept (0.95); 0.96 open |
| 2 | free graph/runtime memory so lever 1 can go higher (`traded-off-by -> mtp-depth`) | both legs | MTP K5 -> K3 left ~4.1 GB more free after capture at 0.93 (11.74 vs 7.66 GB); 0.95 aborted at K5, ran clean at K3 | kept (as MTP lever) |
| 3 | collectives memory (`traded-off-by -> decode-collectives`) | decode | custom AR off at 0.95: +148,096 tokens/rank, +0.47 GB free; `--enable-dp-lm-head` -48,000 tokens/rank | trade-off; custom AR stayed on in the best stack |
| 4 | shorten KV residence before generation | prefill / router | teammate's ledger: KV held while waiting for prefill grew 3.10 M -> 8.63 M token-equivalents from C80 to C112; rank balance by in-flight demand (`router-r2-decode-demand`) +6.6 % | R2 kept; `prefill-complete-policy` rejected (sign flip) |
| 5 | closed doors (check the gate before spending runs) | decode | see `## Sub-items` | rejected / open |

## Result

All throughput numbers: AgentX total tok/s per GPU, **simulated MTP acceptance** (3.61 at K5, 2.99 at K3); not a
correctness result. Run labels: `llrN` = one run of the 4+4 reproduction-and-tuning series (prefill PP4xTP1 on
`<prefill-node>` -> decode TP4/DP4 DP-attention on `<decode-node>`); `T2` = an early 1P1D P4D4 concurrency sweep
(2026-09-20); `X1` = a C44 run with a 5 s metrics sampler (2026-10-12). Noise band of the 4+4 series: ±1 % at C104 (3
runs), ±0.1-0.2 % at C96 (2 runs); single runs otherwise.

**Children's headline results (comparison).**

| handoff | lever | reference | value | delta | C | shape | status | evidence |
|---|---|---|---|---|---|---|---|---|
| `decode-mem-fraction` | decode mem 0.93 -> 0.95 (llr33) | llr32 47,447 | 47,957 | +1.1 % | 96 | 4+4 PP4 -> DPA4, K3 + FP8 draft | kept | experiment |
| `decode-mem-fraction` | decode mem 0.95 -> 0.96 at C104 (llr51) | llr37 x3 mean 48,204 | 48,806 | +1.2 % | 104 | same | open (unreplicated, qps flat) | experiment |
| `decode-mem-fraction` | decode mem 0.92 -> 0.95 at K5 + custom AR + fused kernels (llr8) | llr7 41,679 | void | — | 80 | 4+4, K5 | void (HSA OOR, 2.22 GB free) | experiment |

Related levers in other branches that move decode KV (not children; see their handoffs):

| handoff | lever | reference | value | delta | C | status |
|---|---|---|---|---|---|---|
| `mtp-depth` | EAGLE 5/1/6 -> 3/1/4 (llr27) | llr24 44,432 | 46,565 | +4.8 % | 96 | kept; also freed ~4.1 GB after capture |
| `router-r2-decode-demand` | decode rank pick by in-flight demand | ppda1 34,288 | 36,543 | +6.6 % | 80 | kept |
| `allocator-empty-cache` | DCP4 decode 0.88 + all-rank empty_cache | S2 25,941 | 27,685 | +6.7 % | 80 | kept (DCP4 only) |
| `prefill-complete-policy` | late decode allocation | pc48e A1/A2 19,313 / 19,158 | 18,225 / 20,002 | -5.6 / +4.4 % | 48 | rejected (sign flip) |
| `context-resend-decode-radix` | decode radix / prefix reuse | llr11 42,506 | 40,814 | -4.0 % | 80 | rejected |

**A. Geometry and pool sizes (experiment, startup logs).**

| item | value | source run |
|---|---|---|
| main KV cell | 55,224 B/token (MLA 576 x 78 = 44,928 + index-K 132 x 78 = 10,296); measured 55,228 | v0.5.19 decode, 0.85 |
| draft (MTP) pool | 708 B/token, decode only; decode total 55,932 B/token | same |
| decode weights per rank (TP4/DP4, EP1, 256 experts) | target 119.24 GB + NextN draft 6.92 GB | same |
| decode pool at 0.85 | 2,226,368 tokens/rank, 114.51 + 1.47 GB, 39.67 GB avail after pool | same |
| 4+4 decode at 0.92 (llr1) | 3,001,920 tokens/rank, 133.36 GB + 1.98 GB draft, max_running 64/rank, 11.19 GB available after start | v0.5.22 stack |
| logged main cell on the v0.5.22 stack | 133.36 GiB / 3,001,920 = 47,700 B/token (also 129.74 GiB / 2,920,512 at 0.93), i.e. the index-K-elided cell, not 55,224 | computed from the startup lines |
| 4+4 decode, llr7 (0.92) / llr8 (0.95) | 2,858,496 / 3,043,456 tokens/rank | v0.5.22 stack |
| 4+4 prefill PP4 (llr1) | 10,738,496 tokens in one pool across stages (108.97-124.45 GB per stage) | v0.5.22 stack |
| earlier cross-node TP4/DP4 both legs (g3x1) | prefill 3,092,288 per DP rank, decode 2,634,048 per rank | v0.5.21 stack |
| teammate, decode TP8 -> TP4 | estimate ~2.01 M tokens/rank (weights 407.92 GiB: ~50.99 GiB/GPU at TP8, ~101.98 at TP4); measured 2,111,808 | teammate, second-hand |

PP prefill: every stage logs the same 10,738,496-token pool but a different size in GB (each stage stores KV only for
its own layers), so one large token pool spans the four stages. DP-attention decode has one pool per rank, so with
~180k-token residence a 3 M-token rank holds ~16 requests at most before any in-flight share (arithmetic). The per-rank reading of decode
`max_total_num_tokens` is consistent with the per-rank `KV Cache is allocated` lines (one per DP rank, same value).

**B. Is decode KV binding? Measurements by shape and concurrency.**

| shape / run | C | decode pool | usage | prealloc | running / rank | other | reading | evidence |
|---|---|---|---|---|---|---|---|---|
| T2 1P1D P4D4, mem ~0.85 | 40 / 56 / 72 / 96 | 2,226,688 tokens/rank | 0.432 / 0.751 / 0.840 / 0.833 | `#prealloc-req` 0 / 0.57 / 6.17 / 14.58 | 3.87 / 3.73 / 2.58 / 1.72 | holding set 5.58 / 10.60 / 12.58 / 12.16; transfer 1.71 / 6.87 / 10.00 / 10.43; decode `#queue-req` 0 and `#optimistic-req` 0 throughout | binds from C56; holding set flat ~12/rank; running share 69 % -> 14 %; C96 stalls | experiment (table quoted in the queue-semantics note, not re-read from raw logs; older image/config) |
| X1 same-node 1P1D, v0.5.21 | 44 | — | max 0.71 / 0.82 / 0.87 / 0.72 per DP | prealloc queue always 0; retracted 0 | — | held by transfer (used - running seq lens): p50 0.06-0.09, p90 0.33-0.45, max 0.59-0.71 of the pool; DP0 peak used 0.71 = running 0.06 (1 req) + transfer 0.65 (7 reqs) | not binding at C44, but in-flight KV dominates peaks | experiment (`/metrics` 5 s sampler; split inferred from gauges, `decode_sum_seq_lens` semantics not confirmed) |
| llr7 / llr7r, 4+4 DPA4 | 80 | 2,858,496 tokens/rank | mean 0.81-0.83; >= 0.95 in 23-28 % of time; usage + pre-allocated >= 0.95 in 60-65 % | frac > 0: 0.25-0.31; P(prealloc > 0 given usage >= 0.95) 0.53-0.60 | 9.99-11.63 | ~180k tokens per running request; transfer-req 5.2-6.5 at usage >= 0.95 vs 3.3-4.4 below | binding part of the time; 40-52 % of prealloc wait falls at usage < 0.95, so capacity does not explain all admission wait | experiment |
| llr35 / llr37 / llr39, 4+4, K3, mem 0.95 | 96 / 104 / 112 | 3,043,840 tokens/rank | 0.86 / 0.92 / 0.95 | 0.35 / 0.58 / 0.90 | — | score 47,843 / 48,713 / 45,668 (C112 -6.3 % vs C104) | throughput peaks between C104 and C112 as decode KV saturates | experiment |
| teammate 3P1D, decode TP8, mem 0.85 | 144 / 160 / 176 | 2.99 M tokens/rank | — | per rank 0.00 / 0.04 / 0.52 | ~11 at C176 (88 total) | transfer-req 1.33 / 1.79 / 2.20 per rank holding 7.1 / 9.4 / 11.9 % of KV; running holds 62 / 68 / 76 % | KV and ITL limits both reached at C176 | second-hand |
| teammate P8D8 (another cluster), decode radix off | 80 | 24.03 M total (8 ranks) | mean used 8.636 M (~36 %); per-rank p99 92.11 %, max ~99.85 % | direct KV blocks 38 / 9,651 requests; prealloc mean 0.089 | — | removing blocked requests leaves prefill queue 5.569 s, TTFT 10.626 s | local hot spots only; decode KV not the C80 throughput root cause | second-hand |

**C. Capacity model: residence-weighted, not mean input (teammate, second-hand, 3P1D decode TP8, mem 0.85).**

| | first estimate | measured at C176 |
|---|---|---|
| KV per running request | ~125k tokens (mean input + ~4k generation reserve) | 207k tokens = sum(`#token`) / sum(`#running-req`) over decode log lines |
| KV held by requests not yet generating | not counted | waiting for KV transfer 2.2 per rank, 11.9 % of KV; waiting-prealloc requests hold none |
| concurrent running requests | ~190 (~150 with imbalance) | ~88 (~11 per rank) |

- Step-weighted check at C144 / C160 / C176: mean input 125k / 130k / 134k, output-length-weighted 156k / 166k / 172k,
  measured 178k / 195k / 207k. The remaining 172k -> 207k gap was not individually verified.
- Recompute: 2.99 M x (~90 % usable - 12 % in transfer) / 207k ~ 11 per rank, ~90 over 8 ranks, matching the
  measured ~88.
- On the 4+4 stack the same quantity was ~180k tokens per running request at C80 (llr7).

**D. Decode KV residence ledger (teammate, second-hand, P8D8, decode radix off, C80 -> C112).**
Proxy `K_stage = sum(input_tokens_i x seconds_in_stage_i) / 3600`, in million token-equivalents:

| | C80 | C112 | change |
|---|---|---|---|
| waiting for KV (transfer stage) | 3.101 | 8.634 | +5.533 |
| generation | 5.405 | 4.654 | -0.751 |
| sum of proxies | 8.506 | 13.288 | +4.782 |
| measured KV used gauge mean | 8.636 | 13.473 | +4.837 |

The growth of decode KV from C80 to C112 is almost all KV held while waiting for prefill; generation residency fell.
Proxy excludes output growth, page rounding, reserves, warm-up carry-in and cancelled requests.

## Environment

- Hardware: 8 x AMD Instinct MI355X (gfx950, 287.98 GiB) per node; 4+4 cross-node set `<prefill-node>` GPU4-7 ->
  `<decode-node>` GPU4-7 over Mooncake RDMA; earlier sets on one node (same-node 1P1D P4D4, KV over HIP IPC).
- Software: `${IMAGE}` (SGLang v0.5.19-, v0.5.21- and v0.5.22-based ROCm images + local patches; sglang
  `0.5.19.dev20260917+ga9fb1c3238`, `11b1fb21de`, `0.5.22.dev20261018+g8dee3f6bdb`), Mooncake transfer engine.
- Model: GLM-5.2-MXFP4 (`${MODEL_DIR}`), 78 layers, MLA + DSA sparse attention (21 full / 57 shared indexer layers),
  NextN MTP draft, KV fp8_e4m3, page 64.
- Bench: InferenceX AgentX (`918524ff94` in the 4+4 series), 3600 s, closed loop.
- Teammate data: 3P1D (decode TP8) and P8D8 runs on SGLang v0.5.21-based and earlier images (second-hand).
- Full placeholder environment: `items/env/environment.md`.

## Watch out

- **Mean input length under-sizes decode KV by ~1.65x.** Long requests stay longer; use the step-weighted KV per running
  request (207k vs 125k measured on a teammate's 3P1D).
- **Prefill cache hits do not shrink decode KV.** With decode prefix reuse off, decode allocates and receives the full
  input (a 100k request with 96k prefill hit still needs ~100k decode KV and a full transfer).
- **Prealloc holds the full input KV before prefill runs.** Prefill slowness shows up as decode KV pressure; a full pool
  can be mostly requests that are not generating (T2: running share 69 % -> 14 %; X1 peak: 0.65 of the pool in transfer).
- **High average usage is not proof that capacity limits throughput.** llr7: 40-52 % of prealloc wait at usage < 0.95;
  teammate P8D8 C80: global use ~36 % with local rank hot spots, root cause upstream. Whether capacity limits throughput
  vs only accompanying it was an inference at llr7; it was tested only by the fraction steps in `decode-mem-fraction`.
- **Rank imbalance eats capacity.** One rank near 99.8 % while another is below 50 % (teammate, 72 samples). Subtract
  imbalance before predicting max concurrency.
- **Decode `/metrics` gauges can be frozen.** On one image every decode-side `sglang:*` series had std 0 for an hour
  while the log showed load. Read the `Decode batch` lines; check std/min/max before trusting a gauge.
- **More KV pays only if concurrency can use it.** Teammate 3P1D (second-hand): decode mem 0.85 -> 0.92 at C176 gave
  30,291 vs 30,562 (-0.9 %, within noise; output 232.5 -> 228.2 tok/s/GPU) although KV>90 % time fell 37.7 % -> 15.3 %
  and prealloc 0.52 -> 0.08; the same 0.92 at C192 gave 31,829 (+4.1 %, their best). Their reading: C176 was bound by
  decode step compute. Re-sweep concurrency after every capacity gain (`concurrency-sweep`). Separately, a DCP4 decode
  at 0.92 + empty_cache patch scored 22,540 vs 27,685 at 0.88 + patch (single run, cause not measured). See
  `decode-mem-fraction`.
- **Capacity-only knobs prove nothing about runtime safety.** The pool is a formula; aborts (HSA out-of-resources) come
  from headroom outside the pool (`hsa-oor-headroom`).
- **The cell is version-dependent.** GLM-5.2 logged 55,224 B/token on v0.5.19/v0.5.21 and 47,700 B/token on the
  v0.5.22-based stack (index-K of shared indexer layers apparently elided). Re-derive pool sizes after every engine
  upgrade from the startup lines; a capacity comparison across versions mixes the cell change with the fraction.
- **Simulated acceptance** in every throughput number; real acceptance changes batch and memory profile.
- **Second-hand data** (teammate tables C, D and two rows of B) are marked; their images and shapes differ from ours.

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Decode mem 0.96 at C104 (llr51, +1.2 %) is unreplicated with qps flat; the DCP4 drop at 0.92 (22,540 vs 27,685) has no
  measured cause.
- DSA index-K elision: its ~+15.5 % capacity was never measured as a single variable; the v0.5.22 build `8dee3f6bdb`
  source was not read; no upstream proposal was made. DCP index-K sharding (~17 GiB/GPU) was prepared, not built.
- MTP off (+7.3 % capacity) throughput trade, non-expert FP8 (~+11 % KV, inference, rules unclear), the extra-slots trap
  above max_running 128 at DP4, and an SGLang equivalent of ATOM's shared comm groups were not tested or checked.
- Unexplained: 40-52 % of llr7 prealloc wait at usage < 0.95; the 172k -> 207k residual of the capacity model.

Could flip on another model/hardware (inference): a dense-MHA model (much larger cell; host receive needs dense MHA plus a host-destination transfer backend and a `layer_first` host
layout), a
non-DSA model (no index-K, FP4 KV and page size not gated), a decode leg with prefix reuse (no EAGLE, or the opt-in radix
path), larger HBM, or a shorter-ISL workload where usage stays low.

If this lever stalls (consecutive fraction steps inside the noise band), re-diagnose the binding stage and consider
structural options: P:D ratio / instance count (`shape-pd-ratio-instances`), decode layout DPA vs DCP vs DEP
(`decode-dpa-vs-dcp`), decode prefix reuse (`context-resend-decode-radix`), shortening KV residence upstream
(`prefill-pp4-tp1`, `decode-admission-policy`, `router-r2-decode-demand`), and the async CPU tier (`async-cpu-tier`).

Cheap analysis before a GPU run on a new model: read `pop_preallocated()` in SGLang `disaggregation/decode.py`,
`_should_elide_dsa_index_k` (`kv_cache_configurator.py`), the PD buffer matching (`disaggregation/utils.py`, Mooncake
`conn.py`) and the extra-slots default (`pd_disaggregation_hook.py`) with LSP/serena; search gh issues/PRs for the PD +
radix/HiCache/MTP gates and KV-layout elision (GLM-5.2 examples: Infera PR #209 (ATOM recipe analysis, second-hand) for the decode memory recipe; the
upstream prefill_complete +26.8 % claim held only on a decode-KV-capped mixed workload); read the startup
`KV Cache is allocated` lines and the per-rank `Decode batch` counters. Prealloc-wait ~0, or KV mostly in
`#transfer-req`, makes a capacity experiment unnecessary; usage >= 0.95 with prealloc-wait high and running below
`max_running_requests` makes one fraction step decisive.

## Mechanism (evidenced)

- **Code read (SGLang `disaggregation/decode.py`, recorded in a queue-semantics note).** Decode life cycle Prealloc ->
  Transfer -> Waiting -> Running. Only `#transfer-req + #queue-req + #running-req` hold KV; `#prealloc-req` holds none.
  `pop_preallocated()` (FIFO) is the only admission gate: a request is admitted when
  `max(required_alloc + num_reserved_decode_tokens, input - prefix + min(max_new_tokens, CLIP))` fits in
  `available_size - max(reserved_tokens, need_space_for_single_req)`. Transfer-queue KV cannot be retracted.
  A prefill request leaves its bootstrap queue only after decode preallocated (the optimistic path was unused, 0 in T2),
  so decode KV pressure should appear as prefill bootstrap latency (inference from the code read; not measured as such).
- **Code read (teammate, decode radix off).** `prefix_len = 0`, so decode preallocates the full input regardless of the
  prefill hit rate; a large head-of-queue request can block smaller ones behind it.
- **Experiment.** Decode-solo pool = 1P1D pool (control and validation reproduced exact token counts).
- **Experiment.** CUDA-graph max bs does not change the pool (64 -> 16: identical 2,226,368, twice): sizing precedes
  capture.
- **Experiment (teammate ledger).** Token-second proxies by stage sum to the measured KV gauge within ~1.5 % at C80 and
  C112 (table D).
- **Not established.** Why 40-52 % of llr7's prealloc wait happened at usage < 0.95; the 172k -> 207k residual of the
  capacity model.

## Sub-items

### decode-capacity-closed-doors — Decode KV capacity: closed doors in PD
[arch:MLA/DSA/MTP] Checked so that a new model does not spend runs on them. Mostly code reads on SGLang v0.5.19/v0.5.21
(recorded in the capacity report from an earlier research note; not re-checked here) plus decode-solo experiments.

| door | finding | evidence | status |
|---|---|---|---|
| decode HiCache | PD decode forces `disable_radix_cache` -> ChunkCache, so HiCache is a no-op; it is a host tier, never device capacity. A teammate adds that running requests read their full context every step, so host KV cannot raise the running count (reasoning, second-hand) | code read (+ second-hand reasoning) | closed |
| `--enable-dsa-cache-layer-split` | rejected on decode workers | code read | closed |
| FP4 KV | DSA always builds the DSA KV pool; fp8_e4m3 is the floor | code read | closed |
| `--page-size` | 64 forced by the HIP DSA kernels | code read | closed |
| `--max-total-tokens` | can only cap, never raise | code read | closed |
| decode host receive / retraction backup | host-pool retraction backup excluded on HIP; `--disaggregation-decode-host-receive-threshold` needs dense MHA and a host-target backend (teammate reading of the flag help) | code read / second-hand | closed |
| CUDA-graph max bs | 64 -> 16 at 0.85: 2,226,368 both (twice); 0.96 + bs 16 = 0.96 alone | experiment | not a capacity lever (runtime headroom only) |
| MTP off | +7.3 % at 0.85 (2,389,504); +37.2 % with 0.97 (3,054,336, largest real-model point). Gain = 6.92 GB draft weights + draft graphs, not cell size (main cell stays 55,224 B) | experiment (capacity only) | neutral: loses speculative decoding, throughput trade not measured |
| DSA index-K elision | 57 of 78 indexer layers are `shared`; eliding their index-K makes the cell 55,224 -> 47,700 B (~+15.5 % decode total; seen in a non-PD offline run with exactly 47,700 B). On v0.5.19/v0.5.21 gated off in PD (`_should_elide_dsa_index_k` requires `disaggregation_mode == "null"`) and PD transfer matches buffer lists by length, so a decode-only patch would corrupt transfers. On the v0.5.22-based DCP overlay (sglang `93034eba91`) the gate only excludes NPU PD (its docstring: shared-topk layers get a 0-row index-K buffer, HiCache and PD skip those entries), and the 4+4 v0.5.22 stack logs a 47,700 B/token main cell | code read (two versions) + non-PD experiment + startup-log arithmetic | closed on v0.5.19/v0.5.21; apparently present after the v0.5.22 upgrade (source of the 4+4 build `8dee3f6bdb` not read; its gain was never measured as a single variable) |
| reserve knobs | `num_reserved_decode_tokens` 512 x ~61 active = ~31k tokens = 0.13 % of a 24.03 M pool (teammate); 512 x 12 = 6,144 = 0.28 % of a 2,226,688 pool (T2); clipping max-new-tokens estimate 4096 -> 2048 saves ~100 tokens/request (< 0.1 %). Dropping the reserve to 0 risks retraction | inference from measured counts | neutral (not worth cutting) |
| `--disaggregation-decode-extra-slots` default | 2 x per-worker running when per-worker <= 32, else 0 (`pd_disaggregation_hook.py:142`): pushing `--max-running-requests` past 128 at DP4 silently removes transfer-queue slot headroom | code read, untested | trap |
| ATOM decode memory recipe | mem util 0.94 + `--max-num-batched-tokens 2048` (charges K+1 tokens per sequence; capture sizes above mbt/(K+1) = 512 dropped) + `AITER_REUSE_IDENTICAL_COMM_GROUPS=1`: ~160K -> ~198.5K KV blocks (~12.7 M tokens over 4 DCP ranks), AgentX decode-prefix cliff ~C85 -> ~C100. Our SGLang DCP4: 8.87 M (0.85) / 9.46 M (0.88); SGLang 0.92 + empty_cache gave 22,540 vs 27,685 at 0.88 (single run, cause not measured) | second-hand: the ATOM numbers are as stated in the description of Infera PR #209 (ATOM recipe analysis), not re-measured here | info; not ported (whether SGLang has an equivalent of the shared comm groups was not checked) |
| non-expert layers FP8 (ATOM `ptpc_fp8`) | attention, dense MLP, gate, lm_head are BF16 in the checkpoint (~30 GB replicated per DPA rank); FP8 would cut ~15 GB reads/step (~-2 ms) and give ~+11 % KV on a 4-GPU decode | inference (teammate) | open, not adopted: precision change, benchmark-rule compliance unclear |

Lesson: before sweeping capacity knobs, code-read which are gated or no-ops in PD mode; model-specific KV-layout savings
need both legs to agree on buffer layout.

## Sources

- pack-up v0521-cap-c44c48 (2026-10-13): analysis/decode.kvcache.report §2.1 geometry, §2.2 round table, §3 key
  conclusions; research R3 verify note "Questions R3 did not answer" item 7.
- queue-semantics note on SGLang PD (2026-09-20 T2 sweep): §1-§6 (KV-holding set, transition gates, knobs, sizing
  arithmetic, frozen decode gauges).
- pack-up llrepro-pp4-dpa4 (2026-10-24): llr1 prefill/decode key lines.
- pack-up llrepro-kf-ar-topk (2026-10-24): README "Where the time goes at llr7", llr8 row.
- pack-up llrepro-atomdyn-tune (2026-10-25): analysis/llr7r REPORT §2.4; audit_ours_vs_llr7 §B1.
- pack-up llrepro-c104-conc (2026-10-27): README results (llr35/llr37/llr38/llr39).
- v0.5.21 capacity ledger X1 (2026-10-12).
- teammate notes: P8D8 C80/C112 tracing (2026-09-22) §3.2, §5.1, §6, §9; scheduling Q&A §6.3/§8.1; session-affinity
  follow-up capacity §2; 3P1D TP4/TP8 v0.5.21 result §4.5, §4.8, §6.5 and review §6 (2026-10-12..15); ATOM-vs-GB300
  analysis §7 (2026-10-21).
- ATOM-vs-SGLang analysis (2026-10-23): Infera PR #209 body (ATOM recipe analysis, second-hand), adversarial review.
- child handoff `decode-mem-fraction`.
