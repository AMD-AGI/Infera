# Model intake: characterize a new model before the first PD run

Load this before run 1 on a new model. Output = one **intake card** (a markdown file next to your run ledger) with
sections I1-I10 below filled in, each value with its source (file, log line, profile). Every later step of the
tuning flow (`handoff:tuning-flow`) reads from this card: decode/prefill KV capacity, the parallel shape, which kernels
to tune, and which levers in this skill even apply to the model.

Why it matters (GLM-5.2, `handoff:model-intake`): four facts written down only weeks into the campaign would each have
changed the plan on day one:
1. the "MXFP4" checkpoint quantizes **only the target routed experts**; draft experts, attention, indexer, router,
   dense MLP and embedding are bf16 (bf16 GEMM retune and draft FP8 later both entered the best stack);
2. the per-token KV cell is **55,224 B** main pool + **708 B** draft pool, which turns every pool size into
   "requests at ISL";
3. `config.json` had `index_share_for_mtp_iteration = true`, so an empty override `'{}'` meant ON while every earlier
   run had forced it OFF;
4. the NextN draft class silently lost shared-experts fusion (a gate returned a reason string, not an error).

Rule for the whole card: **prove every value from the running engine (both legs, target and draft), not from the
launcher or `config.json`.**

GLM-5.2 values below are examples (`[specific]`), not targets. Units: SGLang prints "GB" in several memory lines but
divides by 2^30 (GiB) (code read, prefill memory accounting atom); keep the unit you copied.

---

## I1. Architecture feature map

Fill one row per feature; the "gates" column says which tuning levers of this skill the feature unlocks or blocks
(details in I9).

| feature | what to record | GLM-5.2 example | source of truth |
|---|---|---|---|
| MoE | routed experts, top-k, shared experts (fused as an extra expert?), MoE layers vs dense layers, per-rank intermediate | 256 routed top-8 + 1 shared fused as expert 257 (top-k 9), layers 3-77 MoE, 0-2 dense; moe_intermediate 2048 (512/rank at MoE TP4) | `config.json` + one shape capture |
| MLA / latent KV | kv_lora_rank, rope dim, heads, q_lora, absorb matrices dtype | 64 heads, q_lora 2048, kv_lora 512, rope 64, v_head 256; absorb bmm fp8 | config + kernel shapes |
| Sparse attention (DSA indexer) | indexer heads x dim, top-k, which layers compute the selection vs reuse it, side cache per token | 32 x 128, top-k 2048; computed on 21 of 78 layers (0, 1, 2, 6, 10, ..., 74), other 57 reuse `prev_topk_indices`; index-K 132 B/token/layer | config + shape capture |
| MTP / NextN draft | number of draft layers, own lm-head / eh_proj, draft experts dtype, model class name | 1 NextN layer (layer 78), bf16 draft experts, class `GlmMoeDsaForCausalLMNextN` | config + startup log |
| Heads per GPU per candidate shape | heads / attn-TP for every shape you may run | TP1 prefill = 64 heads/GPU falls to an untuned sparse-MLA path; the tuned FP8 path handles 8 or 16 heads/GPU only (second-hand) | kernel dispatch code / log |
| Sliding-window / hybrid attention | window size, which layers are SWA vs full | none (no SWA) | `config.json` + startup log; gates decode radix (hybrid-SWA rejected, `handoff:context-resend-decode-radix`), HiCache E2 (non-SWA only, `handoff:hicache-evict-headroom`) and SWA-specific pool sizing |
| Context length default | `max_position_embeddings` / engine `context_len` | 1,048,576 (live server args); graph page tables are sized by it (I5) | `/get_server_info` |

Sources: `handoff:model-intake` (C1, C5), `handoff:decode-step-anatomy`, `handoff:sparse-mla-2gib`.

## I2. Per-rank weight inventory by dtype

Two passes: checkpoint headers (no GPU) and the running engine (what actually runs; packed / fused / repacked layouts
differ). Tool: `handoff:model-intake` `items/code/ckpt_inventory.py` (reads only safetensors JSON headers).

| weight group | checkpoint GiB (GLM-5.2) | runtime dtype [shape] per rank (decode TP4 / attn-DP4 / EP1) |
|---|---:|---|
| target routed experts (+ fused shared) | 358.59 | MXFP4 packed uint8 [257, 1024, 3072] (w13) + e8m0 scales |
| target shared experts | 1.40 | fused into the routed tensor as expert 257 |
| target attention (incl. indexer) | 24.34 | bf16 (fused_qkv_a [2624, 6144], q_b, o_proj, indexer wq_b/wk) |
| target dense MLP (layers 0-2) | 1.27 | bf16 |
| router gate + bias | 0.22 | bf16 + f32 |
| embedding / norm / head / other | 3.55 | bf16 |
| draft (MTP layer) | 18.54 | **bf16** experts [257, 1024, 6144], run by a bf16 MoE kernel |

Engine-measured per-rank weights (`Load weight end` lines): decode target 119.24 GB + NextN draft 6.92 GB; prefill
119.84 GiB (TP4/DP4). Per MoE layer per GPU (TP4, 257 experts incl. fused shared): 1,212,678,144 B (1.129 GiB, header
arithmetic); all 75 MoE layers 84.7 GiB/GPU — this is the number that sizes host weight offload
(`handoff:offloaderv2`).

Checklist:
- [ ] Every weight group has a dtype from the **engine**, not from the checkpoint name ("FP4 checkpoint" != FP4 model).
- [ ] Target and draft listed separately (the draft is a separate model class).
- [ ] Per-rank bytes for every candidate TP/EP split (header bytes / split, then confirm with `Load weight end`).
- [ ] Header bytes are not VRAM: no padding, repacking, workspaces, graphs or KV.

Sources: `handoff:model-intake` (C2, C3); prefill memory accounting and OffloaderV2 header accounting (research atoms,
see `handoff:offloaderv2`).

## I3. Per-token KV cell for every pool

Formula per layer: latent KV bytes `(kv_lora_rank + rope_dim) x dtype` (or `2 x kv_heads x head_dim x dtype` for GQA)
+ every per-token side cache (sparse-attention index-K **including its scale**) ; x layers; plus the draft model's own
pool. Then check against `pool_bytes / max_total_num_tokens` of the `KV Cache is allocated` line **per attention-DP
rank** on each leg; accept within ~1 %.

Per-rank cell for GQA (not exercised on GLM-5.2, which is MLA): `2 x max(1, kv_heads // kv_TP) x head_dim x dtype x
layers`, with kv_TP = attn_TP / dcp and attn_TP = TP / DP under DP attention; when kv_heads < kv_TP each rank keeps one
replicated head (code read, SGLang `ModelConfig.get_num_kv_heads`, called with `attn_tp_size`). Compute it for every
candidate decode layout and confirm with `pool_bytes / max_total_num_tokens` on the KV log line of each leg.

| pool (GLM-5.2, fp8_e4m3 KV, page 64) | B/token/layer | layers | B/token | log check |
|---|---:|---:|---:|---|
| MLA latent (512 + 64) | 576 | 78 | 44,928 | |
| DSA index-K (128 fp8 + per-128 scale) | 132 | 78 | 10,296 | |
| **main pool** | 708 | 78 | **55,224** | decode 114.51 GB / 2,226,368 = 55,228; prefill 125.14 GiB / 2,433,088 = 55,226 |
| MTP draft pool (decode only) | | | **708** | 1.47 GB / 2,226,368 |
| decode total | | | 55,932 | |

Cell-changing switches to write on the card even if unused:

| switch | effect on the cell | status on GLM-5.2 | evidence |
|---|---|---|---|
| DSA index-K elision for "shared" indexer layers (57 of 78) | 55,224 -> 47,700 B (+15.8 % tokens) | blocked under PD on v0.5.19/v0.5.21: engine elides only when `disaggregation_mode == "null"` and PD transfer matches buffer lists by length -> needed a symmetric prefill + decode change (not done). The v0.5.22-based stack logs the elided cell under PD: the 4+4 decode startup line gives 133.36 GiB / 3,001,920 tokens = 47,700 B/token (llr1, `handoff:decode-kv-capacity`), and the DCP overlay's pool account is 47,700 B/row for a DPA decode (78 x 576 + 21 x 132, code read, logs within 5 B/row, `handoff:decode-dpa-vs-dcp`). The I4 slope (~61,600 tokens per 0.01) and the ~48.4 KB DPA wire figure in `handoff:dcp-on-pd-enablement` (47,700 + 708) agree; the gain was never isolated as one variable. **Re-derive the cell per engine version from the log** | code read; 47,700 B seen in a non-PD offline run, in the v0.5.22 4+4 startup line and in the v0.5.22 DCP-overlay account |
| KV dtype (bf16 -> fp8) | halves the latent/KV bytes of the cell | not a lever on GLM-5.2 (KV already fp8_e4m3) | config; for a bf16-KV model measure capacity and correctness |
| FP4 KV | — | unreachable for DSA (fp8 floor) | code read |
| page size | — | 64 forced by the HIP DSA kernels | code read |
| MTP off | frees the 708 B draft pool + 6.92 GB draft weights/rank: +7.3 % tokens at mem 0.85 (2,389,504 tokens; +163,136 computed vs 2,226,368) | loses speculation; throughput trade not measured | experiment (capacity only) |
| DCP-W decode | latent KV striped over W ranks by slot, index-K **replicated x W**, page 64 -> 64 x W | DCP4: 56,016 B per row per rank = 78 x 576 + 4 x 21 x 132 (vs 47,700 DPA on the same overlay); index-K replication 11,088 B/row = 19.8 % of the pool (~17.2 GiB/GPU replicated part) | code read + startup logs (< 5 B/row), `handoff:decode-dpa-vs-dcp` |

Pitfalls: an earlier sizing note used 128 B for index-K (no scale) and was 0.57 % low; one pack-up called the KV log
line "across the 4 DP ranks" — it is per attention-DP rank (one GPU).

Sources: `handoff:model-intake` (C4), `handoff:decode-mem-fraction`, tree node `decode-capacity-closed-doors`,
`handoff:dcp-on-pd-enablement`, `handoff:decode-dpa-vs-dcp`.

## I4. Capacity math (decode and prefill)

**Capacity line.** The pool is sized after weights load: `pool = avail_before_weights x frac - weights - non-pool
reserve`, and post-pool free = `avail_before_weights x (1 - frac)` (prefill DP0: 278.42 GiB x (1 - frac) matched the
`Memory pool end` free 33.18 / 27.70 / 22.21 GiB at 0.88 / 0.90 / 0.92 within 0.25 GiB). Tokens per 0.01 =
`avail_before_weights x 0.01 / cell`. One startup log gives the slope (GLM-5.2 matched within 0.25 GiB); a second
fraction is worth a cold launch only when you are about to tune mem-fraction (decode-solo capacity equals 1P1D
capacity: verified twice).

| leg / stack (GLM-5.2) | tokens per rank per 0.01 | GB per 0.01 | evidence |
|---|---:|---:|---|
| decode, v0.5.19-based, K5, decode-solo 0.85 -> 0.97 | ~54,700 | ~2.86 | experiment (8-point line, computed slope) |
| decode, v0.5.22-based 4+4 stack (K5 and K3) | ~61,600 (+61,632 per step) | free-after-capture -2.64 .. -2.80 per step | experiment (computed from startup lines); the higher slope is consistent with a smaller cell (I3, inference) |
| prefill, v0.5.21, TP4/DP4, 0.88 -> 0.92 | ~54,100 (2,433,088 -> 2,649,600 over 0.04) | ~2.78 GiB (278.42 x 0.01) | experiment (computed) |

The slope differs between images/stacks: re-measure, do not reuse.

**Requests that fit.** `requests/rank ~= pool_tokens / (KV held per running request)`. Use the **step-weighted** KV per
running request = `sum(#token) / sum(#running-req)` over decode log lines, not the mean ISL: long inputs also produce
long outputs and stay longer. A teammate measured ~207k tokens per running request at C176 with mean input ~125k
(second-hand, 3P1D TP8 decode, different stack); the recomputed ~11 requests/rank (~90 total) matched the measured ~88.
First-pass alternative from the intake (GLM-5.2, 09 workload): ISL p50 ~109k -> ~6 GB/request; a 114.5 GiB pool held
~20 p50-sized requests/rank, ~13 at the length-biased mix -> ~52 concurrent over 4 ranks, consistent with the first
`#prealloc-req > 0` at C56.

What the pool must also hold (PD decode, SGLang):
- Under the default "early" allocation the decode allocates the **full input KV at prealloc** and holds it through
  prefill queue + compute + transfer (requests in transfer held 7-12 % of KV in the teammate's measurement,
  second-hand). Prefill prefix hits do not shrink it; decode radix / decode HiCache are rejected with EAGLE on
  v0.5.19/v0.5.21; decode radix with EAGLE is accepted on v0.5.22-based images and after sglang #40857
  (`handoff:context-resend-decode-radix`).
- Example of the holding set dominating (older 1P1D P4D4 sweep, older image/config, experiment): running share of KV-holding requests
  fell 69 % (C40) -> 14 % (C96); prealloc queue 0 -> 14.58/rank (`handoff:decode-kv-capacity`).

Count caps that are slots, not bytes (code read, SGLang v0.5.21):
- `--max-running-requests` is global and divided by attention-DP size; it sizes `ReqToTokenPool` (slots) and clamps
  the per-rank graph capture. Unset, SGLang auto-sets 48 -> 6 slots per rank at DP8 and `alloc_req_slots` fails with
  a misleading "lower mem-fraction" message.
- `disaggregation_decode_extra_slots` defaults to 2 x per-worker running when that is <= 32, else **0**.
- `--max-total-tokens` can only cap the pool; it never adds tokens.
- Weight savings are invisible in total VRAM: the pool absorbs them. Read the weight/KV split in the startup log.

Card rows to fill: tokens/rank at your fraction; tokens per 0.01; free after graph capture
(`available_gpu_mem` on the `max_total_num_tokens` line); requests/rank at your ISL p50 and at the step-weighted
estimate; planned concurrency / decode DP ranks.

Sources: `handoff:decode-mem-fraction` (tables A, B), tree nodes `decode-kv-capacity`, `memory-accounting`,
`handoff:decode-max-running-graph-bs`, `handoff:prefill-complete-policy`, `handoff:capacity-probe-truncation`.

## I5. Memory outside the KV pool (runtime headroom)

Raising mem fraction moves memory from runtime headroom to KV one-for-one. Write down, decode-solo:

| item | GLM-5.2 measurement | evidence |
|---|---|---|
| graph page tables: `[max_num_tokens, context_len + 10]` int32 per graph runner, sized by the **largest captured bs** and `context_len` | DCP4 decode at 0.92: verify 5.75, draft decode 1.92, draft extend 3.40 GiB; `--context-length 262144` raised free-after-capture 8.93 -> 15.06 GiB but would reject 11.7 % of AgentX inputs — size the cap from the workload's max ISL | experiment (decode-only startup probes), `handoff:decode-dpa-vs-dcp` |
| MTP depth (verify graph) | K5 -> K3: verify graph ~10.5 -> ~7.5 GB; free after capture 7.66 -> 11.74 GB at 0.93 | experiment, `handoff:mtp-depth` |
| decode custom all-reduce | at 0.95, K3: off frees +148,096 KV tokens/rank (llr44 -> llr45, experiment); ~14 GiB/GPU on a DCP decode (teammate, second-hand) | experiment / second-hand |
| replicated state under DCP | index-K x W (~17.2 GiB/GPU at DCP4) | experiment |
| PD pack buffers (DCP prefill side) | allocated **after** KV sizing: 4 x 351.0 MB per DP rank at chunk 8192 (log line); ~6 GB/GPU at chunk 32768 (scaled, not logged) | experiment (log line) + arithmetic |
| prefill MTP layer (needed under PD, I8) | one extra draft layer on the prefill: ~4.6 GB/GPU, 6.6 % fewer prefill KV tokens | second-hand (teammate), `handoff:prefill-mtp-seed` |
| caching-allocator reserve growth | DCP decode: reserved +15.7 GiB vs allocated +0.8 GiB | experiment, `handoff:allocator-empty-cache` |
| prefill runtime above the pool | ~20.2-22.6 GiB over the pool at 0.88 (rocm-smi sampler) | experiment |

Guard metric: free after graph capture is **necessary, not sufficient** — runs survived at 2.65 and 3.16 GB and
aborted (`HSA_STATUS_ERROR_OUT_OF_RESOURCES`) at 2.22, 5.85 and 7.66 GB depending on the rest of the stack
(mechanism not established; tree node `hsa-oor-headroom`). Arm a log watcher on every run.

## I6. Per-layer compute budget

Write T and G for the decode shape, then one profiled steady-state step per leg (graph ON on decode; check the graph
really replays). Under DP attention every decode GEMM / MoE shape depends only on T and G; only the sparse-attention
indexer logits and its block table scale with context — so GEMM/MoE tuning tables can be generated before any e2e run.
This holds for DSA / top-k sparse attention only [arch:DSA], where attention reads a fixed 2048 selected tokens. With
full attention (MHA/GQA/dense MLA) decode attention reads every resident KV token of every request each step, so its
share grows with context: profile the decode step at the workload ISL (see I4: ISL p50 ~109k on our mix), not with short prompts,
and rank attention kernels / attention backend / KV dtype (bytes read per step) next to GEMMs. Untested in this KB.

- T = requests per attention-DP rank x tokens per request in verify (EAGLE 5/1/6: T = 6B); G = T x attention-DP size
  at the MoE (G = 4T at DP4). GLM-5.2 B=4: T=24, G=96.

Decode TARGET_VERIFY, GLM-5.2, B=4, ISL 110k, graph ON, 33.1 ms/iter, rank 0 (experiment, synthetic KV, simulated
acceptance: use for "which ops matter", not latency):

| op | per-rank shape | share |
|---|---|---:|
| MoE gemm1 (MXFP4 a4w4) | x bf16[96, 6144], w13 [257, 1024, 3072] | 20.6 % |
| all-gather / reduce-scatter (DP attention) | [24, 6144] <-> [96, 6144] | 13.4 % |
| sparse MLA (triton) | q fp8[24, 64, 576], top-k [24, 2048] | 12.4 % |
| MoE gemm2 | [96 x 9, 512] x w2 | 10.0 % |
| o_proj (bf16) | [24, 16384] x [16384 -> 6144] | 8.4 % |
| q_b_proj (bf16) | [24, 2048] -> 16384 | 4.1 % |
| indexer logits (21 layers) | -> f32[24, 110080] (scales with context) | 3.3 % |

Whole decode step (`handoff:decode-step-anatomy`): verify <= 42.3 of a 50.9 ms step; at B=4/rank, ISL 110k: routed
MoE 35.5 %, sparse MLA 18.4 %, RCCL 13.4 %, o_proj 10 %, DSA indexer ~9.8 %. Draft-extend: the bf16 draft MoE is
37.2 % of its 1.52 ms.

Prefill (two traces, different stacks — record your own): PP4 x TP1, chunk 8192, ~237 ms steady step: sparse MLA ~44 %,
MoE 17 %, bf16 GEMM 15 %, indexer logits 7 % (second-hand, older stack, `handoff:model-intake` C7); a later trace of the
best stack: MoE 23 %, indexer 22 %, sparse MLA 19 %, scheduler IO 17 %, GPU busy only ~54 % (tree node
`prefill-step-anatomy`). Kernel shares apply only to the GPU-busy part: report GPU-busy % too.

Rank tuning candidates by share x headroom (e.g. MXFP4 MoE was bytes-bound at ~6.7 TB/s with <= 1.10x left, tree node
`moe-kernel-roofline`).

## I7. Model and engine defaults that silently enable or disable features

For each: checkpoint/engine default, value your launcher passes (both legs), live value. Resolve empty overrides to the
default. `AutoConfig.from_pretrained` ignores `--json-model-override-args`; read the live server args.

| default | GLM-5.2 fact | consequence | handoff |
|---|---|---|---|
| `index_share_for_mtp_iteration` in `config.json` | **true**; `'{}'` = ON; forced false for weeks as a workaround | +0.9 % score, TPOT -3.4 % (single run) once a MAF was fixed; changes the PD metadata wire schema -> must match on both legs; resolved value not visible in `/get_server_info` | `handoff:index-share-for-mtp`, `handoff:index-share-maf` |
| `SGLANG_DSA_FUSE_TOPK` (default true) | off costs ~2.92x decode TPOT (PR #36714 table, official source) | never turn off as a workaround | tree node `fused-indexer` |
| engine `context_len` from the model (1,048,576) | sizes every graph page table | `--context-length` matching the workload frees GiB | I5 |
| DSA backends unset | defaulted to `trtllm` on every platform -> ROCm DCP decode crashed in graph capture | set backends explicitly per leg | `handoff:dcp-on-pd-enablement` |
| `--max-running-requests` unset | auto 48, divided by attention-DP | slot failure at DP8 | I4 |
| `disaggregation_decode_extra_slots` | 2 x per-worker running if <= 32, else 0 | transfer-queue headroom vanishes above 128 at DP4 | I4 |
| decode radix / decode HiCache with EAGLE | rejected on v0.5.19/v0.5.21 (decode radix with EAGLE/EAGLE3 accepted on v0.5.22-based images and after sglang #40857) | prefill hits do not shrink decode KV or transfer bytes | `handoff:context-resend-decode-radix` |
| optimization gates that return a reason string | log one line and continue | grep "not support" / "enabled" on both legs, target vs draft | `handoff:model-intake` C8 |

## I8. Draft-head (MTP / NextN) overrides

| check | GLM-5.2 fact | handoff |
|---|---|---|
| draft class inherits the target's fusion overrides? | NO: NextN class inherited `fused_shared_experts_architecture` from the DeepSeek NextN class; the loader renames the arch, the string compare never matched; draft logged `Config does not support fused shared expert(s)`. 1-line fix: draft weights 6.90 -> 6.92 GB, acceptance effect not separable from noise (n = 1) | `handoff:model-intake` |
| draft precision | bf16 draft MoE; online FP8 (`SGLANG_GLM_NEXTN_MOE_PTPC=1`) +1.4 % K5 / +1.0 % K3 but disables draft shared-expert fusion; MXFP4 draft neutral with lower acceptance; re-collect untuned GEMM shapes after changing it | tree node `draft-quantization` |
| prefill carries the decode's EAGLE flags | required under PD: without it the decode draft reads stale prompt KV and one seedless request sends the batch's draft to eager | `handoff:prefill-mtp-seed` |
| top-k / depth constraints | index_share gated on `--speculative-eagle-topk 1`; DSA DCP enforces topk 1; K3 vs K5 chosen per concurrency | `handoff:index-share-for-mtp`, `handoff:mtp-depth` |
| acceptance | simulated acceptance (`SGLANG_SIMULATE_ACC_LEN`) is timing-only and never correctness; real AgentX-like: K5 2.67-2.81, K3 2.32-2.61 vs simulated 3.61 / 2.99 | `handoff:acceptance-measurement`, `handoff:sim-acceptance-waiver` |
| draft-only kernel paths | decode custom all-reduce garbled the MTP path on v0.5.19 (accept 1.25); gain on PD decode only +0.2-0.4 % | `handoff:custom-ar-garble` |

## I9. Which levers are architecture-gated

Use the transferability tags of the knowledge tree. `[agnostic]` levers (concurrency, shape/placement, HiCache,
mem fraction, measurement) apply to any model; conditional ones: PP prefill (measured only against an imbalanced
DP-attention prefill), router R2 (needs > 1 decode DP rank or decode instance), sender-queue shard (constant shard
key). The rows below apply only if I1 shows the feature.
GLM-5.2 results are single-stack numbers, simulated acceptance.

| lever / node | tag | applies when the new model has | GLM-5.2 result |
|---|---|---|---|
| `handoff:offloaderv2` (host-streamed expert weights -> prefill KV) | [arch:MoE] | large routed-expert bytes, prefill KV-bound, H2D bandwidth to hide the copy | ~1.0-1.15 GB/layer/rank freed, all to KV; G3 cross-node 25,524; gain vs no-offload never isolated |
| tree node `offload-is-shuffled` (child of `offloaderv2`) | [arch:MoE, aiter specific] | preshuffled-weight MoE kernels chosen via a Python attribute | re-materialized weights drop the attribute; check kernel dispatch after any weight re-load path |
| `handoff:capacity-probe-truncation` (synthetic expert truncation on one leg) | [arch:MoE probe] | MoE; to find which leg's KV binds | prefill-only expert8 +16 %, capped control = baseline -> prefill KV, not MoE compute |
| tree node `moe-kernel-roofline` | [arch:MoE] | MoE | routed MoE ~35 % of verify; bytes-bound |
| `handoff:mtp-depth` | [arch:MTP] | MTP/EAGLE | K3 +4.8 %, freed ~4 GB after capture |
| tree node `draft-quantization` | [arch:MTP+MoE] | MoE draft head | FP8 draft +1.0-1.4 % |
| `handoff:prefill-mtp-seed` | [arch:MTP under PD] | MTP served PD | teammate low-C +14 % (C32) / +17 % (C64), interactivity p90 +46 % / +28 % (second-hand, confounded); fresh stack ~ warmed (-0.8 %, n = 1); our DCP4 round -6.1 % (single, bundled); kept for draft-input correctness |
| `handoff:index-share-for-mtp`, `handoff:index-share-maf` | [arch:DSA+MTP] | sparse selector + multi-step draft | +0.9 % (single run, inside noise), TPOT -3.4 % after the idle-batch MAF fix (ours sglang #45483, closed as duplicate of upstream #45156) |
| `handoff:acceptance-measurement`, `handoff:sim-acceptance-waiver` | [arch:MTP] | any speculative decoding | simulated acceptance is timing-only; measure real acceptance on the workload |
| tree node `prefill-step-anatomy` | [arch:DSA+MoE] | — (prefill cost model) | PP0 step MoE 23 %, indexer 22 %, sparse MLA 19 %, scheduler IO 17 % |
| tree nodes `fused-indexer`, `dsa-backend-choice` | [arch:DSA] | sparse-attention indexer | fused indexer +0.9 % (built-in) / -1.5 % (overlay); triton backend +5.94 % (teammate P8D8, second-hand) |
| `handoff:sparse-mla-2gib` | [arch:DSA, Triton/ROCm] | per-layer KV pool tensor > 2 GiB | ~38 % slower sparse MLA; fix not implemented |
| `handoff:decode-step-anatomy` | [arch:MTP+MoE+DSA] | — (cost model) | only the indexer scales with context |
| tree node `decode-dpa-vs-dcp` and children (`handoff:dcp-pack-fix`, `handoff:dcp-step-levers`, `handoff:dcp-on-pd-enablement`, tree nodes `dcp-memory-overheads`, `dp2-dcp2-hybrid`) | [layout: DCP; MLA, or GQA with kv_heads < attn_TP; engine support required] | KV replicated across attention-TP ranks (MLA latent, or GQA with kv_heads < attn_TP); DCP stripes it | DPA4 beat DCP4: 26,321 vs 25,197 at C56; 34,288 vs 31,076 at C80 with PP4 prefill (one run each; DCP mem 0.88 vs DPA 0.95 also differ) |
| tree node `decode-capacity-closed-doors` | [arch:MLA/DSA/MTP] | DSA/MTP under PD | HiCache, FP4 KV, page size closed on decode; index-K elision version-dependent (off under PD on v0.5.19/v0.5.21, elided on the v0.5.22-based stack, +15.8 % tokens, see I3) |

For plain GQA with kv_heads >= attn_TP, skip the DCP subtree (no replicated KV to stripe). With kv_heads < attn_TP the
KV is replicated per rank as with MLA (I3): DCP may apply if your engine's DCP path supports your attention backend
(not checked in this KB); the pack-fix mechanism (transfer kernels must not wait on the compute stream) is agnostic. For a model without MTP, skip spec-decoding levers and the
draft pool (I3); for a dense model, skip the MoE rows and use the dense GEMM budget (I6).

Dense model, "which leg's KV binds": there is no removable weight component, so probe downward. Cap one leg's KV with
`--max-total-tokens` (or a lower mem fraction) by X % and check whether the score falls; repeat on the other leg. Same
one-leg-at-a-time + control logic as `handoff:capacity-probe-truncation` (whose x8pc capped control fell back to
baseline); this downward variant was not run on GLM-5.2.

## I10. DCP (decode context parallel) porting pointer

If the new model has MLA-style latent KV and you consider a DCP decode, run `handoff:dcp-on-pd-enablement` **after**
this card. It needs from I3: the list of every per-token state (latent KV, index-K, draft KV, seeds, hidden states)
marked sharded or replicated **per leg**. Key items from that checklist:

- DCP saves work only in decode (latent KV memory / W and sparse KV reads); keep the prefill at DCP1.
- The sparse/MLA decode kernel must return the LSE; the latent-KV write must be DCP-sharded (missing either = fluent
  garble, second-hand reports on sglang PR #44322).
- `attn_tp % dcp == 0` is documented but not enforced (DP4 x DCP4 is invalid; no guard rejects it).
- Replicated state costs x W in memory and on the wire (~57 KB/token to a DCP4 decode vs ~48.4 KB DPA -> DPA,
  arithmetic, not measured).
- Gate with sim-off math + passkey 8K/34K/96K, eager -> graph -> 40-concurrent before any perf number.
- Under DCP the MTP seed is not remapped to local slots (code read; correctness under DCP not verified).
- Expect most of the work after enablement: on GLM-5.2 the transfer fan-out needed `handoff:dcp-pack-fix` (+23.8 %, one
  run each, measured on a historical no-wait variant that does not carry over to the PR form) and DCP4 still lost to
  DPA4 (`handoff:decode-dpa-vs-dcp`).

---

## Card completeness reminder (not a gate)

Rows that need a running engine (live values, the I3 log match, I5, I6, I7/I8 startup-log diffs) are filled after the
first bring-up; fill what drives shape, capacity and lever choice, and say n/a with a reason where a row does not apply.

- [ ] I1 every feature row filled; heads per GPU for each candidate shape.
- [ ] I2 dtype per weight group from the engine, target and draft; per-rank bytes per candidate split.
- [ ] I3 cell for every pool matches the log within ~1 %; cell-changing switches checked **in PD mode, both legs**.
- [ ] I4 capacity slope (from one startup log; a second fraction only before tuning mem-fraction) and requests/rank at
      ISL p50 and step-weighted.
- [ ] I5 free after capture recorded; graph page-table size vs `context_len`.
- [ ] I6 T, G and one profiled step per leg with GPU-busy %.
- [ ] I7/I8 every flag: checkpoint default / launcher value / live value, both legs; target-vs-draft startup-log diff.
- [ ] I9 list of levers that apply / do not apply.
- [ ] Simulated-acceptance runs are labelled; a real-acceptance correctness gate exists before perf work
      (`handoff:correctness-gates`).

## Watch out

- Shape captures used synthetic KV and simulated acceptance: shapes are exact, routing balance and timings are not; a
  "graph ON" capture can silently run eager — check replay counters.
- A KV-saving feature that works offline may be disabled under PD; check on both legs.
- "Comes up at fraction f" says nothing about runtime safety (I5).
- Prefill compute shares above are second-hand / older stacks; re-measure for your model.
- Open on GLM-5.2: whether the NextN fusion fix changes acceptance or throughput (n = 1 per arm); whether the
  index_share override mechanism resolves as intended was never proven by a discriminating test.
