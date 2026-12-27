# Model intake: characterize a new model before tuning (dtype inventory, KV cell, compute budget, feature switches, silent defaults)

Completed diagnostic/reproduction procedure and selected observed outputs.

What this is: a **method / checklist** to run once, before the first PD benchmark of a new model. It produces a one-page "intake card" for the model: what precision every weight group really has, how many bytes one token of context costs in every KV pool, where the per-layer compute goes and with which tensor shapes, which architecture features (sparse-attention indexer, MLA, MTP/NextN draft, MoE with fused shared expert) run on which layers, and which model or server defaults silently switch features on or off. Every later step of the tuning flow reads from this card: decode KV capacity (requests that fit at the workload's ISL), memory accounting before choosing a parallel shape, the prefill and decode step anatomy (which kernels to tune), and the list of quantization / fusion candidates.

Transferability: **[agnostic]** as a checklist (every item applies to any model served PD-disaggregated); the example values are **[specific]** to GLM-5.2-MXFP4 (78 layers, MLA latent KV, DSA sparse-attention indexer, 1 NextN MTP layer, 256-expert MoE + 1 shared expert), and the DSA/MTP-specific items are **[arch:DSA]**, **[arch:MLA]**, **[arch:MTP]**, **[arch:MoE]**.

Takeaway for a new model: on GLM-5.2 four facts that were only written down weeks into the campaign would each have changed the plan on day one: (1) the checkpoint advertised as MXFP4 quantizes **only the target routed experts**; the draft (MTP) experts, all attention linears, the indexer, the router, the dense MLP and the embedding are bf16, and the bf16 GEMMs and the bf16 draft MoE later became tuning targets; (2) the per-token KV cell is **55,224 B** in the main pool (MLA 576 B + sparse-attention index-K 132 B, x 78 layers) plus a separate **708 B** draft pool on decode, which turns every pool size into "requests at ISL"; (3) the model's `config.json` had `index_share_for_mtp_iteration = true`, so an empty override `'{}'` meant ON while every earlier run had forced it OFF; (4) the NextN draft class silently lost shared-experts fusion (a class attribute was inherited, the gate returned a reason string, not an error). Do the intake first, write the card, and prove every switch from the **running engine**, not from the launcher.

## Source and conditions

Original recorded handoff: `model-intake`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| KV cell computed vs log (decode) | 55,228 B/token | 55,224 B/token arithmetic |
| header-only checkpoint accounting (282 shards) | routed experts 358.5938 GiB; attention 24.3421; draft 18.5388; shared 1.4008; dense 1.2656; embed/norm/head 3.5467; router 0.2198 |  |

## Procedure

`items/command` holds the commands for every step; `items/code/ckpt_inventory.py` is the header-only checkpoint
inventory tool. Collect the results in one intake card (a markdown file next to your run ledger) before run 1. The
table is guidance: fill the rows that matter for your next decision first; a row you cannot fill yet is an open item,
not a blocker.

| step | what to write down | how (source of truth) | GLM-5.2 value (see Result) |
|---|---|---|---|
| C1 | model config: layers, hidden, heads, latent/rope dims, experts / top-k / shared, MTP layers, sparse-attention params, every boolean feature flag | `config.json` (all keys, not only the ones you know) | 78 layers + 1 MTP, hidden 6144, 256 routed top-8 + 1 shared |
| C2 | per-weight-group dtype inventory, target vs draft | safetensors headers (dtype + shape, no tensor load) and the engine's own parameter dump on one rank | only target routed experts MXFP4; rest bf16; MLA absorb fp8 |
| C3 | checkpoint bytes per category, and per rank for each candidate EP/TP | header byte accounting (`ckpt_inventory.py`) | routed experts 358.59 GiB of the target |
| C4 | per-token KV cell for every pool (main, sparse index-K, draft) | arithmetic from C1 x KV dtype, then confirm with the `KV Cache is allocated` log line (pool bytes / tokens) | 55,224 B main + 708 B draft |
| C5 | which features run on which layers (dense vs MoE layers, indexer layers, MTP layer) | config + one shape capture | indexer on 21 of 78 layers |
| C6 | decode module shapes per rank: T and G | T = requests per attention-DP rank x tokens per request in verify; G = T x attention-DP size at the MoE | B=4: T=24, G=96 |
| C7 | per-layer compute budget, prefill and decode | one profiled step per leg, kernel table with shapes and achieved PFLOPS / TB/s | sparse MLA ~44 % of prefill step |
| C8 | silent defaults and silently disabled optimizations | startup-log greps on BOTH legs (target and draft), and the live server args (`/get_server_info`) | NextN lost shared-expert fusion; index_share ON by default |

Procedure (suggested order; steps 0-3 and 6 need no GPU, 4-5 cost GPU time):

0. **Cheap analysis first.** Before any profiled or shape-capture run (C6/C7), read the code paths and logs listed
   under "Open directions" (config rewrite of the draft class, fusion gates, KV-pool construction, the PD transfer's
   buffer-list matching) and the startup logs you already have. Spend GPU time on C6/C7 only for the questions that
   reading cannot answer (achieved kernel times, GPU-busy %, which kernel variant a shape selects).
1. **C1 config dump.** Print every key of `config.json`. Mark each boolean / enum that changes the forward path
   (GLM-5.2 examples: `index_share_for_mtp_iteration`, the indexer layer list, the number of MTP layers). For each one,
   write the checkpoint default AND the value your launcher passes (`--json-model-override-args`, later flag wins).
2. **C2/C3 header inventory.** Run `ckpt_inventory.py` on `${MODEL_DIR}` with category regexes for your model
   (routed experts, shared experts, router, attention, dense MLP, embedding/head, draft layers = layer index >=
   `num_hidden_layers`). It reads only the JSON headers (no GPU). Then confirm on the running engine: per-rank weight
   bytes from the `Load weight end` lines (target and draft separately) and, if possible, a parameter dump of one rank
   (module pattern -> dtype[shape]). The header gives the checkpoint; the engine dump gives what runs (packed / fused /
   repacked layouts differ: GLM-5.2's MXFP4 experts appear as uint8 with e8m0 scales, 257 experts after fusing the
   shared expert).
3. **C4 KV cell.** Per token: for each layer, latent KV bytes (`kv_lora_rank + qk_rope_head_dim` at the KV dtype; or
   2 x heads_kv x head_dim for plain GQA) plus any per-token side cache (sparse-attention index-K incl. its scale) plus
   the draft model's own pool. Multiply by layers. Check against `pool_bytes / max_total_num_tokens` from the
   `KV Cache is allocated` line of every leg. Then express capacity as requests: `pool_bytes / (cell x ISL_p50)` per
   rank, x decode DP ranks, and compare with your planned concurrency (see `decode-kv-capacity`).
4. **C5/C6 decode shapes.** Write down T and G for the decode shape you will run (under DP attention every GEMM / MoE
   shape on decode is a function of T and G; only the sparse-attention indexer logits and its block table scale with
   context). That holds for DSA / top-k sparse attention only [arch:DSA] (attention reads a fixed 2048 selected
   tokens); with full attention (MHA / GQA / dense MLA) decode attention reads every resident KV token each step and
   its share grows with context, so profile the decode step at the workload ISL and rank attention kernels / backend /
   KV dtype next to GEMMs (untested in this KB). If you can, capture one decode iteration with a module-shape recorder (an offline decode bench with the
   deployment's flags and synthetic KV) at the median running batch per rank and the request-median ISL, plus one
   variant at a longer ISL and one at the p90 batch.
5. **C7 compute budget.** One profiled steady-state step per leg (graph ON for decode; check the graph really replays).
   Build a per-layer op table: op, shape, kernel name, median time, share, achieved PFLOPS or TB/s. Rank tuning
   candidates by share x headroom. Kernel shares only apply to the GPU-busy part of a step: report GPU-busy % too.
6. **C8 silent switches.** Grep both legs' startup logs for every fusion / optimization "enabled" and "not support"
   line and compare target vs draft (the draft is a separate model class and may not inherit the target's overrides).
   Dump the live server args from each running leg and diff them against your intended config, resolving empty
   overrides to the model default.
7. **DCP or other context-parallel decode:** after this checklist, run the `dcp-on-pd-enablement` porting checklist
   (it needs C4's list of per-token states, each marked sharded or replicated per leg).

Decision rule: this is a method, not a lever: the output is the card. A useful card gives each filled row its source
(file, log line or profile), gives the forward-path feature flags "checkpoint default / launcher value / live value",
and has a KV cell that matches the log within ~1 % (this last one is a correctness check on your capacity numbers).
These are a minimum bar; polishing trivia (formatting, rows irrelevant to your model) is a waste of budget.

## Applicability

Worked through on GLM-5.2-MXFP4 (78 decoder layers plus one NextN MTP layer, MLA with a DSA sparse-attention indexer, 256 routed experts plus one shared expert, hidden 6144; 282 safetensors shards) served by SGLang on 8 x MI355X nodes. The NextN-fusion and index_share findings and the module-shape capture used SGLang v0.5.19-based images (shape capture: offline decode bench, TP4 / attention-DP4 / EP1, EAGLE 5/1/6, fp8_e4m3 KV page 64, triton DSA backends, synthetic KV, simulated acceptance 3.61); the KV cell was confirmed from v0.5.19 and v0.5.21 log lines, and the prefill compute budget is a second-hand v0.5.22-based PP4 x TP1 trace. The checklist applies to any model served PD-disaggregated; the values and the DSA, MLA, MTP and MoE items are specific to this architecture and these engine versions.

## Watch out

1. An FP4 checkpoint is not an FP4 model: in GLM-5.2-MXFP4 only the target routed experts are MXFP4, while the draft (MTP) experts, attention linears, indexer, router, dense MLP and embedding are bf16 (MLA absorb fp8). Inventory every weight group, target and draft separately.
2. The MTP/NextN draft is its own model class with a rewritten architecture name and does not inherit the target's overrides: it lost shared-experts fusion with one log line (Config does not support fused shared expert(s)) and no error. Diff the target and draft startup lines on every new image.
3. An empty override '{}' means the checkpoint default: GLM-5.2's config.json sets index_share_for_mtp_iteration to true while earlier runs had forced it false. Set forward-path flags explicitly on both legs and confirm them in each leg's /get_server_info args, which showed the override string but not the resolved index_share value.
4. Count every per-token pool: GLM-5.2's KV cell is MLA 576 B plus index-K 132 B (with its scale, not 128 B) per layer, plus a separate 708 B/token draft pool on decode. The KV Cache is allocated log line is per attention-DP rank (one GPU), not per instance.
5. A KV-saving feature that works offline can be gated off under PD depending on the engine version: DSA index-K elision required non-disaggregated mode on v0.5.19 and v0.5.21. Re-derive the cell from each leg's KV log line on your engine version.
6. Header byte accounting gives checkpoint bytes, not VRAM (no padding, repacking, workspaces, graphs or KV). Shape captures with synthetic KV and simulated acceptance give exact shapes but not routing balance or timings, and a graph-ON capture can silently run eager, so check the replay counters.
7. Heads per GPU select kernel variants: the FP8 sparse-MLA path tuned for gfx950 handled 8 or 16 heads per GPU (TP8 / TP4 of 64 heads), so the TP1 prefill with 64 heads per GPU fell to an untuned kernel (second-hand). Record heads per GPU for each candidate shape, and re-measure the prefill compute budget, which is second-hand and from an older stack.
8. The NextN shared-experts-fusion patch restored the fusion (decode log: Shared experts fusion optimization enabled), but its effect on acceptance or throughput is not established (one sample per arm); do not cite it as a gain. Apply it with an applier anchored on the class statement, not git apply, because the line moves between sglang trees.
