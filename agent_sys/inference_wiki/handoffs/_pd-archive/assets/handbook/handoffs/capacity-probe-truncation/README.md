# Causal capacity probe: synthetic expert truncation on one leg + capped control

## Purpose

This node is a **method** for answering "which PD leg's memory capacity binds the score, and how much is it worth?"
before spending engineering time on real memory savings (weight offload, quantization, KV compression).

The probe: load a deliberately **non-faithful** checkpoint on ONE leg only, with most routed MoE experts removed
(keep 8 or 128 of 256). The freed weight HBM goes to that leg's KV pool. Attention and KV geometry are untouched,
so prefill -> decode KV transfer stays layout-compatible with a real full-expert leg on the other side.
Then add a **control arm**: the same truncated leg, but with its KV pool capped back to the real-model size
(`--max-total-tokens`). If the uncapped arm gains and the capped arm does not, the gain is capacity, not the
lighter MoE compute that truncation also brings.

On GLM-5.2 (v0.5.21, same-node P4D4, AgentX C48) this localized the limiter to **prefill device KV (prefix-cache)
capacity**: prefill-only 8 experts 25,905 tok/s/chip (+16.1 % vs the real model's 22,306), prefill-only 128 experts
25,297 (+13.4 %), decode-only 8 experts 23,591 (+5.8 %), and the capped control 22,489 (+0.8 %, i.e. same as the
real model). It also bounded the upside of freeing prefill HBM: the phase conclusions noted that prefill mem fraction
alone adds only ~13 % prefill KV [inferred] while the synthetic arms needed +36-51 %, and named freeing prefill HBM
(e.g. expert-weight offload) as the remaining lever; OffloaderV2 (move expert weights host <-> GPU to buy prefill KV)
was the faithful lever pursued next.

Transferability: **[arch:MoE probe, agnostic logic]**. The truncation trick needs a model whose weights are dominated
by a removable component that does not touch the KV layout (MoE experts here). The logic "relieve one leg at a time,
then add an arm that undoes one of the two things the hack changed" is model-agnostic. The numbers are
**[specific]** to GLM-5.2 on this recipe and do not transfer; throughput only, outputs are garbage by design.

Takeaway for a new model: if you suspect a capacity limit and cannot tell which leg, build a synthetic weight-reduced
checkpoint for one leg (filter tensors in the loader, overlay `config.json` in that leg's container only), run
prefill-only and decode-only arms against the real model at the operating concurrency, and add a capped-KV control
on the arm that wins. Size the payoff before investing in a faithful memory lever. Never carry any absolute capacity
knob (e.g. `--max-total-tokens`) from the synthetic model back to the real one, and trace the provenance of any
remembered "synthetic" headline number before chasing it. Dense model (nothing to truncate): probe downward instead,
capping one leg's KV with `--max-total-tokens` by X % and checking whether the score falls, then the other leg (not run
on GLM-5.2).

## Tree position

- Parent handoff: `bottleneck-localization` (Locate the binding PD stage (queue states, Little's law)), under the
  `methodology` area node, under `root`.
- Child handoffs: none.
- Sub-items covered inline (no separate tree nodes): the expert8 patch (loader filter + all-eight routing), the
  expert128 truncation, the one-leg harness integration (overlay `config.json` on one container), the capped control
  arm, the decode-only arm (secondary lever), the original cross-node expert8 kit (memory split, fixed-length smoke),
  pitfall "synthetic capacity numbers do not transfer", pitfall "the remembered 26k was another config".
- Cross-links (edges from the tree):
  - `found -> prefill-kv-capacity` (the probe found that prefill device KV is the C48 lever).
  - `found -> offloaderv2` (the probe bounded the upside of freeing prefill HBM; OffloaderV2 is the faithful way to do it).

## How to run

Full commands with placeholders are in `items/command`; the patches are in `items/code/`.

Knobs (all on the truncated leg only):

| Knob | Value used on GLM-5.2 | Purpose |
|---|---|---|
| overlay `config.json` (expert8) | `n_routed_experts 256 -> 8`, `ep_size 1 -> 4`, marker `synthetic_expert8: true` (model already has `num_experts_per_tok 8`, `n_group 1`, `topk_group 1`, `scoring_func sigmoid`, which the patch asserts) | tell the model class there are 8 experts |
| overlay `config.json` (expert128) | `n_routed_experts 256 -> 128`, marker `synthetic_keep_experts: 128` | milder cut, model's own sigmoid top-8 routing |
| loader patch | filtered safetensors iterator: names of experts >= N are never read; router `gate.weight` and `e_score_correction_bias` sliced to the first N rows | free the HBM; no discarded tensor materialized |
| routing patch (expert8 only) | custom routing function `route_all_eight` (sigmoid weights, optional renormalize, ids 0..7) + a `topk.py` bypass that applies `routed_scaling_factor` | every token runs all 8 experts |
| `--ep-size 4` (expert8 only) | 2 local experts per rank | as in the original 8-expert runs; EP1 with 8 experts never tested |
| `--disable-shared-experts-fusion` | required | expert8 patch refuses fused shared experts; SGLang fuses shared experts only for 256/384 routed experts |
| `--max-total-tokens` | 3670016 (expert8 default), 2433088 (capped control x8pc), none (expert128) | cap / control the KV pool size |
| leg selector (harness) | `E8_LEG=prefill|decode`, `E8_MAX_TOTAL_TOKENS=<n|empty>`; `EN_LEG=prefill` | which leg gets the overlay |

Suggested procedure (one variable per arm, against a named real-model reference at the operating concurrency). The
steps and checks below are a minimum bar to keep the probe meaningful, not a checklist to polish; adapt them to your
harness. The probe costs a patch port plus several GPU-hours of arms, so start with the analysis step.

0. Analyze before building anything (see Open directions below, last bullet): read the reference run's per-leg
   `max_total_num_tokens`, prefill/decode `token_usage` p90/max, queue depths, radix vs host-tier hit and decode
   retractions, and read the model class / loader / MoE routing code. If the reference shows no leg near its KV pool
   (or a faithful knob such as prefill `--mem-fraction-static` already answers the question), the probe may be
   unnecessary; run it only when it can discriminate "prefill capacity" vs "decode capacity" vs "neither".
1. Reference: the real model on both legs, at the concurrency you care about (here C48, the best concurrency of that
   recipe: C44 21,862 / C48 22,306 / C52 21,418). Record per-leg `max_total_num_tokens` (startup log or /metrics).
2. Build the truncated checkpoint as an overlay: patched loader/model sources + an overlay `config.json`, both
   bind-mounted read-only into ONE leg's container. Keeping the same `--model-path` string on both legs (overlay config
   mounted over `${MODEL_DIR}/config.json` in that container only) worked well on GLM-5.2: router, tokenizer,
   benchmark validator and audits all see one model path.
3. Check the hack engaged (this protects the result's meaning): count the patch's log lines per role (GLM-5.2
   expert8: 304 `EXPERT8` lines on a prefill leg; 312 on a decode leg, of which 8 are `role=draft` because the MTP
   draft is truncated too), check the loader summary (`loaded=... skipped=...`), and read the new
   `max_total_num_tokens`. A dryrun + token-diff of the launch against the reference is a cheap way to confirm that
   only the overlay mounts, EP, the fusion flag and the cap differ, on the reduced leg only.
4. Run the arms with the same warm-stack protocol as the reference (A1 fresh unscored, flush decode then prefill
   caches, A2 scored):
   - prefill-only truncation, uncapped or at a large cap;
   - decode-only truncation (draft model truncated too if the decode runs MTP);
   - a milder cut on the winning leg (here 128 experts) to see whether a smaller capacity gain gives most of the score;
   - the **capped control**: winning leg truncated, KV capped back to the reference pool size.
5. Read (judge on several of these, not the score alone): score (tok/s/chip), TTFT mean/p95, prefill GPU (radix) hit
   and host-tier hit, prompt tokens actually computed (not cache hits), per-DP `token_usage` p90/max and queue depths
   from a 5 s /metrics sampler, decode retractions.
6. Decision rule: the leg whose extra KV raises the score, with its capped control flat, is the capacity-bound leg.
   The uncapped delta is an **upper bound** on what a faithful memory lever of that size could buy (it also includes
   whatever the lighter compute adds, which the control bounds). Then pick a faithful lever (here prefill
   `--mem-fraction-static`, OffloaderV2) and re-measure it on the real model.

## Result

Reference q1 = the best real-model recipe of that phase (real 256 experts both legs). All rows: same-node 1P1D P4D4
(prefill GPU0-3, decode GPU4-7), TP4/DP4 DP-attention both legs, EAGLE 5/1/6 with `SGLANG_SIMULATE_ACC_LEN=3.61`,
prefill mem 0.88, decode mem 0.95, decode max running 96, prefill HiCache 450 GB/rank write_through, AgentX 3600 s.
Score = `request_metrics.throughput.per_gpu.total_tput_tps` (tok/s/chip, 8 GPUs). KV = `max_total_num_tokens`
per DP rank. A2 = warm scored run. Date 2026-10-13. Deltas vs q1 computed by us from the run JSONs.

| Run | Change vs q1 | Node | Prefill KV/rank | Decode KV/rank | A1 (fresh) | A2 (scored) | Delta vs q1 | TTFT mean / p95 s | Prefill GPU / CPU hit | Status | Evidence |
|---|---|---|---|---|---|---|---|---|---|---|---|
| q1 (A3) | reference, real 256 experts | node-A | 2,433,088 | 2,762,176 | - | 22,306 | ref | 11.97 / 38.19 | 0.839 / 0.088 | reference | experiment |
| x8pc | prefill 8 experts, KV **capped** to 2,433,088 (control) | node-B | 2,433,088 | 2,762,176 | 21,591 | 22,489 | +0.8 % | 12.28 / 43.83 | 0.847 / 0.080 | neutral (control) | experiment |
| x8d2 | decode 8 experts (target + MTP draft) | node-B | 2,433,088 | 3,670,016 (+32.9 %) | 22,511 | 23,591 | +5.8 % (+4.9 % vs x8pc, same node) | 10.43 / 33.44 | 0.857 / 0.076 | info | experiment |
| x128p | prefill 128 experts, no cap | node-C | 3,318,400 (+36.4 %) | 2,762,176 | 24,316 | 25,297 | +13.4 % | 6.23 / 19.47 | 0.944 / 0.005 | info | experiment |
| x8p | prefill 8 experts, cap 3,670,016 | node-D | 3,670,016 (+50.8 %) | 2,762,176 | 25,347 | 25,905 | +16.1 % | 5.45 / 17.02 | 0.950 / 0.002 | info | experiment |
| x8d2 (A3) | as x8d2, at **C52** | node-B | 2,433,088 | 3,670,016 | - | 21,713 (A3) | below its C48 | 16.12 / 52.11 | 0.800 / 0.118 | info | experiment |
| x8d | decode 8 experts | node-E | 2,433,088 | 3,670,016 | 20,230 (flagged) | crashed | - | 14.03 / 46.28 (A1) | 0.893 / 0.041 | void (GPU HBM ECC errors) | experiment |

Supporting observations (same runs):

| Observation | Values | Evidence |
|---|---|---|
| Prompt tokens actually computed (not a cache hit) per run | q1 54.9 M, x8pc 55.5 M -> x128p 42.8 M, x8p 41.4 M (total prompt tokens rose 1.50 G -> 1.68-1.72 G) | experiment |
| Prefill `token_usage` p90 per DP (5 s /metrics) | 0.34-0.54 with the 2.43 M prefill pool (q1, x8d2, x8pc; max 0.92-1.00) vs 0.19-0.22 (x8p; max <= 0.75) and 0.22-0.28 (x128p; max <= 0.92) | experiment |
| Prefill `num_queue_reqs` mean | 1.44-1.67 (2.43 M pool) vs 0.88-0.90 (bigger pool) | experiment |
| Decode with +32.9 % KV (x8d2) | decode `token_usage` max 0.77-0.99 (q1) -> 0.63-0.72; TTFT 10.43 vs 11.97 s; decode retractions 0 in every run | experiment |
| A2 vs A1 | A2 > A1 in every round (+2.2 % ... +4.8 %) | experiment |
| Real-model points on the same ordering (prefill mem fraction, see `prefill-mem-fraction`) | prefill KV 2.54 M (pf90, prefill mem 0.90, another node) A2 23,127; A1 series 2.43 M x8pc 21,591 -> 2.54 M pf90 21,859 -> 2.65 M pf92 23,003 -> 3.67 M x8p 25,347 | experiment |

Reading (inferred, suspended): at C48 on this recipe the score orders with **prefill device KV per DP**
(2.43 M -> 22.3-22.5 k; 3.32 M -> 25.3 k; 3.67 M -> 25.9 k), together with prefill GPU hit 0.84 -> 0.95, host-tier hit
0.088 -> 0.002 and TTFT 12 -> 5-6 s. With prefill KV held at 2.43 M, 8 prefill experts score like 256 (x8pc 22,489 vs
q1 22,306), so lighter MoE compute alone did not move the score. Decode KV is a secondary lever (+5.8 % for +32.9 %).
Not proven causally: one run per arm, four different nodes, and the truncated leg also changes MoE compute/weights.
No faithful (256-expert) configuration of that phase exceeded ~23.1 k.

Noise and replicates: every arm is n = 1 (A2), on different nodes (q1 node-A; x8pc and x8d2 node-B; x128p node-C;
x8p node-D). Node-to-node spread for identical configs was not measured in this session; the only same-node pair is
x8d2 vs x8pc (23,591 vs 22,489). Warm-replicate spread seen earlier for C40 on one node: 21,681-22,114 (~2 %).
Elsewhere in the campaign node-to-node spread reached ~9-10 % with identical argv (see `noise-replicates`), so the
x8p vs x128p difference (25,905 vs 25,297) is not resolvable.

Original expert8 kit (2026-09-23, the tool's origin; cross-node 1P1D P4D4, TP4/DP4/DP-attention/EP4, MTP off,
HiCache off, simulated acceptance off, triton DSA, fp8_e4m3 KV, mem 0.85, max running 64, SGLang v0.5.19-based image):

| Measure | Prefill | Decode | Evidence |
|---|---|---|---|
| Post-weight-load usage per rank | 31.43 GB | 31.44 GB | experiment |
| KV pool per rank | 205.23 GB | 210.74 GB | experiment |
| KV tokens per rank | 3,990,400 | 4,097,408 | experiment |
| Loader | retained 5,019 tensors / 44,848,135,008 bytes, skipped 112,391 tensors before materialization | | experiment |
| Fixed-length smoke, 4096/1024, C32, 32 warm-up + 256 measured | 0 failures, 184.09 s, output 1,424.02 tok/s, total 7,120.09 tok/s, TTFT mean 1.126 s (p50 0.810, p99 4.202), TPOT mean 20.87 ms, latency mean 22.476 s | | experiment |

Same-EP4 theoretical expert + gate saving was 87.06 GiB/rank (accounting, not a measured 256-vs-8 A/B).

## Environment

See `items/env/environment.md`. Summary: one node of 8 x AMD MI355X (gfx950, 288 GiB HBM each), same-node 1P1D P4D4
(`<tuning-node>`, prefill GPUs 0-3, decode GPUs 4-7), KV over Mooncake RDMA (HIP transport disabled), `${IMAGE}` =
SGLang v0.5.21-based ROCm image + local patches (base `lmsysorg/sglang-rocm:v0.5.21-rocm720-mi35x-20261008`), model GLM-5.2-MXFP4 at `${MODEL_DIR}`, AgentX trace workload at C48/C52,
3600 s. The original expert8 kit ran on a SGLang v0.5.19-based image, cross-node `<prefill-node> -> <decode-node>`.

## Watch out

- **Throughput only, never correctness.** The truncated leg produces garbage; acceptance was simulated
  (`SGLANG_SIMULATE_ACC_LEN=3.61`). Do not quote these numbers as model performance.
- **Truncation changes two things** (KV capacity and MoE compute/weight reads; expert8 also forces every token onto
  the same 8 experts with EP4). Only the capped control separates them, and it was run on the prefill leg only. The
  decode arm (x8d2) has no control.
- **Different nodes per arm, n = 1.** Treat each delta as a single-sample difference across nodes.
- **x128p had 180 `InvalidInferenceResultError` (empty content) in each of A1 and A2** (other rounds 0-5); cause not
  investigated. Its score still counts 5,030 ok requests (A2).
- **x8d is void**: one GPU of that node had 13,198,148 correctable + 2 deferred HBM ECC errors and the A2 died with a
  memory access fault. Check ECC counters on every GPU before a round; rerun elsewhere (x8d2).
- **Synthetic capacity numbers do not transfer.** With 8 experts decode held 4.10 M tokens/rank; the real 256 experts
  at EP4 add 87.40 GB/rank of weights, so the hard-coded `--max-total-tokens 3670016` would have needed 307.6 GB on a
  287.98 GB card. Re-derive capacity knobs from the real model's "Load weight end" / "Memory pool end" log lines.
- **Trace the provenance of a remembered number.** The "26k" recalled as an 8-expert result was v0.5.19, 8 experts on
  BOTH legs (target + draft), C56, `--max-total-tokens 3670016` on both legs, decode mem 0.85 (r001-hc274 26,462 /
  r001-hc450chunk512 26,071). Not comparable to v0.5.21 one-leg numbers. The 3,670,016 cap comes from those v0.5.19
  runs; its config comment gives an int32 device-side KV-store index bound as the reason and also credits it with
  removing Mooncake auto-split and memory-region registration failures (second-hand: config comment); v0.5.21 already indexes that store with int64 (code read), and whether v0.5.21
  needs any cap at 8 experts was not tested. In x8p it is an inherited cap, not a derived size.
- **Allocated KV is not proven sustainable at full occupancy**; the original kit tested only 4096/1024 at C32.
- **Check that an old synthetic result ran the same feature set** (MTP, HiCache, EP). The original expert8 kit was a
  separate cross-node recipe (EP4, no MTP, no HiCache), not a knob in the later harness.
- **Two patch variants.** The target-only expert8 patch drops all layers >= num_hidden_layers (incl. the MTP layer)
  and raises on the draft: it cannot run with MTP. Use the nextn-capable variant on a leg that runs MTP. The expert128
  loader hook refuses the draft model, so it is prefill-only here.
- **Trace the real model class before patching.** GLM-5.2's `GlmMoeDsaForCausalLM` is a thin `DeepseekV2ForCausalLM`
  subclass, so the hook point is `DeepseekV2MoE` in `deepseek_v2.py`, not the unused `glm4_moe` block.
- **Higher concurrency did not follow capacity**: x8d2 at C52 (21,713) is below its C48 (23,591), as for q1.

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated on GLM-5.2**: a capped control on the decode arm (x8d2 mixes capacity and MoE compute);
  replicates (every arm n = 1, different nodes; x8p vs x128p unresolved); the cause of x128p's 180 empty-content
  errors; whether v0.5.21 needs any cap at 8 experts (3,670,016 is inherited); expert8 at EP1; KV sustainability at
  full occupancy; the downward probe for a dense model; a re-probe on later stacks (PP4 prefill, 4+4, decode-bound at
  C96+). Prefill KV expansion at P8D8 was neutral (second-hand); OffloaderV2's gain vs no-offload was never isolated.
- **When the verdict could flip (inference)**: low prefix reuse (the gain tracked prefill radix hit 0.84 -> 0.95); a
  decode-bound stack or a decode that retracts (0 retractions here); a host KV tier that already absorbs misses (host
  hit fell 0.088 -> 0.002 with more device KV); no removable weight component (probe downward); more HBM per GPU.
- **If this lever stalls** (probe flat, or faithful memory levers inside the noise band): re-diagnose the binding stage
  (`bottleneck-localization`, `bottleneck-history`), then structural options: `prefill-pp4-tp1`,
  `shape-pd-ratio-instances` (P:D > 1 / DEP decode, untested here), `decode-dpa-vs-dcp`, `hicache`; faithful memory
  levers are `prefill-kv-capacity`, `offloaderv2`, `decode-kv-capacity`.
- **Cheap analysis before a GPU run**: (a) from the existing reference run: per-leg `max_total_num_tokens` ("Load
  weight end" / "Memory pool end"), `token_usage` p90/max and `num_queue_reqs` (5 s /metrics), radix vs host-tier hit,
  decode retractions. (b) Code via LSP/serena: the model class chain (`GlmMoeDsaForCausalLM` -> `DeepseekV2ForCausalLM`,
  hook `DeepseekV2MoE.__init__` in `deepseek_v2.py`), the weight iterator in `model_loader/loader.py`, `select_experts`
  in `layers/moe/topk.py`, the shared-experts fusion condition (256/384 experts only), the PD bootstrap check
  (`page_size`, `kv_cache_dtype`). (c) Upstream: no SGLang issue/PR was searched for this probe on GLM-5.2; searching
  the fusion condition and the int32 -> int64 KV-store index change is a suggestion. Inference: no leg near pool usage
  1.0 and a high hit rate -> probe likely unnecessary; one leg peaking at 0.92-1.00 with queues and host-tier hits (as
  GLM-5.2's prefill did) -> one-leg probe plus capped control is decisive.

## Mechanism (evidenced)

- Capacity, not compute, explains the prefill gain **by elimination** (experiment, n = 1 per arm, x8pc and x8p on
  different nodes): x8pc (8 experts, KV capped to the
  real pool) 22,489 ~ q1 22,306, while x8p (8 experts, KV 3.67 M) 25,905.
- The path from more prefill KV to the score was observed, not traced: higher prefill radix hit, fewer computed prompt
  tokens, lower prefill queue and TTFT (experiment, correlational). Why decode KV matters less: decode never retracted
  in any run (observation); mechanism not established.
- Code-read facts used by the probe: the PD bootstrap only checks `page_size`, `kv_cache_dtype` and one DSV4.1 layout,
  no expert/weight check, so a truncated leg can pair with a full leg as long as attention/KV geometry is unchanged.
  The expert8 v0.5.19 patch applied cleanly to the v0.5.21 sources (hunk offsets deepseek_v2 +92, loader +17,
  topk +189).

## Sub-items

### Expert8 patch: loader filter + all-eight routing (tool)
Four files (`items/code/01-expert8-synthetic.patch`, identifiers renamed): a new helper module; a hook in
`DeepseekV2MoE.__init__` that installs the custom routing function and logs one line per MoE layer
(`role=target|draft layer=... routed=8 topk=8 ep=... local=...`); a loader branch that returns a filtered safetensors
iterator (opens shards on CPU, filters names before `get_tensor`, drops experts >= 8 and, for the draft, keeps only the
NextN layer minus `embed_tokens` / `shared_head.head`); and a `select_experts` branch in `topk.py` that bypasses biased
grouped top-k for the tagged function and applies `routed_scaling_factor`. Asserts: `n_routed_experts ==
num_experts_per_tok == 8`, `n_group == topk_group == 1`, sigmoid scoring; refuses fused shared experts and hash
routing. Without the config marker the patch does nothing. Shared-expert fusion is disabled rather than padding fake
experts.

### Expert128 truncation (tool)
`items/code/02-expertn-truncation.patch`: a new module + one loader hunk keep experts 0..N-1, slice gate and
correction bias to N rows, and keep the model's own sigmoid top-8 routing over N. Config marker
`synthetic_keep_experts: N` together with `n_routed_experts: N`. EP stays 1. Target model only (no draft/MTP), so
prefill-only here. x128p: prefill KV 3,318,400 (+36.4 %), A2 25,297.

### One-leg harness integration (method)
Mount the overlay `config.json` over `${MODEL_DIR}/config.json` and the patched sources over the image's SGLang
package, in the reduced leg's container only; keep the same `--model-path` on both legs. A separate overlay model dir
would make the router and the benchmark recipe disagree (they take one model path and one served-model name). Append
the leg's extra flags (`--ep-size 4 --disable-shared-experts-fusion --max-total-tokens <cap>`) last. Add a live audit
that checks per role: fusion off and the cap on the reduced leg only, mounts on that leg only.

### Capped control arm (method)
x8pc = x8p with `--max-total-tokens 2433088` (the real prefill pool at mem 0.88). General rule: when a hack changes two
things (compute and capacity), add an arm that keeps the hack but undoes one of them.

### Decode-only arm: decode KV is secondary (finding)
x8d2: decode target and MTP draft truncated to 8 experts, decode KV 2,762,176 -> 3,670,016 (+32.9 %): A2 23,591
(+5.8 % vs q1, +4.9 % vs x8pc on the same node), decode `token_usage` max 0.63-0.72, 0 decode retractions. Check the
decode's retraction count and peak usage before buying decode capacity; compare the gain per unit of capacity across
legs.

## Sources

- pack-up v0521-prefill-kv-bottleneck (2026-10-14): README (headline table), notes (caveats, wrong turns),
  patches/README, results/results.csv, harness overlays expert8leg / expertnleg, env files x8p / x8pc, dryruns.
- v0521 CONCLUSIONS (2026-10-14), sections 1, 2 and 4.
- pack-up expert8-pd (2026-09-24): README, spec/README (measured memory), notes, patches.
- pack-up v0521-cap-c44c48 (2026-10-13): decode KV-cache report, section 3.
- pack-up v0521-hicache-sensitivity (2026-10-14): research note on the 8-expert model (Q1-Q4).
- pack-up v0521-prefill-complete (2026-10-14): harness research note, verify section.
- pack-up v0521-prefill-mem-hicache-policy (2026-10-14): ledger polls 2026-10-13T18:36Z and 20:16Z.
- patch inventory (2026-10-27), X01-X02.
- v0.5.21 debug ledger and working-process log (2026-10-13).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `items/code/01-expert8-synthetic.patch` (unreleased historical overlay, diff or raw log).
- `items/code/02-expertn-truncation.patch` (unreleased historical overlay, diff or raw log).
