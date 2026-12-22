# Causal capacity probe: synthetic expert truncation on one leg + capped control

Completed diagnostic/reproduction procedure and selected observed outputs.

This node is a **method** for answering "which PD leg's memory capacity binds the score, and how much is it worth?" before spending engineering time on real memory savings (weight offload, quantization, KV compression).

The probe: load a deliberately **non-faithful** checkpoint on ONE leg only, with most routed MoE experts removed (keep 8 or 128 of 256). The freed weight HBM goes to that leg's KV pool. Attention and KV geometry are untouched, so prefill -> decode KV transfer stays layout-compatible with a real full-expert leg on the other side. Then add a **control arm**: the same truncated leg, but with its KV pool capped back to the real-model size (`--max-total-tokens`). If the uncapped arm gains and the capped arm does not, the gain is capacity, not the lighter MoE compute that truncation also brings.

On GLM-5.2 (v0.5.21, same-node P4D4, AgentX C48) this localized the limiter to **prefill device KV (prefix-cache) capacity**: prefill-only 8 experts 25,905 tok/s/chip (+16.1 % vs the real model's 22,306), prefill-only 128 experts 25,297 (+13.4 %), decode-only 8 experts 23,591 (+5.8 %), and the capped control 22,489 (+0.8 %, i.e. same as the real model). It also bounded the upside of freeing prefill HBM: the phase conclusions noted that prefill mem fraction alone adds only ~13 % prefill KV [inferred] while the synthetic arms needed +36-51 %, and named freeing prefill HBM (e.g. expert-weight offload) as the remaining lever; OffloaderV2 (move expert weights host <-> GPU to buy prefill KV) was the faithful lever pursued next.

## Source and conditions

Original recorded handoff: `capacity-probe-truncation`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| q1 (A3) | 22306 |  |
| x8d2 | 23591 | q1 22306 |
| x128p | 25297 | q1 22306 |
| x8p | 25905 | q1 22306 |
| x8d2 (A3, C52) | 21713 | x8d2 C48 23591 |
| expert8 origin kit | 7120.09 |  |
| remembered 26k | 26462 |  |

## Procedure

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

## Applicability

A diagnostic method demonstrated on GLM-5.2-MXFP4 (256 routed experts, top-8 sigmoid routing, one NextN layer) with an SGLang v0.5.21-based ROCm 7.2.0 image and Mooncake RDMA: same-node 1P1D P4D4 on one 8 x MI355X node, TP4/DP4 DP-attention on both legs, EAGLE 5/1/6 with simulated acceptance 3.61, prefill HiCache, AgentX at C48 for 3600 s, one run per arm on different nodes. It applies to MoE models whose experts can be removed without changing attention and KV geometry, and it bounds what a faithful memory lever could buy on the leg it identifies; the truncated leg is non-faithful, so its scores are neither model-quality nor deliverable throughput results. A dense model needs the downward probe (capping one leg's KV with `--max-total-tokens`), which was not run here.

## Watch out

1. Throughput only: the truncated leg is a non-faithful model whose output is garbage by design, and acceptance was simulated (`SGLANG_SIMULATE_ACC_LEN=3.61`). Never quote these scores as model quality or real throughput.
2. Truncation changes both KV capacity and MoE compute and weight reads (expert8 also routes every token to the same 8 experts at EP4), and only the capped control, `--max-total-tokens` set back to the real pool size, separates them. The control ran on the prefill leg only, so the decode-only arm has no control.
3. Each arm is one run on a different node and node-to-node spread was not measured in that session, so close arms such as x8p and x128p are not resolvable. x128p also logged 180 `InvalidInferenceResultError` (empty content) per bench, cause not investigated.
4. Read `amd-smi metric --ecc` on every GPU before each round: an arm on a GPU with HBM ECC errors ended in a memory access fault and had to be discarded.
5. Never carry capacity knobs from the synthetic model to the real one: the real 256 experts at EP4 add 87.40 GB of weights per rank, so the synthetic `--max-total-tokens 3670016` would exceed the card's HBM. Re-derive capacity from the real model's "Load weight end" and "Memory pool end" log lines.
6. The 3,670,016 cap was inherited from v0.5.19 runs rather than derived, and whether v0.5.21 needs any cap at 8 experts was not tested. Trace the provenance of a remembered synthetic number before chasing it (the remembered 26k came from v0.5.19 with 8 experts on both legs including the draft at C56), and confirm that an old kit ran the same features (MTP, HiCache, EP).
7. On a leg that runs MTP use the NextN-capable expert8 patch, because the target-only variant drops the NextN layer and raises on the draft; the expert128 hook refuses the draft model, so it is prefill-only. Keep one `--model-path` on both legs by mounting the overlay `config.json` over `${MODEL_DIR}/config.json` in the reduced leg's container only.
8. The capacity ordering is specific to the regime it was measured in (same-node C48 on that recipe): higher concurrency did not follow capacity, and the larger pool was not shown to be sustainable at full occupancy. Re-probe after every structural change.
