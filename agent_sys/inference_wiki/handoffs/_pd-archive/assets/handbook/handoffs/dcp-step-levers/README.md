# DCP decode step levers (custom AR, kv_b BF16 q-rep, split indexer, a2a)

Only correctness-qualified positive effects and the controls needed to interpret them.

What this is: the per-step levers measured on a **decode context parallel (DCP) decode** (decode TP4 = DCP4, one DP group, EP4 MoE, EAGLE 5/1/6, MLA latent KV + DSA sparse-attention indexer) of GLM-5.2 on MI355X with SGLang, and the method used to find and judge them: a per-category kernel breakdown of one verify step, a per-GPU work model (replicated vs split work), estimate-before-build arithmetic, and a fixed-batch decode microbenchmark ("decodebench") with swapped GPU halves at several context lengths.

Bottleneck it applies to: a **decode-bound** PD deployment whose decode runs attention tensor/context parallel (attn_tp > 1), so each layer carries extra collectives (Q all-gather, LSE all-to-all, o_proj and MoE all-reduces) and any work that is replicated across the attention group (a sparse-attention indexer that scores the whole context, the latent projections) is paid W times.

Transferability: **[layout:DCP]** (GLM-5.2 numbers are MLA/DSA). The method (trace -> work model -> estimate -> decodebench across context lengths) is model-agnostic; custom all-reduce on an attn_tp > 1 decode is [agnostic] for any TP-attention decode; the q-rep dtype gate, the split indexer and the a2a merge are specific to MLA + DSA-style indexers under DCP in SGLang ROCm.

## Source and conditions

Original recorded handoff: `dcp-step-levers`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience dcp-kv-b-bf16-decode-layout-04](../../../../../../graph/routes/dcp-kv-b-bf16.json). At N ≥16 the BF16 KV-B path reduced the measured DCP decode step by 1.6–1.7 ms. The additional replicated weight allocation was 0.34 GB/GPU. Scope: decode-step timing under the DCP correctness-tested path. Source locator: line:280 (decode-layout-04).
- [Qualified source experience dcp-split-indexer-merge-decode-layout-07](../../../../../../graph/routes/dcp-split-indexer-merge.json). At 200K context, T16 reduced measured steps from 50.1/62.65/72.45 ms to 45.7/56.0/63.3 ms at N16/24/32. T15 recorded the separate 40/40 simulation-off decodebench gate for this radix merge. Source locator: line:283 (decode-layout-07).

## Procedure

Knobs (SGLang branch state 2026-10-21/22: main `fda84f80b7` + PR #44322 + local DCP-PD commits, head `93034eba91`;
decode leg only; names may differ upstream later). `items/command` has the full procedure.

| Lever | Knob | GLM-5.2 value kept | Default | Gate / check |
|---|---|---|---|---|
| Custom all-reduce | drop `--disable-custom-all-reduce`; add `--enable-aiter-allreduce-fusion` | on + fusion on | AR on unless disabled | 40-concurrent sim-off correctness check; grep KV `max_total_num_tokens` (costs ~9-10 % KV) |
| Q-proj replication | `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` (local branch; upstream draft #46828) with `--dcp-replicate-q-proj` | on | env off; q-rep flag True under a2a | startup log `prepared full-head Q weights for 78 MLA layers` (inert: `for 0 MLA layers`) |
| Split decode indexer | `SGLANG_DSA_DCP_SPLIT_DECODE_INDEXER=1` + `SGLANG_DSA_DCP_SPLIT_INDEXER_TRITON=1` | on (radix merge, `93034eba91`) | off | decodebench at 34K and at the workload's context (~180-200K here) |
| Merge backend | `--dcp-comm-backend a2a` | a2a (unset resolves to a2a on HIP) | a2a on HIP | none needed |
| MTP index share | `index_share_for_mtp_iteration` (`--json-model-override-args`) | false on PD (must match both legs) | checkpoint config sets true | neutral at 34K |
| Graph coverage | `--cuda-graph-max-bs-decode` >= expected running | 64 (later 96) | — | decode log graph share; one DP group holds the whole batch |

Procedure (a suggested order, not a checklist to complete; one variable per A/B, against the step before; skip
steps whose answer you already have):
0. **Analyse before spending GPU hours** (see "Open directions"): read the code path of the lever, search upstream
   issues/PRs, and read existing traces/logs. Run an experiment only when it can tell named hypotheses apart; some
   levers are settled by a log grep or a trace share alone.
1. **Trace one decode step** at the operating point (CUDA graph on, real load, nothing else on the node). Break kernel
   time into categories (collectives, indexer logits, indexer top-k, MoE, GEMM, attention, merge, copies). Check that
   the target-verify graph launch actually carries kernels (on GLM-5.2 only 1 of 20 verify launches did).
2. **Write the per-GPU work model** for the candidate layouts: which work is split over attn_tp/DCP, which is
   replicated (indexer, `fused_qkv_a`), which collectives DCP adds (Q all-gather, LSE a2a, top-k remap).
3. **Grep startup logs for "feature active on N layers" lines** (q-rep: `prepared full-head Q weights for N MLA
   layers`; fused indexer decline `row count is outside [1, 48]`). A default-on path can be inert.
4. **Estimate before building**: payload x microbenchmarked collective latency x layers, minus added compute; for a
   split of replicated work, break-even = exchange cost / fraction removed.
5. **Decodebench A/B**: two identical 4-GPU mixed servers (sim acceptance on, graph on, cached prompts), one per GPU
   half; waves of N = 8/16/24/32 concurrent requests with `ignore_eos`; median step ms over decode-log lines with
   running == N; then **swap halves** and repeat. Run at 34K and at the workload's real per-request context (measure
   it first: here ~180K per decode request, max ~700K).
6. **Sim-off correctness gate per arm** (exact-answer + passkey 8K/34K/96K, then 40 concurrent requests) before any
   end-to-end run.
7. **End-to-end PD A/B** at fixed concurrency (score, TPOT, decode ms/step vs running), one variable.

Decision rule: keep a lever if the decodebench delta reproduces across both GPU halves (cells agree within ~0.6 ms
here) at the workload's context and the sim-off gate passes; then confirm end to end. Reject a kernel change that wins
only at contexts the workload does not have. Price memory-costing levers (custom AR, q-rep) against KV capacity only
when the decode is KV-bound (KV usage was 0.43-0.47 at C40 in these PD runs, so not binding then). The sim-off
correctness gate is the one step not to skip; the rest is guidance and a minimum bar, and polishing numbers beyond
what discriminates the hypotheses is a waste. If several one-knob levers in a row land inside the noise band, stop
tuning levers and revisit the layout (see "Open directions").

## Applicability

Measured on GLM-5.2-MXFP4 on MI355X (gfx950) with a decode TP4 = DCP4 leg (one DP group, EP4 MoE, EAGLE 5/1/6) on the SGLang ROCm DCP branch (main fda84f80b7 + PR #44322 + local commits, head 93034eba91) and the v0.5.22 ROCm 7.2.0 image. The qualified effects are decode-step timings from fixed-batch decodebench runs with swapped GPU halves and simulated acceptance 3.61: kv_b BF16 q-rep at 34K context (N16/24/32) and the Triton radix split indexer at about 200K context. Correctness came only from separate simulation-off gates, no lever is qualified as an end-to-end serving gain, and none of them made the DCP4 decode faster than the DP-attention decode on GLM-5.2.

## Watch out

1. Simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.61`) is timing only. Correctness came from separate simulation-off gates (40/40 concurrent in the decodebench arms, 5-request gates in PD); the 40-concurrent graph-mode gate of the DCP4 PD decode was still pending.
2. Treat custom all-reduce as a correctness risk: it was part of an earlier GLM-5.2 garble root cause, the DP2 x DCP2 PD decode that carried these levers garbled in graph mode under simulation-off checks (not bisected), and custom AR off aborted graph capture there (`hipErrorCapturedEvent`). Gate it under concurrency with simulation off; its buffers are charged to the KV budget, which matters only when the decode is KV-bound.
3. A default-on path can be inert: `--dcp-replicate-q-proj` resolved to True but prepared 0 layers, because the gfx950 loader converts GLM's BF16 `kv_b_proj` to FP8 and q-rep needs BF16/FP16 `w_kc`. Set `SGLANG_DSA_DCP_KEEP_KV_B_BF16=1` and grep `prepared full-head Q weights for N MLA layers`.
4. q-rep allocates full-head `q_b` and `w_kc` copies after KV sizing (code estimate 5.86 GiB for 79 layers), so it consumes post-pool headroom that the +0.34 GB/GPU weight delta does not show. It also disables the fused bmm + rope + KV-write kernel, which is separately gated on `dcp_size == 1` and FP8 kv_b (code read).
5. The split indexer loses at short context: the Triton radix merge still cost 0.5-1.5 ms per step at 34K and pays only from about 150K. Measure the workload's per-request decode context before choosing it (about 180-216K here, max about 700K).
6. The gfx950 fused DSA indexer serves at most 48 rows (verify rows = 6 x batch with EAGLE 6), so at small batch the split hook never runs on verify and a split A/B at N <= 8 tests nothing. The split's int32 top-k exchange also misses the aiter custom all-gather (fp32/fp16/bf16 only) and falls back to RCCL.
7. Compile Triton kernels on the GPU before scheduling A/Bs: CPU-interpreter tests passed for a kernel that failed GPU compile (`constexpr` reassigned inside `tl.static_range`, triton 3.7 amd). `SGLANG_OPT_USE_TOPK_V2` is not read on the decode when the split knobs are on (code read).
8. Judge levers by decodebench with swapped GPU halves at the workload context: short end-to-end smokes pointed the wrong way twice, and the PD comparisons changed several variables at once. In traces a CUDA-graph verify launch may carry no kernels and eager communication time includes waits; the AgentX JSON field `decode_dcp_size` reads 1 for DCP4 runs.
