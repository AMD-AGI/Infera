# Porting DCP to a new DSA/MLA model under PD (checklist)

Successful eager and graph enablement correctness gate.

What this is: a method / checklist for turning on decode context parallelism (DCP: the latent KV of every request is striped by token slot over the W ranks of the decode TP group, each rank attends only its owned top-k slots, and partial outputs are merged with their log-sum-exp, LSE) on the **decode leg** of a PD-disaggregated deployment, for a model with MLA latent KV (and, as for GLM-5.2, DSA sparse attention + an MTP/NextN draft). It is distilled from the GLM-5.2 bring-up of a DCP1 prefill -> DCP4 decode on MI355X with SGLang + Mooncake (2026-10-21/22).

Transferability: **[layout:DCP]; port specifics [arch:DSA]** (the per-buffer layout reasoning and the test ladder are model-agnostic for any MLA-style latent KV; the specific guard, file names and the draft layout rule are SGLang/ROCm/DSA specific).

A public sweep on an older image died in graph capture with `UnboundLocalError ... 'lse'`. - SGLang PR #44322 (triton sparse-MLA DCP for ROCm; merged upstream 2026-10-28, after these runs) fixed the mixed (non-PD) path. The crash/garble rows above describe main before that merge. PD needed 4 more local commits (the relayout and guard changes; upstream drafts #46824 and #46826, open as of 2026-10-29); the final local branch was 31 commits on top of main fda84f80b7 + #44322.

## Source and conditions

Original recorded handoff: `dcp-on-pd-enablement`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| cpu-unit-tests | 27 passed, 18 subtests | T1/T2 fail-first on old code |
| pdBe-r1 | math 29 x2, passkey 8K/34K/96K PASS; pack buffers 4 x 351.0 MB; decode KV 9,764,096 tokens | expected 29, passkey 3/3; predicted 351.0 MB (mode N, chunk 8192) |
| pdBe-r5g | PASS, accept length 2.85 | same gate |

## Procedure

Knobs (SGLang branch state of 2026-10-21/22; names may differ upstream later):

| Leg | Knob | Value on GLM-5.2 | Note |
|---|---|---|---|
| decode | `--dcp-size` | 4 (= TP size, DP1) | requires `attn_tp_size % dcp_size == 0` |
| decode | `--tp-size --ep-size` | 4 / 4, **no** `--enable-dp-attention` | DPA4 would give attn_tp 1, invalid with DCP4 |
| decode | `--dsa-prefill-backend --dsa-decode-backend` | `triton triton` | on ROCm only triton has a DCP path (#44322) |
| decode | `--speculative-algorithm EAGLE --speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6` | EAGLE chain | DSA DCP enforces topk 1 |
| decode | `--kv-cache-dtype fp8_e4m3`, page 64 (DSA) | | allocator page widens to 64 x W = 256 |
| decode | `--disaggregation-mode decode --disaggregation-transfer-backend mooncake` | | NIXL / Mori raise on a sharded draft |
| prefill | `--dcp-size` | 1 (unchanged prefill) | DCP on a PD prefill stays rejected |
| router | PD DP-rank affinity | off (`INFERA_PD_DP_RANK_AFFINITY=false`) | decode has a single DP rank |
| prefill | `--mem-fraction-static` | 0.85 as ran (pdBe-r1/r4 audit) | pack buffers come after KV sizing; fallback per the design: -0.03 or chunk 16384 |
| both | `SGLANG_OPT_USE_TOPK_V2` | `false` on both legs as audited (pdBe-r1, pdBeperf-r4); the runbook planned decode `true` | not read on the decode once the split-indexer knobs are on |
| both | sglang tree | the same DCP-PD source on both legs | the relayout code runs on the prefill side |

Procedure (suggested order; on a correctness failure, keep both legs' logs and diagnose before moving on, since later
steps assume earlier ones hold). Enabling DCP on PD costs days of engineering plus GPU time, so it starts with desk work:
0. **Cheap analysis first** (see "Open directions" for the code paths, PRs and metrics): check whether your SGLang
   version already supports the combination, write the per-buffer table, and estimate whether DCP can beat your current
   decode layout on this model. Run GPU experiments only when they can decide between named hypotheses.
1. **Read which phase the feature saves work in** (code read). For DSA DCP: decode/verify only. Keep the prefill as is.
2. **Inventory every per-token state** of the new model and write the per-buffer table (layers, bytes/token, page
   geometry, sharded or replicated) for *both* legs; see "Sub-items: per-buffer layout" below. Include the MTP/NextN
   draft KV, any indexer keys, seeds and hidden states.
3. **Check what the engine already provides** for cross-layout transfer (on SGLang main: DCP1 -> DCP-N token relayout
   for MLA pools, dest-contiguous pack buffers, logical-capacity admission, a generic page path for the DSA index-K);
   write code only for the gaps.
4. **Write CPU fail-first unit tests** (T1-T3 below) for every layout that differs between legs, then the change.
5. **Relax the launch guard narrowly** (only the combination you validated; keep explicit errors for the rest).
6. **GPU ladder** (`items/command`): eager decode, sim-off, low concurrency: math prompt + one 32K prompt; passkey
   8K/34K/96K, each sent several times so different prefill DP ranks serve it; then CUDA graph on; then 40-concurrent
   sim-off + GSM8K + real acceptance; only then perf (simulated acceptance) and the full AgentX protocol.
7. Before each benchmark, grep the positive and negative startup log lines (below); it is the cheapest proof that the
   intended path is live.

The checklist and ladder are a guide to save tokens and GPU hours, not a gate to polish: adapt the steps to your model,
skip what your engine already proves, and do not spend effort on cosmetic trivia. The correctness gates (exact answer,
passkey recall, sim-off concurrency) are the parts worth keeping strict.

Measurement to read: correctness gates (exact answer `29`; passkey 3/3 at each length; garble count at 40 concurrent);
real accept length vs a mixed (non-PD) DCP server (a value near 1 means the draft KV or seed is mis-sent); then
tok/s/chip vs the non-DCP PD decode at equal conditions.

Decision rule: DCP-on-PD is *enabled* when all gates pass; it is *kept* only if it beats the DPA/TP decode at the same
prefill, concurrency and acceptance setting (parent handoff). Do not trust perf numbers from a stack that passed only
5-request gates (see Watch out 2).

## Applicability

Validated for GLM-5.2-MXFP4 (DSA sparse attention, MLA latent KV, one NextN draft layer, fp8_e4m3 KV, DSA page 64) as a DCP1 TP4 + DPA4 prefill without EAGLE feeding a TP4/EP4 DCP4 decode (no DP attention, EAGLE 5/1/6, triton DSA backends), same-node 1P1D P4D4 on 8 x MI355X nodes with Mooncake over HIP IPC, using an SGLang v0.5.22-based ROCm 7.2 image and the DCP-PD source tree (main `fda84f80b7` + PR #44322 + local commits) mounted on both legs, 2026-10-21/22. The qualified scope is enablement correctness: CPU unit tests and the 5-request eager and CUDA-graph gates (exact answer, passkey 8K/34K/96K, real accept length 2.85). Concurrency correctness, the sharded-draft relayout on GPU and any gain over the DPA decode are outside it; the per-buffer method transfers to MLA-style latent KV, while the guard, file names and draft layout rule are SGLang/ROCm/DSA specific.

## Watch out

1. Garbled DCP output stays fluent and its first tokens are right. On ROCm, upstream main with `--dcp-size` > 1 crashed in decode graph capture with the default `trtllm` DSA backend or, with triton forced, garbled (second-hand, PR #44322 review: no LSE from the sparse-MLA kernel, FP8 latent write not sharded), so gate with exact-answer prompts and passkey recall at several lengths, never with "it answers".
2. 5-request gates are not concurrency correctness. The DCP4 PD decode passed only 5-request sim-off gates (the 40-concurrent sim-off check, full GSM8K and the real-acceptance comparison were never run on it), and the sibling DP2 x DCP2 PD decode garbled under 40-concurrent CUDA-graph load while its eager check was clean.
3. The draft path is unverified on GPU. Every gate ran a prefill without EAGLE (mode N), which never exercises the sharded-draft relayout, and under DCP the MTP seed is not remapped to local slots (code read); simulated acceptance hides a mis-sent draft KV, so before relying on it run a mode-S gate (prefill with the decode's EAGLE flags) and compare real accept length with a mixed (non-PD) DCP server, where a value near 1 means the draft path is broken.
4. `attn_tp_size % dcp_size == 0` is required but no launch guard enforces it, so do not run DP4 x DCP4. On the DCP decode do not pass `--enable-hierarchical-cache`, `--disaggregation-decode-enable-radix-cache`, `--disaggregation-decode-host-receive-threshold` < 1, `--disaggregation-decode-allocation-policy prefill_complete` or `--enable-dp-attention` (branch state 2026-10-21); the token plan also needs `decode_prefix_len % (page x W) == 0`, which decode radix off satisfies with a prefix length of 0.
5. DCP pack buffers are allocated on the prefill after KV sizing (4 queues x chunk x per-token bytes: about 1.4 GB/GPU at chunk 8192, about 6 GB at 32768), so lower the prefill memory fraction or chunk and grep the allocation line. Replicated per-token state such as the DSA index-K costs x W in memory and on the wire (arithmetic, not measured).
6. Check what actually runs. Mount the same DCP-PD SGLang tree on both legs and re-cut image-baked patches as commits (the source overlay shadows them), verify DCP from the server args because the AgentX result JSON records `decode_dcp_size: 1` even for DCP4, and keep the ROCm debug agent off for perf (it aborted a prefill scheduler in 2/2 perf runs on amdgpu 6.16 nodes; cause not established).
