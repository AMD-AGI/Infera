# Correct capture-copy-in path for custom all-reduce

Applicable correctness repair and native-output gate, rather than a throughput claim.

This is a correctness case study, not a throughput lever. On ROCm (MI355X, aiter), SGLang's custom all-reduce (`ca_comm`, aiter `CustomAllreduce`) is on by default and is a small decode optimization.

1. **PD decode, SGLang v0.5.19, TP4 / DP4 DP attention, EAGLE MTP, real acceptance (2026-09-18).** The first token was right and every later token degenerated (`1!!!!!!!!!!!`, word salad); measured MTP acceptance collapsed to accept length 1.25 / accept rate 0.05. A five-round, one-variable bisect (R03-R07) isolated decode custom all-reduce; `--disable-custom-all-reduce` on the decode leg alone restored coherent text and accept length 2.55-3.05. Root cause found by a teammate (code read + experiments): under CUDA-graph capture, aiter `CustomAllreduce` is built with `enable_register_for_capturing=True`, i.e. it registers the graph-pool input tensor with its peers; when eager EXTEND steps alternate with decode-graph replays, peers read stale data on replay.

Transferability: **[agnostic lesson, ROCm specifics]**. The lesson (a collective-kernel fast path can be numerically wrong only under certain message shapes or graph/eager interleavings; it hides behind simulated acceptance) applies to any model and any vendor. The specific bug (aiter `CustomAllreduce` registered-capture path) applies to SGLang on ROCm with DP attention + CUDA graphs.

## Source and conditions

Original recorded handoff: `custom-ar-garble`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| agg car-arcopy (V1), aggregated DPA | GSM8K 0.975, 0/200 garbled | Second-hand teammate result |

## Procedure

Knobs:

| knob | effect | where |
|---|---|---|
| `--disable-custom-all-reduce` | custom all-reduce (`ca_comm`) not initialized; collectives fall back to RCCL. On SGLang/ROCm it also turns off QuickReduce (`qr_comm`) | decode engine args only (the prefill in our shapes had either no TP collectives (PP4 x TP1) or was never implicated) |
| launcher hook `DECODE_CUSTOM_AR=1` / `DECODE_NO_CUSTOM_AR=1` / `DECODE_EXTRA_ARGS=--disable-custom-all-reduce` | how our kits toggled it (strip or add the flag on the decode role only) | site env |
| `AITER_ALLREDUCE_FUSION=0` (kit hook) | drops `--enable-aiter-allreduce-fusion` (SGLang has only the positive store_true flag, so the kit needed a conditional) | decode engine args |
| `SGLANG_AITER_CAPTURE_COPY_IN=1` | stages aiter custom all-gather / reduce-scatter inputs through the pre-registered IPC pool under graph capture. Stock SGLang does **not** apply it to the all-reduce; with `items/code/ar-capture-copy-in.patch` it does | engine env |
| `ROCM_QUICK_REDUCE_QUANTIZATION` | the base image sets `INT8` (lossy QuickReduce); code default `NONE`. Not the garble cause here (see Result), but know it is on | engine env |
| `SGLANG_SIMULATE_ACC_LEN` | must be **unset/empty** for any correctness run; forced acceptance hides this bug | decode env |

Procedure for a new model (see `items/command`). Treat it as a guide, not a checklist: skip or reorder steps that
your analysis already settles, and do not spend effort polishing trivia; the real-acceptance and content checks are
the parts that protect correctness.

0. Analyse before launching (cheap, no GPU): read the custom all-reduce dispatch and capture path in your engine
   (see "Open directions" for the functions), check whether your aiter build registers graph-pool inputs under
   capture, and search upstream issues/PRs. If the code shows the registered-capture path is not taken on your
   shape, or a copy-in fix is already present, the bisect below may reduce to one gate run.
1. Start from the throughput config with **real acceptance** (unset `SGLANG_SIMULATE_ACC_LEN`; in our kit
   `DECODE_SIMULATE_ACC_LEN=""` worked only because the config used `${VAR-default}` with a single dash).
2. Probe: 16 identical temperature-0 requests (e.g. "What is 2+2? ..."), a nonce echo
   ("Reply with exactly: BASELINE_OK_<nonce>"), then the full gate (GSM8K-style 200 prompts at concurrency 64,
   1319 for rare events, long-context needle/long-prefix at 16k+). Read per-rank `spec_accept_length` only from ranks
   whose counters moved. Classify coherence by eye.
3. If garbled with "first token right, later degenerate": bisect one variable per round against that failing
   control, writing down beforehand what each outcome means:
   - R04: MTP off (`DECODE_MTP=0`). Clean -> the fault needs the speculative path.
   - R05: decode `--disable-custom-all-reduce`, MTP on. Clean -> custom all-reduce is the discriminator.
   - R07: custom all-reduce back on, aiter all-reduce fusion off. Still garbled -> custom all-reduce misbehaves on
     its own; no narrower knob on that axis.
   - Also remove any other fix you added on the way (R06) to see whether it is needed.
4. Verify the engine actually ran what you intended from its own dump (`server_args` / `server_info`:
   `disable_custom_all_reduce`, `enable_aiter_allreduce_fusion`, `speculative_algorithm`), not from the launcher.
5. Decide on cost: A/B `--disable-custom-all-reduce` for throughput at more than one concurrency (our cost
   changed sign between C40 and C56) and compare with the noise band.
6. Suggested decision rule: if custom all-reduce on is garbled on your shape, ship with it off unless a copy-in style
   fix passes the full real-acceptance gate (a correctness requirement); if it is clean, keeping it is worthwhile
   when the measured gain exceeds noise. A re-gate is advisable after a change of TP size, graph sizes, MTP depth or
   aggregated vs PD mode.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
