# Correctness gates with real acceptance

Completed diagnostic/reproduction procedure and selected observed outputs.

What this node is: the set of functional checks that must pass, with REAL speculative (MTP) acceptance, before a PD deployment is switched to simulated acceptance for throughput runs, and again whenever a change touches the KV path (transfer, cache tiers, eviction), the speculative path, collectives, or decode kernels. It is a method node, not a throughput lever: it decides whether a throughput number may be kept at all.

Why it exists. Each of those was found by a gate of the kind described here, never by a throughput run.

Transferability: **[agnostic]**. The gate design (known answers, cross-rank coverage, prompts longer than the prefill chunk and longer than the sparse-attention threshold, concurrency under continuous arrival, forced cache eviction, finish_reason-first triage, a sensitivity check of the probe itself) applies to any PD deployment with speculative decoding. Thresholds, prompt lengths (2048-token DSA top-k threshold, 8192/32768 chunk) and the specific failure signatures are GLM-5.2 values.

## Source and conditions

Original recorded handoff: `correctness-gates`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| R03 rank test (custom AR on, MTP on, real acceptance) | 0/16 coherent; accept len 1.00/1.00/2.81/1.00 |  |
| R05 (decode --disable-custom-all-reduce) | 8/8 coherent; accept 2.89/3.05/2.87/2.86; nonce exact | R03 |
| KV checksum cost (--disaggregation-enable-kv-checksum) | first call 13.2 s JIT; 2-5 ms/request idle; up to ~200 ms under long kernels |  |
| runshare v1 burst smoke 64 x ~231k tokens | 64/64 ok, max 616 s; pre-allocated usage max 0.50 (= cap); 0 faults |  |
| runshare v2 burst smoke 64 x ~231k tokens | 64/64 ok, max 616.1 s; usage max 0.42; anti-starvation waited 78-152 s; 0 faults |  |
| cx90 (pf90 config, sim acceptance off) | 22/23 |  |
| ofs0c (OffloaderV2 1/8) | 23/23 | cx90 22/23 |
| ofg3c / ofg2c (OffloaderV2 1/3, 1/2) | 23/23 each | cx90 22/23 |
| ofg4c (OffloaderV2 1/4) | 22/23 | cx90 22/23 |
| 3P1D kv_gate r1 (JIT grouped top-k on) | 0/48 |  |
| 3P1D kv_gate r2 | easy 48/48; hard 38 + 10 other-record + 0 fabricated | r1 |
| 2P1D HiCache round-trip check v2 | 16/16 first tokens; max logprob diff 0.0005 (write_through) / 0.0006 (write_back); host read-back 557,056 tokens (100 %) |  |

## Procedure

The commands are in `items/command` (placeholders; faithful to what ran). The suite source is in
`items/code/correctness_tests.py`. The steps below are guidance distilled from GLM-5.2, not a checklist to
complete verbatim: scale the gate to what the change touches (a decode-kernel change does not need the HiCache
round-trip; a cache-tier change does). The correctness warnings (real acceptance, concurrency, graph mode,
finish_reason first, a probe that can fail) are the parts that protect against wrong conclusions; formatting and
bookkeeping details are not worth polishing.

Knobs:
- Real acceptance for gates: leave `SGLANG_SIMULATE_ACC_LEN` unset (in our harness `DECODE_SIMULATE_ACC_LEN=`
  empty; ideally the dryrun diff against the perf config shows only the three `SGLANG_SIMULATE_ACC_*` envs removed:
  `SGLANG_SIMULATE_ACC_LEN`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`,
  `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`).
- Keep the perf config otherwise identical, including CUDA graphs (an eager-only gate missed a graph-mode garble).
- Chat endpoint `/v1/chat/completions` with the server-side chat template; greedy (T=0) and the model's
  generation_config sampling (GLM-5.2: T=1.0, top_p=0.95).
- `max_tokens` large enough for reasoning: 4096 was too small for 128k needles (two failures were budget, not wrong
  answers); the teammate's garble probe used 16384.
- Transfer validation only: `--disaggregation-enable-kv-checksum` on both legs (SGLang v0.5.21).
- Cache-path validation: `--max-total-tokens 300000` on the prefill (per stage) to force eviction, backup and reload.

Procedure (suggested order):
0. When a gate fails or a full gate round is costly (long-context and capped-pool passes take hours of a full PD
   stack), do the cheap analysis first (see `## Open directions`, last bullet): read the failure signature from the
   cheapest probe (max_tokens ladder, rank test), read the code path the change touches, search upstream issues/PRs,
   and pick the probe that can discriminate between the named hypotheses before launching the long ones.
1. Launch the full stack with real acceptance. Read the engine's own server-args dump to confirm the simulate envs
   are absent and every other knob matches the perf config.
2. Smoke: max_tokens 1/3/8 ladder on a one-digit question, nonce echo ("Reply with exactly: BASELINE_OK_<nonce>"),
   then 8 concurrent 400-token generations and a `/metrics` snapshot: `sglang:spec_accept_length` per rank, counting
   only ranks with a non-zero gauge (an idle rank reports 0.0, which is not "accepts nothing"). Bar used: min over
   active ranks >= 2.0 for EAGLE 5/1/6.
3. Rank test: 16 identical requests (T=0, max_tokens 12); read every reply by hand. Different ranks can fail in
   different modes from one shared cause.
4. Known-answer KV gate: per-request unique registry documents (~40k and ~115k tokens, i.e. several prefill chunks),
   T=0, ask for one record's code; DP-rank affinity off so most transfers cross ranks. Split wrong answers into
   other-record (retrieval miss), fabricated (corruption signature) and missing first token (prefill-made token).
5. Garble probe: 200 GSM8K prompts, concurrency 64, continuous arrival, T=0, max_tokens 16384; count `garbled`
   (literal `</think>`, `</arg_value>` in content or reasoning) and `runaway` (finish=length); also check MTP accept
   length on long tails (healthy ~3.5-4.5; ~1.03-1.36 seen on garbage).
6. Long context: needle 8k/32k/64k/128k/256k x depth 10/50/90 and 5-fact ~100k (sampled), and 128 x ~16k
   independent-filler prompts at concurrency 32 (half needle, half GSM8K after filler).
7. If the change touches HiCache / eviction / early send: repeat 5-6 with a capped prefill pool, run two identical
   long-context passes (the second reloads evicted prefixes), and always run a same-cap control without the change;
   or run the HiCache round-trip check (probes, filler = 1.6 x sum of prefill pools, re-ask; pass needs identical
   first tokens AND host read-back >= half the probe tokens, else inconclusive).
8. Only after PASS: switch the decode leg to simulated acceptance, smoke the transfer path, then run the benchmark.
   The teammate's pipeline restarts only the decode leg (prefill and router stay warm); in the DCP kit a decode-only
   restart under a live prefill/router once produced "no content" errors (cause not established), so restart the
   full stack if anything looks off. Re-run the gate on the final stack before publishing.

Decision rule:
- Keep the perf config only if: smoke all pass, nonce reproduced, active-rank accept length >= the bar, garble
  count 0 in every probe, no fabricated answers, and accuracy within the thresholds calibrated on a known-good
  deployment (teammate's capped-pool gate: smoke 6/6, probe garbled 0 and correct >= 0.955, needle >= 62/64,
  long-prefix GSM8K >= 60/64, at least 2 long-context passes).
- A FAIL with `finish=length` and empty content is a budget artifact until shown otherwise: raise max_tokens, rerun.
- A gate change that also fails its control (same cap, change removed) is not attributable to the change; open a
  separate correctness item.
- A gate that cannot fail on a known-bad config proves nothing: run it on the unfixed baseline first.

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
