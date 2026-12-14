# Correctness gates with real acceptance

## Purpose

What this node is: the set of functional checks that must pass, with REAL speculative (MTP) acceptance, before a
PD deployment is switched to simulated acceptance for throughput runs, and again whenever a change touches the KV
path (transfer, cache tiers, eviction), the speculative path, collectives, or decode kernels. It is a method node,
not a throughput lever: it decides whether a throughput number may be kept at all.

Why it exists. On GLM-5.2 every throughput number was measured with `SGLANG_SIMULATE_ACC_LEN` (3.61 for EAGLE
5/1/6, 2.99 for 3/1/4), which force-accepts drafts: the text is garbled by design, so a throughput run cannot see a
correctness bug (see sibling `sim-acceptance-waiver`). Throughput flags repeatedly broke output (decode custom
all-reduce, prefill `SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1`, a JIT grouped-top-k switch), and the
configuration behind the final 48.2k number (llr37 = the llr35 config run at C104) garbles under real acceptance
(teammate's check on llr35, second-hand; llr37 itself was not gated). Each of those was found by a gate of the kind
described here, never by a throughput run.

Transferability: **[agnostic]**. The gate design (known answers, cross-rank coverage, prompts longer than the
prefill chunk and longer than the sparse-attention threshold, concurrency under continuous arrival, forced cache
eviction, finish_reason-first triage, a sensitivity check of the probe itself) applies to any PD deployment with
speculative decoding. Thresholds, prompt lengths (2048-token DSA top-k threshold, 8192/32768 chunk) and the
specific failure signatures are GLM-5.2 values.

Takeaway for a new model: build the gate before the first throughput run and keep it fixed. Minimum set:
(1) a two-minute smoke (max_tokens 1/3/8 ladder, nonce echo, live acceptance per rank);
(2) a known-answer KV gate whose documents span several prefill chunks and whose requests cross DP ranks;
(3) a reasoning-aware garble probe (template tags leaked into text, runaway to max_tokens) at concurrency 64 with
continuous arrival, not a burst and not concurrency 1;
(4) a long-context probe (needle + multi-fact, 8k-256k, and 128 x ~16k independent prompts) past the sparse-attention
threshold;
(5) for any cache-tier or eviction change, the same probes with a capped prefill pool (`--max-total-tokens 300000`)
plus a same-cap control, or a HiCache round-trip check that proves the host path was exercised;
(6) optionally `--disaggregation-enable-kv-checksum` on a validation run when the transfer path changes.
Classify every failure by `finish_reason` first, read the replies yourself, and prove each probe can detect a
known bug before trusting its "clean".

## Tree position

- Parent handoff: `correctness` — Correctness under performance tuning.
- Ancestors: `correctness` -> `root` (PD-disaggregated AgentX throughput tuning knowledge tree).
- Child handoffs: none (leaf).
- Inline sub-nodes (from tree.final.json): none. Sub-items covered inline in `## Sub-items`: smoke and acceptance
  probe; 16-identical-request rank test; 23-test long-context suite; built-in KV checksum; known-answer KV gate
  (teammate); HiCache round-trip check (teammate); reasoning-aware garble probe (teammate); 128 x 16k long-context
  probe (teammate); capped-pool gate (teammate); synthetic burst smoke for scheduler patches; the real-acceptance ->
  simulated-acceptance switch protocol.
- Edges (tree.final.json): no outgoing edges on this node. Incoming: `tuning-flow` uses -> `correctness-gates`;
  `runshare-inflight-cap` verified-by -> `correctness-gates`; `triton-config-pitfalls` related -> `correctness-gates`.
- Related nodes (not formal edges, for navigation): `sim-acceptance-waiver` (why gates are needed),
  `custom-ar-garble` and `best-stack-garble` (cases these gates caught), `garble-bisect-method` (what to do once a
  gate fails), `acceptance-measurement` (reading acceptance correctly), `runshare-inflight-cap` (the patch the burst
  smoke validated), `hicache-write-policy`, `pp-comm-overlap`, `tuning-flow` (step 1 and step 8 are these gates).

## How to run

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

## Result

All GLM-5.2, MI355X, SGLang PD with EAGLE MTP. "Ours" = our runs; "teammate" rows are second-hand (read from the
teammate's notes, not rerun by us). No gate result here is a throughput result; gates were single rounds unless
stated. Status uses: info (method evidence), fixed, open.

Our gates

| date | run (label explained) | config / shape | gate | result | status | evidence |
|---|---|---|---|---|---|---|
| 2026-09-18 | R03 (control: custom AR on, MTP on, real acceptance) | 1P1D P4D4 TP4/DP4 DPA, EAGLE 5/1/6, SGLang 0.5.19 | 16-identical rank test + accept probe | 0/16 coherent; accept len per rank 1.00/1.00/2.81/1.00 (the failing baseline's decode log read `accept len 1.25 / accept rate 0.05` vs a healthy ~3) | FAIL (bug found; fixed in R05) | experiment |
| 2026-09-18 | R04 (MTP off) | same | rank test | 16/16 | PASS | experiment |
| 2026-09-18 | R05 (decode `--disable-custom-all-reduce` only) | same | rank test + probe | 8/8; accept 2.89/3.05/2.87/2.86; nonce exact; ladder `1` / `1. ` / `1.  **Analyze the Request` | PASS (fixed) | experiment |
| 2026-09-18 | R06 (R05 + NextN fusion fix out) | same | rank test + probe | 8/8; accept min 2.55 | PASS | experiment |
| 2026-09-18 | R07 (custom AR on, AITER fusion off) | same | rank test | 0/16; accept 2.51/3.65/1.00/1.00 | FAIL | experiment |
| 2026-10-10 | KV checksum microbench | SGLang v0.5.21, same-node | `--disaggregation-enable-kv-checksum` cost | first call 13.2 s (JIT) per process; idle 2-5 ms/request (16k-128k tokens); up to ~200 ms when 200 ms full-GPU kernels run on the source GPU (microbench), synchronous on the scheduler thread | info (keep OFF for score runs) | experiment |
| 2026-10-12 | runshare v1 smoke #1 (decode in-flight KV cap 0.5) | same-node P4D4, v0.5.21 | burst 64 x ~69.4k tokens | 64/64 ok (max 178 s); kv_used max 0.25-0.30; 0 cap blocks: cap never exercised | info (smoke too small) | experiment |
| 2026-10-12 | runshare v1 smoke #2 | same | burst 64 x ~231k tokens | 64/64 ok, max latency 616 s; decode "pre-allocated usage" max 0.50 (= cap); rate-limited block-log counter 49,943 -> 74,474 (each line = 100 blocks); 0 faults | PASS (functional) | experiment |
| 2026-10-12 | runshare v2 smoke | same | burst 64 x ~231k tokens | 64/64 ok, max latency 616.1 s; usage max 0.42; anti-starvation stop engaged (waited 78-152 s); 26,799 block lines; 0 faults | PASS (functional) | experiment |
| 2026-10-14 | cx90 (pf90 config with the 3 simulate envs removed; pf90 = best same-node v0.5.21 config then, C48 21,859 A1 / 23,127 A2) | same-node P4D4, prefill mem 0.90, HiCache 450 GB write_through, chunk 8192, decode mem 0.95, max_running 96, EAGLE 5/1/6 | 23-test suite | 22/23; FAIL needle_128k_d10 sampled: finish=length, empty content, reasoning_tokens 4101 vs max_tokens 4096; first 256k prefill 470 s (cold cache) | PASS with budget artifact | experiment |
| 2026-10-14/15 | ofs0c (OffloaderV2 1/8 of MoE layers) | pf90 + offload | 23-test suite | 23/23 (needle_128k_d10 answered in 14.9 s) | PASS | experiment |
| 2026-10-15 | ofg3c (offload 1/3), ofg2c (offload 1/2) | pf90 + offload | 23-test suite | 23/23 each | PASS | experiment |
| 2026-10-15 | ofg4c (offload 1/4) | pf90 + offload | 23-test suite | 22/23; FAIL needle_128k_d50 sampled: finish=length, reasoning_tokens 4098 vs 4096 | PASS with budget artifact | experiment |
| 2026-10-22 | DCP4 decode PD, gate round pdBe-r5g (from the DCP kit we adopted) | same-node P4D4, decode TP4 + `--dcp-size 4`, graph on | math + passkey 8K/34K/96K, 5 requests | PASS | PASS (too small, see Watch out) | experiment (kit; run in another session, not rerun by us) |
| 2026-10-22 | E2 layout (decode DP2 x DCP2, PD, CUDA graph), 40-concurrent fresh-seed checks, sim off | same-node | check40 | garbled 3/200 (r2), 13/240 (r5), 27/320 (r6); eager gate 0/40 (one round); 5-request check 5/5 in all | open (known risk) | experiment (kit; run in another session, not rerun by us) |

Teammate gates (second-hand)

| date | run | shape | gate | result | status |
|---|---|---|---|---|---|
| 2026-09-24 | decode radix cache group B | P4D4 TP4/DP4 DPA, EAGLE 5/1/6, decode `--disable-custom-all-reduce` | full GSM8K 1319, real acceptance; threshold 0.9 | random few-shot strict 0.9682 / flexible 0.9704; fixed few-shot 0.9757 / 0.9765 | PASS |
| 2026-09-28 | B2 gate (decode radix, real acceptance) | PD, decode radix on | strict thinking-text equality cold/cold, then known answers | strict equality FAILED (wording differs cold vs cold); 24/24 known answers correct; D prefix-hit path confirmed | PASS on known answers |
| 2026-09-28 | B4 gate | PD, 8 prefill + 8 decode ranks | known answers covering all 8 P and 8 D ranks | 16/16 | PASS |
| 2026-10-08 | B4 realigned on another cluster | PD | answer_check, 136 requests | 0 transfer errors; 128 cross-rank requests 1 wrong; 2nd round 64/64 all with D prefix hit; all errors one question (record 396 answered 397), 3 of 11 tries, same- and cross-rank | PASS |
| 2026-10-12 | 3P1D r1 (JIT grouped top-k on) | P DP4 -> D DP8, affinity off | kv_gate (~40k / ~115k docs) | 0/48; 18-token prompts correct, 1.7k-2.7k ~40 % correct; first-token "Z" probability ~0.4 | FAIL -> fixed by `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0` |
| 2026-10-12 | 3P1D r2 (grouped top-k off) | same | kv_gate | easy 48/48; hard 38 correct + 10 other-record + 0 fabricated; the 95 % hard threshold had no baseline -> false FAIL -> gate split into two tiers | PASS (open: no known-good baseline on the same set) |
| 2026-10-15 | 3P1D HiCache check v1 | 3P1D | most-frequent-word probes | 5/16 first tokens changed, max logprob diff 3.28, but host read-back 0 (filler sized for 8 ranks, 12 present) | inconclusive (check design) |
| 2026-10-20 | 2P1D HiCache check v2 | 2P1D | unique pass-code probes, filler 1.6 x pools | write_through: 16/16, max diff 0.0005; write_back: 16/16, 0.0006; host read-back 557,056 tokens (100 %) | PASS |
| 2026-10-15 | aggregated TP4+DPA HiCache check | agg | same check | 16/16, max diff 0.0013, read-back 87 % of probe tokens | PASS |
| 2026-10-19 | aggregated TP4 + DP4 attention, v0.5.22 | agg | lm-eval GSM8K 200 at conc 64 vs conc 1 | conc 64: 0.74 / 0.69, 63 garbled; conc 1 (24 q): 0.958, 0 | FAIL (bug found) |
| 2026-10-19 | same, probe design | agg | garble probe 64 q burst vs 200 q continuous | burst: 7 empty answers; continuous: 60 garbled | method |
| 2026-10-20 | same, decode `--disable-custom-all-reduce` | agg v0.5.21 / v0.5.22 | garble probe 200 / 64 | 0.985 / 0 garbled; 0.975 / 0 | PASS (fixed) |
| 2026-10-20 | long-context probe sensitivity (unfixed baseline) | agg v0.5.22 | 128 x ~16k, conc 32 | needle 64/64, long-prefix GSM8K 63/64, 0 garbled: did NOT catch the custom-AR garble | method (probe insensitive to that bug) |
| 2026-10-27 | llr35 (our 47.9k stack; K3 MTP, PP4 prefill) at real acceptance | 4+4 PP4 + DPA4 | smoke + probe + long context | smoke 5/6; probe 0.945, garbled 10; needle 13/64; lm-eval GSM8K 0.9697 looked healthy | FAIL -> teammate's one-knob-removed bisect: main cause prefill `SGLANG_PP_COMM_OVERLAP=1` (removing it: smoke 6/6, probe 0.975 / 0 garbled); long context recovered only when prefill `--pp-async-batch-depth 1` was also removed (16/16, 15/16 on 16k x 32); mechanism: PP chunk-KV race, a non-final chunk sent before its forward completes (teammate code read + patch v3: 0 garbled, needle 64/64; second-hand; see `best-stack-garble`, `pp-comm-overlap`) |
| 2026-10-28 | E1 (eviction headroom) capped-pool gate, and control | 4+4 PP4, `--max-total-tokens 300000`, headroom 64K | gate_pass (2 long-context passes) | E1: long context clean (63/64, 62/63), probe 0.975 with 4 garbled; control (no E1): 4 garbled, 0.965; uncapped 1319-probe reference 0 garbled | open: bug present under the cap independent of E1 |

Noise / replicates: every gate above is one round (the rank tests were run twice with the fusion fix in and out).
The DP2 x DCP2 garble rates "are not separable from round-to-round variance" (kit notes). Temperature-0 text was
not reproducible run to run on this stack (cold/cold thinking text differed across DP ranks), so text equality is
not a usable differential signal; known answers are.

## Environment

See `items/env/environment.md`. Placeholder summary: <prefill-node> and <decode-node>, 8 x AMD MI355X each;
same-node 1P1D P4D4 (prefill GPU0-3, decode GPU4-7) or cross-node; ${IMAGE} (SGLang v0.5.19 / v0.5.21 / v0.5.22-based
ROCm 7.2 image + local patches; Mooncake with PR #4340); GLM-5.2 MXFP4 at ${MODEL_DIR}, fp8_e4m3 KV, EAGLE MTP;
OpenAI-compatible router in front of both legs.

## Watch out

- Simulated acceptance is not correctness. Never quote acceptance or text from a simulated stack as evidence of
  correctness; switch to simulation only after the gate passed on the same config.
- Small gates miss concurrency bugs. 5-request gates passed on a DCP config whose sibling layout garbled 3-27 times
  per 200-320 requests at 40-concurrent; GSM8K at concurrency 1 was 0.958 while concurrency 64 gave 63 garbled (teammate, aggregated deployment).
  Continuous arrival (200 q at 64 in flight) found 60 garbled where a 64 q burst showed 7 empty answers.
- Accuracy-only evals hide garble: lm-eval reads only `content`; a reasoning model that never closes its thinking
  gives an empty content with garbage in `reasoning_content`. lm-eval GSM8K 0.9697 coexisted with 10 garbled probe
  answers and needle 13/64 on llr35.
- finish_reason first: `length` with empty content and reasoning at the budget is a budget artifact (4096 too small
  at 128k), not a wrong answer.
- Human classification: an automatic classifier mis-scored truncated-but-correct replies (max_tokens 12) and ASCII
  word-salad. Dump every reply and read it.
- Idle-rank acceptance gauge reads 0.0: measure acceptance after load and only on ranks whose counters moved.
  `accept_length` and `accept_rate` are different metrics; the bar is on length.
- A probe must be able to fail: the 128 x 16k long-context probe at concurrency 32 passed the unfixed custom-AR
  baseline; the first HiCache check never reached the host path; the first runshare burst never reached the cap.
  Size the stress from the target condition and prove it fired (host read-back counter, cap log counter, usage gauge).
- Capped pools change behaviour: the 300K cap exposed 4 garbled answers also present in the control; a cap gate
  needs a same-cap control to attribute anything.
- KV checksum is synchronous on the scheduler thread (2-5 ms/request idle, up to ~200 ms when long kernels occupy the
  GPU in a microbench, 13.2 s JIT first call): validation runs only. It verifies transferred bytes, not decode math.
- Decode-only restarts: switching to simulated acceptance by restarting only the decode leg under a live
  prefill/router once produced "no content" errors in the DCP kit (cause not established); restart the full stack if
  anything looks off.
- Thresholds without a baseline cause false fails (95 % on the hard 115k set); calibrate on a known-good deployment.
- Gate the final stack too: the 48.2k stack (llr37 = the llr35 config at C104) was never gated itself; its llr35
  config garbles under real acceptance per the teammate's check (second-hand); the perf phase waived correctness
  (user decision 2026-10-28), so its numbers are not a publishable recipe.
- Open: the capped-pool garble (4 per 200) and the DP2 x DCP2 graph-mode garble have no established mechanism.

## Open directions

- Not tried / not isolated: a logit-level differential (对拍) against an unpatched build was planned for the 23-test
  suite and not run; the hard kv_gate set (~115k) has no known-good baseline; the capped-pool garble (4/200, present
  in the same-cap control) and the DP2 x DCP2 graph-mode garble (3/200-27/320) have no mechanism; llr37 itself was
  never gated; every gate is a single round, so garble rates below a few per 200 are not separable from variance.
- Could flip on another model/hardware (inference): the 2048-token DSA threshold, 8192/32768 chunk sizes, the 2.0
  accept-length bar and the literal-tag garble signature are GLM-5.2 values (older SGLang showed runaway repetition
  instead of tags); the custom-AR garble is ROCm/aiter-specific; a deterministic stack would make text equality usable
  where here it was not.
- If gating stalls the campaign: report a garble-free envelope separately (`best-stack-garble`: peak C88 44,245) and
  fix the race at its source rather than dropping the flag (`pp-comm-overlap` patch v3: 48,360 in one teammate run on another node pair, cost not isolated);
  `garble-bisect-method` for localisation; `tuning-flow` steps 1 and 8 for where gates sit.
- Cheap analysis before a costly gate round on a new model (labelled guidance from the GLM-5.2 cases):
  read the code the change touches with LSP/serena (KV checksum: `decode.py` verify path, v0.5.21 lines 3061-3115;
  PP chunk-KV send ordering in `prefill.py` for overlap/early-send changes; aiter `CustomAllreduce` graph-capture
  buffer registration for collective changes); search upstream issues/PRs for the flag name plus "garble"/"accuracy"
  (the evidence records no PR numbers for these GLM-5.2 bugs; the DSA DCP + PD rejection upstream is noted in
  `dcp-on-pd-enablement`); read the decode-log `accept len` series, per-rank `sglang:spec_accept_length`, the
  max_tokens 1/3/8 ladder and the 16-identical rank test first. A first-token-right-then-degenerate or rank-periodic
  failure there already localises to decode and makes a one-knob bisect the decisive next run (long probes add
  nothing); a clean cheap result does not clear concurrency-dependent garble (5-request gates passed a layout that
  garbled at 40 in flight), so the continuous-arrival probe stays; a probe that passes the known-bad baseline is not
  decisive and needs resizing before GPU hours go into it.

## Sub-items

### Smoke and acceptance probe (ours)
max_tokens 1/3/8 ladder on "What is 2+2? Answer with a single digit." (the R01 signature was `1` / `1!!` /
`1!!!!!!!`: first token right, every later one degenerate, which points at decode, not prefill), a 64-token arithmetic
target, a nonce echo, an idle `/metrics` snapshot (expected uninformative), 8 concurrent 400-token generations, a
loaded snapshot, and the decode-log `accept len: X, accept rate: Y` series as a second source. Verdict: degenerate
tail, nonce reproduced, min active accept length >= 2.0. A before/after variant wraps an AgentX run.

### 16-identical-request rank test (ours)
16 identical requests, T=0, max_tokens 12, through the router; replies dumped to one readable list. In R03 the mode
of wrongness alternated with period 4 = dp_size while all 16 were wrong: one shared cause surfaced as different
garbage per rank. Recorded as a clue, not a localisation; disabling custom AR removed it.

### 23-test long-context suite (ours; `items/code/correctness_tests.py`)
Smoke arith/primes/capital (greedy + sampled), needle 8k/32k/64k/128k/256k x depth 10/50/90 (sampled), 5-fact
~100k (greedy + sampled); deterministic filler (~12 tokens/sentence, seed 7); results.jsonl with content,
reasoning_content, usage, finish, latency. Not a quality benchmark. Gave 22/23-23/23 on the pf90 family; both FAILs
were reasoning exhausting max_tokens 4096.

### Built-in KV checksum
SGLang v0.5.21 `--disaggregation-enable-kv-checksum` (both legs): Adler-32 over all KV buffers plus the DSA state
of every request at the prefill's last chunk, verified on decode before use; mismatch -> error log + abort
(code read: disagg args and decode.py). Cost in the results table. Use on one validation run whenever the
transfer path or routing changes.

### Known-answer KV gate (teammate)
`kv_gate.py`: per-request unique registry documents ("Record j: city C; code Zdddd."), ~40k (several prefill chunks)
and ~115k tokens, T=0. Prefill DP4 -> decode DP8 with rank affinity off, so most transfers cross ranks. Wrong answers
split into other_record / fabricated / missing_prefix. Exit 0 with no HTTP errors, fabricated <= max (default 0),
accuracy >= min-correct (default 0.95). Pipeline: launch with real acceptance -> census of logs -> gate -> restart
decode only with simulated acceptance 3.61 -> smoke -> benchmark.

### HiCache round-trip check (teammate)
16 probes of ~40k tokens with a unique pass code stated at the start and asked at the end, thinking off,
max_tokens 1 (the token comes from prefill, so MTP simulation does not enter), top-5 logprobs; fillers totalling
1.6 x the sum of prefill `sglang:max_total_num_tokens`; re-ask with the same session ids (prefill session affinity
on). Pass: identical first tokens, top-1 logprob delta <= 0.1, evictions/backups during fill and host load-back
>= half the probe tokens; otherwise inconclusive (exit 2).

### Reasoning-aware garble probe (teammate)
`gsm8k_probe.py`: replays GSM8K prompts directly, T=0, max_tokens 16384; `garbled` = literal template tags in
content or reasoning (real special tokens are stripped by the parser, so a literal tag means broken decoding);
`runaway` = finish=length (a clean config showed 2-3 coherent over-deliberations). Older SGLang versions showed
runaway repetitions instead of tags, so runaway is the more general second indicator.

### 128 x 16k long-context probe (teammate)
`longctx_probe.py`: independent random filler per prompt (no shared prefix, every request beyond the 2048-token DSA
top-k threshold), half needle (4 access codes at random depth), half GSM8K after filler. Validates sparse selection
itself (needle 64/64 on every variant) but did not detect the concurrency garble at concurrency 32.

### Capped-pool gate (teammate)
Prefill `--max-total-tokens 300000` per stage, eviction headroom 64K (above a single 8K allocation, below the pool),
smoke + 200-prompt probe + two identical 16k x 128 long-context passes (the second reloads evicted prefixes from
host); verdict by `gate_pass.py` (smoke 6/6; probe garbled 0 and correct >= 0.955; needle >= 62/64; long-prefix
GSM8K >= 60/64; >= 2 passes). On failure, the same cap without the change runs automatically as control.

### Synthetic burst smoke for scheduler patches (ours)
`longprompt_burst.py URL 64 200000 16`: 64 concurrent prompts of distinct random words (no prefix caching) to push
decode in-flight KV over an admission cap. Compute the needed in-flight tokens first: 64 x ~69.4k never reached
0.5 of the pool; 64 x ~231k did (planning estimate ~0.75 in flight without the cap). Prove engagement from the
patch's own rate-limited log counter and the decode usage gauge. Functional only, says nothing about throughput;
during AgentX warm-up (max_tokens=1) the cap fired ~2.6 M times in 14 min, benign.

## Sources

- pack-up mtp-garbled-decode-rootcause (2026-09-18): README (symptom, result table), REPRODUCE (rank test),
  notes §6, results/README (how coherence was counted), results/matrix.csv, scripts/probe.
- pack-up agentx-c40-realacc (2026-09-18): scripts/collect_accept.
- pack-up v0521-1p1d-agentx-c44 (2026-10-12): working process R034, R038 (KV checksum).
- pack-up v0521-decode-transfer-kvcap (2026-10-13): notes §3; pack-up v0521-cap-c44c48: tools/longprompt_burst.
- pack-up v0521-prefill-mem-hicache-policy (2026-10-14): working process TB5, TB6, TB7.
- pack-up v0521-c48-followups (2026-10-15): README (cx90), notes §5, scripts/correctness_tests.
- pack-up v0521-offloaderv2 (2026-10-15): README "Result at a glance"; offloaderv2-burst ledger poll 2026-10-15 03:14.
- pack-up dcp4-pd (2026-10-22): RUN_BEST_DCP §6-7, notes §11, §14.
- Teammate notes (second-hand): router-capacity campaign b2/b4 gate results (2026-09-28); b4 realignment result
  (2026-10-08); decode-kv-aware MTP radix gate results (2026-09-24); 3P1D TP4/TP8 v0.5.21 README/RESULT/REVIEW and
  status 10-15 (kv_gate, hicache_check); 2P1D v0.5.21 result §2.6; aggregated TP4/DPA a3 HiCache check; mixed v0.5.22
  correctness study (garble probe, long-context probe); prefill-opt 2026-10-27 README (llr35 real-acceptance check,
  10-28 updates), config site-llr35-v3-cap300k-gate / evict-gate, scripts quick_correct and gate_pass.
