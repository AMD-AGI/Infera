# Case: the 48k stack garbles under real acceptance

## Purpose

This is a correctness case study, not a throughput lever. The best GLM-5.2 PD-AgentX stack was built one variable at
a time under **simulated** MTP acceptance. It reached 48,204 tok/s/GPU (llr37 = the best-stack run: C104, mean of 3).
With **real** acceptance the same stack produced garbled text. A teammate's 200-prompt GSM8K probe had 10 garbled
answers. The long-context needle test passed 13/64 at 16k and 2/16 at ~86k tokens, against 64/64 on a clean config.

The case covers:
- how the corruption was found;
- how the bisect ran and why its first round was partly masked;
- what the "correct settings" cost in throughput;
- which hypothesis was rejected and which fix was confirmed.

It applies to any PD-disaggregated deployment whose prefill uses pipeline parallelism (PP) with chunked prefill, and
whose KV is shipped by an out-of-stream transfer engine (Mooncake RDMA here). It also applies, more generally, to any
perf stack accumulated under a correctness waiver.

Transferability: **[agnostic lesson]**. The specific race is [agnostic SGLang PP + PD]. The custom all-reduce and
fused-flag details are ROCm/aiter specific.

Takeaway for a new model:
1. Throughput flags that "win" under simulated acceptance can each be a silent-corruption source. Simulated
   acceptance forces the accept count and never looks at content, and lm-eval GSM8K (last-number extraction, 0.9697)
   did not see this corruption either.
2. Run a real-acceptance gate on the accumulated stack periodically. The gate must include prompts **longer than the
   prefill chunk size**: here only multi-chunk prompts broke.
3. Bisect in rounds. First remove the dominant cause, then re-test the other suspects on the cleaned base.
4. Measure the safe configuration alongside the fast one, so the price of each unsafe flag is known. Here the price
   was -14.4 % at C104, and the safe stack was unstable.
5. Here the root cause turned out to be a missing stream-ordering gate, not the flags themselves (second-hand:
   teammate code read + add-back and patch experiments). The flags
   (`SGLANG_PP_COMM_OVERLAP=1`, `--pp-async-batch-depth 1`) only let the CPU run ahead of the GPU. A 2-hunk patch
   ("v3") restored correctness (second-hand); its throughput cost is unmeasured (one teammate run of 48,360 on another
   node pair vs our 48,408 without v3; no same-node A/B).

## Tree position

- Parent handoff: `correctness` (Correctness under performance tuning). Ancestors: `correctness` -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no tree node of their own):
  - detection: what the probe showed and what missed it;
  - bisect rounds 1-2, add-back tests, and the masking pitfall;
  - the rejected proxy-tensor-lifetime hypothesis (patches v1/v2);
  - the confirmed chunk-KV race and patch v3 (summary; the patch itself lives in `pp-comm-overlap`);
  - the garble-free throughput envelope (llr44-llr48);
  - the decode custom all-reduce contribution and its cost;
  - the kit fused-flag garbage on a single server;
  - residual open garbles.
- Cross-links (edges from tree.final.json):
  - `caused-by -> pp-comm-overlap`: the main cause. That handoff carries the v3 patch (`items/code/pp-chunk-wait.patch`).
  - `related -> transfer-timeouts`: 1800 s KVPoll.WaitingForInput timeouts rose on the garble-free stack.
- Incoming links:
  - `pp-comm-overlap` has `causes -> best-stack-garble`;
  - `pp-async-batch-depth` has `hazard -> best-stack-garble` (the second cause, same race);
  - `transfer-timeouts` has `related -> best-stack-garble`;
  - `case-llrepro-48k` has `exercised -> best-stack-garble`;
  - `case-best-stack-llr37` has `caveat -> best-stack-garble`.
- Related siblings: `sim-acceptance-waiver` (why it was hidden), `correctness-gates` (the gate set to run),
  `custom-ar-garble` (an earlier, different custom all-reduce garble case), `garble-bisect-method`.

## How to run

This is a diagnostic procedure for a new model's perf stack. `items/command` holds the commands. The steps below are
guidance and a minimum bar, not a checklist to polish: scale the gate to what the stack changed. The parts that
protect correctness (real acceptance, prompts longer than the chunk) are the ones not to skip.

Knobs that mattered here (all on the GLM-5.2 stack):

| knob | leg | role in this case |
|---|---|---|
| `SGLANG_PP_COMM_OVERLAP=1` (env) | prefill | main cause of round 1; exposes the chunk-KV race |
| `--pp-async-batch-depth 1` | prefill | second cause (long contexts); exposes the same race |
| `--chunked-prefill-size 8192` (PP4 chunk) | prefill | only prompts above one chunk (or split by batching) break |
| custom all-reduce (`--disable-custom-all-reduce` removed; kit hook `DECODE_CUSTOM_AR=1`) | decode | short-prompt garbles 7 -> 1 when off (round 1); not reproduced at 1319 prompts |
| `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` | both legs (kit default; the single-server garbage test was on a decode-style TP4/DP4 server) | garbage on a single TP4/DP4 server together with custom AR; not isolated |
| `SGLANG_SIMULATE_ACC_LEN` (2.99 at K3) | decode | must be UNSET for any correctness run |
| patch v3 (`disaggregation/prefill.py`, 2 hunks) | prefill | the fix; see `pp-comm-overlap` |

Procedure:

0. **Analyse before spending deployments (a bisect costs one fresh deployment per variant).** For every flag the
   stack added under simulated acceptance, ask whether it changes when the CPU issues work relative to the GPU
   (comm overlap, async depth, overlap schedule) or which kernel/all-reduce path runs. Then read the code paths and
   upstream items listed in "Open directions" (cheap analysis). A code read that shows an out-of-stream reader with
   no stream event on a path the flag enables names a hypothesis; the gate in step 1 then discriminates it.
1. **Gate the stack under real acceptance.** Unset the simulated-acceptance env (a correctness requirement), deploy
   the exact perf stack, and run what fits the stack; the teammate's gate was:
   - smoke, including a cold long-prefix request and a cached repeat of it;
   - a 200-prompt GSM8K probe at concurrency 64 that flags garbled text and runaway-to-max-tokens;
   - long-context needle + long-prefix GSM8K at 16k (x128 or x32) and ~100k (x32), at concurrency 32 (keep some
     prompts longer than the prefill chunk: only those broke here);
   - for rare events, the 1319-prompt probe and a "bad start" check (text corrupt right after the first token).

   Pass rule used by the teammate's gate (a GLM-5.2 reference point, not a universal threshold): smoke 6/6, probe
   garbled 0 and accuracy >= 0.955, each long-context pass garbled 0 with needle >= 62/64 and long-prefix GSM8K >= 60/64.
2. **Read the signature before bisecting.** Here: cold long prefix wrong but the cached repeat right; short prompts
   fine; multi-chunk prompts wrong; reproducible at concurrency 1; text readable at first, then context details lost.
   This points to freshly computed prefill KV for chunked prompts, not to a request-mixing race. A clear signature
   plus the step-0 code read may let you go straight to add-back (step 5) instead of a full bisect.
3. **Round 1: remove one item at a time from the failing stack.** Disabling host cache (HiCache) in all variants
   made teardown fast here. A "ref" variant that should still fail tells you the shortened setup still reproduces.
4. **Round 2: re-base on the stack minus the dominant cause, then remove one item at a time again.** Items that
   showed "no change" in round 1 are not cleared: the dominant fault masked them.
5. **Confirm by add-back.** Add the suspect alone to a known-clean config. Here both causes broke a clean K3/K5
   config on their own.
6. **Test mechanism hypotheses with minimal patches.** Drop a hypothesis when the symptom persists (v1/v2 here).
   Then gate the full stack with the fix.
7. **Price the safe settings.** Run the stack with the unsafe flags removed at the operating concurrency and in a
   short concurrency sweep. Count the 1800 s transfer timeouts in every run.

Decision rule (correctness, so these are firm):
- Keep a flag in a recipe when the full stack plus that flag passes the gate.
- If a fix exists (here v3), keep the flag together with the fix.
- Report the fast number alongside its correctness status.

## Result

All throughput numbers use simulated acceptance 2.99 (EAGLE K3 3/1/4) and the AgentX 3600 s score
(total tok/s per GPU over 8 GPUs). The 4+4 shape is PP4 x TP1 prefill (chunk 8192, async depth 1) -> TP4/DP4
DP-attention decode, cross-node. Run-to-run noise: llr37 x3 spread +-1 % (48,713 / 48,103 / 47,795). The
garble-free settings were much noisier: llr45 vs llr45r differed by -10 %.

### Detection (second-hand: teammate, real acceptance, llr35 stack on a different node pair, 2026-10-27)

llr35 = the stack one step before llr37; same config at C96. The correctness probes do not depend on C.

| check | llr35 (unpatched) | previously verified clean configs |
|---|---|---|
| smoke | 5/6: `long_prefix_cold` garbled, the same prefix as `long_prefix_repeat` correct | 6/6 |
| lm-eval GSM8K strict / flexible | 0.9697 / 0.9712 (did not detect it) | 0.966-0.968 |
| 200-prompt probe (conc 64) | 0.945, **10 garbled**, 10 hit max tokens | 0.980-0.985, 0 garbled |
| 16k x 128 (median prompt ~13.9k) | needle **13/64**, long-prefix GSM8K **1/64** | 64/64, 62-63/64 |
| 100k x 32 (median ~86k) | needle **2/16**, long-prefix GSM8K **1/16** | not run |

### Bisect (second-hand; every variant = one fresh deployment, HiCache off; probe = correct / garbled / max-tokens; long-context 16k x 32 = needle / long-prefix GSM8K)

Round 1 (base = llr35):

| variant (llr35 minus one item) | smoke cold prefix | 200 probe | 16k x 32 |
|---|---|---|---|
| ref (HiCache off only; must still fail) | garbled | 0.945 / 7 / 10 | 2/16 / 1/16 |
| no-kf (kernel overlay off) | garbled | 0.945 / 7 / 10 | 2/16 / 1/16 |
| no-car (decode custom AR off) | garbled | 0.960 / 1 / 6 | 3/16 / 0/16 |
| no-fp8draft | garbled | 0.950 / 4 / 9 | 2/16 / 0/16 |
| k5 (EAGLE 5/1/6 both legs) | garbled; smoke 3/6 | 0.730 / 17 / 49 | 3/16 / 2/16 |
| no-idxshare | garbled | 0.945 / 3 / 7 | 3/16 / 0/16 |
| **no-ppcomm (prefill overlap off)** | **correct, smoke 6/6** | **0.975 / 0 / 3** | 2/16 / 3/16 |

Round 2 (base = llr35 minus PP comm overlap):

| variant | smoke | 200 probe | 16k x 32 |
|---|---|---|---|
| clean-k5 (kit default recipe) | 6/6 | 0.990 / 0 | 16/16 / 16/16 |
| clean-k3 | 6/6 | 0.985 / 0 | 16/16 / 15/16 |
| no-car | 6/6 | 0.970 / 1 / 5 | 3/16 / 2/16 |
| no-kf | 6/6 | 0.935 / 6 / 12 | 4/16 / 1/16 |
| no-gemmcsv | 6/6 | 0.985 / 0 / 3 | 2/16 / 2/16 |
| no-idxshare | 6/6 | 0.935 / 6 / 7 | 6/16 / 2/16 |
| **no-async (prefill `--pp-async-batch-depth 1` removed)** | 6/6 | 0.975 / 3 / 3 | **16/16 / 15/16** |
| no-fp8draft | 6/6 | 0.980 / 0 / 3 | 5/16 / 2/16 |
| no-decodeknobs (mem 0.92, no stream-interval 30, no CLIP 8) | 6/6 | 0.950 / 5 / 9 | 1/16 / 3/16 |

Add-back and mechanism tests (200 probe = correct / garbled; long-context = needle / long-prefix GSM8K):

| variant | smoke cold prefix | 200 probe | long context |
|---|---|---|---|
| clean-k3 + async (only async added) | - | 0.990 / 0 | 16k: 2/16 / 2/16 |
| clean-k5 + async | - | - | 16k: 2/16 / 0/16; at concurrency 1 (16k x 8): 0/8 |
| clean-k3 + PP comm overlap (only overlap added) | fail (5/6) | 0.970 / 0 | 16k: 2/16 / 1/16 |
| + patch v1 (receiver `record_stream(forward_stream)`) | fail (5/6) | 0.960 / 1 | 16k: 3/16 / 0/16 |
| + patch v2 (v1 + sender `record_stream(comm stream)`) | fail (5/6) | 0.965 / 0 | 16k: 1/16 / 0/16 |
| clean-k5 + async + v1 | 6/6 | 0.970 / 0 | 16k: 3/16 / 1/16 |
| clean-k5 + async + v2 | 6/6 | 0.980 / 1 | 16k: 5/16 / 2/16 |
| clean-k5 + async, chunk 16384 | - | 0.965 / 1 | 13.9k: 9/16 / 4/16; ~26k: 0/8 / 5/8 |
| **clean-k5 + async + v3 (chunk 8192)** | - | **0.980 / 0** | 13.9k: **16/16 / 15/16**; ~26k: **8/8 / 8/8** |
| **clean-k3 + PP comm overlap + v3** | **6/6** | **0.980 / 0** | 13.9k: **16/16 / 15/16**; ~26k: **8/8 / 8/8** |
| b3 = llr35 minus overlap, async, custom AR (1319 probe) | 6/6 | 0.967 / 0, bad-start 0 | 16k x 32: 16/16 / 16/16 |

Final gate (1319 probe = correct / garbled / bad-start):

| config | smoke | 1319 probe | 16k x 128 | 100k x 32 |
|---|---|---|---|---|
| **full llr35 + v3** (HiCache, overlap, async, custom AR, all decode options) | 6/6 | **0.972 / 0 / 0** (1 flag = false positive on a name) | **64/64 / 63/64** | **16/16 / 16/16** |
| b3 + custom AR (no patch) | 6/6 | 0.970 / 1 / 0 | 16/16 / 16/16 (16k x 32) | - |
| control: llr35 unpatched | 5/6 | 0.945 (200) / 10 | 13/64 / 1/64 | 2/16 / 1/16 |

### Throughput of the safe settings (own experiments, simulated acceptance, 2026-10-27/28)

"Garble-free settings" = prefill `SGLANG_PP_COMM_OVERLAP` unset + decode custom AR off. These runs still had
`--pp-async-batch-depth 1`; see Watch out.

| run | settings | C | tok/s/GPU | reference | delta | qps | TTFT p50 s | 1800 s timeouts | status |
|---|---|---|---|---|---|---|---|---|---|
| llr37 / llr37r / llr37r2 | both on (best stack) | 104 | 48,713 / 48,103 / 47,795, mean 48,204 | - | - | 3.21 | 6.0 | 3 / 4 / 2 | reference |
| llr44 | overlap off only | 104 | 41,457 | 48,408 (llr37/llr37r mean) | -14.4 % | 2.853 | 9.2 | 12 | info (single) |
| llr45 | both off | 104 | 42,186 | 41,457 (llr44) | +1.8 % (inside spread) | 2.896 | 7.6 | 14 | info |
| llr45r | both off, replicate | 104 | 37,919 | 42,186 (llr45) | -10 % | 2.639 | 11.3 | 17 | info |
| llr46 | both off | 96 | 42,543 | 42,186 (llr45) | +0.8 % | 2.831 | 5.9 | 5 | info |
| llr48 | both off | 88 | **44,245** | 48,204 | -8.2 % (computed) | 2.947 | 4.8 | 1 | best garble-free, single run |
| llr47 | both off | 112 | 39,475 | 42,186 (llr45) | -6.4 % | 2.744 | 11.8 | 21 | rejected |
| llr49 / llr48r | C80 / C88 replicate | - | cancelled | - | - | - | - | - | void (perf phase, user 10-28) |
| llr37 + v3 (teammate, other node pair) | full stack + v3 | 104 | 48,360 | 48,408 | -0.1 % | 3.206 | 6.23 | - | second-hand; 11,624 requests, 0 errors |

Stage readings:
- llr44 vs llr37: prefill PP0 batches 1.93 -> 1.61/s; TTFT p50 6.3 -> 9.2 s; decode running per rank 12 -> 10;
  prealloc-wait fraction 0.60 -> 0.84; transfer-req 5.6 -> 7.6. The same flag gave only +1.7 % at C80 when it was
  adopted (llr21, mean of 3). Why the C104 cost is so much larger was not measured.
- llr45 (custom AR off): decode step p50 40.5 -> 43.4 ms (+7 %), but the score did not drop, because the prefill
  binds (PP0 1.64 batches/s).
- llr45r: prefill bootstrap-req mean 15.7 (llr45 8.9), KV transfer p90 8.3 s.

Evidence class: detection, bisect and v3 are **second-hand** (teammate experiments + teammate code read). Throughput
of the safe settings is **experiment** (own). Both kinds of claim are single runs unless stated.

## Environment

See `items/env/environment.md`. In short:
- 2 nodes x 8 MI355X; 4 GPUs used per node. `<prefill-node>` runs PP4 x TP1, `<decode-node>` runs TP4/DP4
  DP-attention. Mooncake RDMA over 8 NICs.
- `${IMAGE}` = SGLang v0.5.22-based ROCm image + local patches. GLM-5.2 MXFP4 model, KV fp8_e4m3.
- The teammate's correctness and v3 runs used the same kit and image on a different node pair (`<node-C> -> <node-D>`).

## Watch out

- **Simulated acceptance hid everything.** Every number of the 48k stack is a timing-only number. lm-eval GSM8K
  (0.9697) also missed the corruption: it extracts only the last number. Use a garble-aware probe and long-context
  needle tests.
- **The "garble-free" envelope is not proven correct.** llr44-llr48 removed overlap and custom AR but kept
  `--pp-async-batch-depth 1` (site files, read). The teammate's round 2 showed that async alone breaks
  long-context prompts (clean-k3 + async: needle 2/16). So 37.9-44.2k is the price of "two flags off", not of a
  correct stack (inference from site file + second-hand result). No real-acceptance gate was run on llr44-48.
- **Masking.** In round 1, KF, FP8 draft and index_share showed "no change". They were tested with the dominant
  fault still present, so that does not clear them. Clear suspects only on a base without the dominant fault.
- **Add-back of a single flag can look clean on short prompts.** clean-k3 + async: probe 0.990 / 0 garbled, yet
  needle 2/16. Gates must include prompts longer than the prefill chunk; concurrent short prompts can also be split
  across chunks by batching.
- **Custom all-reduce and the "bad start" signature.** Bad start = text corrupt right after the first token, e.g.
  "Theedb7..." or "Therenzcaff1:"; the final answer was often still right, so the probe's garbled flag missed it. On 200 prompts it appeared only in variants with decode custom AR on (up to 6 per run). On 1319 prompts
  it did not reproduce (b3 + custom AR 0, full llr35 + v3 0). The teammate inferred, without separate proof, that it
  is the same race and that the custom-AR association was sampling noise. A 1-3 % event cannot be resolved with 200
  prompts.
- **Fused flags (open, not isolated).** On a single TP4/DP4 server (`<tuning-node>`), kit decode flags
  `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` together with custom AR gave garbage output (bf16 and
  MXFP4 draft). Without them and with `--disable-custom-all-reduce`, output was sane. The kit passes both flags on
  every e2e run (kit worker script, read), and the full llr35 + v3 PD stack passed the teammate's gate with them. The
  single-server result was not re-examined. Validate inherited fusion flags on your own image.
- **Residual garbles under a capped pool (open, second-hand).** With v3 and the prefill device pool capped at 300k
  tokens per stage, a 200-prompt probe still had 4 garbled answers (first word right, then corrupt). The control
  without the teammate's eviction change had the same count, at different prompt indices. The uncapped v3 reference
  had 0 of 1319. One candidate under test is the early send of cached-prefix pages
  (`SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=0`); the result was not available at writing.
- **Safe settings were unstable.** Run-to-run variation was -10 % (42,186 vs 37,919). Timeouts were more frequent
  with overlap off: 5-21 per run at C96-C112 (1 at C88), vs 2-4 with it on at C104. The correlation is measured; the prefill-side cause is not.
- **KV checksum does not work across PP -> TP.** `--disaggregation-enable-kv-checksum` (Adler-32, prefill computes,
  decode compares) false-aborts everything with PP4 prefill -> TP4 decode, because each prefill stage hashes only
  its own layers (teammate code read). Per-layer checksums would need a patch.
- **Single runs.** Every row of the safe-settings table except llr37 x3 is a single run. Correctness probes are
  single deployments too.

## Open directions

GLM-5.2 results here are priors, not rules.
- **Not tried / not isolated:** the fused-flag garbage (`--enable-fused-qk-norm-rope` vs `--enable-aiter-allreduce-fusion`
  vs custom AR) on a single server; the 4/200 residual garbles with a 300k-token capped prefill pool (candidate: early
  send of cached-prefix pages, untested at writing); the "bad start" link to custom AR (200 vs 1319 prompts disagree);
  a real-acceptance gate and replicates of the "garble-free" envelope (llr44-48 kept async depth 1); own replicates of
  llr37 + v3 (48,360 is one teammate run on another node pair); why overlap cost -14.4 % at C104 but gained only +1.7 %
  at C80; the cause of the extra 1800 s timeouts with overlap off; a per-layer KV checksum for PP -> TP.
- **When the conclusion could flip (inference):** the race needs a PP prefill, chunked prompts longer than one chunk,
  an out-of-stream KV reader (Mooncake RDMA) and a flag that lets the CPU run ahead. Without one of these (non-PP
  prefill on the overlap path, which records the wait event; prompts within one chunk; an engine version that
  already gates PP chunk sends) the garble may not appear. The price of the safe flags depends on whether prefill binds.
- **If this lever stalls** (no portable fix, flags must stay off, prefill becomes binding as in llr44: PP0 1.93 -> 1.61
  batches/s): add prefill capacity structurally rather than re-tuning flags: `shape-pd-ratio-instances` (2P1D won above
  ~C88 for a teammate; P:D > 1 and DEP decode untested here), `pp-lockstep-bubbles` (decouple the PP ring, open),
  `async-cpu-tier`, other shapes in `deployment-shape`. Use `correctness-gates` for the gate set.
- **Cheap analysis before a GPU run on a new model:** read `disaggregation/prefill.py` `process_prefill_chunk`,
  `send_kv_chunk` and `maybe_send_cached_prefix_chunk` (LSP/serena) and check whether a stream event on the stream
  that writes the KV (`forward_stream` under PP) precedes every non-final chunk send, and whether it is gated on
  `enable_overlap` only; check what `SGLANG_PP_COMM_OVERLAP` / `--pp-async-batch-depth` remove from the CPU blocking.
  Search upstream (`gh search prs/issues` for PP chunked-prefill KV send / wait event in sglang; sglang PR #15545,
  closed unmerged, is the proxy-lifetime idea rejected here). Read the smoke signature (cold vs cached long prefix)
  and needle pass rate by prompt length vs chunk size. If the code already orders the send after the forward, a
  single gate run suffices and the bisect is unnecessary; if it does not, a long-context add-back at concurrency 1
  (a few 16k prompts) is decisive.

## Mechanism (evidenced)

This section is a second-hand code read plus experiments by a teammate. The own code read is in the
`pp-comm-overlap` handoff.

1. `process_prefill_chunk` (`disaggregation/prefill.py`) runs in a PP prefill with the overlap schedule off (the
   prefill ran `--disable-overlap-schedule`; the own code read in `pp-comm-overlap` finds it forced off for pp > 1). For a request still being chunked, it immediately calls `send_kv_chunk` for the chunk just
   launched.
2. The Mooncake transfer worker reads device memory outside any CUDA stream.
3. The overlap path records a wait event for this (Infera's non-final chunk wait event, and the event in
   `maybe_send_cached_prefix_chunk`), but only when `enable_overlap` is set. PP launches on `forward_stream` and is
   not covered.
4. The default config worked only because the CPU blocks on PP send/recv every round and so never runs far ahead
   of the GPU. `--pp-async-batch-depth 1` and `SGLANG_PP_COMM_OVERLAP=1` both remove that blocking. The non-final
   chunk is then RDMA-read before its forward has written the KV.
5. This matches every symptom: only multi-chunk prompts break, it reproduces at concurrency 1, and the first chunk's
   context is lost. It also matches the effect of chunk 16384: 13.9k prompts mostly pass, ~26k prompts still fail.
6. Patch v3 records an event on `forward_stream` before sending a middle chunk under PP, and also enables the
   existing cached-prefix early-send event under PP. That fixed both causes.
7. Rejected: the PP proxy-tensor lifetime / allocator cross-stream reuse hypothesis, modelled on sglang PR #15545
   (closed unmerged). Patches v1/v2 did not fix either cause.

## Sources

- Teammate notes "prefill-opt 2026-10-27", sections: llr35 long-context garbles; bisect rounds 1-2; add-back and
  patch tests; new mechanism hypothesis; final results; 10-27 evening (llr37 + v3 = 48,360); 10-28 morning updates
  (capped-pool gate).
- Teammate bisect configs `site-bis*.env`, `site-llr35-4p4.env`, `site-llr35-v3.env`, patch `pp-chunk-wait.patch`,
  script `quick_correct.sh`.
- Pack-up llrepro-garblefree-sweep (2026-10-28): README Part 2, analysis/transfer_timeouts, sites llr44-llr49, kit
  worker script.
- OPT_LEDGER rows A-44, A-45, A-45r, A-46, A-47, A-48, A-37r2, A-49, A-48r, section F; tuning-node correctness note
  (A2).
- Patch inventory 2026-10-27, INDEX section 0 "Read this first - correctness"; config_findings correctness warning.
- Pack-up llrepro-k3-mtp (2026-10-26), README "Correctness note".
