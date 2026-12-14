# index_share_for_mtp_iteration (reuse DSA top-k across draft steps)

## Purpose

`index_share_for_mtp_iteration` is a **model-config** switch (set in the checkpoint `config.json`, overridable with
`--json-model-override-args`) of SGLang's DeepSeek-Sparse-Attention (DSA) models. With it on, the sparse-attention
"lightning indexer" top-k selection (the `index_topk = 2048` KV positions each query attends to) is computed once at
draft extend and **reused across the in-loop MTP / EAGLE draft-decode steps** instead of being recomputed at every
draft step. It is a decode-step compute lever for a model that has BOTH a sparse-attention indexer AND a multi-step
draft. It also changes the PD metadata wire format, so it is a PD configuration item, not only a decode knob.

Transferability: **[arch:DSA+MTP]** for the lever itself (any model with a per-token sparse-attention selector and a
multi-step speculative draft); the "PD-payload model flags must match on both legs" and "know what a workaround
override silently changed" lessons are **[agnostic PD]**.

Takeaway for a new model: on GLM-5.2 the checkpoint default was ON, but it was overridden OFF for weeks as a
fault/garble workaround. Its measured value is small: +0.9 % score and TPOT -3.4 % (20.5 -> 19.8 ms) on the 4+4
PP4 prefill + DP-attention decode kit at C80 (single run, kept); neutral (within 1 %, inside noise) on a same-node
TP4/DP4 stack at C56, on a DCP decode microbenchmark (<= 0.6 ms/step) and in a teammate's aggregated run. It only
became usable after an unrelated-looking decode bug (an eager IDLE DP-padding draft step reading stale indexer
metadata, which made a top-k kernel over-read and fault) was fixed — see the `index-share-maf` case. For a new
model: find out what the checkpoint default is, which value your launcher really passes (both legs), whether any
earlier workaround forced it, and then A/B it once the stack is stable for hours; expect a few percent of decode step
at most, because the target verify still runs its own selection and the saving is limited to
`speculative_num_steps - 1` indexer calls per verify cycle.

## Tree position

- Parent handoff: `spec-decoding` (Speculative decoding (EAGLE / NextN MTP)).
- Ancestors: `spec-decoding` -> `root`.
- Child handoffs: none.
- Sub-items covered inline (no tree node of their own): the v0.5.19 "index_share=false" fault/garble workaround and
  its cost; the PD wire-schema coupling (must match on both legs); the v0.5.21 protocol-mismatch mis-classification
  (e2d); behaviour under a DCP decode; the teammate's aggregated A/B; interaction with `SGLANG_DSA_FUSE_TOPK`;
  seedless PD requests forcing an eager draft step. See "Sub-items".
- Cross-links (edges from tree.final.json):
  - `unblocked-by -> index-share-maf` (the decode memory access fault with the flag ON; root cause and additive fix
    live in that case handoff; upstream it is sglang #45156, open; our #45483 was closed as its duplicate on 2026-10-27).
- Incoming links: `index-share-maf` has `unblocks -> index-share-for-mtp`; `model-intake` has
  `related -> index-share-for-mtp`. Related siblings (not edges): `prefill-mtp-seed` (prefill must carry the decode's
  EAGLE flags), `mtp-depth` (K3 halves the number of draft steps the flag can save), `fused-indexer` /
  `topk-v2-gating` (other indexer knobs), `idle-padding-rank-faults`.

## How to run

Knobs:

| knob | value | where | note |
|---|---|---|---|
| `--json-model-override-args '{"index_share_for_mtp_iteration":true}'` | true / false | prefill AND decode | identical on both legs (wire schema); passing `'{}'` keeps the checkpoint default (true for GLM-5.2) |
| `--speculative-eagle-topk 1` | 1 | decode (and prefill in kits that run EAGLE there) | the share is gated on topk == 1 (code read) |
| `--speculative-num-steps` | K | both | saving = K - 1 indexer selections per verify cycle (4 at K5, 2 at K3; arithmetic from the code read) |
| idle draft backend init fix (local patch; upstream sglang #45156, open; our #45483 was closed as its duplicate on 2026-10-27) | applied | decode image | required on the SGLang v0.5.21 image used here; see `index-share-maf` |

Procedure (one variable vs a stated reference; `items/command` shows the commands). The steps are guidance and a
minimum bar, not a checklist to polish; skip what does not apply to your stack. Steps 2, 4 and 6 protect correctness
and stability and are worth keeping.

0. Analyse before spending GPU hours (see "Open directions" for the code paths, upstream PRs and metrics): estimate
   the indexer share of a draft step from a decode trace and read the share / idle-draft code paths of your engine
   version. Run the A/B only if that analysis leaves the outcome open.
1. Read the checkpoint default: `grep index_share "${MODEL_DIR}/config.json"`. Then grep your launcher for every
   `--json-model-override-args` (kits and harnesses hard-set it; the teammate's kit had `false` in its worker script,
   our harness hard-set it in its base config). Later flags win when the flag is appended.
2. Make prefill and decode identical. A mismatch changes the size of the per-request DSA seed field in the PD metadata
   buffers (code read). In a parallel DCP effort one round (pdE2-r4) aborted on this knob because the harness hard-set it in its base config (source note; the abort mechanism was not written down).
3. Prove the live value from the **running engine**, not from `AutoConfig.from_pretrained` (that reads only the
   checkpoint `config.json` and ignores the override). Read `json_model_override_args` from the server-info dump /
   `/get_server_info` or the server_args line in each leg's log. There is no other runtime observable: no log line
   prints the seed width, and Mooncake registration counts did not differ in a true/false A/B.
4. Stability first: with the flag ON, run at least one full-length load (the GLM-5.2 fault came 23-100 min into
   load, and once at 1 h 26 m); grep the decode log for `Memory access fault`. On a DP-attention decode, test with
   idle/padded DP ranks present (uneven per-rank load), because that is where the fault lived.
5. Perf A/B at the operating concurrency, same protocol on both arms (fresh vs fresh or warm vs warm; on v0.5.21 a
   fresh first run scored ~10 % lower than a warm one). Read: AgentX score (tok/s/GPU), TPOT / ITL, decode step
   median at matched running batch (busiest rank), qps, ISL of the mix.
6. Correctness with REAL acceptance (no `SGLANG_SIMULATE_ACC_LEN`): the flag touches the sparse path, so prompts must
   exceed `index_topk` (2048 for GLM-5.2; shorter contexts never take the sparse selection). Use a long-context
   needle + long-prefix GSM8K probe (e.g. 128 requests x ~16k tokens at concurrency 32) plus GSM8K at concurrency 64.
7. Decision rule (a suggestion): keep ON if it runs a full load without a fault, the long-context probe is at the OFF
   level, and TPOT / step time does not get worse (the score gain will usually be inside the noise band; TPOT and step
   medians are the cleaner signal). Keep it identical on both legs. If it faults and you ship OFF, record OFF as a
   workaround together with the test that would close it.

## Result

Scores are AgentX total tok/s per GPU over all GPUs of the deployment (8 GPUs unless noted), 3600 s, simulated
acceptance unless noted (3.61 at EAGLE 5/1/6). Simulated acceptance makes these **timing-only** numbers; they say
nothing about correctness. Run labels are internal ids, explained in the table.

| run (label = meaning) | stack / shape | conc | reference | value | delta | status | evidence | date |
|---|---|---|---|---|---|---|---|---|
| llr1 -> **llr3** (llr1 = teammate's 4+4 kit reproduced on our node pair; llr3 = llr1 + flag true on both legs) | PP4xTP1 prefill -> TP4/DP4 DP-attention decode, cross-node, SGLang 0.5.22-based image | 80 | llr1 37,392, TPOT 20.5 ms, qps 2.557, ISL 116.0k | **37,743**, TPOT **19.8 ms**, qps 2.574, ISL 116.4k, TTFT p50/p90 3.68/9.76 s | **+0.9 %**, TPOT -3.4 % | kept | experiment, n = 1 | 2026-10-23 |
| g4n3 (false) vs idxf1a (true + idle fix) | same-node P4D4, TP4/DP4 DPA both legs, v0.5.21 image, A1 fresh + A2 scored, node A | 56 | g4n3 A2 22,045, TPOT 12.8 | idxf1a A2 21,814, TPOT 12.7 | -1.0 % | neutral | experiment, n = 1 each | 2026-10-20 |
| same pair, A1 (fresh) | as above | 56 | g4n3 A1 20,331, TPOT 15.1 | idxf1a A1 20,530, TPOT 12.2 | +1.0 % | neutral | experiment | 2026-10-20 |
| g4n3b (false, node B) | as above | 56 | - | A1 19,933 / A2 21,044 | node-to-node spread vs g4n3 A2 -4.5 % | info (noise) | experiment | 2026-10-20 |
| g4n1 (true, no fix) | as above | 56 | g4n3 A1 20,331 | A1 21,671, then decode MAF ~43 min into A2 | +6.6 % on A1 | void (faulted) | experiment | 2026-10-20 |
| e2c (false, warm) vs e2d (true, fresh, + debug agent + seed guard) | same-node P4D4, v0.5.21 image | 40 | e2c 21,696 (warm); fresh false runs 19,335-20,371 | e2d 21,383, 0 MAF in 60 min, TPOT p50 12.0 ms | -1.4 % vs warm; +5..+11 % vs fresh | open (first logged as "rejected"; refuted as protocol-mismatched) | experiment, n = 1 | 2026-10-10 / 10-12 |
| t2f reference vs triton + true | v0.5.19: cross-node tilelang/false vs same-node triton/true | 40 | 19,799 (cross-node); ~18,700 same-node tilelang/false (partial 89 % window) | 21,032 | triton + flag together ~+12.5 % vs same-node (approx.) | info (confounded: two variables) | experiment | 2026-09-23 |
| peer P8D8 (on + fused top-k off) vs (off + fused on) | cross-node 1P1D, TP8/DP8 DPA both legs, v0.5.19 | 80 | 19,575 (the "on" run had garbled output) | 19,513 | -0.3 % | info (bounds, not isolates, the cost of OFF) | experiment (parallel session of ours), n = 1 | 2026-09-19 |
| DCP decodebench (fixed-batch, mixed server, 34K context, sim off) | TP4 EP4 + DCP4 decode | N = 8/16/24/32 | false 33.05 / 43.35 / 53.35 / 59.5 ms/step | true 32.8 / 43.3 / 53.05 / 59.35 ms/step | <= 0.6 ms | neutral | experiment (parallel DCP effort) | 2026-10-21 |
| teammate aggregated A/B | aggregated TP4 + DP4 attention, v0.5.22, custom AR off, `'{}'` (= checkpoint default true) vs false | 48 | 33,098 | 32,675; interactivity p90 +7 % (higher = better), TTFT p90 +15 % (worse) | -1.3 % (same-config two-node spread 3.5 %) | neutral (kept false in that recipe) | second-hand | 2026-10-20 |

Stability record (decode `Memory access fault`, grep of decode logs):

| image | flag | runs / hours | faults | status |
|---|---|---|---|---|
| v0.5.19 (TP4 and TP8 shapes) | on | 6 runs (5 TP4 + 1 parallel-session TP8) | 5: TP4 at 32 / 39 / 54 / 71 min, TP8 at 1 h 26 m (one TP4 run, C40, completed clean) | workaround OFF adopted |
| v0.5.19 | off | ~11.5 h accumulated (later 13 h 33 m), both custom-AR settings | 0 | (correlational) |
| v0.5.21 same-node P4D4 C56 | on, no fix | g4n1, g4n2, g4n2b, g4n4, debug rounds | MAF 23-100 min into load in every finished faulting round | root-caused (`index-share-maf`) |
| v0.5.21 | on + idle fix | idxf1a full A1 + A2 (~170 min), dbge6a A1 | 0 | fix validated (3 nodes per the case handoff) |
| v0.5.22-based 4+4 kit | on | llr3 one hour, then every later best-stack run | 0 in llr3 / llr7 (audit) | in the final stack (llr37) |

Noise and replicates: every A/B above is n = 1 per arm. Same-config spreads measured in this campaign: 3.5 % between
two nodes (teammate, aggregated), 4.5 % between two nodes (g4n3 vs g4n3b A2), +-0.8-0.9 % run-to-run at C80 on the
4+4 kit (3 runs, later). The +0.9 % of llr3 is inside that band; the TPOT drop (same mix, ISL within 0.3 %) is the
clearer signal. Status overall: **kept** (ON on both legs in the final 48.2k stack), small effect.

## Environment

- Hardware: MI355X nodes (8 x 288 GB HBM each). Shapes: 4+4 cross-node `<prefill-node>` GPU4-7 (PP4 x TP1 prefill) ->
  `<decode-node>` GPU4-7 (TP4 / DP4 DP-attention decode) for llr1/llr3; same-node 1P1D P4D4 (prefill GPU0-3, decode
  GPU4-7, TP4/DP4 DPA both legs) for the v0.5.21 runs; P8D8 TP8/DP8 cross-node for the v0.5.19 peer run.
- KV transfer: Mooncake RDMA (8 NICs registered per node) cross-node; Mooncake over HIP/XGMI same-node.
- Software: `${IMAGE}` = SGLang-based ROCm image + local patches, in three generations: v0.5.19
  (sglang 0.5.19.dev20260917+ga9fb1c3238), v0.5.21 (sglang 0.5.21.dev20261008+g11b1fb21de; fix applied as a mounted
  file), v0.5.22 (sglang 0.5.22.dev20261018+g8dee3f6bdb, used by the 4+4 kit). Model GLM-5.2 MXFP4 (`${MODEL_DIR}`),
  KV fp8_e4m3, DSA backends triton (tilelang in the v0.5.19 runs), EAGLE 5/1/6 (top-k 1).
- Details: `items/env/environment.md`.

## Watch out

- **Checkpoint default vs recipe.** GLM-5.2's `config.json` sets the flag TRUE; kits and harnesses overrode it to
  FALSE for weeks (inherited workaround). Any result labelled "baseline" in that period was a non-default
  configuration. Record the live value with every result.
- **Prove the override from the engine.** `AutoConfig.from_pretrained` ignores `--json-model-override-args`, so it
  cannot show the override worked. Read the engine's server args (`json_model_override_args`).
- **Both legs, same value.** The flag sizes the DSA seed field of the PD metadata (code read); keep P and D equal.
- **Word splitting.** The 4+4 kit splits `PREFILL_EXTRA_ARGS` / `DECODE_EXTRA_ARGS` on whitespace (`read -ra`); the
  JSON must contain no spaces (`{"index_share_for_mtp_iteration":true}`), or quote it through an array.
- **Faults need hours, not smokes.** The ON-path fault appeared 23-100 min into load; a 1-hour clean run did not prove
  stability (e2d ran 60 min clean at C40; the same flag later faulted 23-100 min into C56 loads). The root cause was on idle DP-padding ranks; see `index-share-maf`.
- **Protocol mismatch can flip a verdict.** e2d (ON) was first logged "no gain, rejected" against a warm OFF run; it
  was a fresh run and beat every fresh OFF run by +5-11 %. Compare fresh with fresh. (It also carried a debug agent
  and a seed guard; n = 1; still open as an isolated number.)
- **Do not credit acceptance.** The target verify recomputes its own selection, so served output and acceptance are
  not supposed to change (per upstream PR #29787 accept length moves by at most +0.061). Any acceptance change you see
  under simulated acceptance is meaningless by construction.
- **Short-prompt gates do not exercise it.** DSA only takes the sparse top-k path when context exceeds `index_topk`
  (2048); GSM8K prompts (~1,000 tokens) mostly do not. One coherent repetition loop was seen in the ON arm of the
  teammate's long-context probe (single case, not garbling).
- **Garble history is unresolved, not refuted.** Removing the OFF override gave garbled smoke output in another
  team's v0.5.19 2P1D harness (second-hand, never reproduced here). Our own C40 run on that harness with the override removed dropped 3
  `InvalidInferenceResultError` (link to the flag not established); it also ran decode custom all-reduce on, which on
  TP4/DP4 with the flag OFF was later shown to garble the MTP path by itself, so the flag attribution is confounded
  (inference). A parallel TP8/DP8 session with the flag ON and custom AR ON measured 16/16 coherent probes at real
  acceptance 4.69. Under a DP2+DCP2 PD decode the garble rate was 13/240 with ON vs
  3/200 with OFF — not separable from round-to-round variance; correctness of DCP + flag beyond small gates is untested.
- **DCP side effect (unexplained, not isolated).** On the cross-node DCP decode, late Triton kernel loads before an
  `HSA_STATUS_ERROR_OUT_OF_RESOURCES` abort were seen in dcpx3 (mem 0.92) and dcpx4 (0.90) (5.87 / 11.11 GB free after
  init). Those rounds switched the flag on together with max-running 128, graph bs 128, a higher mem fraction and a
  rebuilt image, and dcpx2 (flag false) never finished a run (stopped mid-A1). dcpx6 (flag true, 0.85) ran clean. The
  flag is not isolated as a factor; mechanism not established.
- **Seedless requests cost eager draft steps when ON.** See Sub-items; per-step eager cost not measured.
- **Do not confuse with `SGLANG_DSA_FUSE_TOPK`.** Disabling the share does not disable fused top-k on the decode leg
  (code read); `SGLANG_DSA_FUSE_TOPK=0` is a different and expensive switch (~2.92x decode TPOT per upstream PR #36714's
  own table on MI355X).
- InferenceX-style reviewers may question FLOP-changing model overrides; the teammate's publish plan notes that OFF
  only disables cross-iteration reuse (compute only grows).

## Open directions

GLM-5.2 numbers here are priors, not rules. Not tried or not isolated around this node:
- Every perf A/B is n = 1 per arm; why llr3 showed TPOT -3.4 % while the v0.5.21 pair and the DCP decodebench showed no
  per-step change is not traced. e2d (+5..+11 % fresh vs fresh) is still open as an isolated number.
- The flag's value at K3 (the final stack moved to EAGLE 3/1/4, `mtp-depth`) was not re-measured; the saving drops
  from 4 to 2 indexer selections per cycle (arithmetic). The cost of OFF is unmeasured above C80.
- The per-step cost of seedless eager draft steps, and whether prefill EAGLE (`prefill-mtp-seed`) removes them, were not
  measured. Whether the v0.5.22-based kit image contains the idle fix is unverified (source note).
- Correctness of ON beyond small gates under DCP, the DCP late-Triton-load / out-of-resources side effect, and the
  v0.5.19 garble history (root-cause checklist in the bench issue document 2.4) remain open.
Could flip on another model/hardware (inference): a larger indexer share of the draft step (larger `index_topk`, longer
contexts, a slower indexer kernel), deeper K, or a hardware where the indexer is cheap; with `--speculative-eagle-topk`
> 1 the share is gated off altogether.
If this lever stalls (inside noise twice), step back to the binding stage: the decode was the binding leg at C96+ on
GLM-5.2, so consider `mtp-depth`, `decode-dpa-vs-dcp`, `prefill-mtp-seed`, and other indexer knobs (`topk-v2-gating`,
`fused-indexer` — whose 1.36-1.40x op speedup was -1.5 % e2e, a warning about op-level wins).
Cheap analysis before a GPU run (for a new model):
- Code (open with LSP/serena): `eagle_worker_v2.py` seed/`select_index` path, `IndexTopKShareState.mtp_iteration`
  (`layers/attention/index_topk_share.py`), `get_dsa_seed_metadata_dim()` (`disaggregation/utils.py`), the eager idle
  draft path and `EagleDraftInput.cuda_graph_compatible`.
- Upstream: sglang #45156 (idle-draft fault, open), #45483 (ours, duplicate), #29787 (accept length +0.061 at most),
  #36714 (fused top-k cost on MI355X); check their current state before patching.
- Trace/metrics: indexer kernel time per draft step, decode step median at matched batch, draft eager fraction.
- Decision (inference): if (K-1) x indexer time is below the step noise band, the perf run is unnecessary — just keep
  the model default on both legs and spend the run on stability; if it is a few percent of the step, the A/B is worth it.

## Mechanism (evidenced)

Code read of the SGLang v0.5.19-based tree (2026-09-19), re-read for v0.5.21 in the fault case:
- Seeded at **draft extend** from the last verified token (`eagle_worker_v2.py:293-294`), captured in
  `forward_mha.py:100-118`, gathered at `select_index` (`eagle_worker_v2.py:938-949`, `1096-1103`), stowed on
  `next_draft_input.dsa_topk_indices` (`:1152-1153`) and carried across steps by `IndexTopKShareState.mtp_iteration`
  (`layers/attention/index_topk_share.py:24-97`, driven from `eagle_worker_v2.py:714-718`).
- Buffer width `dsa_seed_topk_width = index_topk + index_kpool - 1` (`model_config.py:357-361`).
- Gated on `topk == 1` because `select_top_k_tokens` reorders rows and would desync the indices (`eagle_worker_v2.py:288`).
- OFF = the indexer top-k runs on every in-loop draft-decode forward: `speculative_num_steps - 1` extra selections per
  verify cycle (4 at K5). Compute only: the target verify recomputes its own selection.
- PD coupling: `disaggregation/utils.py` `get_dsa_seed_metadata_dim()` is non-zero iff the flag is truthy and the model
  is DeepSeek-DSA; it becomes `output_dsa_topk_indices_dim` of the decode `MetadataBuffers` (`scheduler.py:1518` in
  v0.5.19; `disaggregation/utils.py:130-139` in the v0.5.22-based DCP overlay). The field is reserved on both legs to
  keep the wire schema symmetric; a prefill without a draft writes an invalid sentinel.

What is NOT established: why llr3 gained TPOT -3.4 % while the v0.5.21 same-node pair and the DCP decodebench showed
no per-step difference (different image, shape, concurrency and running batch; not traced).

## Sub-items

### v0.5.19: OFF as a fault workaround, and its cost
Five decode memory access faults with the flag ON (TP4 x4, peer TP8 x1), 0 in ~11.5 h with it OFF across two TP sizes
and both custom-AR settings (correlational; no faulting kernel identified then). The cost of OFF was bounded by a peer
pair (a parallel session of ours, P8D8 TP8/DP8) that differed in two settings: 19,513 (OFF, fused top-k on) vs 19,575 (ON, fused off), -0.3 %, inside noise, C80
only. Lesson: the narrow switch (this flag) was preferred over disabling fused top-k (2.92x TPOT).

### v0.5.21: mis-classified by protocol, then faulted, then fixed
e2d (ON, C40) was first written up as "no gain" (-1.4 % vs a warm OFF run) and rejected; a verification pass refuted
that framing (fresh vs fresh it was +5-11 %) and marked it open. At C44 the ON config faulted after 6 min (c44c, cause
open then). At C56 every ON round without the fix faulted 23-100 min into load; the fix (initialize the active
forward-context attention backend in the eager idle path; upstream sglang #45156, open; our #45483 was closed as its duplicate on 2026-10-27) gave a clean full A1 + A2. With the fix
the A/B was neutral (-1.0 % A2, +1.0 % A1); the TPOT analysis found no measurable per-step benefit at its granularity.

### Seedless PD requests force eager draft steps (cost of ON in PD)
Code read (v0.5.21): a PD decode batch without a DSA seed sets `EagleDraftInput.cuda_graph_compatible = False`; the bit
is min-reduced over DP ranks, so every DP rank drafts eagerly for that step. With the flag OFF it is never False. In our
v0.5.21 harness the prefill ran without a draft, so every newly admitted request was seedless. Measured: draft_eager
~4.4 % of draft iterations (e2d, C40); upper bound of such steps ~12.5 % (cross-node g4x1) vs ~8.6 % (same-node). The
per-step eager cost was not measured. In the 4+4 kit the prefill runs the EAGLE flags too (see `prefill-mtp-seed`);
whether that removes the seedless steps was not checked.

### Under a DCP decode
Decodebench (fixed batch, 34K context, sim off): true vs false within 0.6 ms/step at N = 8-32 — neutral. The design
review of the DCP merge found no DCP-specific code in the share path and no test covering DCP + share (risk "medium,
untested"); the cross-node DCP rounds from dcpx3 on ran it true (dcpx2 false).

### Teammate's aggregated A/B (second-hand)
Aggregated TP4 + DP4 attention, v0.5.22, C48, on top of `--disable-custom-all-reduce`: checkpoint default (`'{}'`, ON)
32,675 vs OFF 33,098 (-1.3 %, noise band 3.5 %); interactivity p90 +7 % (better), TTFT p90 +15 % (worse): mixed directions. GSM8K
0.975, 0 garbled (200 prompts); long-context probe needle 64/64, long-prefix GSM8K 61/64. The teammate kept OFF in that
recipe; we kept ON in the PD stack.

## Sources

- pack-up llrepro-pp4-dpa4 (2026-10-24): README Results table, notes 4, site env llr3, kit worker script.
- pack-up v0521-idxshare-maf-fix (2026-10-21): README (evidence table, fix), results scores read-out.
- pack-up v0521-baseline-xnode-g3g4 (2026-10-22): TPOT analysis section 3.
- DSA top-k indexer fault analysis (2026-09-19/23): sections 6.3-6.5, 7, 8.
- pack-up samenode-triton-idxshare c40-full (2026-09-23): README, notes "index_share is not cosmetic", "AutoConfig cannot prove the override".
- pack-up p8d8 agentx-sweep (2026-09-20): sweep results "Turning IndexShare off".
- pack-up v0521-1p1d-agentx-c44 (2026-10-12): working process R031; pack-up v0521-cap-c44c48 (2026-10-13): R2 verification "Refuted".
- pack-up dcp4-pd (2026-10-22): RESULT section 5 and garble table, notes 15, design phase6 merge table row 3; pack-up dcpx-xnode-dcp4decode (2026-10-22): notes 2.
- pack-ups glm52-mtp-garbled-decode-rootcause and 1p1d-samerail-c32-c40 (2026-09-18): scope correction, notes 8; bench harness issue document section 2.4 (other team).
- teammate notes mix-v0522-correctness (2026-10-19/20) and InferenceX publish plan (2026-10-27); patch-inventory config findings (2026-10-27); llr37 site env (2026-10-27).
