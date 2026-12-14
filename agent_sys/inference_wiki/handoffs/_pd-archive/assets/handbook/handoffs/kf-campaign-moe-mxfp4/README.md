# KernelForge campaign: GLM-5.2 MXFP4 routed MoE (a4w4, EP1 decode), with the roofline directive

## Purpose

A `kernel_campaign_result` instance: one KernelForge (KF) campaign on the largest decode operator of
GLM-5.2-MXFP4 on MI355X (gfx950), the routed MoE (aiter `fused_moe`, MXFP4 activations x MXFP4 weights, FlyDSL
GEMMs, 257 experts incl. one fused shared expert, top-9, EP1). It covers the whole chain: task construction from
the decode workset, oracle repair, campaign run with two operator steering directives (one of them a
"roofline first" directive), the best kernel (iter 14, 1.104899x KF-measured), re-measurement inside the serving
image, integration through the overlay, and the e2e bundle A/B.

Transferability: method [agnostic]; the byte-roofline reasoning [arch:MoE] (any decode MoE whose weight stream
dominates); the numbers are GLM-5.2-MXFP4 / MI355X / one software stack only.

Takeaway for a new model:
1. **Decode MoE at small M is a weight-streaming problem.** Every call here touched all 257 experts (1.288 GB of
   weights + scales per call per rank). Compute the bytes per call and divide by an **achievable** stream rate
   measured for that access pattern before you spend optimizer hours. The spec-sheet estimate (8 TB/s ->
   floor ~161 us, "~1.3x left") was wrong by a wide margin; the measured streaming ceiling was 6.70-6.74 TB/s and
   the op floor ~192-194 us, i.e. at most ~1.09-1.10x over the 212-213 us iter-8 incumbent. That bound is
   relative to the incumbent, not to pristine (pristine 236 us -> floor gives ~1.2x total). The final best
   (iter 14, 1.105x vs pristine) recorded case times within ~1 % of iter 8's, so the ~1.09x left by the
   roofline was **not** consumed; the campaign ended there (iters 17/18 reverted).
2. **A KF campaign on a production MoE finds small, real, structural wins, not multiples.** The kept iterations
   removed non-weight traffic or latency (tuned-table key -> block_m 16, a cheaper prologue sort, a multi-CTA HIP
   sort+zero kernel); 0.236 -> 0.214 ms came from iters 2, 6 and 8. Iter 14 (shared-expert tile spreading +
   pre-quantized activations + BK-256 gemm2 + 4-MiB aligned output) documents eager per-kernel gains, but its
   KF score over iter 8 is inside the cross-node spread (see Result). Tile/config retuning of the existing GEMMs
   stayed within about +-1 % per the kernel comments.
3. **Steering works through KF's own state.** Writing an operator review into `run_state.json`
   (`active_hypothesis`, `suppressed_directions`, stall counter = 3) made the supervisor intervene at the next
   iteration; the first directive was followed by the 1.097x iteration, the second produced a full roofline
   report that bounded the remaining headroom (that iteration was preempted before it submitted a candidate). Attribution of the gain to the directive is
   plausible, not proven.
4. **Fix the oracle before the kernel.** The workset reference for this op scored 13.0 / 12.8 dB against
   production (wrong activation-quant rule); the gate would have been meaningless. Prove "oracle == production"
   first.
5. **A KF number is a hypothesis for the serving stack.** In the serving image the same candidate measured
   1.087-1.129x (CUDA graph) on the workset shapes; e2e only the three-kernel bundle was measured, and the live
   per-rank batch (mean 4.6-5.4) sat mostly below the tuned shapes (bs 8-14). The MoE's own e2e contribution was
   never isolated; arithmetic from its 24.6 % share gives about 2.3 % of the decode iteration [inference].

## How to run

Full command set: `items/command` (placeholders; faithful to what ran). Overlay names follow the redacted
kernel-registry catalog (`infera_kernels`, `INFERA_KERNEL_<K>`, log prefix `[infera-kernels]`); the original names
carried a personal prefix, logic is unchanged. Code: `items/code/` (task files, steering
scripts, overlay excerpt, key patch excerpts; see `items/code/README.md`). Procedure for a new model:

1. **Pick the op by time share in the target deployment.** Here the phase-2 decode workset ranked MXFP4 MoE first
   at 24.6 % of the distribution-weighted decode iteration (handoff:workset-glm52-decode). Get the per-call anchor
   = profiled verify-phase op time / calls per iteration (here MoE 14110 us / 75 = 188 us at bs10,
   14914 / 75 = 199 us at bs12).
2. **Read the production call path** (LSP/serena) and write it into `program.md` with file:line: weight
   processing (`process_weights_after_loading`: `e8m0_shuffle`, `shuffle_weight((16,16))`), the runner
   (`AiterRunnerCore.run`), which fast paths are NOT taken and why (here `smallm_moe_gfx950` needs hidden 4096 and
   topk 10/11; the small-sort patch needs `topk_ids.numel() <= 256`), the sorting dispatch policy, and the tuned
   config row aiter picks (`get_2stage_cfgs(get_padded_M(M), ...)`; here padded M 256 / 512 -> block_m 32 FlyDSL
   pair). Probe it in the image (`get_2stage_cfgs` metadata, kernel names in a torch-profiler run).
3. **Build the task dir** (`tasks/<op>/`): verbatim production entry reduced to the deployment path with the
   production signature (`glm52_moe_mxfp4(hidden_states, w13, w2, w13_scale, w2_scale, topk_weights, topk_ids)`
   + `prepare_weights` = load-time layout), protected `driver.py` + `graph_harness.py`, `data/` (workset routing
   blobs, md5-checked), `campaign.env` (`KERNEL_FILE`, `FELLOW=flydsl-fellow`, `SNR=30.0`,
   `TARGET_FUNCTIONS=glm52_moe_mxfp4,prepare_weights`).
   Driver specifics that mattered for a weight-streaming op:
   - cases M = 24 x bs_graph for bs 8/10/12/14 (P = 2 / 42 / 49 / 7 %); score only bs10 + bs12 (91 % of mass);
   - one graph replay runs the op over 4 distinct weight sets (5.2 GB) so nothing is MALL-resident (256 MB);
     `case_ms = replay / 4`;
   - weights: random bf16 quantized with aiter's MXFP4 quantizer (bit-exact with the checkpoint's Quark "even"
     rule), routing from the workset blobs, activations random;
   - environment set before importing aiter: `SGLANG_USE_AITER=1`, `AITER_USE_FLYDSL_MOE_SORTING=1`,
     `AITER_CONFIG_FMOE=<pre-merged tuned_fmoe.csv>`, `FLYDSL_RUNTIME_CACHE_DIR=<writable node-local dir>`.
4. **Prove pristine == production and calibrate the gate.** Probe the production quantizers bit by bit; fix the
   oracle, not the kernel. Here: activation scale `2^ceil(log2(amax/6))` + round-to-nearest-even matched 100 % of
   55,296 groups and all 1,769,472 elements; the same rule for the inter-GEMM quant. Pristine then scores
   46.29-50.71 dB; run-to-run 55-56 dB (bf16 atomics) -> gate 30 dB. Record the pristine baseline twice
   (`driver.py --bench-mode` x2; here median_ms 0.235286 / 0.234251, spread 0.44 %) and compare with the anchor.
5. **Launch KF** (`kernel-agents forge-loop --workspace <campaign git repo> --kernel ... --driver driver.py
   --program-md-file program.md --fellow flydsl-fellow --snr-threshold 30 --git-branch forge-optimize
   --target-functions glm52_moe_mxfp4,prepare_weights --gpu-target gfx950 --gpu-type mi355x --model <model>
   --max-hours 6 --deadline-unix <D> --result-json ...`; `--resume` thereafter). One GPU per campaign; budget
   hours: in this campaign an iteration took 18 min (iter 2) to 5.2 h (iter 18), iter 14 took 4.5 h / 295 agent
   turns (`events.jsonl` timestamps). Make it preemption-tolerant (state on shared
   storage, resume script that stashes interrupted edits only after checking the workspace lock).
6. **When it stalls in tuning, inject a bound analysis** (stopped campaign only): `items/code/steering/`.
   First compute the byte floor; if the remaining headroom is small, ask for a roofline report before more edits
   (`roofline_directive.md`); if it is large, list exhausted directions and 3-4 structural ones.
7. **Re-measure outside KF**: kernel A/B in the serving image under CUDA-graph replay through the overlay's
   `FORCE_ORIG` toggle (`kbench`), with SNR vs production per case.
8. **Integrate** behind the overlay switch `INFERA_KERNEL_MOE=1` with the explicit shape gate (EP1, 257 experts,
   topk 9, per_1x32, M 97..455, no expert mask / MORI output arena / fp8 activations, dispatch policy 2), the
   live one-shot CHECK and fallback-on-exception (handoff:kf-overlay-integration). Prove engagement per M from
   the `[infera-kernels] moe M=... -> KF|orig` log lines.
9. **e2e A/B** crossed over two nodes, one variable (the overlay), then read the live batch histogram against
   the tuned cases.

Decision rule (guidance): keep a candidate if (a) SNR vs production in the serving image stays well above the
gate (here 46-52 dB), (b) the in-image graph-replay speedup on the served M range exceeds the run-to-run noise
(here ~3 % between processes), and (c) the e2e A/B with engagement proof is not worse (check TTFT as well as
TPOT; here TTFT p50 rose with the bundle). Stop optimizing an op when the measured gap to its stream floor is
within a few percent and move to the next op by time share; here the gap stayed ~9-10 % and the remaining
microseconds were itemised (shared-expert re-reads, gemm2 slow mode, prologue, atomics) but not removed.

Cheap analysis before GPU time on a new model:
- Bytes per call: sum of weights + scales of the experts actually touched per call (count unique experts in
  routing samples; at decode M x topk >> E every expert is touched). Divide by an achievable rate from a
  streaming microbenchmark of the same pattern (non-temporal dwordx4, rotating buffers > MALL), not by the spec
  sheet and not by a profiler's "empirical roof" (rocprof-compute reported 6.258 TB/s; gemm1 ran at 6.80).
- Read the aiter tuned-config lookup (`get_padded_M` -> `get_2stage_cfgs`) for your (E, topk, hidden, inter, dtype)
  key: the M bucket picks block_m; padding rows cost MFMA (cheap when bytes-bound) and gather traffic.
- Check fast-path gates in the runner (`smallm_moe_gfx950`, small-sort patch) for your shape; a gate miss can
  explain an anchor gap.
- Search upstream aiter / sglang issues and PRs for your MoE shape on gfx950 (FlyDSL a4w4 kernel choice, sort
  policy) before tuning around a library selection change.

## Result

GLM-5.2-MXFP4, MI355X (gfx950), per-rank shapes TP4 / attention-DP4 / EP1, campaign 2026-10-20 .. 10-23.
KF-measured numbers are graph replay on the driver (workset routing, random activations and weights). Evidence
class per row in brackets. Machine-readable: `items/result/campaign_iterations.csv`, `items/result/summary.json`.

### Pristine baseline and anchor

| case | run 1 case_ms | run 2 case_ms | in-model anchor (older image) |
|---|---|---|---|
| T48_bs8 (M 192, unscored) | 0.236331 | 0.235872 | ~0.179 ms |
| T60_bs10 (M 240) | 0.234012 | 0.233202 | ~0.188 ms |
| T72_bs12 (M 288) | 0.236171 | 0.234782 | ~0.199 ms |
| T84_bs14 (M 336, unscored) | 0.236551 | 0.236462 | ~0.203 ms |
| median_ms (P-weighted) | 0.235286 | 0.234251 | |

[experiment] Pristine per-call kernels (eager, us, bs10): sort 9.4, activation quant + scale sort 9.1, gemm1
(+SiLU*up + MXFP4 requant) 138.7, gemm2 (x topk weight, bf16 atomics) 77.2; GEMMs 91-92 % of the op; gemm1 859 MB
at ~6.2 TB/s, gemm2 430 MB at ~5.6 TB/s. The anchor gap (~235 us flat vs 179-203 us growing with bs) is **not
explained**: MALL warmth (<= 2 %) and sorting policy (<= 3 %) were ruled out; the older image's kernel choice
for this shape was not available for comparison (a session note says it ran `gemm1/2_a4w4` kernels, but the
current image's profiled kernels are also named `..._a4w4_port`), so a selection change is suspected, not
established. A separate process on the same GPU measured 2-3 % lower; ~3 % was taken as the noise floor.

### Iterations (campaign `ed2b3055...`, flydsl-fellow, gate 30 dB)

| iter | outcome | mean case speedup | raw mean ms | SNR dB | change | date (UTC) |
|---|---|---|---|---|---|---|
| 0 | pristine | 1.0 | 0.236 | 46.29 | aiter `fused_moe` as in production | 10-20 |
| 2 | KEEP | 1.042025 | 0.2261 | 49.4 | key aiter's tuned-config lookup to the token=128 row (block_m 16 pair) for M 97..512 | 10-20 20:18 |
| 6 | KEEP | 1.059421 | 0.2232 | 49.25 | fused single-kernel prologue sort instead of the 2-kernel Opus sort at block_size 16; gemm2 partitioner knobs | 10-21 02:17 |
| (directive 1 injected 10-21 04:52; supervisor intervened at iter 8) | | | | | | |
| 8 | KEEP | 1.096951 | 0.2142 | 49.26 | multi-CTA HIP sort + zero-fill prologue (aiter's single-CTA sort 8.2-8.9 us cold -> 5.1-5.3 us) | 10-21 06:49 |
| 9 | orchestration error | - | - | - | - | |
| 10 | no change | - | - | - | "keep iter-8 kernel; no feasible gain" (192 turns) | |
| 11 | interrupted (preemption) | - | - | - | - | |
| (directive 2 "roofline first" injected 10-22 05:25; resumed 14:26) | | | | | | |
| 12 | report, then preempted | - | - | - | `roofline_operator_report.md` written (read 16:12); node preempted 17:44 before a candidate was submitted (no iteration result in `events.jsonl`) | 10-22 |
| 13 | orchestration error | - | - | - | - | |
| 14 | **KEEP (best, integrated)** | **1.104899** | **0.213** | **49.51** | shared-expert gemm1 tiles spread over XCDs + pre-quantized activations, BK-256 gemm2, 4-MiB-aligned output buffer, non-temporal zero fill (295 turns) | 10-22 22:57 |
| 17 | REVERT (correct, not faster) | 1.101790 | 0.2132 | pass | shared-expert block count from a prologue header | |
| 18 | REVERT (correct, not faster) | 1.104067 | 0.2134 | pass | gemm1 weight loads first, tiles from a prologue record | |

[experiment, KF-recorded] Iter 14 per case (KF benchmark, 3 measurements; scored = bs10 + bs12):
T48_bs8 0.236192 -> 0.212042, T60_bs10 0.234043 -> 0.211172, T72_bs12 0.236042 -> 0.213382, T84_bs14 0.236633 ->
0.216682 ms; the three measurement scores were 1.1095 / 1.1049 / 1.1072 (KF keeps the minimum). KF's documented
KEEP rule: all three run scores >= current_best x 1.005, the weakest becomes the new best (KernelForge
`forge_long_horizon_state.md`, Scoring); the session observed 1.1024x required after 1.097x.

[experiment, KF-recorded; comparison is arithmetic] **Iter 14 vs iter 8 is not resolved.** Recorded case times:
iter 8 bs10 0.212062 / bs12 0.213272 ms, iter 14 0.211172 / 0.213382 ms (bs8 0.2117 vs 0.2120, bs14 0.2188 vs
0.2167). Iter 8's three run scores were 1.1009 / 1.1066 / 1.0970, overlapping iter 14's 1.1049-1.1095, and the
two were measured on different nodes; on the roofline node the iter-8 incumbent scored 1.068-1.093. The iter-14
comments report eager per-kernel gains (gemm1 133.0 -> 126.9 us at bs10, gemm2 fast mode 71.4-73.2 vs 75.0-76.0
us), which do not show up at that size in the graph-replay case times; why is not established.

### Roofline of the iter-8 best (KF iter 12, directive-driven) [experiment by KF, arithmetic labelled]

| item | bs10 | bs12 | limit / note |
|---|---|---|---|
| gemm1 fabric reads | 906.7 MB at 6.80 TB/s | 917.8 MB at 6.82 TB/s | 100-101 % of measured stream ceiling 6.70-6.74 TB/s (85 % of 8 TB/s) |
| gemm2 reads / atomic writes | 434.7 / 26.5 MB | 435.5 / 31.9 MB | fast mode 6.47 TB/s (~100 % of w2 ceiling 6.44-6.48); slow mode 5.69 TB/s |
| minimum bytes (weights + scales) | 858.98 + 429.49 MB | same | all experts routed every call |
| gemm1 excess bytes | 47.7 MB | 58.8 MB | = shared-expert w13 re-reads (2168 / 2200 tiles x 417,792 B) |
| MFMA F6F4 achieved | 0.41 PF/s gemm1, 0.37 gemm2 | same | ~4 % of 10 PF; AI ~60 FLOP/B vs ridge 1250-1480 |
| occupancy | 8 waves/SIMD (wave-slot limited) | | 7 / 6 / 4 WG/CU ran equally fast: not a lever |
| prologue | 5.2 us | 5.1-5.3 us | empty-launch floor ~2.3 us; latency-bound |
| op | 212.1 us | 213.3 us | floor ~194 us -> at most ~1.09-1.10x left |

Ranked directions from the report: (1) stop re-reading the shared expert's w13 (<= 7 / 8.7 us; V2 measured
-3.25 us eager); (2) gemm2 slow mode (mean ~4.0 / 3.6 us, placement dependent); (3) prologue (<= ~3 us, only by
removing the launch); (4) gemm2 atomic writes (<= 3.5 / 4.2 us, trades weight reuse). Iter 14 then targeted (1)
and (2): the 4-MiB-aligned output buffer kept gemm2 in its fast mode in a graph trace (gemm2 71.4-73.2 us vs
75.0-76.0 slow; mechanism not established); its net effect on the KF score is the open point above. Full copy: `items/result/roofline_operator_report.md`.

### Outside KF

| measurement | result | evidence |
|---|---|---|
| kernel A/B in the serving image (v0.5.22-based, CUDA graph, overlay `FORCE_ORIG` toggle) | M192 0.2317 -> 0.2053 ms (1.129x, 46.05 dB); M240 0.2241 -> 0.2058 (1.089x, 46.05); M288 0.2261 -> 0.2065 (1.095x, 51.45); M336 0.2282 -> 0.2099 (1.087x, 50.73) | experiment |
| overlay engagement (live, kfb2) | KF for M 120..432 (bs 5-18); M <= 96 (bs <= 4, draft/tiny) and M >= 480 on the original | experiment (log) |
| live per-rank decode bs (A2 windows) | mean 5.38 (KF off) / 4.60 (KF on); bs <= 8 in 88.3 % / 92.9 % of samples | experiment |
| e2e bundle (sparse MLA + indexer + MoE), same-node P4D4, AgentX C56, sim acceptance 3.61, crossed over 2 nodes; 2 runs per arm x 2 bench windows (A1 / A2) | TPOT mean 15.31 / 14.69 / 15.10 / 15.05 -> 11.29 / 11.19 / 11.33 / 11.34 ms; score 24,190 / 25,336 / 24,267 / 24,991 -> 25,529 / 25,763 / 25,850 / 26,180 tok/s/chip; TTFT p50 6.85-7.63 -> 8.20-8.65 s (cause not established) | experiment, bundle only |
| MoE share of the e2e gain | not measured; 24.6 % x (1 - 1/1.105) ~ 2.3 % of the iteration at the tuned shapes; the live batch sat mostly at bs <= 8 and bs <= 4 never engaged the KF MoE, so the real share is unknown | inference |
| DCP4 decode (EP4 MoE) | overlay MoE never engaged (expert mask) | experiment (log) |

Status: **kept** (integrated as iter 14 in every later DPA stack; never measured alone e2e).

## Environment

| item | campaign | serving-image re-check and e2e |
|---|---|---|
| hardware | MI355X (gfx950), 1 GPU per campaign, nodes lent from a pool, preempted 30 min .. hours | MI355X x8 per node, P4D4 on one node, two nodes crossed |
| image | `${IMAGE_KF}`: upstream SGLang v0.5.21 ROCm 7.2 MI35x image (sglang 11bfd868, aiter e7d2453), torch 2.9.1+rocm7.2, triton 3.7.0 | `${IMAGE}`: SGLang v0.5.22-based ROCm image + local patches; sglang overlay 93034eba91; aiter 2bb549102 (amd-aiter 0.1.25.dev178); flydsl 0.3.4 (patch level 1) |
| KernelForge | f107746, `kernel-agents forge-loop`, pip-installed into the image venv | - |
| agent model | `claude-opus-5` until 10-21 05:29Z, then `claude-opus-5-5` (`--model`, allowed on `--resume`) | - |
| key env | `SGLANG_USE_AITER=1 AITER_USE_FLYDSL_MOE_SORTING=1 AITER_CONFIG_FMOE=<pre-merged csv> FLYDSL_RUNTIME_CACHE_DIR=<node-local> SGLANG_JIT_CACHE_DIR=<node-local> GPU_TARGET=gfx950` | `PYTHONPATH=<overlay> INFERA_KERNEL_MOE=1` (+ SPARSE, INDEXER), decode leg only |

Details: `items/env/environment.md`.

## Watch out

- **Spec-sheet rooflines overstate headroom.** 8 TB/s gave "~1.3x left"; the measured stream ceiling gave
  "<= 1.10x". Measure the ceiling for the actual access pattern; profiler "empirical roofs" can also be wrong
  (6.258 TB/s reported, 6.80 achieved).
- **The driver is optimistic for activations.** The same `x` feeds every call, so hidden-state reads hit L2;
  in the model each layer's input is new (the roofline report's counter arithmetic shows ~1.8 M hidden-state L2
  requests all hitting). The in-model per-call time can therefore be higher than the driver's. Note the
  "<= 1.10x" bound is over the iter-8 incumbent (212-213 us), not over pristine.
- **Anchor gap left open.** Driver ~235 us vs older-image in-model 179-203 us. It may be a library kernel-selection
  change worth more than the campaign; the planned check (same driver in the older image) was never run.
- **Shapes drifted.** Campaign cases bs 8-14 (workset batch model N(9, 5/3)); live decode ran mean bs 4.6-5.4;
  bs <= 4 (M <= 96) stays on the original MoE by the gate.
- **Node-to-node score variation.** The iter-8 incumbent scored 1.068-1.093 (median 1.075-1.079) on another node
  vs 1.097 recorded; compare candidates interleaved on the same node.
- **gemm2 slow mode is placement dependent** (follows the output-buffer allocation offset); the fix is an
  empirical 4-MiB alignment, mechanism not established; another allocator or image may move it.
- **bf16 atomics make outputs non-bitwise**; verify by SNR, not equality (run-to-run 55-56 dB).
- **Hard-coded shape.** The candidate assumes E 257, topk 9, hidden 6144, I 512, per_1x32, EP1, M*topk <= 4096 for
  the HIP sort (falls back above); EP4 / DCP decode never engages it.
- **Infra traps hit:** KF exits 0 after 3 consecutive orchestration errors (use the newest run's exit file + a
  force-resume switch); a resume script once stashed a live run's edits on another node (check the workspace
  flock first); FlyDSL prebuilt caches root-only, aiter re-merge into a root-owned dir fails, NFS refuses
  `rename()` for JIT caches -> node-local caches + pre-merged config path.
- **Simulated acceptance (3.61) in all e2e numbers**: speed only, not model correctness; correctness evidence is
  kernel-level (46-52 dB vs production plus the live CHECK).

More in `items/watchout`.

## Open directions

Not tried / not isolated:
- **Iter 14 vs iter 8.** Interleaved same-node, same-process A/B of the two committed kernels (5536f6c9 vs
  9cd51e60) with the task driver; plus a rocprofv3 graph trace of both to see whether the eager gemm1/gemm2 gains
  survive graph replay. If they do not, iter 8 (smaller patch) may be the simpler integration candidate.
- **Per-kernel e2e attribution.** MoE was only ever measured inside the three-kernel bundle. A one-variable A/B
  (`INFERA_KERNEL_MOE` alone) or a post-KF decode profile would size its real contribution (~2.3 % expected by share).
- **Small-M shapes.** Live bs 1-8 dominate; M <= 96 is excluded by the gate and the campaign never tuned M 24..168.
  A second campaign (or extending cases) on the live histogram may matter more than squeezing bs 10/12.
- **Anchor gap.** Run the same driver in the older image (or diff aiter's kernel choice for this key) — if the
  older selection is ~20 % faster, a library/config fix beats any KF iteration.
- **Remaining bytes.** Real dedup of the shared-expert w13 (one B load feeding several m-blocks, bound ~3.4-5.8 us);
  removing gemm2 atomic writes (~3.5-4.2 us, trades weight reuse); folding the sort into gemm1 (~3 us).
- **Activations from a fresh buffer per call** in the driver (optimistic L2 hits today).
- **Upstream.** The candidate hard-codes GLM-5.2 shapes; an upstream port (shape-gated, opt-in) was being staged
  in a local branch, not opened as of 11-02.

Conditions under which the conclusion could flip on a new model:
- Fewer experts touched per call (large E, small M x topk, or EP sharding) -> bytes per call shrink and the op is
  no longer at a single stream ceiling; routing histograms then decide (empty experts, tails).
- A model with hidden 4096 / topk 10-11 hits aiter's `smallm_moe_gfx950` fast path; re-baseline first.
- FP8 activations (A8W4) or MORI output arenas change the runner path; the overlay gate excludes them.
- A different GPU (MALL size, HBM rate) changes the floor; re-run the streaming microbenchmark.

Structural alternatives if this lever stalls: reduce bytes at the model/deployment level (EP sharding of
experts so each rank streams fewer weights, see pdx:deployment-shape and handoff:sweep-tp8-ep8-vs-ep1), retune
aiter's tuned_fmoe rows for the live M buckets (pdx:aiter-gemm-retune), or move effort to the next op by time
share (sparse MLA, indexer: handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer).

Analysis before spending GPU time:
- Byte floor from shapes + a 10-minute streaming microbenchmark -> if the incumbent is within ~10 % of the floor,
  a KF campaign is worth at most that; decide before booking hours.
- Read `aiter/fused_moe.py` (`get_padded_M`, `get_2stage_cfgs`, `_moe_sorting_impl`, `_aux_uses_opus`) and
  sglang `moe_runner/aiter.py` (`AiterRunnerCore.run`) via LSP/serena for your key.
- Search sgl-project/sglang and ROCm/aiter PRs/issues for "a4w4", "mxfp4 moe", "flydsl moe" on gfx950.
- Trace: per-kernel rocprofv3 graph trace of one decode step to get sort / quant / gemm1 / gemm2 split and launch gaps.

## Related

- handoff:workset-glm52-decode (where shares, shapes and routing blobs came from)
- handoff:kf-overlay-integration (the overlay, gates, CHECK, engagement logs)
- handoff:kf-campaign-sparse-mla, handoff:kf-campaign-indexer, handoff:kf-campaign-fused-indexer,
  handoff:kf-campaign-dcp-sparse, handoff:kf-campaign-dcp-indexer (sibling campaigns)
- handoff:kernel-profiling-overview, handoff:profile-decode-side-prefill-shapes (anchors)
- handoff:sweep-tp8-ep8-vs-ep1 (EP as a byte-reduction lever)
- pdx:kf-decode-overlay, pdx:kernels, pdx:aiter-gemm-retune, pdx:decode-step-anatomy, pdx:measurement-discipline

## Sources

- KF task `moe_mxfp4`: program.md, VALIDATION.md, driver.py, campaign.env, roofline directive (2026-10-20/21).
- Campaign `ed2b3055...` forge_experiments: campaign_config.json, best_result.json, optimization_history.md,
  experience.jsonl, best/iter_00{2,6,8}/publication.json, best/iter_014/{publication,benchmark}.json,
  validation.txt, forge.patch (comment blocks), roofline_operator_report.md, run_state.json backups.
- Steering script (apply directive) and the run_state injection command of 2026-10-21 04:52Z (session record).
- Pack-up "KF decode kernels e2e" (2026-10-23): README, notes, environment, results (kbench log, engagement,
  decode bs distribution, summary.tsv); overlay `__init__.py` (MoE gate).
- Kernel registry GLM-5.2 catalog (Infera PR #221, open): kernel.moe_mxfp4.json.
- Research groups T5 (`T5-kf-catalog-result-moe-mxfp4`, `-pitfall-oracle-quant-rule`, `-workset-source`,
  `-result-kernel-level-in-stack`, `-result-engagement-shapes`, `-result-dpa-bundle-e2e`) and T6
  (`T6-kf-session-lessons-moe-roofline`, `-directive-injection`, `-moe-anchor-gap`, `-oracle-fix-moe-quant`,
  `-graph-harness-rotation`, `-kf-cadence`, `-shape-drift`, `-nfs-caches`, `-kbench-in-target-image`).

## Public release contents

The result tables, environment and historical reproduction record preserve the
stated boundary of this experiment. Reproduction may require the pinned engine
or an equivalent public implementation. The following source artifacts were
held back during portability and provenance review.

- `MIGRATION.md` (private cross-package symlink replaced with the published Forge reference).
- `current_forge.sh` (private cross-package symlink replaced with the published Forge reference).
- `items/code/task/campaign.env` (campaign-site environment snapshot; published environment and run evidence retained).

## Archived source excerpts

The following original Python source is retained as text. In the historical
command its original path ends in `.py`. These files need the original engine
and driver environment or are code excerpts rather than standalone tools. Use
the active task packages for a new run.

- [`items/code/task/driver.py.txt`](items/code/task/driver.py.txt)
