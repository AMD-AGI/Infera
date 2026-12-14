# Correctness under performance tuning

## Purpose

**What this is.** The parent node of the correctness branch of the PD-AgentX tuning tree. It is not a throughput
lever. It collects what kept a GLM-5.2 prefill/decode-disaggregated (PD) deployment from producing correct output,
or from staying alive, while it was being tuned from 20.7k to 48.2k tok/s/chip (2026-09-18 .. 10-28): garbled text,
GPU memory-access faults (MAF) and hangs. It applies to every PD deployment that is tuned under a correctness waiver,
in particular with speculative decoding (MTP / EAGLE) benchmarked at a forced acceptance length, DP attention,
CUDA/HIP graphs, chunked or pipeline-parallel prefill and fast collective paths. Transferability: **[agnostic]**
(the method and the failure classes); the concrete bugs are ROCm / aiter / SGLang / DSA specific and are labelled so.

**What happened on GLM-5.2, in four facts.**
1. Every throughput number of the campaign was measured with simulated acceptance
   (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at EAGLE 3/1/4). It forces the accept count, so the text is
   garbled by design and no throughput run can see a content-correctness bug (crashes and hangs still show)
   (child `sim-acceptance-waiver`).
2. Throughput flags were repeat offenders: decode custom all-reduce garbled the MTP path (09-18, child
   `custom-ar-garble`); prefill `SGLANG_PP_COMM_OVERLAP=1` and `--pp-async-batch-depth 1` garbled long prompts via a
   PP chunk-KV race (child `best-stack-garble`, second-hand); a JIT grouped top-k switch failed a known-answer gate 0/48
   (second-hand); fusion flags + custom all-reduce gave garbage on a single server (not isolated).
3. The configuration behind the best number (llr37 = the llr35 stack run at C104, 48,204 tok/s/GPU mean of 3)
   garbles under real acceptance (teammate's check on llr35: 200-prompt probe 10 garbled, needle 13/64 at 16k;
   second-hand). With prefill PP comm overlap off (and decode custom all-reduce off in most runs; prefill
   `--pp-async-batch-depth 1` still on, so not a gated garble-free config) the stack ran 37.9-44.2k at C88-C104 and
   was unstable (own experiments, simulated acceptance); a teammate patch ("v3") fixed the race (second-hand); its
   throughput cost is unmeasured (one v3 run of 48,360 on another node pair vs our 48,408 without v3; no same-node A/B).
4. Stability faults were found with a localization ladder, not by reading host stacks: the index_share decode MAF
   (child `index-share-maf`) was an eager IDLE (DP-padding) draft step reading stale indexer metadata (experiment +
   code read); a prefill hang was ranks in different all-reduce backends (second-hand, teammate rocgdb capture); a
   decode hang was a rank-local KV-release decision (code read + CPU tests; GPU repro not run).

**Takeaway for a new model.** Build the real-acceptance gate (child `correctness-gates`) before the first throughput
run, re-run it on every lever that touches numerics, communication, the KV path, the speculative path or idle/padded
ranks, and on the final stack; measure the price of each unsafe flag next to the fast config; and when something
breaks, bisect one knob per round with the methods below (inline `garble-bisect-method`,
`gpu-fault-localization`). Report the garble-free envelope separately from the simulated-acceptance peak.

## Tree position

- **Parent handoff:** `root` - PD-disaggregated AgentX throughput tuning knowledge tree (distilled from GLM-5.2 on
  MI355X, SGLang + Mooncake RDMA: 20.7k -> 48.2k tok/s/chip).
- **Child handoffs** (read their README; this file summarizes and orders them):
  - `sim-acceptance-waiver` - Simulated acceptance waives correctness.
  - `correctness-gates` - Correctness gates with real acceptance.
  - `custom-ar-garble` - Case: decode custom all-reduce garbles the MTP path.
  - `best-stack-garble` - Case: the 48k stack garbles under real acceptance.
  - `index-share-maf` - Case: index_share decode memory access fault.
- **Sub-items covered inline** (see `## Sub-items`):
  - `gpu-fault-localization` - GPU memory-access-fault localization ladder (method).
  - `garble-bisect-method` - Garble bisect method (method).
  - `collective-backend-hazards` - Collective-backend and cross-rank agreement hazards (hangs) (pitfall).
  - `idle-padding-rank-faults` - Idle / DP-padding ranks are a repeated fault source (pitfall).
  - `unresolved-faults` - Open correctness / fault items (pitfall).
- **Cross-links (edges in tree.final.json):**
  - this node: no outgoing edges.
  - inline sub-nodes: `idle-padding-rank-faults related -> decode-dp-balance`; incoming
    `dp2-dcp2-hybrid related -> gpu-fault-localization`, `debug-loop uses -> gpu-fault-localization`,
    `debug-loop uses -> garble-bisect-method`, `custom-ar-garble method -> garble-bisect-method`,
    `index-share-maf method -> gpu-fault-localization`, `decode-dp-balance related -> idle-padding-rank-faults`.
  - children (summary): `sim-acceptance-waiver related -> acceptance-measurement`, `related -> tuning-flow`;
    `tuning-flow uses -> correctness-gates`, `runshare-inflight-cap verified-by -> correctness-gates`,
    `triton-config-pitfalls related -> correctness-gates`; `custom-ar-garble related -> decode-collectives`,
    `decode-collectives hazard -> custom-ar-garble`; `best-stack-garble caused-by -> pp-comm-overlap`,
    `related -> transfer-timeouts`, `pp-async-batch-depth hazard -> best-stack-garble`,
    `pp-comm-overlap causes -> best-stack-garble`, `transfer-timeouts related -> best-stack-garble`;
    `acceptance-measurement related -> sim-acceptance-waiver`;
    `index-share-maf unblocks -> index-share-for-mtp`, `index-share-for-mtp unblocked-by -> index-share-maf`,
    `index-share-maf method -> gpu-fault-localization`; case links `case-v0519-start exercised -> custom-ar-garble`,
    `case-crossnode-g3x1 exercised -> index-share-maf`, `case-llrepro-48k exercised -> best-stack-garble`,
    `case-best-stack-llr37 caveat -> best-stack-garble`.

## How to run

Diagnostic commands with placeholders: `items/command` (smoke ladder, sim-env check, per-rank acceptance, error and
output-fulfilment accounting, fault-localization env, kernel-log read, hang capture). The full gate suite is in the
child `correctness-gates` (`items/code/correctness_tests.py` there).

### Decision guide (which child / sub-item applies when, in order)

| step | situation | use | measured effect on GLM-5.2 |
|---|---|---|---|
| 0 | before the first throughput run on a new model / image | child `sim-acceptance-waiver` (decide the waiver and its rules) + child `correctness-gates` (build and calibrate the gate with real acceptance) | gate on the best same-node perf config (cx90 = the pf90 config with simulation off): 22/23 long-context tests, the FAIL = reasoning ran out of max_tokens 4096; gate R03 caught the decode custom-AR garble 0/16 |
| 1 | output wrong (garbled, degenerate, word salad) | inline `garble-bisect-method`; first axes MTP on/off and custom all-reduce on/off | 09-18: max_tokens 1/3/8 ladder put the fault on decode in one minute; MTP off 16/16 coherent vs 0/16; decode `--disable-custom-all-reduce` 8/8 (child `custom-ar-garble`) |
| 2 | a perf stack accumulated under the waiver fails the gate | child `best-stack-garble`: remove-one from the failing stack, add-one to a clean kit, re-bisect after the dominant cause | (second-hand) main cause prefill `SGLANG_PP_COMM_OVERLAP=1`, second `--pp-async-batch-depth 1`; overlap off -14.4 % at C104 (41,457 vs 48,408); patch v3 48,360 (-0.1 %) with 1319-prompt probe 0 garbled |
| 3 | GPU memory access fault (`Reason: Unknown`), rank death | inline `gpu-fault-localization` ladder; worked example child `index-share-maf` | knob bisect isolated index_share in 6 rounds; debug agent named `coop_topk_kernel` pc +700; fix -> 0 MAF on 3 nodes vs faults 23-100 min into load before |
| 4 | hang with GPUs spinning or ranks in different collectives | inline `collective-backend-hazards` | (second-hand) prefill hang = ranks in QuickReduce vs RCCL; QuickReduce off: no hang in ~4.5 h, prefill full chunk +13 % slower; decode cancel hang fixed in code (not GPU-verified) |
| 5 | DP attention, padded or idle ranks, eager fallbacks, spec decode | inline `idle-padding-rank-faults`: test idle/padded ranks explicitly | 4 distinct idle/padding bugs (index_share idle draft + 3 DP2 x DCP2 padding bugs) |
| 6 | before reporting a run or the final stack | inline `unresolved-faults` checklist: error-dropped records, OSL fulfilment, fault rates per instance-hour; re-run the gate on the final stack | constant small InvalidInferenceResultError counts; a 40.95 % output-token shortfall in the first real-acceptance run; a prefill MAF ~1 per 17-19 instance-hours (second-hand) |

The steps below are guidance and a minimum bar, not a checklist to polish: spend effort on the gate that can catch
the failure class at hand, not on formatting or completeness of trivia. The real-acceptance gate and the
simulated-acceptance rule are correctness protections and stay firm.

### Procedure for a new model (suggested order)

0. When a fault or garble would cost GPU hours to bisect, do the cheap analysis of `## Open directions` first (code
   read of the suspect path, upstream issue/PR search, the last batch lines / fault log / per-rank counters) and
   run an experiment only when it discriminates between named hypotheses (09-18: the global-flag hypothesis was
   killed by a code read; 10-20: the debug agent + disassembly named the kernel before any fix).
1. Agree the objective of the phase (throughput only vs correctness-constrained) and write it into the brief. On
   GLM-5.2 the user waived correctness for the perf phase (10-28), which is why the best number is not a verified
   stack.
2. With real acceptance (`SGLANG_SIMULATE_ACC_LEN` unset in the live decode container), on the exact perf config
   including CUDA graphs: run the gate of `correctness-gates` (smoke ladder, nonce, rank test, known-answer KV gate
   across DP ranks, 200-prompt garble probe at concurrency 64 with continuous arrival, long-context needle/multi-fact
   past the chunk size and the sparse-attention threshold). Prove each probe can fail on a known-bad config.
3. Record the real acceptance on workload-like prompts (it decides MTP depth and the forced value).
4. Switch to simulated acceptance for throughput; from now on a garbled smoke only proves KV moved.
5. Tag every lever by risk class: touches collectives / fused kernels / comm overlap / async depth / KV path /
   speculative path / idle ranks -> re-gate it with real acceptance before calling it "kept" (correctness).
6. Soak at load for longer than any observed time-to-fault (>1.5 h here) and count faults per hour per variant;
   count error-dropped records and per-request OSL fulfilment in the runs you report.
7. When a failure appears: classify it (garble vs MAF vs hang vs empty content), read the matching code path and
   logs, then go to the matching step of the decision guide; prefer one knob per round and keep the failing config
   as the known-bad reference.
8. Re-gate the final stack and publish the garble-free envelope next to the simulated peak, with the price of
   each unsafe flag.

### Decision rule

- A lever is **kept** only if its throughput gain is outside the noise band AND the real-acceptance gate passes
  with it. A gain within noise (custom all-reduce: +0.2 to +0.4 % on the PD decode) does not justify a
  correctness risk.
- A fix is **accepted** only with (a) a counter showing the trigger path was exercised, (b) zero faults over a run
  longer than the prior time-to-fault, (c) replicates on other nodes (the `index-share-maf` standard).
- A "clean" from a probe that was never shown to fail on a known-bad config proves nothing.

### Knobs that recurred (exact names; details in the children)

| knob | where | role in this branch |
|---|---|---|
| `SGLANG_SIMULATE_ACC_LEN=3.61` / `2.99` (+ `SGLANG_SIMULATE_ACC_METHOD=match-expected`, `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`) | decode env | perf mode; must be unset for any correctness run |
| `--disable-custom-all-reduce` | decode (and prefill) args | removes the custom-AR garble; also disables QuickReduce on SGLang/ROCm |
| `SGLANG_PP_COMM_OVERLAP=1`, `--pp-async-batch-depth 1` | prefill (PP4) | main / second garble cause on the best stack (second-hand) |
| `ROCM_QUICK_REDUCE_QUANTIZATION=NONE` | prefill env | prefill hang fix (second-hand); base image sets INT8 |
| `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=0` | both legs | known-answer gate 0/48 -> 48/48 (second-hand) |
| `--json-model-override-args '{"index_share_for_mtp_iteration": false}'` | both legs | workaround for the index_share MAF before the idle fix |
| `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=0` | decode env | fallback for the cancel hang (trades it for a write-after-free risk) |
| `HSA_TOOLS_LIB=/opt/rocm/lib/librocm-debug-agent.so.2 HSA_ENABLE_DEBUG=1 ROCM_DEBUG_AGENT_OPTIONS=--disable-linux-signals` | fault leg env | names the faulting kernel and pc; diagnosis only |
| `AMD_SERIALIZE_KERNEL=3` | fault leg env | synchronous host stack |
| `--disaggregation-enable-kv-checksum` | both legs | transfer validation only (misreports PP prefill -> TP decode) |
| `--max-total-tokens 300000` | prefill | capped pool to force eviction/reload in a gate (with a same-cap control) |

## Result

All throughput numbers below use simulated acceptance (timing only, no correctness claim). Score = AgentX total
tok/s per GPU over all P+D GPUs. Noise band (from the measurement nodes of the tree): same-node replicates
+-0.8-1.6 % at C80 and +-1 % at C104, node to node up to ~9-10 %; deltas under ~1-2 % are unresolved. Correctness numbers are counts on the
named probe, each a single pass unless stated.

### Children: headline results

| child | headline | reference | delta | conc | shape | date | status | evidence |
|---|---|---|---|---|---|---|---|---|
| `sim-acceptance-waiver` | real acceptance on AgentX-style prompts K5 2.67-2.81, K3 2.32-2.61; on real coding prompts K5 3.81-3.92, K3 3.12-3.24 | forced 3.61 (K5) / 2.99 (K3) | - | 40 / 16 requests | single-node TP4/DP4 | 2026-10-26 | info (waiver in force for the perf phase) | experiment |
| `correctness-gates` | cx90: 22/23 long-context tests with real acceptance (FAIL = reasoning 4101 tokens vs max_tokens 4096) | same config at sim 3.61 (garbled by design) | - | 1 (sequential) | same-node 1P1D P4D4, TP4/DP4 DPA, EAGLE 5/1/6 | 2026-10-14 | method | experiment |
| `custom-ar-garble` | R05 (decode `--disable-custom-all-reduce`): 8/8 coherent, min per-rank accept 2.8625 | R03 (custom AR on): 0/16, min 1.00 | - | 1 | cross-node 1P1D TP4/DP4 DPA both legs, SGLang 0.5.19, IndexShare off | 2026-09-18 | fixed (mechanism of the PD failure not established) | experiment; aggregated root cause second-hand |
| (same) | price: custom AR on 40,937 | off 40,777 (llr5) | +0.4 % | C80 | 4+4 PP4 prefill -> TP4/DP4 decode | 2026-10-24 | kept for perf (correctness waived) | experiment, single runs |
| `best-stack-garble` | llr44 (prefill PP comm overlap off) 41,457 | 48,408 (llr37/llr37r mean, overlap on) | -14.4 % | C104 | 4+4, EAGLE 3/1/4 | 2026-10-27 | info (price of the safe flag) | experiment |
| (same) | best garble-free-settings run llr48 44,245 (overlap off, decode custom AR off, async depth still 1) | 48,204 (llr37 mean of 3) | -8.2 % | C88 | 4+4 | 2026-10-28 | info; not gated, unstable (llr45 42,186 vs replicate 37,919) | experiment |
| (same) | llr37 + patch v3 48,360; full llr35 + v3: 1319-prompt probe 0 garbled, needle 16k 64/64, 100k 16/16 | 48,408 | -0.1 % | C104 | 4+4, other node pair | 2026-10-27 | kept (fix) | second-hand |
| `index-share-maf` | 0 decode MAF in A1+A2 on 3 nodes (idxf1a/b/c) + dbge6a with the idle fix | 8 faulting rounds with index_share true (faults 23-100 min into load) | - | C56 | same-node 1P1D P4D4, TP4/DP4 DPA, EAGLE 5/1/6, v0.5.21-based | 2026-10-20/21 | fixed | experiment + code read |
| (same) | idxf1a A2 21,814 (n=3 mean 21,289) | index_share false g4n3 A2 22,045 | -1.0 % (n=1) | C56 | same | 2026-10-20 | not a perf claim | experiment |

### The price of correctness (what each safe setting cost)

| safe setting | measured cost | reference | conc | date | evidence |
|---|---|---|---|---|---|
| decode custom all-reduce off | -0.4 % (llr5 40,777 vs llr6 40,937); teammate kit +0.2 % for on (37,400 vs 37,310); v0.5.19 stack off vs on +0.7 % at C40 (158,390 vs 157,362 total tok/s) and -4.2 % at C56 (117,407 vs 122,579) | custom AR on | C80 / C40 / C56 | 09-19, 10-23, 10-24 | experiment (teammate row second-hand); single runs |
| prefill `SGLANG_PP_COMM_OVERLAP` off | -14.4 % (41,457 vs 48,408) | overlap on | C104 | 2026-10-27 | experiment |
| prefill QuickReduce off (`ROCM_QUICK_REDUCE_QUANTIZATION=NONE`) | prefill full chunk 1505/1460 -> 1699/1654 ms (~13 % slower) | QuickReduce on | 2P1D C176 | 2026-10-19 | second-hand |
| patch v3 instead of flags off | -0.1 % (48,360 vs 48,408; different node pairs, single v3 run, cost not isolated) | unpatched | C104 | 2026-10-27 | second-hand |
| index_share off | ~0.3 % (teammate TP8 C80) | on | C80 | 2026-09 | second-hand |

### Incident ledger (what broke, how it was found, how it ended)

| incident | date | symptom | found by | cause | status | evidence |
|---|---|---|---|---|---|---|
| decode custom AR garble (PD, v0.5.19) | 09-18 | first token right, then `1!!!!!!!`, accept 1.25 | gate R03; 5-round bisect R03-R07 | decode custom all-reduce (mechanism not established for PD) | fixed by `--disable-custom-all-reduce` | experiment |
| index_share decode MAF | 09-18 .. 10-21 | decode `Memory access fault ... Reason: Unknown` 23-100 min in | knob bisect, debug agent, SGPR map, guards | eager IDLE draft step read stale indexer metadata | fixed (idle fix, upstream #45483 closed as duplicate of #45156) | experiment + code read |
| aggregated custom AR garble | 10-19 .. 10-23 | ~a quarter of GSM8K answers degrade under concurrency, also with MTP off | concurrency-64 probe | aiter CustomAllreduce registers graph-pool tensors at capture | fixed by a capture copy-in patch | second-hand |
| prefill hang (DPA prefill) | 10-15 .. 10-19 | 4 scheduler threads wait, GPU 100 % | rocgdb capture of active dispatches | ranks in QuickReduce vs RCCL | fixed by QuickReduce off | second-hand |
| DP2 x DCP2 padding bugs | 10-21 .. 10-22 | row-count mismatch, MAF | discriminators -> `AMD_SERIALIZE_KERNEL=3` -> debug agent -> bounds check | 3 DP-padding bugs with attn_tp > 1 + MTP | fixed (3 commits) | experiment (adopted kit, other session) |
| decode hang after client cancel | 10-21 | KVTransferError, then ranks in different collectives | py-spy + code read | rank-local deferred KV release | fixed in code, GPU repro not run | code read |
| JIT grouped top-k | 10-12 | known-answer gate 0/48 | 3P1D KV gate | `SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1` | fixed by =0 (48/48) | second-hand |
| best stack garble | 10-27 | probe 10/200 garbled, needle 13/64 at 16k | teammate real-acceptance check of llr35 | PP non-final chunk KV read before the stage forward finished | fixed by patch v3 (second-hand); residual 4/200 under a capped pool open | second-hand |
| debug agent abort | 10-22 | prefill scheduler abort (`rocm-dbgapi: fatal error`) | log | debug agent itself on amdgpu 6.16 | avoided (agent off for perf) | experiment |

## Environment

Placeholder form; full table in `items/env/environment.md`. Four software generations were involved:
SGLang `0.5.19.dev20260917+ga9fb1c3238`-based image (09-18 .. 09-23), SGLang v0.5.21-based
(`0.5.21.dev20261008+g11b1fb21de`, sglang HEAD `9f5d8712` + local diff; 10-09 .. 10-22), an SGLang v0.5.22-based
overlay `93034eba91` for the DCP kit (10-21 .. 10-23), and the 4+4 kit image (`0.5.22.dev20261018+g8dee3f6bdb`-based;
10-23 .. 10-28), all `${IMAGE}` (ROCm image + local patches). Hardware: 8 x AMD Instinct MI355X (gfx950) per node;
amdgpu driver 6.14.14 on some nodes and 6.16 on others (the debug-agent abort was on 6.16). Model GLM-5.2 MXFP4
(`${MODEL_DIR}`), DSA sparse attention (index_topk 2048), EAGLE MTP; KV over Mooncake (RDMA cross-node, HIP IPC
same-node). ROCm debug agent 2.1.0.70200 / rocm-dbgapi 0.77.4.70200 shipped in the v0.5.21 image.

## Watch out

1. **Simulated acceptance is timing-only.** Never gate a simulated run on coherence, never tear one down for garbled
   text (a healthy 4.6 h run was once torn down that way), never present the forced gauge as model behaviour.
2. **lm-eval accuracy is not a garble gate.** GSM8K 0.9697 on the garbling llr35 stack (last-number extraction).
   Read reasoning_content and finish_reason; read replies by eye.
3. **Gate shape matters.** 5-request and concurrency-1 gates missed batch-dependent garble; prompts must exceed the
   prefill chunk (the PP race only shows on multi-chunk prompts) and the sparse-attention threshold.
4. **Low-rate signatures need large samples.** A 1-3 % "bad start" association with custom AR on 200 prompts did not
   reproduce on 1319.
5. **Dominant causes mask secondary ones.** Items cleared while the dominant cause was on had to be re-tested.
6. **"Garble-free" envelope 37.9-44.2k was not gated** and still had async depth 1, which alone breaks long context
   (second-hand); do not quote it as a verified-correct throughput.
7. **The fast path can be fine in one shape and wrong in another.** TP4/DP4 custom AR garbled (index_share off), TP8
   was coherent (index_share on; teammate, second-hand); PD needed MTP for the garble, aggregated did not (aggregated
   result second-hand).
8. **Async HIP faults lie about their location.** The host stack named `fused_dsa_draft_extend_metadata`; the fault
   was in `coop_topk_kernel`. A dead rank looks like a hang for ~10 min (watchdog 600 s); Mooncake errors after it
   are consequences.
9. **Debug tooling in perf configs.** The ROCm debug agent aborted perf runs on amdgpu 6.16 (2/2); diff rendered
   commands against the baseline to catch inherited debug env.
10. **Inherited lossy defaults.** The base image sets `ROCM_QUICK_REDUCE_QUANTIZATION=INT8`; inspect the image ENV.
11. **Open items** (inline `unresolved-faults`): prefill MAF at `0xfffffffff000`, residual garble under a capped pool,
    DP2 x DCP2 graph-mode garble, OSL shortfall, constant error-dropped counts.

## Open directions

- **Not tried / not isolated** (GLM-5.2 results are priors, not rules): `DECODE_MTP=0` control for the 40.95 % OSL
  shortfall; GPU cancel repro of the deferred-KV-release fix (CPU tests only); the flag behind the fused-flag garbage;
  residual 4/200 garble under the 300k cap; prefill MAF `0xfffffffff000` under PP4; the garble-under-load matrix; 180
  x128p empty-content errors; idle-fix cost and runners other than `EagerRunner`; custom AR vs RCCL divergence
  (theory only); kernel-level RCA of the earlier fused DSA indexer fault (bypass only).
- **Where the conclusion could flip (inference from the recorded contrasts):** custom AR garbled TP4/DP4 but TP8 was
  coherent (second-hand), and PD needed MTP while aggregated did not; the QuickReduce hang needs per-rank tensor sizes
  to differ (DPA prefill; fixed-size decode graphs never hung); bug 3 of `idle-padding-rank-faults` exists because the
  idle short circuit was gated on CUDA, so a CUDA build may not hit it; patch v3 scored 48,360 in one teammate run on another
  node pair (no same-node A/B; flag off cost -14.4 %), so a safe-flag price is engine-version dependent and its cost
  still has to be measured.
- **Structural alternative if a fast flag cannot be made safe:** fix the race in code rather than pay the flag-off
  price (`best-stack-garble`, `pp-comm-overlap`, `pp-async-batch-depth`); change the collective shape (TP8 vs
  TP4/DP4, `decode-collectives`, `decode-dp-balance`); drop a layout whose padding paths keep faulting
  (`dp2-dcp2-hybrid` was rejected); re-plan the phase in `tuning-flow` with correctness as a constraint.
- **Cheap analysis before a GPU run (new model):** read with LSP/serena `EagerRunner._execute_idle` (eager_runner.py)
  and the indexer metadata init (`Indexer.__init__`), `process_batch_result_disagg_prefill` /
  `event_loop_overlap_disagg_prefill` (prefill.py), `pop_transferred` and the deferred KV release, the all-reduce
  dispatch (custom AR -> QuickReduce -> RCCL by local size), and `draft_model_build_scope` in eagle_worker_v2.py for
  draft/target global state. Search upstream (`gh search issues/prs`) for the fault signature; GLM-5.2 examples:
  #45483 (closed as duplicate of #45156), #45453 (merged), #36714, #37648, #39517, #23784. Read the last N batch lines
  before a fault, the `dmesg` fault class, per-rank acceptance, OSL fulfilment, and per-rank active dispatch on a
  hang. A code read that rules a hypothesis out (the global MoE fusion flag) makes the round unnecessary; a named
  kernel + pc or a rank-divergent decision makes the next experiment decisive.

## Sub-items

### `gpu-fault-localization` - GPU memory-access-fault localization ladder (method)

[ROCm tools, agnostic logic]. A MAF on MI355X prints only `Memory access fault by GPU node-N ... Reason: Unknown`.
Ladder that worked (index_share MAF 10-20; DP2 x DCP2 bugs 10-21):

| step | action (exact form) | what it gave on GLM-5.2 | evidence |
|---|---|---|---|
| 0 | find the first failing rank and time; translate `GPU node-N` (KFD node) to the HIP device | on these 8-GPU nodes KFD enumerates two CPU nodes first: HIP device i = KFD node i+2 (`node-9` = device 7 = decode DP3); VRAM hole of the dead rank confirms; offset changes with the host's NUMA node count | experiment |
| 0b | rule out hardware | `amd-smi metric --ecc`: one MAF said `DRAM ECC failure / SRAM ECC failure`; GPU3 UMC correctable 13,198,148, deferred 2; node excluded; ECC checked on every new node since | experiment |
| 1 | discriminator reruns (one knob each) | DP2 x DCP2 bugs: custom AR off, `SGLANG_DP_USE_REDUCE_SCATTER=0` (adopted kit); for index_share: chunk 65536 -> 32768, other node, custom AR off all still faulted, index_share false clean (6 rounds) | experiment (own for index_share; adopted kit for DP2 x DCP2) |
| 2 | `AMD_SERIALIZE_KERNEL=3` | synchronous host stack: NextN draft IDLE forward -> `_topk_transform_v2_paged` (DP2 bugs) | experiment (adopted kit) |
| 3 | ROCm debug agent, lean mode: `HSA_TOOLS_LIB=/opt/rocm/lib/librocm-debug-agent.so.2 HSA_ENABLE_DEBUG=1 ROCM_DEBUG_AGENT_OPTIONS=--disable-linux-signals` | wave pc, kernel, SGPR/VGPR dump, disassembly in eager and graph replay: `sgl::dsa_topk::coop_topk_kernel<2048,12,4096,1024>` pc +700 in both faults; overhead ~1.00x (matmul 1.00x, tiny launches 0.95-1.02x, graph replay 1.00x) vs 4.3x full mode (`--precise-memory --all`) | experiment |
| 4 | disassemble the image's code object, map SGPRs to kernel args | `s[40:55]` = CoopParams, `s76` = lengths[row]; row length 60,314 / 99,462 while the fault page was 47,616 / 45,056 B past the input -> buffer far narrower than the row (2048-wide k-only path), confirmed by a guard record (len 19,238 in a 2048-wide row, MAF 1 s later) | experiment |
| 5 | kernel log from a `--cap-add SYSLOG` container (`dmesg -T`) | UTCL2 client TCP (shader), PERMISSION fault, 2 MiB-aligned pages, WALKER_ERROR 0, MAPPING_ERROR 0 -> a compute kernel touched an unmapped address, not a DMA engine; dmesg clock ~49 s ahead of the server log | experiment |
| 6 | guards armed **before graph capture**, synchronous check on eager calls | guard versions v1-v4 and call-site guard v1 were blind (eager-only logging, counters allocated after capture, wrong path, async logger died with the process); v2 armed at `Indexer.__init__` caught the BAD call with its stack; v3 (dump + mask) 12/24 samples, 0 MAF | experiment |
| 7 | host-side bounds check before launch | `SGLANG_DEBUG_DSA_ROWS=1` (debug-only commit `bd6a337ab7`) raises before the GPU faults | experiment (adopted kit) |
| 8 | no-model micro-repros for each hypothesis | chunked host registration (24 GiB / 8 GiB chunks, then 420 GiB), cross-container IPC matrix 16/16, Mooncake TE pair, PID-guard pairs; one hour-long-run hypothesis (prefill MAF R005) was later explained as chunked host registration (H1) | experiment |

Traps: the debug agent aborted a prefill scheduler in 2/2 perf runs on amdgpu 6.16 (`rocm-dbgapi: fatal error:
os_queue_packet_id ... is not within [...]`; not seen on 6.14.14, cause not established) - perf runs use it off. When
adding the agent to an image, fail the build if apt touches `rocm-core` / `hip-runtime-amd` / `hsa-rocr`. A rank fault
looks like a hang: `/metrics` still answers 200 with `num_running_reqs` frozen while survivors wait for the 600 s
collective watchdog. Time-to-fault must be aligned to the sustained-load phase (warm-up is not load) and one observed
time is a sample, not a deadline. Engine debug aids may not support the model's KV pool (here: breakable decode graph
backend, `--kv-canary log`, KV checksum under PP4 -> TP4; second-hand).

### `garble-bisect-method` - Garble bisect method (method)

[agnostic]. Steps in the order that paid off:

1. **Read the signature.** Probe `What is 2+2? Answer with a single digit.` at temperature 0 with max_tokens 1/3/8:
   `1` / `1!!` / `1!!!!!!!`. In PD the first token is made by the prefill, so a right first token and wrong later
   tokens put the fault on the decode side; valid tokens in nonsense order mean numerics, not tokenizer/parser.
   Mooncake failure count 0 ruled out transport.
2. **MTP off first.** `DECODE_MTP=0` (confirm `--speculative-algorithm` absent): 16/16 coherent vs 0/16; it cleared
   the target model, the KV handoff, NIC pinning, router affinity and plain decode attention in one round.
3. **Low acceptance is a symptom, not a cause.** Accept rate 0.05 with wrong text means the target or verify/fallback
   is wrong; rejected drafts fall back to the target token.
4. **Rank-periodic patterns.** 16 identical sequential requests alternated between two garbage modes with period 4
   (= dp_size); per-rank acceptance bimodal (2.81 vs 1.00). It pointed at rank-indexed state but vanished with custom
   AR off: one shared cause can show different garbage per rank.
5. **Fill the 2x2.** AITER all-reduce fusion off + custom AR on still 0/16: fusion neither necessary nor sufficient.
6. **Kill attractive hypotheses by code read** before spending a GPU round (a global MoE fusion flag clobbered by the
   draft: ruled out because the draft build scope restores it).
7. **Remove-one / add-one** (teammate, best stack): remove one item from the failing stack (it must still fail),
   then add items back to the clean kit; concurrency-1 run separates deterministic from race; sweep 2k/4k/8k/14k/26k
   around the chunk size; HiCache off to speed restarts; re-test removals after the dominant cause is fixed.
8. **Crash bisect:** one knob per round across nodes, each round's rendered config token-diffed against its parent,
   and runs longer than the observed time-to-fault (index_share: 6 rounds).
9. **Judge by hand and by task.** An automatic classifier mis-scored truncated-correct replies; reasoning models put
   short replies in `reasoning_content` (content empty) - check both, use 512+ tokens; temperature 0 under DP
   attention gave 16 different strings, so check task correctness, not byte identity.
10. **Under load:** a garble report during high-concurrency AgentX was never reproduced; suggested matrix = idle
    control, then C64/C96/C128 with a nonce probe every 1-5 s, raw bytes saved, router vs direct decode path, then
    single toggles (second-hand, open).

### `collective-backend-hazards` - Collective-backend and cross-rank agreement hazards (hangs) (pitfall)

[agnostic]. Rule: any decision that gates a collective must be identical on every rank of the group.

| case | evidence | detail |
|---|---|---|
| prefill hang, QuickReduce vs RCCL | second-hand (teammate) | hang capture: TP0/1/3 in `ncclDevKernel_Generic_1`, TP2 in `quickreduce::allreduce_prototype_twoshot<CodecQ8>`. SGLang v0.5.21 picks custom AR -> QuickReduce -> RCCL per call by local tensor size; under DP attention prefill ranks have different sizes. `ROCM_QUICK_REDUCE_QUANTIZATION=NONE` on prefill: ~4.5 h without hang; prefill full chunk 1505/1460 -> 1699/1654 ms. An earlier 3P1D prefill hung 3 times at `copy_done.synchronize` with GPU 100 %; `HSA_NO_SCRATCH_RECLAIM=1` did not fix it; the cause there is inferred from the later capture. Decode uses fixed graph sizes and did not hang. |
| decode hang after client cancel | code read + CPU tests | after 36 cancelled requests ranks hung in different collectives (TP0/1 broadcast, TP2/3 all_reduce under `pop_transferred`). Deferred KV release freed pages on rank-local acks/deadlines, so prealloc admission diverged. Fix `c4eda0343e`: MIN-reduce ready flags, group decision for the empty-queue skip, RuntimeError on divergence; 4 of 5 new CPU tests fail on old code; GPU cancel repro never run. Release hunk superseded by merged sglang #45453. Cost: one 2-int gloo all-reduce per transfer poll (unmeasured). Fallback `SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE=0` trades the hang for a write-after-free risk. |
| lossy QuickReduce default | second-hand | code default NONE, but the base image ENV sets `ROCM_QUICK_REDUCE_QUANTIZATION=INT8`; both v0.5.21/v0.5.22-based images inherited it. QuickReduce alone off still left 44 garbled (vs 53-61) in an aggregated probe; `--disable-custom-all-reduce` disables both. |
| DP2 PD decode graph capture with custom AR off | experiment (adopted kit) | crashed at capture (`hipErrorCapturedEvent`), so the custom-AR-off arm is not testable in graph mode on that shape. |

### `idle-padding-rank-faults` - Idle / DP-padding ranks are a repeated fault source (pitfall)

[agnostic DP-attention]. Under DP attention, ranks without real work still run model code on padded or IDLE batches,
and spec decode plus eager fallbacks multiply the paths. Four bugs of this class were found:

1. **index_share MAF** (child `index-share-maf`): a PD decode batch without a DSA seed forces the whole DP group
   eager; the EAGLE v2 idle draft step ran under a forward-context backend that was not re-initialized, so the DSA
   indexer used stale lengths (e.g. 104,740) and `coop_topk_kernel` read past the buffer. Fix in
   `EagerRunner._execute_idle`: also `init_forward_metadata` on the active forward-context backend when it differs
   from `model_runner.attn_backend`. Validation: dbge6a 0 BAD / 0 MAF with the trigger exercised (pd_seedless 1360,
   draft_eager 3653 / 83,297 iterations); idxf1a/b/c 0 MAF on three nodes.
2. **DP2 x DCP2, padded output** (adopted kit): `graph_utils.padded()` did not pad a batch-major `[1, seq, H, D]` DSA
   triton prefill output -> 49 vs 50 rows. Fix `31309dc4f1`.
3. **DP2 x DCP2, idle indexer short circuit** (adopted kit): ROCm lacked the eager-IDLE indexer short circuit (gated on
   CUDA) -> idle DP group ran `topk_main_kernel` (v2 paged) on padded rows -> MAF. Fix `fdf73b6fb2`.
4. **DP2 x DCP2, in-place pad** (adopted kit): `_pad_inputs_to_size` extended `extend_seq_lens_cpu` in place, shared
   with pre-planned draft-extend DSA metadata -> q 42 vs 36 rows -> MAF in the paged MQA logits kernel. Fix
   `fa810b9f69`. The same in-place extend remains for two other fields (no pre-pad reader found).

Related (second-hand, earlier image): a decode fused DSA indexer fault under real MTP after 10-13 min, bypassed by
`--no-enable-dsa-fused-indexer` (GSM8K 1,319/1,319); suggested remedy a base including upstream #36714.
Test: force idle/padded ranks explicitly (low concurrency with DP > 1, seedless batches, eager fallbacks) and count
eager fallbacks after startup as a health metric. Cross-link: `decode-dp-balance`.

### `unresolved-faults` - Open correctness / fault items (pitfall)

[specific]. Still open at machine release (2026-10-28):

| item | numbers | what is known | evidence |
|---|---|---|---|
| prefill MAF at `0xfffffffff000` | ~1 per 17-19 prefill instance-hours, v0.5.21 and v0.5.22 | batch = small new + long cached prefix (553 new + 104,768 cached; at C32: 352-4,426 new tokens with 158,144-174,848 cached tokens, token usage 0.05-0.06); faulted GPU stays wedged until an admin GPU reset; not seen yet under PP4; address = -4096 suggests a page index -1 (inference only) | second-hand |
| residual garble under a capped prefill pool | patch v3 + `--max-total-tokens 300000`: 4/200 garbled, same-cap control also 4 | bug present under the cap independent of the change under test | second-hand |
| DP2 x DCP2 graph-mode garble | 3/200, 13/240, 27/320 (sim off, 40-concurrent); eager 0/40 | index_share and split indexer ruled out as necessary; recorded as a known risk by user decision | experiment (adopted kit) |
| single-server fused flags | `--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion` + custom AR gave garbage (bf16 and MXFP4 draft) | responsible flag not isolated; all e2e perf runs of that phase carried the flags | experiment |
| 40.95 % output shortfall | first real-acceptance run C40: requested 919,893 vs produced 543,225 tokens; 183 of 1067 requests short (worst -96.2 %), long and late-turn | not client cancel, not context overflow, not a hard cap; benign EOS vs MTP defect not separated; AgentX still reported 0 errors | experiment |
| constant InvalidInferenceResultError | 1-5 per point (P4D4), P8D8 3/5/32/185/487 rising to 7.43 % at c256; x128p exactly 180 per bench | one source found: warm-up max_tokens=1 emitting a single `<think>` token -> empty content (second-hand); the 180 and the saturation growth not investigated | experiment |
| garble under AgentX load | reported, never reproduced | probe matrix designed (garble-bisect-method step 10) | second-hand |

Frequency-check any log line adjacent to a fault before treating it as a lead. In one prefill MAF (12 min into
profiling, right after a 4,277-token chunk with 123,328 cached tokens; main thread in synchronize, a Mooncake transfer
worker mid-copy) the neighbouring "untuned BF16 GEMM shape" line occurred 3,240 times in 3,384 batches, so it was
noise. Closest upstream look-alikes: sglang #37648 (open; KFD fault after ~24 min of long-context agent load, no
PD/HiCache) and #23784 (closed, no fix). That fault's root cause was later established as chunked host registration
(experiment, 2026-10-10).

## Sources

- pack-up glm52-mtp-garbled-decode-rootcause (2026-09-18): notes §1, §6-§8; working process R03, R04.
- pack-up glm52-1p1d-samerail-c32-c40 (2026-09-18): notes §3, §8; debug working process R01.
- pack-up glm52-agentx-c40-realacc (2026-09-18): notes §2-§3.
- pack-ups glm52-agentx-t2sweep-simacc and glm52.p8d8.agentx-sweep (2026-09-20): notes, DSA top-k indexer bug analysis.
- pack-up samenode-v0521-agentx-c44 (2026-10-10) and 1p1d-v0521-agentx-c44 (2026-10-12):
  working process R004-R020, runbook (ROCm debug agent).
- pack-up glm52.v0521-prefill-kv-bottleneck (2026-10-14): notes §x128p.
- pack-up glm52.v0521-idxshare-maf-fix (2026-10-21): README, notes §1-§4, REPRODUCE §3, patches.
- pack-up glm52.dcp4-pd (2026-10-22, adopted kit): notes §6, §8-§11; patches README; design r5 plan.
- patch inventory (2026-10-27): INDEX D10-D31, PR status.
- teammate notes: 2P1D v0.5.21 result §2.4/§2.8; 3P1D result §4.12; v0.5.22 2P1D memfault evidence; v0.5.22
  correctness mix README; prefill-opt bisect README (2026-10-27); r1r4 smoke review.
- debug ledger (2026-10-13 .. 10-21 polls); the five child handoffs listed above.
