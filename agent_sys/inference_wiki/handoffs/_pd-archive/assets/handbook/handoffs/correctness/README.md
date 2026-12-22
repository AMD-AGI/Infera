# Correctness under performance tuning

Completed diagnostic/reproduction procedure and selected observed outputs.

**What this is.** The parent node of the correctness branch of the PD-AgentX tuning tree. It is not a throughput lever. It applies to every PD deployment that is tuned under a correctness waiver, in particular with speculative decoding (MTP / EAGLE) benchmarked at a forced acceptance length, DP attention, CUDA/HIP graphs, chunked or pipeline-parallel prefill and fast collective paths. Transferability: **[agnostic]** (the method and the failure classes); the concrete bugs are ROCm / aiter / SGLang / DSA specific and are labelled so.

**What happened on GLM-5.2, in four facts.** 1. Every throughput number of the campaign was measured with simulated acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 at EAGLE 5/1/6, 2.99 at EAGLE 3/1/4). Stability faults were found with a localization ladder, not by reading host stacks: the index_share decode MAF (child `index-share-maf`) was an eager IDLE (DP-padding) draft step reading stale indexer metadata (experiment + code read); a prefill hang was ranks in different all-reduce backends (second-hand, teammate rocgdb capture); a decode hang was a rank-local KV-release decision (code read + CPU tests; GPU repro not run).

**Takeaway for a new model.** Build the real-acceptance gate (child `correctness-gates`) before the first throughput run, re-run it on every lever that touches numerics, communication, the KV path, the speculative path or idle/padded ranks, and on the final stack; measure the price of each unsafe flag next to the fast config; and when something breaks, bisect one knob per round with the methods below (inline `garble-bisect-method`, `gpu-fault-localization`). Report the garble-free envelope separately from the simulated-acceptance peak.

## Source and conditions

Original recorded handoff: `correctness`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| llr6 vs llr5 (decode custom AR on) | 40937 | 40,777 (off) |
| cx90 correctness suite | 22/23 | same config at sim 3.61 |
| idxf1a/b/c (idle fix) | 0 decode MAF in A1+A2 on 3 nodes | 8 faulting rounds, faults 23-100 min into load |
| prefill QuickReduce off | prefill full chunk 1699/1654 ms | 1505/1460 ms (QuickReduce on) |
| JIT grouped top-k off | 48/48 | 0/48 with SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=1 |

## Procedure

Diagnostic commands with placeholders: `items/command` (smoke ladder, sim-env check, per-rank acceptance, error and
output-fulfilment accounting, fault-localization env, kernel-log read, hang capture). The full gate suite is in the
child `correctness-gates` (`items/code/correctness_tests.py` there).

### Decision guide (which child / sub-item applies when, in order)

| step | situation | use | measured effect on GLM-5.2 |
|---|---|---|---|
| 0 | before the first throughput run on a new model / image | child `sim-acceptance-waiver` (decide the waiver and its rules) + child `correctness-gates` (build and calibrate the gate with real acceptance) | gate on the best same-node perf config (cx90 = the pf90 config with simulation off): 22/23 long-context tests, the FAIL = reasoning ran out of max_tokens 4096; gate R03 caught the decode custom-AR garble 0/16 |
| 1 | output wrong (garbled, degenerate, word salad) | inline `garble-bisect-method`; first axes MTP on/off and custom all-reduce on/off | 09-18: max_tokens 1/3/8 ladder put the fault on decode in one minute; MTP off 16/16 coherent vs 0/16; decode `--disable-custom-all-reduce` 8/8 (child `custom-ar-garble`) |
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

## Applicability

Drawn from the GLM-5.2 MXFP4 PD campaign of 2026-09-18 to 10-28 (DSA sparse attention with index_topk 2048, EAGLE/NextN MTP, fp8_e4m3 KV) on 8 x MI355X nodes with amdgpu 6.14.14 or 6.16, using SGLang PD disaggregation and Mooncake KV transfer (RDMA cross-node, HIP IPC same-node) across four software generations: v0.5.19- and v0.5.21-based images, a v0.5.22-based DCP overlay and the v0.5.22-based 4+4 kit image. The shapes were cross-node and same-node 1P1D P4D4, DP2 x DCP2 and DCP4 decode legs, and a PP4 x TP1 prefill with TP4/DP4 DP-attention decode. Throughput was measured with simulated acceptance and correctness with real acceptance; the QuickReduce hang, JIT grouped top-k and aggregated custom all-reduce results are second-hand. The method and failure classes transfer; the concrete bugs are ROCm, aiter, SGLang and DSA specific.

## Watch out

1. Every throughput number taken with SGLANG_SIMULATE_ACC_LEN (3.61 or 2.99) is timing-only, and a garbled smoke under simulation only proves that KV moved. Never tear down a simulated run for garbled text, and never present the forced gauge as model behaviour.
2. The fastest simulated stack garbled under real acceptance (second-hand check), and the settings run as garble-free were never gated and still used --pp-async-batch-depth 1. Do not quote either as verified-correct throughput; report a gated garble-free envelope separately.
3. Accuracy-only evals are not garble gates: an lm-eval GSM8K run with last-number extraction scored high on a stack that garbled. Read the replies, reasoning_content and finish_reason; finish_reason length with empty content is a max_tokens budget artifact.
4. Gate on the exact perf config including CUDA graphs, at concurrency with continuous arrival, with prompts longer than the prefill chunk and the sparse-attention threshold and requests on every DP rank; 5-request, concurrency-1 and eager-only gates missed real failures. A probe never shown to fail on a known-bad config proves nothing, and 1-3 % signatures need 1000+ prompts.
5. Async HIP faults lie about their location: the host stack named the wrong kernel, a dead rank looked like a hang for about 10 min, and later Mooncake and watchdog errors were consequences. The KFD node id is not the HIP device index, and HBM ECC failures look like memory access faults.
6. Keep diagnostics and lossy defaults out of perf configs: the ROCm debug agent aborted perf runs on amdgpu 6.16 (2/2), and the base image sets ROCM_QUICK_REDUCE_QUANTIZATION=INT8. Diff rendered launch commands and image ENV against the baseline.
7. Any decision that gates a collective must be agreed by all ranks: choosing QuickReduce or RCCL by per-rank tensor size diverged under DP attention and hung the prefill (second-hand). Idle and DP-padding ranks also run model code; four bugs of that class were found, so test them explicitly.
8. Count error-dropped records and per-request output fulfilment in every reported run: the first real-acceptance run delivered far fewer output tokens than requested while the benchmark reported 0 errors.
