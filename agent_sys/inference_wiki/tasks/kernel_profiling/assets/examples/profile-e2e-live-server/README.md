# E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `bottleneck:kernel` `method:profiling` `model:glm-5-2` `engine:sglang` `hardware:mi355x`

**Source** Infera Knowledge handoff `profile-e2e-live-server` from the original `kernel_profiling` task package (draft, historical).

## Purpose

What this is: the toolbox used to profile GLM-5.2 (MXFP4 MoE + DSA sparse MLA + MTP/EAGLE, MI355X, SGLang
v0.5.19-v0.5.22 ROCm images, Mooncake KV transfer, InferenceX AgentX client) **on the running PD-disaggregated
server under real load**, as opposed to the offline decode bench (handoff:profile-ep8-c256-decode,
handoff:tool-inprocess-step-bench). It is one `kernel_profile` instance: tools and profilers used, operating points,
op/kernel shares per phase (draft / verify / draft_extend, prefill PP stages), communication share, **what could not be
seen** (the target-verify HIP graph had 0 kernel records for the whole campaign), and the targets it suggested.

Transferability: [agnostic] for the layer order, the probes and the traps; [arch:MTP] for the
draft/verify/draft_extend graph split; [specific] for the GLM-5.2 numbers (they are priors, not rules).

Takeaway for a new model, in one paragraph: localize with free counters first (scheduler logs, `/metrics`, node
probes, py-spy), instrument the suspect boundary second (log-only timers, LD_PRELOAD shims), and pay for a torch/kineto
trace third, in a **separate collection-only run** (a profiled run scored -6.6 %). Before reading any share from a
trace of a graph-captured decode, **count kernels per `hipGraphLaunch`**: on this stack the target-verify graph
recorded 0 kernels in the live server with ROCm defaults, and both workarounds the leader tried failed (eager decode
crashed, `rocprofv3 --attach` wrote nothing). A teammate later made it visible with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`
(1,937 kernels per step, 40/40 steps; second-hand), which conflicts with the decode-bench README rule "Do not set
`DEBUG_CLR_GRAPH_PACKET_CAPTURE`" — the two were measured on different graphs, see "Graph visibility" below.
Establish a working graph-interior profiling path at bring-up of a new model, before kernel targets are chosen.

## How to run

Full commands with placeholders: `items/command`. Analysis scripts: `items/code/` (see `items/code/code.md`).

### Layer order (cheapest first)

| layer | method | cost | answers | how (short) |
|---|---|---|---|---|
| L0 logs | scheduler `Decode batch` / `Prefill batch` lines, aiperf export | seconds, no run | which PD stage binds; step ms at matched load; mix drift | implied step ms = 1000 x running x accept / gen tok/s; wall ms/step = window / (lines x 40 / nDP); bin by running (pdx:analysis-toolkit) |
| L1 gauges | 5-s `/metrics` sampler on both legs, every DP rank; Little's-law residence | free during a run | per-stage residence, decode saturation (prealloc-wait fraction) | `metrics_sampler.py OUT.tsv DURATION 5 decode=... prefill=...`; `residence.py` (pdx:bottleneck-localization) |
| L2 node probes | 1-s NIC hw counters per rail, per-core `/proc/stat`, `rocm-smi`, `top -H`; GPU telemetry | read-only | wire vs host CPU vs GPU saturation; throttling | `node_probe1s.sh <out> 120` on both nodes; always diff t0/t1 |
| L3 stack sampling | `py-spy dump` (count active threads), `py-spy record --idle --nonblocking` from a SYS_PTRACE sidecar, warm-up watcher | read-only | serialization, host syncs, wedges | see items/command step 3 |
| L4 boundary instrumentation | log-only Mooncake sender timers (`XFER_LOG`/`XFER_STATS`), `hipMemcpyAsync` LD_PRELOAD shim, overlay engagement lines | one mount + env | queue wait vs GPU-event wait vs wire vs pack | pdx:sender-queue-shard, pdx:dcp-pack-fix, pdx:same-node-hip-ipc, pdx:tools |
| L5 torch/kineto | SGLang `POST /start_profile` on the live server (decode 40 steps, prefill 20-30) | perturbs the run | step anatomy, graph segments, idle gaps, kernel ranking | items/command step 4-6 |
| L6 offline bench | in-process decode bench `--profile` | ~6 min per point | exact shapes, per-call cost model | handoff:tool-inprocess-step-bench, handoff:profile-ep8-c256-decode |
| L7 GPU fault tools | lean ROCm debug agent, `AMD_SERIALIZE_KERNEL=3`, disassembly + SGPR map | ~1.00x lean | which kernel faulted, with which arguments | items/command step 8 |
| L8 GEMM-shape harvest | aiter `not found tuned config` lines in the live log | grep | which GEMM shapes fall back at the operating point | handoff:gemm-retune-decode |

Rule that runs through all of it: two independent evidences before naming a bottleneck (e.g. node probe GPU 100 % +
decode prealloc waits for "decode-bound"); instrument a boundary only when a stage is implicated and the wire/GPU is not
saturated; trace last.

### Live torch/kineto window (procedure)

1. Decide the trigger: by time (25 min into the AgentX "Phase profiling" phase, the leader's combined capture) or by
   load (poll `sglang:num_running_reqs` on `/metrics`, fire when >= MIN). Fire in the steady window, never during
   warm-up (decode gauges are 0 there).
2. Collection-only run: do not score it. If you also need a score, run the same config again without the profiler.
3. `POST /start_profile` with `num_steps` (decode 40, prefill 20-30), `activities ["CPU","GPU"]`; for a lighter trace
   `with_stack false`, `record_shapes false` (the v0.5.21 8-step variant). The prefill window was taken 5 min after
   the decode window; even so, the prefill trace save stalled PP stages 45-49 s (budget for it, or profile one leg
   per run).
4. Copy traces out with `docker cp` after the client stops; one file per DP/TP rank.
5. **First check — graph visibility**: run `items/code/dtrace_graph_launch.py TRACE.json.gz`: it maps each kernel's
   `args.correlation` to the `hipGraphLaunch` it came from and prints kernels per launch for draft / verify /
   draft_extend (3 launches per step, MTP stack) plus "launches with 0". Any graph with 0 kernels: the shares are not
   readable; go to "Graph visibility".
6. Then the breakdown: `dtrace_cat.py` (verify ms/step by category per rank), `trace_step_breakdown.py` (kernels
   attributed to `step[VERIFY|DRAFT|DECODE|EXTEND]` CPU spans via launch correlation, regex categories with `--cat`
   overrides and an uncategorized-top list), `kineto_gaps.py` (every GPU idle gap > 1 ms with the CPU launch of the
   gap-ending kernel, the previous sync and enclosing annotations).
7. Sanity checks before reporting: per-stream kernel sum <= window (late end timestamps), top kernels of each regex
   category checked against their call sites, kernel-time sum vs step time (busy %), ranks within ~1 ms of each other.

### Graph visibility: choose the path

| option | what | result on GLM-5.2 | evidence |
|---|---|---|---|
| defaults (packet capture on) | torch profiler / kineto via roctracer | live: verify 0 kernels, draft 94 / draft_extend 57-58 per step (teammate 07:04 trace); leader llr7r: verify 0 on all ranks; DCP4 trace 1 of 20 verify launches had kernels | experiment |
| `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` in the decode container env **before process start** | per-node dispatch at replay | verify 1,937 kernels per step, 40/40 steps, GPU busy 95 %; low-load step 30.3 ms "consistent with the step model" (not an A/B) | second-hand (teammate, 10-30) |
| eager decode (`--disable-decode-cuda-graph`) | profiler sees eager kernels | llr18: start-up crash `topk.hip:184 lengths must have one entry per score row`, then a memory access fault | experiment |
| `rocprofv3 --attach <pid> --attach-duration-msec 3000 --kernel-trace --memory-copy-trace` | system tracer attach | llr19: reported success, wrote no files (rocprofiler-sdk 1.1.0; single attempt, cause not investigated) | experiment |
| offline bench, graph ON | torch.profiler window inside the bench | verify and draft_extend visible, draft-decode graph 0 kernels | experiment (pdx:decode-step-anatomy) |

Cheap pre-checks before a GPU run (deep analysis first):
- `strings $(python3 -c 'import torch,os;print(os.path.dirname(torch.__file__))')/lib/libamdhip64.so* | grep GRAPH_PACKET_CAPTURE`
  or the system `libamdhip64.so`: does this build read the flag (the teammate confirmed it on a ROCm 7.2 image).
- Parse footgun (CLR source read, `rocclr/utils/flags.cpp:174` at tag rocm-7.2.0): the bool is
  `strcmp(value,"true")==0 || atoi(value)!=0`, so `TRUE` (uppercase) **disables** capture. Use `0` / `1`.
- Whether capture is in force at all for a given graph: in the CLR source (`hip_graph_internal.cpp`
  `GraphExec::Init`) the flag is consulted only when `max_streams_ == 1` (a linear graph); a branching graph never uses
  packet capture. One log line reads it off the running system: `AMD_LOG_LEVEL=4 AMD_LOG_MASK=0x4000 ... | grep
  "GraphExec::Run max_streams"` (proposed in the profiling research, not run).
- Read upstream (issue bodies read with `gh api` on 2026-11-02; status open/closed as of that day):
  - ROCm/rocm-systems#14586 (open): rocprofiler-sdk 1.1.0 kernel-dispatch tracing SIGSEGVs HIP graph replays while
    packet capture is on (ROCm 7.2.0: 2/2 and 8/8 runs in its microbench); with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0`
    traced runs are clean; cost of `=0` untraced 1.7 -> 2.7 us per graph kernel (500 small kernels per graph). It is
    about rocprofv3 crashes, not about missing torch-profiler records; whether it relates to the empty llr19 attach is
    not established.
  - ROCm/rocm-systems#13882 (open): on MI355X / ROCm 7.2.0 / torch 2.9.1, roctracer records of eager ops queued behind
    a graph replay on the same queue get begin inside the replay and late end timestamps (9 ms vs 23 us) - the same
    symptom class as the late-end-timestamp trap (Watch out 7); it does not mention packet capture.
  - Neither issue states the teammate's mechanism ("with capture on, roctracer records only some replays"); that
    mechanism stays unverified here (the teammate also cited a third-party PR, not read).
  - ROCm/rocm-systems#9697 (closed): "Report all kernel timestamps in graph profiling trace" - fixes kernel-name
    overwrite in the 7.14 segment scheduler; that scheduler (and its `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING` flag) is
    absent in 7.2.0, but 7.2.0 has the same pointer-to-local kernel-name pattern (source read; effect not claimed).
  - sgl-project/sglang#31545 (closed): ROCm 7.2 / MI355X, kernels captured but 92 % land after the last step marker;
    AMD-AGI/TraceLens#827 (closed): graph kernels share the `hipGraphLaunch` correlation id.
  - Searches for a new stack: `gh search issues --repo ROCm/rocm-systems "graph packet capture profiler"`,
    `gh search issues --repo pytorch/kineto "hipGraphLaunch"`, `gh search issues --repo sgl-project/sglang "profile cuda graph rocm"`.
- Decide by kernels per launch, not by "the trace has kernels".

### Other live methods (procedure summary)

| method | command core | read | decision |
|---|---|---|---|
| py-spy dump | `docker exec <ctr> py-spy dump --nonblocking --pid <p>` for each python process, 3-12 dumps 10 s apart | which threads are busy; count active `transfer_worker` threads per scheduler across dumps | one busy worker of N = serialization; main thread in a sync = host-bound step |
| py-spy record from a sidecar | `docker run --rm --pid container:<ctr> --network none --cpus 1 --cap-add SYS_PTRACE <image> py-spy record --nonblocking --idle --threads -r 100 -d 20 -f raw` | % of samples per frame on MainThread | > 10 % in `.item()` / `synchronize` = host sync on the step path |
| warm-up watcher | if "End of disaggregation warmup" absent after 300 s, two py-spy dumps 60 s apart of every python process | JIT compile vs hang vs I/O wait | name the wedge before forming hypotheses |
| node probes | `node_probe1s.sh <out> 120` on both nodes | NIC GB/s vs line rate, retx, per-core busy, GPU use/VRAM | wire < 10 % of line rate: more RDMA bandwidth not indicated |
| `/metrics` sampler | 5-s scrape of every DP rank on both legs | stage residence by Little's law; closure vs client e2e - TTFT | closure within ~0.3 s before trusting residences |
| send-boundary timers | patched `disaggregation/mooncake/conn.py`, prefill only, `XFER_LOG=1` or `XFER_STATS=1` | queue wait / event wait / transfer / pack per call | a sub-step 100x its isolated kernel time is waiting, not working |
| LD_PRELOAD HIP shim | `hipcc -shared -fPIC -O2 -o libhipxfer.so hipxfer_trace.c -ldl -lpthread`; `LD_PRELOAD` on the prefill | per batch wall / host enqueue / sync wait / GPU span | drop `OVERFLOW` batches; raise the copy cap first |
| ROCm debug agent | `HSA_TOOLS_LIB=/opt/rocm/lib/librocm-debug-agent.so.2 HSA_ENABLE_DEBUG=1 ROCM_DEBUG_AGENT_OPTIONS=--disable-linux-signals` | faulting kernel + pc + SGPRs | stability runs only; ladder: toggles -> `AMD_SERIALIZE_KERNEL=3` -> agent -> host-side bounds check |
| silent graph fallback | `docker logs <dec> | sed -n '/The server is fired up/,$p' | grep -c "NCCL INFO"` (needs `NCCL_DEBUG=INFO`) | eager collectives after start-up | want 0; check-only run (floods capture logs) |
| scheduler-log parsing | `bneck.py`, `decode_stats_dcp.py`, `step_quantiles.py`, `busiest_rank_binning.py` | step ms vs running, per DP rank | validate each parser on a run with a known answer first |
| PP ring trace (teammate) | per-PP-rank 30-step traces, `prefill_pp_critical.py TRACE_PP0..3` | per-stage busy / idle-before-step / own delay split by cause | which stage owns the ring stall |

## Result

Operating points: GLM-5.2, 4+4 GPUs PD (PP4 prefill or TP4/DPA4; decode TP4/DPA4 + EAGLE), AgentX C80-C104, simulated
MTP acceptance (`SGLANG_SIMULATE_ACC_LEN` 3.61 or 2.99): speed only, never correctness. Single captures (n=1) unless
stated. Run ids: llr7 = the 4+4 reproduction stack of 10-24 (41,679 tok/s/chip), llr7r = its profiled replicate,
llr14/18/19 = later stack and its diagnostic variants, dcpx = DCP4-decode rounds, E10 = the teammate's stack of 10-30.

### Decode step anatomy (live)

| capture | step | shares | visibility | evidence |
|---|---|---|---|---|
| llr7r, leader, 40 steps x 4 ranks | p50 50.93 ms | verify graph ends <= 42.3 ms (p50) / 42.5 (mean) after launch = 84 % (upper bound, in-order stream assumption); draft 4.12; draft_extend 2.21; non-graph 0.55; GPU idle ~0.86 ms (1.7 %) | verify 0 kernel records; recorded GPU events 273.7 of 2053.6 ms span (rank 2) | experiment |
| teammate 10-30 07:04, E10, C104 | ~59 ms | draft 94 / verify 0 / draft_extend 57-58 kernels per step; 8,770 kernels of which 6,059 from graph replay | verify invisible | second-hand |
| teammate 10-30 16:40, E10, C104, packet capture off | 55.6 ms | verify MoE GEMM 17.0 (31 %), dense GEMM 8.0 (14 %), comm 8.0 (14 %), sparse MLA 7.0 (13 %), indexer 3.6 (6 %), other 3.5 (6 %); draft+draft_extend 4.7 (8 %); eager 0.9 (2 %); GPU idle 3.0 (5 %); ranks within < 1 ms | verify 1,937 kernels/step, 40/40 | second-hand |
| DCP4 decode (dcp round r2), bs 24 / running 30 | verify 70.6 ms | RCCL 17.8 (25.2 %, 314 kernels), indexer logits 15.6 (22.1 %), MoE GEMM 10.3, indexer top-k 9.3, other GEMM 8.0, sparse MLA 3.4; draft and draft_extend 3.41 each | 1 of 20 verify launches carried kernels (one-sample read) | experiment |
| v0.5.21 same-node, fresh stack, 8 steps x 4 DP | — | "gap A" 8.5-10 ms per step: forward stream idle after `hipStreamWaitEvent` on the schedule stream (~14 % of step); "gap B" 2.4-4.3 ms CPU-late launch around draft_extend | kineto_gaps | experiment; mechanism not established |

Communication share: 14 % of the 55.6 ms step (teammate, per layer RCCL all-gather ~42 us + aiter all-reduce ~55 us +
dp_scatter copy ~10 us, second-hand); 25.2 % RCCL on the DCP4 verify step. Targets suggested: post-MoE combine as aiter
reduce-scatter (teammate microbench 22.7 vs 39.5 us at 64 rows/rank, estimate -1.3..-2.4 ms/step, not run e2e);
host-sync `.item()` in EAGLE verify prep (>= 0.86 ms/step, open); MoE GEMM bandwidth (KF kernels already deep-tuned).

### What each live method found

| method | finding | value | led to / status | evidence |
|---|---|---|---|---|
| combined capture llr7r (probes + 3 py-spy + 40-step decode + 20-step prefill trace) | profiled run scores lower | 38,935 vs llr7 41,679 (-6.6 %); prefill save stalled PP2 49.1 s, PP3 49.1 + 45.9 s | rule: never quote a profiled run | experiment (~82 % attribution to the window is inference) |
| llr7r prefill trace | PP stage busy | 72.5 / 73.6 / 76.3 / 75.3 % of cycle (PP0-3); inter-step gaps 101.0 / 98.7 / 88.0 / 87.7 ms; PP0 step p50 257.9 ms | serial CPU handshake between stages | experiment (profiler overhead may inflate gaps) |
| py-spy sidecar record (v0.5.21) | decode MainThread | 65-76 % in `synchronize <- resolve_seq_lens_cpu`; 12-23 % in `seq_lens.max().item()`; fresh run 22.3-22.7 % vs warm 11.5-12.1 % in the `.item()` sync | open | experiment |
| py-spy dumps (llr7r) | host sync | 10-11 of 12 samples in `graph_variants.select` `.item()`; GPU idle draft-end -> verify launch p50 0.56-0.61 ms + ~0.30 ms between steps | open, fix not attempted | experiment |
| py-spy dump (v0.5.21 prefill) | silent wedge | main thread in zmq send <- `emit_kv_metrics` | NOBLOCK publisher (fixed) | experiment |
| py-spy dumps, prefill senders (dcpx6) | transfer serialization | exactly 1 active transfer worker per prefill DP in each of 10 dumps | hashed room shard 19,691 -> 21,302 (+8.2 %) | experiment |
| send-boundary timers | DCP pack | 91 % of send time, 77.6 ms per pack vs 0.66 ms isolated kernel | cached metadata + priority stream 19,997 -> 24,753 (+23.8 %) | experiment |
| node probes llr7r | wire load | prefill tx mean 16.35 / p90 33.45 / max 65.9 GB/s = 8.2 % of 4 x 400 Gb/s; retx 0 | "more RDMA bandwidth not indicated" | experiment |
| node probes + queue readout, C96 | decode-bound verdict | decode GPUs 100 %, VRAM 286-288 / 288 GiB, KV 0.90-0.91, prealloc > 0 on 57-61 % of lines, step p50 55.0-55.6 ms; prefill GPUs 61-81 % | decode work prioritized | experiment |
| GPU telemetry sampler | throttling ruled out | decode power vs step time r = -0.64 (slow windows draw ~30-46 W less: idle gaps, not throttling); prefill PPT-throttled 10-28 % | engine mechanism chased instead | experiment |
| `/metrics` sampler | residence closure | decode #running / lambda vs client e2e - TTFT within 0.05-0.28 s in 9 windows | residences trusted | experiment |
| TTFT decomposition (same-node C40) | TTFT split | queue 1.10 s (21 %), bootstrap 0.02, compute 2.28 (43 %), KV transfer 1.91 (36 %); sum 5.31 vs client 5.61 s | — | experiment |
| LD_PRELOAD HIP shim (same-node) | HIP copy rate | clean batches wall/GPU-span median 1.00 (p90 1.25), 4.89 GiB/s per copy; 14,664 of 40,641 batches overflowed the 1024-copy cap | open (why ~4.9 GiB/s) | experiment |
| ROCm debug agent (lean) | MAF | 16 waves MEMORY_VIOLATION at pc +700 of `coop_topk_kernel<2048,...>`; fault ~45-47 KB past input base; overhead lean 1.00x, full mode 4.3x | k-only path confirmed, fix kept | experiment |
| NCCL INFO counter | silent eager fallback | ~17.8k eager collective lines per rank (index_share true) vs 0 | config decision | experiment |
| untuned-GEMM harvest | decode shapes | csv #1 75 rows, csv #2 49 rows; prefill 3,523 distinct shapes | +0.9 % (47,014 -> 47,447), step p50 43.3 -> 42.1 ms | experiment |
| teammate PP critical path (llr37 stack, C104, 27 steps) | ring stall | PP0 busy 247 / idle 188 / own delay 27 ms per step (pp recv 61, sync 40, evict/load-back 28, hicache pp sync 28, pp send 23); PP1 239/195/61; PP2 242/219/22; PP3 236/222/5 | eviction-headroom lever | second-hand |
| teammate scheduler-thread census, PP0 | blocking calls | 35 % of 13,330 ms in blocking runtime calls; `hipEventSynchronize` in HiCache `writing_check` 3,700.8 ms x42; PP1 `hipMemcpyWithStream` 459.8 ms over 16 calls | E1 headroom +2.6-3.0 %; E4 queued, no result | second-hand |
| teammate log step model | fixed vs per-request | step ~= 25.8 ms fixed + 1.09 ms x busiest DP rank's running (corr 0.943 vs 0.692 own rank) | the fixed part is what a kernel profile must explain | second-hand |

Status: `method` (an instance of the live-profiling path). The production-batch verify interior on the leader's stack
remained unknown for the whole campaign; kernel targets were chosen from a B=4/rank offline profile.

## Environment

- Hardware: <prefill-node> and <decode-node>, 8x MI355X (gfx950, 288 GiB) each, 8 RDMA rails (ionic NICs, 400 Gb/s
  each); 4+4 GPUs per PD pair. Cross-node <prefill-node> -> <decode-node>; one same-node phase.
- Software: `${IMAGE}` = SGLang v0.5.19 / v0.5.21 / v0.5.22-based ROCm images + local patches; ROCm 7.2.0,
  torch 2.9.1+rocm7.2.0 (kineto via roctracer and rocprofv3 1.1.0 were read off the decode-bench image of the same
  ROCm/torch versions; not re-read on every live image), py-spy in the image,
  Mooncake transfer engine, aiter; amdgpu 6.16 (debug agent aborted a scheduler there).
- Client: InferenceX AgentX trace replay (aiperf), C80-C104.
- Details: `items/env/environment.md`.

## Watch out

1. A profiled run is not a score (-6.6 %); a prefill trace save stalls the whole pipeline. Collection-only runs.
2. Graph kernels can be invisible: count kernels per `hipGraphLaunch` correlation before reading any share. Live verify
   0 records; offline draft-decode 0; DCP 1 of 20.
3. `DEBUG_CLR_GRAPH_PACKET_CAPTURE` conflict: the decode-bench README says "Do not set" — based on a model-free
   3-kernel probe (15/15 runs identical across unset / 0 / 1, 19/20 replays seen) and on the offline bench where verify
   was visible. The live-server verify graph was not visible at defaults; the teammate's `=0` made it visible
   (second-hand). Both can hold: in CLR 7.2 source the flag only matters for linear (`max_streams_ == 1`) graphs, and
   the capture path has a silent truncation to `min(timestamps, kernel_names)` (activity.cpp) and a signal-ring reuse
   path that can coalesce timestamps. Whether that is what dropped the live verify records is **not established**
   (inference; neither mechanism was observed to fire in the probe). Treat `=0` as a collection-only setting:
   ROCm/rocm-systems#14586 reports 1.7 -> 2.7 us per graph kernel untraced in a 500-small-kernel microbench (issue
   read; not measured on this stack); in source it changes replay to per-node commands. For ~1,937 verify kernels that
   rate would be ~2 ms per step if it transferred (arithmetic, not measured) — no on/off A/B at fixed load exists.
4. `TRUE` in uppercase disables packet capture (parse footgun).
5. Eager timing is not graph timing (offline: verify 51,738.2 vs 33,079.6 us/iter, 1.56x); eager debug paths rot
   (llr18 crash). Use eager only for shapes.
6. Attach-mode tracers can silently capture nothing (llr19): check output files during the run. Separately,
   rocprofiler-sdk 1.1.0 kernel tracing is reported to crash graph replays on ROCm 7.2.0 with packet capture on
   (ROCm/rocm-systems#14586): pair any rocprofv3 kernel trace of a graph decode with `=0`, collection only.
7. ROCm late end timestamps (teammate): a 64 KB HtoD "200 ms"; PP3 logits 95.8 % of 30 steps. Clip each kernel end to
   the next op on the same stream; per-stream sum <= window.
8. Regex categories misattribute: `coop_topk_kernel` -> MoE (`topk_`), `fp8_mqa_logits` -> sampling (teammate).
   NCCL kernel time on middle PP stages is waiting for the peer, not communication.
9. Profile alone: a concurrent job inflated the DP all-gather 62,159.6 vs 4,386.1 us/iter (45.3 % vs 8.5 % of verify).
10. Probe pitfalls: NIC counters are cumulative (diff t0/t1); decode gauges 0 during warm-up; append-mode TSV merged
    two benches; `grep -ci retract` matched ~23k unrelated lines; a dead scheduler still serves `/metrics` 200.
11. Debug tooling in perf runs: the debug agent aborted a prefill scheduler on amdgpu 6.16; inherited
    `NCCL_DEBUG=INFO` flooded graph capture (~24k lines); py-spy attached during graph capture coincided once with an
    RCCL "invalid device pointer" crash. Attach py-spy after "fired up".
12. Instrument caps: the HIP shim times <= 1024 copies per batch (first whole-run figures were wrong); kineto's
    `ACTIVITIES_MAX_GPU_BUFFER_SIZE_MB` overflow drops records silently (config-file key, source read).
13. Validate every parser on a run with a known answer (jsonl_score 43,043 / 42,659 exact; decode_stats_dcp 7653
    lines 47.6 ms/step; trace_step_breakdown 23.57 vs 23.58 ms).
14. Batch point: offline shares at B=4/rank vs live ~10-12/rank.
15. A fix that did not test its hypothesis: the `room % 4` shard key equalled the DP rank; the py-spy re-probe still
    showed 1 worker per DP. Re-probe after every fix.

More detail: `items/watchout`.

## Open directions

- Not done on the leader's stack: a production-batch graph-ON verify breakdown with packet capture off, re-derived
  (the only one is the teammate's C104 trace). Cheap first: confirm the flag in the build (`strings`), read
  `max_streams` for the verify graph from the CLR log line, then one collection-only run; decisive result = verify
  kernels per launch ~1,000+ on 40/40 steps and kernel sum close to the step.
- Not isolated: why only the verify graph (not draft / draft_extend) lost records with capture on — candidate
  explanations are the linear-graph capture path plus the activity truncation / signal-ring paths read in CLR 7.2
  source; a known-K replay test (`sum(count) == K x R` per kernel name, `=0` vs `=1`, `ROC_SIGNAL_POOL_SIZE` 8 / 64 /
  1024, idle GPU) would decide it in minutes on one GPU.
- Not measured: the step-time cost of `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (on/off A/B at fixed load); tracing overhead of
  request-level tracing; the ~98.7 % native thread per scheduler (~83 % sys); the "gap A" mechanism (env levers
  `GPU_MAX_HW_QUEUES`, `ROC_CPU_WAIT_FOR_SIGNAL=0`, `HSA_ENABLE_INTERRUPT=0` prepared, never run); why same-node HIP
  copies run ~4.9 GiB/s (a short rocprofv3 kernel+copy trace of one prefill rank was proposed, not run).
- Not resolved (teammate, second-hand): the trace showed the post-MoE combine as aiter all-reduce + slice copy although
  a reduce-scatter path exists (`SGLANG_DP_USE_REDUCE_SCATTER`, default on for HIP per the teammate); which condition
  is not met was being checked. Cheap first: grep the SGLang tree for `SGLANG_DP_USE_REDUCE_SCATTER` and read the
  dp-attention scatter/gather call sites with LSP, then confirm in a trace by kernel names per layer.
- Structural alternatives if live tracing stalls: rocprofv3 launched with the process (not attach) on one DP rank for a
  short window, with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (item 6 above); rocpd (installed in the image, SQLite queries) instead of chrome traces; roctx ranges around graph
  replays; the offline bench at the live batch (bs 8/10/12/14 graph-ON sweep was planned, never run); fit the log step
  model (fixed + slope x busiest rank) first so the trace only has to explain the fixed part.
- Flip conditions on a new model: a branching (multi-stream) verify graph may be visible at defaults; a model without
  MTP has one graph per step (the 3-launch indexing in `dtrace_graph_launch.py` must change); a PP-free prefill makes
  the ring trace irrelevant; a DCP/TP-attention decode shifts the share to collectives and replicated indexer work.
- Code to read before a GPU run: SGLang `start_profile` path (`io_struct.py` profile request, `http_server.py`
  endpoint, scheduler profiler mixin; `SGLANG_PROFILE_V2` default 0 per the teammate's code read), `utils/profile_utils.py`
  step span names, CLR `hip_graph_internal.cpp` `GraphExec::Init` / `EnqueueGraphWithSingleList`, `activity.cpp`.

## Related

- handoff:kernel-profiling-overview (parent: where to profile, graph-mode attribution)
- handoff:profile-ep8-c256-decode (offline bench profiling, graph-visibility probe, the README rule)
- handoff:tool-inprocess-step-bench, handoff:tool-fake-input-decode, handoff:decode-bench-tools-overview
- handoff:profile-decode-side-prefill-shapes, handoff:workset-glm52-decode, handoff:gemm-retune-decode
- handoff:kf-overlay-integration (engagement lines as a profile of what ran)
- pdx:tools, pdx:analysis-toolkit, pdx:bottleneck-localization, pdx:decode-step-anatomy, pdx:kernels,
  pdx:measurement-discipline, pdx:sender-queue-shard, pdx:dcp-pack-fix, pdx:same-node-hip-ipc, pdx:index-share-maf,
  pdx:prefill-pp4-tp1, pdx:warm-stack-protocol, pdx:aiter-gemm-retune, pdx:kf-decode-overlay

## Sources

- Research group T8 notes and atoms (e2e profiling methods), 2026-11-02.
- Pack-up llrepro-ppcomm-c88 (2026-10-25): combined-capture and diagnostic scripts for llr7r / llr18 / llr19.
- Pack-up llrepro-atomdyn-tune: llr7r analysis REPORT (M/I/U-labelled step anatomy).
- Pack-up dcp4-pd tools: load-triggered profile and step-breakdown script; pack-up ppdc-pp4-dcp4: py-spy transfer probes.
- Pack-up v0.5.21 decode-cost diagnosis: kineto-on-chain, gap analysis, py-spy sidecar.
- Decode-bench README (Profiling section) and the decode-profiling pack-up research note on ROCm 7.2 profiling
  environment (CLR source read at tag rocm-7.2.0, graph-visibility probe).
- A teammate's prefill-optimization notes, 10-30 sections (packet-capture-off decode profile, communication
  microbenchmark, PP critical path) and scripts (second-hand).
