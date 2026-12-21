# E2E profiling on the live PD server: torch/kineto windows, stack sampling, node probes, boundary shims, fault tools, and the verify-graph visibility problem

Completed diagnostic/reproduction procedure and selected observed outputs.

What this is: the toolbox used to profile GLM-5.2 (MXFP4 MoE + DSA sparse MLA + MTP/EAGLE, MI355X, SGLang v0.5.19-v0.5.22 ROCm images, Mooncake KV transfer, InferenceX AgentX client) **on the running PD-disaggregated server under real load**, as opposed to the offline decode bench (handoff:profile-ep8-c256-decode, handoff:tool-inprocess-step-bench). It is one `kernel_profile` instance: tools and profilers used, operating points, op/kernel shares per phase (draft / verify / draft_extend, prefill PP stages), communication share, **what could not be seen** (the target-verify HIP graph had 0 kernel records for the whole campaign), and the targets it suggested.

Transferability: [agnostic] for the layer order, the probes and the traps; [arch:MTP] for the draft/verify/draft_extend graph split; [specific] for the GLM-5.2 numbers (they are priors, not rules).

Takeaway for a new model, in one paragraph: localize with free counters first (scheduler logs, `/metrics`, node probes, py-spy), instrument the suspect boundary second (log-only timers, LD_PRELOAD shims), and pay for a torch/kineto trace third, in a **separate collection-only run** (a profiled run scored -6.6 %). A teammate later made it visible with `DEBUG_CLR_GRAPH_PACKET_CAPTURE=0` (1,937 kernels per step, 40/40 steps; second-hand), which conflicts with the decode-bench README rule "Do not set `DEBUG_CLR_GRAPH_PACKET_CAPTURE`" — the two were measured on different graphs, see "Graph visibility" below. Establish a working graph-interior profiling path at bring-up of a new model, before kernel targets are chosen.

## Source and conditions

Original recorded handoff: `profile-e2e-live-server`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)
- [Recorded procedure](items/command)

## Selected measured result

| Recorded label | Observation | Recorded reference |
| --- | --- | --- |
| teammate E10 packet capture off | 1,937 verify kernels/step, 40/40 | 0 before |
| DCP4 verify trace | 70.6 ms verify step |  |
| dcpx6 py-spy transfer probe | One active transfer worker per prefill DP in each of 10 dumps, NIC TX ~2.5 GB/s per rail |  |
| send-boundary timers (DCP pack) | 77.6 ms per pack, 91% of send time |  |
| GEMM fallback harvest | 75 rows in the first decode tuning CSV |  |

## Procedure

Full commands with placeholders: `items/command`. Analysis scripts: `items/code/` (see `items/code/code.md`).

### Layer order (cheapest first)

| layer | method | cost | answers | how (short) |
|---|---|---|---|---|
| L0 logs | scheduler `Decode batch` / `Prefill batch` lines, aiperf export | seconds, no run | which PD stage binds; step ms at matched load; mix drift | implied step ms = 1000 x running x accept / gen tok/s; wall ms/step = window / (lines x 40 / nDP); bin by running (pdx:analysis-toolkit) |
| L1 gauges | 5-s `/metrics` sampler on both legs, every DP rank; Little's-law residence | free during a run | per-stage residence, decode saturation (prealloc-wait fraction) | `metrics_sampler.py OUT.tsv DURATION 5 decode=... prefill=...`; `residence.py` (pdx:bottleneck-localization) |
| L2 node probes | 1-s NIC hw counters per rail, per-core `/proc/stat`, `rocm-smi`, `top -H`; GPU telemetry | read-only | wire vs host CPU vs GPU saturation; throttling | `node_probe1s.sh <out> 120` on both nodes; always diff t0/t1 |
| L3 stack sampling | `py-spy dump` (count active threads), `py-spy record --idle --nonblocking` from a SYS_PTRACE sidecar, warm-up watcher | read-only | serialization, host syncs, wedges | see items/command step 3 |
| L4 boundary instrumentation | log-only Mooncake sender timers (`XFER_LOG`/`XFER_STATS`), `hipMemcpyAsync` LD_PRELOAD shim, overlay engagement lines | one mount + env | queue wait vs GPU-event wait vs wire vs pack | Wiki Handoffs `dcp-pack-fix`, `same-node-hip-ipc`, `misc` |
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

## Watch out

1. Keep the instrumented run out of the unprofiled score series.
2. Confirm every target rank wrote kernels inside the window. A graph launch can appear with zero correlated kernel records.
3. For an empty live verify graph, test packet capture disabled on a separate short window. Record its overhead before using timings.
4. Use numeric 0 or 1 for the CLR capture flag. Case changes can reverse the intended setting.
5. Verify each replay counter after a server flag or engine revision change.
6. Use eager traces for attribution gaps. Preserve graph replay for latency comparisons.
7. ROCm late end timestamps can resemble stalls. Compare the end with the next start on the same stream and report any clipping alongside the original trace.
