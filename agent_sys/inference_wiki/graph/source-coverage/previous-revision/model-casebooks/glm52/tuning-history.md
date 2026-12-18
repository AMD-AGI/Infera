# GLM-5.2 AgentX optimization history on MI355X

**Tags** `scope:di` `goal:max-tput` `kind:index` `kind:case` `model:glm-5-2` `hardware:mi355x` `engine:sglang` `engine:mooncake` `stage:p` `stage:d` `stage:kv` `stage:router` `layout:pd-disaggregated` `method:concurrency-sweep` `method:pp` `method:dpa` `method:dcp` `method:rdma` `method:mtp` `method:kernel-forge` `bottleneck:capacity` `bottleneck:load-balance` `bottleneck:kv-transfer` `bottleneck:kernel` `bottleneck:correctness` `attention:dsa` `attention:mla` `moe:routed` `main-kernel:sparse-mla` `main-kernel:dsa-indexer` `main-kernel:aiter-gemm`

This case follows the original serving optimization from the first working two-leg
deployment to the final correctness investigation. Use it to see how a
measurement changes the next experiment, how a lever can move the binding
stage, and how a timing result becomes unsuitable for adoption. The figures
come from the archived runs. Read the [original case handoff][case] for the
phase notes and the [full optimization record][history] for measurements and the
rejected ledger.

## Scoring and evidence contract

The model was GLM-5.2-MXFP4, with MoE, DSA sparse attention, MLA and a NextN
draft. The engine was a SGLang ROCm build. The optimization used closed-loop,
multi-turn AgentX traffic and counted cached input tokens plus output tokens
per second across every provisioned P and D GPU. C denotes the harness's
client concurrency. At the first C104 peak replicate, input contributed
48,310.3 of 48,713 tok/s/chip. Read completed turns per second, completed
input length, cache reuse, TTFT, TPOT and failures alongside this score.
Concurrency changes can change which requests complete in the scored window.
[Measurement contract][measurement] · [Workload census][workload]

Except where explicitly labeled real acceptance, the figures below are
historical simulated-MTP timings. The run forced acceptance to 3.61 at
EAGLE K5 (5/1/6), or 2.99 at K3 (3/1/4). The actual acceptance check on
synthetic AgentX-style inputs found 2.81 and 2.61 in the sample summarized
by the case. Real coding inputs produced 3.92 and 3.24 for the two depths.
Each workload can change the ordering. The 20,711 to 48,204 trajectory
crossed software builds, node placement, parallelism, running depth and
acceptance regimes. Treat it as a historical comparison. Use equal-context
controls for an attributable gain. [Acceptance measurements][acceptance]

| Phase and score | Stage indicated by the evidence | Control or unresolved uncertainty |
| --- | --- | --- |
| September 18–23. v0.5.19 cross-node 4+4 TP4/DPA4 started at 20,711 at C40. | Rail mapping prevented some KV transfers. After bring-up, pressure accumulated near the load knee. | Early samples were single runs. The start point carried decode custom all-reduce, which the concurrent correctness investigation implicated in garbling. [Bring-up][start] |
| October 9–19. v0.5.21 same-node 4+4 reached 22,114 at warm C40 and 23,771 at C48. | At C40 the decode step looked busy. As concurrency grew, prefill queueing and outgoing KV grew while decode residence stayed near 12–13 s. | Warm and fresh results differed. The capacity probe paired a changed model with a capped control, then real-model memory changes tested whether the trend was useful. [Same-node case][same] |
| October 19–22. A same-node C56 reference band averaged 21,289. Cross-node RDMA produced 25,524 and 25,376 at C56 on one bring-up. | Same-node copying and sender behavior dominated transfer latency. Beyond the new C56 knee, prefill queueing grew. | Node changes and a 4–7% shift in mean input length limit causal attribution. The later offload ratio was a separate step. [Cross-node case][cross] |
| October 21–23. On the v0.5.22-dev DCP branch, DCP4 reached 25,197 after transfer fixes. PP4 prefill + DCP4 reached 31,128 at C72, and PP4 + DPA4 reached 34,288 at C80. | Localize DCP packing and then compare prefill and decode layouts at matched load. | The PP switch bundled several knobs. The DPA/DCP comparison retained different memory fractions and graph policies. [DCP branch][dcp] |
| October 23–28. The 4+4 PP4 × TP1 prefill and TP4/DPA4 decode kit reproduced at 37,392 at C80. Its tuned timing peak averaged 48,204 at C104 over three runs. | Decode verify latency, then prefill PP scheduling and decode KV headroom became successive optimization targets. At C104, both legs showed pressure. | Reproduction matched the kit's workload indicators. Several later gains had only one arm each. Both pipeline overlap and custom all-reduce needed correctness ablation. [4+4 optimization][repro] |

## 1. Qualify a reference and bracket its cliff

Start with transfers that actually succeed. On the original rail-isolated
fabric, the working recipe pinned the two ends to compatible NIC rails
and used aligned prefill/decode DP rank picks. A successful host ping was
insufficient. The later cross-rank transfer fix opened the asymmetric
shapes that require independent placement. Save the active transport,
NIC registration and local GPU mapping separately for each leg.
[Rail pinning][rail] · [Cross-rank fix][crossrank]

Run the same stack and benchmark twice before interpreting a small speed
delta. On the v0.5.21 target configuration at C40, the first scored window
was 19,640 and the warm second window was 22,114. Treat the launch order,
cache state, graph capture, observation window and warmup count as part
of the protocol. On the earlier controlled v0.5.19 sweep at C40/C56/C72/C96,
19,799 fell to 14,676, 8,764 and 3,028. GPU KV pressure and queueing rose.
ITL could fall after admissions collapsed and the surviving workload
changed. Read work completed and errors before labeling that a decode win.
[Warm-stack evidence][warm] · [Historical sweep points][sweep-data]

At the C80 4+4 checkpoint, the external kit reported 37,310 and the actual
launcher reproduced 37,392. QPS were 2.553 and 2.557, while mean input
lengths were 115.9k and 116.0k tokens. These near matches qualified that
reference for subsequent ablations. Before that reproduction, the local
34,288 stack was useful as a differential lead, with distinct image and
router inputs. Keep both records. [Reference gap and reproduction][gap]

## 2. Separate prefill capacity from compute and transfer

The original five-state analysis used P input queue and outbound,
then D admission, transfer-in and running. At C44/C48/C52, the P input
residence estimate grew from 2.0 to 3.6 to 5.2 s, and KV-send residence
from 4.5 to 6.5 to 8.2 s. D running stayed around 12–13 s. Align the
sampler window with completed-request QPS and compare stage residence
with client latency. D transfer-in occupancy includes time waiting for P
to produce state. Check P outbound depth and send-boundary timing before
treating that number as a NIC issue. [Bottleneck localization][localize]

The capacity probe altered one leg's expert inventory just to release
memory. It tested the alternative hypothesis that faster prefill compute
explained the apparent win. At C48 the 256-expert reference scored 22,306
with 2.433M prefill KV tokens per rank. The synthetic eight-expert arm
with its KV capped to the same limit scored 22,489. The uncapped eight-expert
arm had 3.670M prefill KV tokens per rank and scored 25,905. Mean TTFT
changed from 11.97 to 5.45 s, and the device prefix hit rate increased from
0.839 to 0.950. With 128 experts, the intermediate pool yielded 25,297.
The synthetic cases used different nodes and could alter the model's work
and outputs. They established a candidate mechanism. On the real model,
raising prefill memory fraction to 0.90 reached 23,127 and OffloaderV2 G4K1
reached 23,771 on another node. Treat each as a directional one-run result.
[Capacity probe and control][capacity] · [OffloaderV2 comparison][offload]

The next iteration should predict the intermediate signals that a capacity
change moves. Check admitted hits and newly computed prompt tokens, KV
occupancy, evictions and tail wait. If the pool gets bigger with unchanged
admitted hits and P queueing, compare service time and transfer. The original
team preserved the rejected decode admission cap and late-allocation runs
because they show why reallocating wait can increase cost elsewhere.
[Admission policy][admission] · [Late preallocation trial][late]

## 3. Decompose transfer, then re-evaluate the layout

Moving the same broad configuration from HIP IPC to cross-node RDMA cut
the transfer p50 from about 7.5 s to about 1.1 s and TTFT p50 from about 15 s
to about 4.5 s. Per-call transfer rates and the stage histogram agreed.
The observed throughput uplift of 14–20% over the same-node band remains a
placement comparison with different nodes and input lengths. At C60 and C64
the new P queue grew while transfer p50 remained about 1.2–1.3 s. Stop
optimizing the original bottleneck once the limiting signal has moved.
[Same-node copy path][ipc] · [Placement comparison][placement]

DCP4 introduced a different transfer failure mode. Each prefill rank
needed fan-out to all four decode ranks. The sender's original shard key
used only one worker at the operating point. A hashed key took 19,691 to
21,302 at C56. With prefill MTP and transfer instrumentation enabled,
the new stock-pack control was 19,997. Timers attributed 91% of measured
send time to the GPU pack path, with about 77.6 ms/pack. The idle
same-geometry comparison measured roughly 0.66 ms for both old and cached
pack kernels, which pointed to launch and queueing costs. The cached
metadata and priority-stream arm brought pack time near 0.6 ms, transfer
p50 from 12.29 to 0.93 s, and the score to 24,753. The original no-wait
path exposed ordering questions on PP early sends. Preserve producer
completion and qualify the actual peer and chunk arrangement when testing
the mechanism today. [Sender sharding][sharding] · [Pack experiment][pack]

With transfer recovered, TP4/DPA4 prefill had a p90 queue around
13.7–15.9 s. The PP4 × TP1 configuration dropped this into the sub-second
range, with one reported configuration around 0.14 s. It used an 8,192-token
chunk, shortest-prefill-first, write-back HiCache and no expert offload.
Together these explain a result worth differentiating, with multiple
variables still coupled. The later equal-C80 arms scored 31,076 for
DCP4 and 34,288 for DPA4 on the same PP prefill. Decode memory, captured
graph sizes and admission differed. The engineers chose to reproduce and tune
the DPA kit, and kept DCP forms as an experimental option for models
where KV sharding or actual operation cost make them viable.
[PP4 prefill][pp] · [Decode layout comparison][decode-layout]

## 4. Turn a reference gap into a one-lever test

At C80, the prefill and KV transfer timings were similar between the
34,288 configuration and the peer's 37,310 kit. Decode admission differed.
The local rank-wise bootstrap means in seconds were 3.69, 7.45, 5.20 and
3.60. That suggested count-based routing sent unequal KV demand to
decode ranks with identical request counts. Under the new input-demand
router policy, the same local stack scored 36,543. Rank bootstrap was
1.09, 1.09, 1.38 and 1.30 s, TTFT p90 22.95 to 10.04 s and QPS 2.372 to
2.520. These are single-run arms with several supporting measurements.
Prefill prefix locality, actual decode running tokens and error-rate
effects remain required when porting. There is no rank choice in a
one-rank, one-instance decode layout. [Gap decomposition][gap] · [Router ablation][router]

Before a serving run, compare old and new router choices in shadow mode
on the same input stream. Verify that the new policy executes the expected
selection in live logs, keep the old binary and stack as a control, then
test the tail and cache behavior. If picks do not change, audit engagement
before spending more GPU hours. If picks change with no queue or KV signal
change, inspect the request-weight estimate and competing bottleneck.
[Router operating notes][router-overview]

## 5. Reopen diagnosis after each accepted change

The reproduced deployment used PP4 × TP1 prefill on four MI355X GPUs,
TP4/DPA4 decode with EAGLE on another four, Mooncake RDMA and KV-aware
routing. Apply the results below to that environment and retain the actual
configuration for every arm. Each row determines what the next experiment
should measure. [Deployment reference and historical flags][shape] · [Actual phase-5 runs][repro]

| Round | Evidence and measured outcome | Next decision |
| --- | --- | --- |
| Verify kernels and active dispatch | At C80, the overlay moved 37,743 to 40,777 (+8.0%) and decode step p50 from 70.1 to 55.3 ms. Selecting the top-k path moved the score to 41,679 after intervening changes. P pending tokens grew from 148k to 367k across this phase. [Overlay evidence][overlay] | Inspect the P queue and PP0 scheduler after removing decode time. Keep a rollback and prove each active hook at production shapes. |
| Prefill pipeline bubbles | Async depth 1 raised PP0 from 1.74 to 1.99 batch/s and gave +2.5%. PP communication overlap gave about +1.7% at C80 across the source comparison. The timing changes later failed real-acceptance checks for long prompts. [PP overlap][overlap] | Add a side-by-side long-prompt gate spanning a chunk boundary before any new throughput claim. Measure idle gaps and forward/send ordering. |
| Raise the offered load | C80 through C96 made the scores 43,399 baseline mean, 44,233 and 44,432. At C96, D GPUs were at 100%, D KV about 0.90 and prealloc-wait fraction 0.59 while P GPUs ranged from 61–81% busy. [Bottleneck movement][movement] | Restore a decode experiment. Separate graph pressure and per-step compute from decode KV residency. |
| Change draft depth and capacity separately | At the C96 anchor, K5 to K3 gave 44,432 to 46,565 (+4.8%) under their respective forced acceptance values. Smaller graphs permitted higher decode memory fraction. Later draft precision, GEMM and memory changes each added about 1% in one measured arm, close to the local noise band. The resulting C96 mean was 47,897. [MTP ablation][mtp] · [GEMM result][gemm] · [Memory ablation][memory] | Preserve separate arms and probe the new knee. Confirm real acceptance, numerical quality and graph/OOM headroom before adoption. |
| Re-sweep the composed stack | C104 gave 48,713, 48,103 and 47,795, averaging 48,204. C108 scored 47,322 and C112 scored 45,668. Preallocation wait rose from 0.58 at C104 to 0.73 and 0.90. PP0 queue nonempty was 89% of the samples in the first C104 run. [Exact sweep table][sweep-data] · [Best measured stack][best] | Use C104 as the historical timing knee only. The intermediate stage measurements justify another hypothesis. The 0.6% C96/C104 mean difference is within the spread, and both legs require examination. |

The source contains important falsifiers. A fused indexer delivered
1.36–1.40× isolated speedup but lost 1.5% end to end after dispatch
engaged. A smaller capture list reduced the set from 27 to 11 shapes,
increased step p50 from 50.5 to 60.1 ms and lost 8.9% at C80. Decode
radix plus affinity cut median transfer from 864 MB to 45 MB but lost
4.0% with rank imbalance. The transfer budget, kernel share, graph
padding and placement are competing explanations for each gain or loss.
[Failed fused indexer][fused] · [Graph cap][graphs] · [Decode radix][radix]

## 6. Publish only within the correctness envelope

The high timing result ends with a correctness failure in the case
record. In a real-acceptance probe of the preceding `llr35` stack on
another node pair, 10 of 200 outputs garbled. The long-context tests
reported needle scores of 13/64 at the 16k test and 2/16 at the longer
test. Ordinary GSM8K strict accuracy was 0.9697, which did not reveal the
silent failure. Bisect and add-back arms implicated the PP asynchronous
batch and communication overlap. The mechanism reported in the handoff
was an early RDMA read of a non-final prefill chunk before its GPU work
completed. Decode custom all-reduce was a separate short-prompt hazard.
[Actual correctness matrix][correctness-data] · [Analysis and bisect][garble]

One engineer's full `llr35` plus chunk-wait v3 configuration passed 6/6
smokes and reported 0 garbles in a 1,319-example real-acceptance probe,
with accuracy 0.972. It also recovered to 64/64 and 16/16 on the two
needle lengths. This is second-hand evidence for that configuration.
The separate 48,360 C104 measurement was one timing run of a patched
stack on another node pair. The comparison lacked same-node, repeated
and real-acceptance throughput arms. Likewise, the 44,245 C88 run with
overlap and decode custom all-reduce disabled retained async depth 1
and had no real correctness gate. Both records are useful to pick the
next paired experiment. [Patched and unpatched evidence][garble] · [Timing arms][garble-timings]

An acceptance gate for a successor should capture real outputs from the
exact final deployment. Start with multi-rank smoke and forced routing
probes, then test long prompts that cross the actual chunk boundary and
exercise cold and reused prefixes. Include first-token and full-output
checks with speculation on, the production attention backend and the final
overlap setting. Keep a separate counter for text corruption, bad starts,
timeouts and failed requests. Repeat a clean comparison on the same
nodes, then re-sweep its load knee. The original gate handoff provides
the probe structure and calibration boundaries. [Correctness gates][gates]

The path from rail bring-up through capacity, transfer, layout, routing,
kernel and draft settings spans a sequence of evidence-driven loops.
Carry forward the observations, alternatives, decision and reproducible
command for each loop. The [serving optimization workflow](../../../../../workflows/serving-optimization/procedure.md)
shows how to apply that cycle to a different engine or model within its
own workload and correctness contract.

[case]: ../../_pd-archive/assets/handbook/handoffs/glm52-case-study/README.md
[history]: ../../_pd-archive/assets/handbook/handoffs/glm52-case-study/items/references/case-glm52.md
[measurement]: ../../_pd-archive/assets/handbook/handoffs/measurement-discipline/README.md
[workload]: ../../_pd-archive/assets/handbook/handoffs/workload-concurrency/README.md
[acceptance]: ../../_pd-archive/assets/handbook/handoffs/acceptance-measurement/README.md
[start]: ../../_pd-archive/assets/handbook/handoffs/case-v0519-start/README.md
[same]: ../../_pd-archive/assets/handbook/handoffs/case-v0521-samenode/README.md
[cross]: ../../_pd-archive/assets/handbook/handoffs/case-crossnode-g3x1/README.md
[dcp]: ../../_pd-archive/assets/handbook/handoffs/case-dcp-decode-leg/README.md
[repro]: ../../_pd-archive/assets/handbook/handoffs/case-llrepro-48k/README.md
[rail]: ../../_pd-archive/assets/handbook/handoffs/rail-pinning/README.md
[crossrank]: ../../_pd-archive/assets/handbook/handoffs/cross-rank-fix/README.md
[warm]: ../../_pd-archive/assets/handbook/handoffs/warm-stack-protocol/README.md
[sweep-data]: ../../_pd-archive/assets/handbook/handoffs/concurrency-sweep/items/result/sweep_points.csv
[gap]: ../../_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/README.md
[localize]: ../../_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md
[capacity]: ../../_pd-archive/assets/handbook/handoffs/capacity-probe-truncation/README.md
[offload]: ../../_pd-archive/assets/handbook/handoffs/offloaderv2/README.md
[admission]: ../../_pd-archive/assets/handbook/handoffs/decode-admission-policy/README.md
[late]: ../../_pd-archive/assets/handbook/handoffs/prefill-complete-policy/README.md
[ipc]: ../../_pd-archive/assets/handbook/handoffs/same-node-hip-ipc/README.md
[placement]: ../../_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/README.md
[sharding]: ../../_pd-archive/assets/handbook/handoffs/sender-queue-shard/README.md
[pack]: ../../_pd-archive/assets/handbook/handoffs/dcp-pack-fix/README.md
[pp]: ../../_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md
[decode-layout]: ../../_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/README.md
[router]: ../../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/README.md
[router-overview]: ../../_pd-archive/assets/handbook/handoffs/router/README.md
[shape]: ../../_pd-archive/assets/handbook/handoffs/shape-4plus4-pp4-dpa4/README.md
[overlay]: ../../_pd-archive/assets/handbook/handoffs/kf-decode-overlay/README.md
[overlap]: ../../_pd-archive/assets/handbook/handoffs/pp-comm-overlap/README.md
[movement]: ../../_pd-archive/assets/handbook/handoffs/bottleneck-history/README.md
[mtp]: ../../_pd-archive/assets/handbook/handoffs/mtp-depth/README.md
[gemm]: ../../_pd-archive/assets/handbook/handoffs/aiter-gemm-retune/README.md
[memory]: ../../_pd-archive/assets/handbook/handoffs/decode-mem-fraction/README.md
[best]: ../../_pd-archive/assets/handbook/handoffs/case-best-stack-llr37/README.md
[fused]: ../../_pd-archive/assets/handbook/handoffs/kf-campaign-fused-indexer/README.md
[graphs]: ../../_pd-archive/assets/handbook/handoffs/decode-max-running-graph-bs/README.md
[radix]: ../../_pd-archive/assets/handbook/handoffs/context-resend-decode-radix/README.md
[correctness-data]: ../../_pd-archive/assets/handbook/handoffs/best-stack-garble/items/result/correctness.md
[garble]: ../../_pd-archive/assets/handbook/handoffs/best-stack-garble/README.md
[garble-timings]: ../../_pd-archive/assets/handbook/handoffs/best-stack-garble/items/result/runs.csv
[gates]: ../../_pd-archive/assets/handbook/handoffs/correctness-gates/README.md
