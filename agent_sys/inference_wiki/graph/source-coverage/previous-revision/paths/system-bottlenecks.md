# Host and transfer bottlenecks

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `stage:kv` `bottleneck:cpu` `bottleneck:kv-transfer` `bottleneck:communication`

## Isolate KV transfer and packing

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:kv` `stage:p` `stage:d` `bottleneck:kv-transfer` `method:mooncake` `method:dcp` `method:rdma` `method:kv-packing`

**Indication.** A transfer-labelled wait is long, even while rail byte
rates look low. PP consensus, D waiting for P completion, last-chunk
enqueue, pack and real wire activity are separate events.

**Differential and first test.** Join request IDs at preallocation,
prefill completion, outbound enqueue, per-worker start, pack, send and
success poll. Use counters for actual transfer bandwidth. For D wait
with shallow P outbound, check P arrival and computation first. For
high outbound wait with idle rails, compare per-worker sharding keys and
packing spans. For saturated or retrying rails, check physical mapping,
rank fanout, registration and effective protocol using the [RDMA and
Mooncake diagnostic](../../../../utils/rdma.md). It takes the transport, GPU-memory
registration and allocator as separate checks.

| Historical evidence | What it tests |
| --- | --- |
| DCP transfer p50 21.3 s vs 1.0 s with unused wire headroom. Instrumentation found GPU pack was 91% of send time. In the patch ablation, transfer p50 fell 12.29 to 0.93 s, pack fell 77.6 to 0.6 ms and throughput rose 19,997 to 24,753 in that patch arm. | Differentiate pack from bandwidth. The upstream revision preserves producer synchronization, so the original gain has a separate correctness boundary. [DCP pack evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/dcp-pack-fix/README.md) |
| Port-based sharding placed each source on one worker for DP1. Room hashing improved the DCP arm +8.2%. Same-node latency fell in another arm and TPOT worsened, so the change was not adopted there. | Diagnose starvation with per-worker queue histograms and actual sharding keys. [Sender sharding](../../../../handoffs/_pd-archive/assets/handbook/handoffs/sender-queue-shard/README.md) |
| Historical transfer field included approximately four PP iteration waits. Decode wait could also include prefill execution. | Define the boundaries before dividing bytes by time. [Original KV transfer record](../../../../handoffs/_pd-archive/assets/handbook/handoffs/kv-transfer/README.md) |

**Coupling and stop.** Check whether asymmetric P/D layout requires
cross-rank rail reachability and verify sender affinity. For stream
changes, reproduce the partial-chunk producer ordering boundary and
real-acceptance outputs. Then re-sweep and report which stage binds.

## Remove CPU dispatch gaps

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:cpu` `bottleneck:scheduling` `method:profiling`

**Differential.** Check per-thread CPU saturation and quota, GPU gaps,
scheduling queue state and dependencies. A tokenizer or scheduler can
limit launch rate. A host thread can also block on a device event,
connector poll, or lock, especially after a change to a cache fence or
graph condition. A queue can remain nonempty when admission cannot
allocate a valid decode batch.

**Intervention.** Align per-thread sampling and event stacks with step
gaps and request traces. Record host task CPU allocation and NIC
locality. Perturb worker count or queue feeder only when the runnable
CPU path dominates. Use a short server or in-process trial comparing a
targeted diagnostic and a control, then verify real request throughput
with tracing off. The historical source records a tokenizer-worker gain
on a CPU-limited stack and a neutral arm when CPU was not binding.
[Bottleneck source and runnable analysis commands](../../../../handoffs/_pd-archive/assets/handbook/handoffs/bottleneck-localization/README.md)

## Reduce communication on the critical path

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:communication` `bottleneck:load-balance` `method:ep` `method:pp` `method:tp` `method:overlap`

A collective interval can be long because ranks arrive late. Align
events and launch shapes across ranks to separate service time from
producer delay, expert placement or queue skew. Keep P pipeline bubbles,
D collective occupancy and KV transport as separate spans. Before an
overlap or custom reduce change, check ownership and code-level event
ordering. Compare the collective which actually runs and perform
eager/graph mode and real-output checks before claiming E2E improvement.
[GLM-5.2 in-process EP8 profile](../../../../tasks/kernel_profiling/assets/examples/profile-ep8-c256-decode/README.md) ·
[PP overlap historical evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/pp-comm-overlap/README.md) ·
[Custom all-reduce negative](../../../../handoffs/_pd-archive/assets/handbook/handoffs/custom-ar-garble/README.md)
