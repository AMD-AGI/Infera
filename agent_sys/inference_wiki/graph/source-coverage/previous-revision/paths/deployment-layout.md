# Deployment and parallelism

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:all` `method:deployment` `bottleneck:load-balance`

## Size and place the prefill and decode pools

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `stage:kv` `bottleneck:capacity` `bottleneck:kv-transfer` `method:pd-ratio` `method:placement` `method:rdma`

**Indication and differential.** A tail on one P rank suggests work
imbalance. A queued and busy P pool with free D slots suggests additional P
compute. High transfer wait with low rail utilization suggests sender or
IPC path cost before extra cards. Compare per-role service capacity at the
same actual context distributions. Include every P and D GPU in the score.

**Intervention.** Change one of placement, allocation ratio, replication,
or parallelism. Exercise same-node and cross-node with the actual KV path,
NUMA placement, rank mapping and rail counters. Confirm whether the runtime
picked GPU IPC, connector staging, or RDMA. For an asymmetric 1P1D, 2P1D or
DEP attempt, confirm cache layout and rank mapping before scoring.

**Historical evidence.** Moving from same-node HIP IPC to a cross-node
RDMA arm in the GLM-5.2 serving comparison moved transfer p50 from about 7.5 s to
1.1 s and yielded +14–20% throughput at the tested operating range. TPOT
increased 12.5 to 15.7 ms while more work was admitted. The independent 2P1D
and wider-D records use different load ranges. Use them to plan a ratio
sweep.
[Placement comparison](../../../../handoffs/_pd-archive/assets/handbook/handoffs/shape-same-vs-cross-node/README.md) ·
[P:D ratio evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/shape-pd-ratio-instances/README.md)

**Coupling and reproduction.** Check rail compatibility and sender
preparation before increasing P workers. Reproduce a compatible
[public Infera deployment](../model-casebooks/glm52/deployment.md). For rollout issues
read [version migration](../../../../handoffs/_pd-archive/assets/handbook/handoffs/version-migration/README.md),
[image provenance](../../../../handoffs/_pd-archive/assets/handbook/handoffs/image-provenance/README.md)
and the [same-node collision case](../../../../handoffs/_pd-archive/assets/handbook/handoffs/samenode-pid-collision/README.md).
Check the effective image and IPC before interpreting a topology result.

## Rebalance prefill with PP and chunking

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `bottleneck:load-balance` `bottleneck:scheduling` `method:pp` `method:dpa` `method:chunk-size` `method:shortest-prefill-first` `model:glm-5-2`

**Indication.** P queue p90 is high while mean GPU utilization looks
reasonable. Work awaiting admission, uncached compute or cache pressure may
be uneven by rank. Check prompt age and affinity before changing PP.

**Intervention.** Compare TP/DPA prefill with PP on the same total GPUs and
preserve D route. Record layer split, stage occupancy, per-rank cache
tokens, chunk length and handoff transitions. PP removes a rank-skew
problem when stages process work as a pipeline. Analyze single-request
chunks, pipeline bubbles and stage hotspots before scaling. Short-first
can help short jobs and degrade tail fairness. Compare completion by
request-length band before changing chunk length.

**Historical evidence.** For one GLM-5.2 branch, TP4/DPA P queue p90 was
13.7–15.9 s. PP4×TP1 prefill with 20/20/20/18 layer placement and chunk
8192 cut this queue to 0.14 s in its tested stack. A single PP4 P instance
had a service ceiling around 3 req/s. The throughput change bundled the
layout and compatible routing adjustments.
[Prefill PP handoff](../../../../handoffs/_pd-archive/assets/handbook/handoffs/prefill-pp4-tp1/README.md) ·
[Scheduling evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/prefill-spf/README.md)

**Coupling and stop.** PP asymmetry may require changing rank affinity and
rails. Prefill MTP seeds decode draft KV in applicable paths. PP
overlap needs producer-event and multi-chunk correctness coverage, as
shown by the [recorded garble](correctness.md#treat-a-correctness-failure-as-a-decision).
Require improved queue and qualified score at a newly bracketed knee.

## Choose decode TP, DPA, DCP and EP

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:d` `stage:kv` `bottleneck:capacity` `bottleneck:communication` `bottleneck:load-balance` `method:dcp` `method:dpa` `method:tp` `method:ep` `arch:mla` `arch:moe`

**Differential.** DPA creates independent attention pools and can suffer
rank skew. DCP shards some context state and adds communication, layout and
transfer fanout. Count the actual latent, index and draft bytes and their
rank replication before projecting a capacity win. For MoE, EP changes
collectives, routed-token skew and dispatch. Larger TP can help capacity
or step latency and cost throughput per chip.

**Historical evidence.** After correcting a transfer issue, GLM-5.2 DPA4
reached 26,321 tok/s/chip and DCP4 25,197 on the same v0.5.22 base. The
historical PP4 comparison at C80 had 34,288 vs 31,076, with additional
decode memory and graph settings different. At fixed running count 24 the
comparison recorded 41.9 vs 55.5 ms/step (DPA vs DCP). Replicated index-K
limited the KV capacity effect; the aggregated radix-caching win had a
different active KV path. In a GLM-5.2 TP8 DPA mechanical EP study, EP1
was faster in nine of ten in-process points with a shrinking advantage at
higher concurrency.
[Decode DPA vs DCP](../../../../handoffs/_pd-archive/assets/handbook/handoffs/decode-dpa-vs-dcp/README.md) ·
[TP8 EP sweep](../../../../tasks/kernel_profiling/assets/examples/sweep-tp8-ep8-vs-ep1/README.md)

**Test and stop.** Match running count, context and forward mode before
drawing a step-time conclusion. Re-sweep by qualified output and total
score and record any changed constraints. Inspect prealloc and transfer
at the new peak and target the resource that now binds.
