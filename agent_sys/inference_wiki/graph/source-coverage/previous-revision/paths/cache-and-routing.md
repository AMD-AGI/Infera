# KV capacity, tiering and routing

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `stage:router` `bottleneck:capacity` `bottleneck:load-balance` `method:kv-cache`

## Recover KV capacity with precision and tiering

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:capacity` `method:kv-precision` `method:offloader-v2` `method:write-back` `method:hicache` `arch:moe` `arch:swa`

**Indication.** Prefill hits fall and computed input rises with eviction.
Decode capacity can bind independently because D may allocate the full
prompt before P finishes, even if P hits the cache. Test the two pools
separately and include index and draft KV, page slack, graph and allocator
reservation.

**Differential.** A genuine P capacity limit shows correlated eviction,
miss, additional compute and queue. When a single rank fills, contrast
router demand and persistent per-rank cache locality. If eviction invokes
GPU-event synchronization, extra memory may reduce the frequency while
the write fence remains the direct scheduler cost. In a hybrid SWA model,
reusable logical prefixes can be limited by preserved local windows.
Inspect model semantics and tier ownership before changing an SWA policy.

**Intervention.** Measure a bounded headroom change at the same actual
concurrency, count KV bytes and computed tokens by pool and rank, and
compare cold/warm hit and eviction. Profile host copy and eviction stacks.
Candidates include a permitted KV dtype, physical KV format, host or
storage tier, or moving selected routed expert weights off GPU to free
KV space. For OffloaderV2, start with a small subset and measure
reclaims against CPU fetch, PCIe bandwidth and model correctness. For
write-back plus decode KV sync, prove durable readiness, stream ownership
and invalidation under delayed writes, eviction, restarted sessions and
long multi-chunk prompts. Compare write-back alone before attribution.

**Historical evidence.** At GLM-5.2 same-node C48, 2.43M and 2.54M
prefill device tokens per DP corresponded to about 22.3k and 23.1k
tok/s/chip. Synthetic expert truncation created capacity probes at
3.3–3.7M and about 25–26k. Hit ratio moved about 0.84 to 0.95 and TTFT
from 12 s to 5–6 s across those arms. The synthetic capacity probe
altered the model, so it gives a direction for capacity, with no quality
claim. OffloaderV2 G4 was within noise of the named P control. On the
cross-node G3/G4 comparison the gain was 2–4%; a no-offload comparison
was absent. In a separate PP cache-eviction investigation the scheduler
spent about 35% in event synchronize, and a headroom change reduced
evictions from 1.16 to 0.11 per step in reported runs.
[Prefill capacity](../../../../handoffs/_pd-archive/assets/handbook/handoffs/prefill-kv-capacity/README.md) ·
[OffloaderV2](../../../../handoffs/_pd-archive/assets/handbook/handoffs/offloaderv2/README.md) ·
[Eviction headroom and write-fence evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/hicache-evict-headroom/README.md)

**Coupling and stop.** Verify HBM remaining after graph capture rather
than advertised capacity. Report reusable KV, host tier footprint, copy
traffic, step time and quality. Confirm which decode cache protections
support the chosen connector/speculative combination. Headroom can move
the knee and expose a different stage. For sliding-window reuse and CPU
tier analogies, read the [aggregation case](../../../../handoffs/by-model/muse-spark-open/README.md).

## Distinguish decode allocation from fragmentation

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:d` `bottleneck:capacity` `method:allocator` `method:kv-cache` `method:gpu-graphs`

**Indication and differential.** Compare usable blocks after graphs with
high-water allocation and reserved memory, and describe preallocated,
transferring and running requests independently. Useful working tokens
can plateau while a separate pool or a handful of preallocations fills
memory. Simultaneous failure on all ranks suggests a whole-pool limit.
A difference between reserved and allocated memory can point to runtime
allocator behavior rather than a KV format problem.

**Historical evidence and test.** The source decode capacity estimate
used its model's MLA/index/draft KV and step-weighted live request length.
In a DCP memory log, reserved increased 15.7 GiB while allocated increased
0.8 GiB. A directional comparison across nodes and both an allocator patch and
a memory change gave 27,685 versus 25,941/25,433 simulated tok/s/chip.
On the same node with the patch active, 0.88 reached 27,685 while 0.92
reached 22,540. The slowdown at 0.92 remained unexplained.
Reproduce a fixed-role capacity step and isolate memory fraction from
allocator handling. Sweep service with the chosen graph and MTP mode.
[Decode capacity source](../../../../handoffs/_pd-archive/assets/handbook/handoffs/decode-kv-capacity/README.md) ·
[Allocator evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/allocator-empty-cache/README.md)

## Balance prefix locality and token demand

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `stage:router` `bottleneck:load-balance` `method:cache-aware-routing` `method:decode-input-demand` `method:session-affinity` `method:dpa` `engine:infera`

**Indication.** Request count looks even while long contexts and
allocated KV concentrate on a rank. In prefill, the router and worker
can disagree on whether the same prefix is live.

**Differential.** Separate router metadata cache, P engine prefix cache
and D KV reuse. Check cold/cold, warm/warm and router-cold/engine-warm
first bursts. Compare per-rank input demand alongside outstanding count;
fast-failing ranks can attract picks. Score session affinity together with
length-weighted strategy only after independent controls.

**Historical evidence.** Demand routing improved the tested PP4
configuration from 34,288 to 36,543 tok/s/chip (+6.6%) while prealloc
imbalance improved. It was neutral in a different P8D8 regime. A radix
plus session-affinity arm reduced transfer volume p50 from 864 MB to
45 MB, yet lost about 4% through uneven D demand. The proposed prefill
affinity release preserved warm-worker and cold-router first-burst
controls and fallback behavior. Check their exact router conditions and
the unsealed evidence scope.
[Decode demand](../../../../handoffs/_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/README.md) ·
[Decode radix trade-off](../../../../handoffs/_pd-archive/assets/handbook/handoffs/context-resend-decode-radix/README.md) ·
[Prefill router affinity handoff](../../../../handoffs/deepseek-v4-1-flash/pdx-router-prefill-affinity/README.md)

**Test and stop.** Shadow candidate rank choices against actual token
demand. Make a matched-live comparison of prealloc, tail TTFT, hit by
cache level and qualified score. Require stable behavior across short and
long sessions and degraded workers. If the saved bytes reveal a sender
or transfer wait, continue with [KV boundary diagnosis](system-bottlenecks.md#isolate-kv-transfer-and-packing).
