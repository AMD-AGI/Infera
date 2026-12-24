# Prefill affinity and router metadata eviction

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:p` `stage:d` `stage:router` `deployment:single-node` `engine:sglang` `hardware:mi355x` `model:deepseek-v4-1-flash` `arch:moe` `workload:agentic` `bottleneck:load-balance` `bottleneck:capacity` `method:hicache` `method:session-affinity` `method:cache-aware-routing`

Source ID `pdx-router-prefill-affinity` comes from an open release proposal.
Its newer notes include the router design trap and attempted fallback
policies. The content preserves the selected source's scripts, environment,
measurements and watchouts. The original source has no Agent System seal.

Read the [handoff](content/README.md) when prefill cache is populated on the
engine yet repeat turns miss, or warmup sends most requests to a single
prefill worker. Router capacity and the engine's KV tiers evict independently.
The source saw a 63.2% increase with consistent hashing and a 68.0% increase
with a larger cache-aware tree at the recorded operating point. These
single-run comparisons crossed two clusters. Moving the prefill constraint
increased decode occupancy and ITL. The source records failed attempts with
event-fed cache-aware routing and sticky routing with a different fallback.

The [measurement record](content/items/result/summary.json) identifies
controls and confounders. The [reproduction outline](content/items/command)
provides historical launcher parameters. Supply the matching engine/router
versions, model, trace and allocated ports. The original engine carried two
site overlays and image digests were missing. A new standalone deployment
needs a locally validated launcher and evidence that its cache and transfer
paths match. The [analysis scripts](content/items/code/README.md) can be run
on a fresh run's scheduler logs and client evidence without copying them
out of an authorized directory.
