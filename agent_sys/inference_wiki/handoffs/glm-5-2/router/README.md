# Router and request placement

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `attention:dsa` `attention:mla` `evidence:bundled-packup` `goal:max-tput` `hardware:mi355x` `layout:pd-disaggregated` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `stage:p` `stage:router` `workload:agentic`

**Primary evidence** [Published evidence projection](../../_pd-archive/assets/handbook/handoffs/router/README.md)

**Producing task** Historical informal task recorded in the primary evidence.

## Purpose

In PD-disaggregated serving, the router makes two choices for every request: a prefill worker/rank and a decode DP rank. It posts the request to both legs. The decode then pre-allocates KV for the full input, the prefill computes the missing prefix and sends the KV, and the decode generates.

- **Bottleneck it targets:** two different ones, depending on the leg. - Prefill pick: prefix reuse (cache misses become new prefill compute) and the prefill queue. - Decode pick: decode KV capacity balance across DP ranks. A full rank makes requests wait in its pre-allocation queue while other ranks have room. - **Architecture:** any PD deployment with a KV-aware router in front of DP-attention ranks. Multi-turn agentic traffic with high prefix reuse is the case measured here. It applies to any model family. - **Transferability:** [agnostic]. Exact flag names are those of the Infera Rust router. The ideas are not router-specific: session pinning, accounting lifetimes, demand-based decode balance, and protecting the prefix.

**Takeaway for a new model (the decision guide in short).** 1. **First prove what the router sees on each leg.** Read the router startup `Config { ... }` line and the per-rank pick counts. - Our decode published no KV events, so the "kv-aware" decode pick was in effect request-count round robin. The decode overlap weight of 2 changed nothing (teammate code-read). - With only one prefill worker, every prefill-side policy (session affinity, R1) has nothing to choose (our code-read). 2. **Set DP-rank affinity by layout, not by habit.** - Prefill rank i -> decode rank i was required on rail-isolated fabrics before the Mooncake cross-rank fix. - It must be OFF when the two legs have different DP widths (PP prefill = one DP rank; DCP decode = DP1). 3. **Pin sessions to a prefill rank** (`--session-affinity prefill`). This was the largest router lever for multi-turn traffic in the teammate's runs: +12.1 % at 3P1D C144, +2.15 % output and TTFT -14 % at P8D8 C80. Turning affinity off in an aggregated deployment cost -70 %. Do not pin decode sessions: that made persistent hot ranks. 4. **Fix accounting lifetimes before formulas (R1).** Release the prefill reservation when the prefill response completes, not when decode ends. - +5.44 % at P8D8 C80, where prefill was the bound (teammate). - Noise (-1.0 %) at 3P1D C144, where decode was near saturation. Kept anyway. 5. **Balance the decode by in-flight token demand, not by request count (R2, child `router-r2-decode-demand`).** - +6.6 % on our PP4 + DPA4 stack at C80 (34,288 -> 36,543 tok/s/chip). - It pays only when decode KV binds. 6. **Avoid trading a large cached prefix for a small queue gain.** Every load-balancing prefill score tried lost: R4 effective work -31.3 % output; a Dynamo-style first-pick score -2.45 %. The tiered-cache directory and the decode hit credit gave no gain. 7. **A/B router policies with one binary and a switch.** Screen them in shadow mode first.

Correctness-qualified positive experimental effect in its recorded scope.

## Run and environment

- [Recorded environment](../../_pd-archive/assets/handbook/handoffs/router/items/env/environment.md)

## Results

- [Selected measured evidence and source scope](../../_pd-archive/assets/handbook/handoffs/router/items/result/summary.json)

## Reproduction

- [Retained procedure](../../_pd-archive/assets/handbook/handoffs/router/items/command)

## Limitations

Historical evidence is limited to the recorded configuration, measurement method and validated scope. A new deployment or workload requires its own applicable validation.

## Evidence

- [Source projection](../../_pd-archive/assets/handbook/handoffs/router/README.md)
