# Router and request placement

Only correctness-qualified positive effects and the controls needed to interpret them.

In PD-disaggregated serving, the router makes two choices for every request: a prefill worker/rank and a decode DP rank. It posts the request to both legs. The decode then pre-allocates KV for the full input, the prefill computes the missing prefix and sends the KV, and the decode generates.

- **Bottleneck it targets:** two different ones, depending on the leg. - Prefill pick: prefix reuse (cache misses become new prefill compute) and the prefill queue. - Decode pick: decode KV capacity balance across DP ranks. A full rank makes requests wait in its pre-allocation queue while other ranks have room. - **Architecture:** any PD deployment with a KV-aware router in front of DP-attention ranks. Multi-turn agentic traffic with high prefix reuse is the case measured here. It applies to any model family. - **Transferability:** [agnostic]. Exact flag names are those of the Infera Rust router. The ideas are not router-specific: session pinning, accounting lifetimes, demand-based decode balance, and protecting the prefix.

**Takeaway for a new model (the decision guide in short).** 1. **First prove what the router sees on each leg.** Read the router startup `Config { ... }` line and the per-rank pick counts. - Our decode published no KV events, so the "kv-aware" decode pick was in effect request-count round robin. The decode overlap weight of 2 changed nothing (teammate code-read). - With only one prefill worker, every prefill-side policy (session affinity, R1) has nothing to choose (our code-read). 2. **Set DP-rank affinity by layout, not by habit.** - Prefill rank i -> decode rank i was required on rail-isolated fabrics before the Mooncake cross-rank fix. - It must be OFF when the two legs have different DP widths (PP prefill = one DP rank; DCP decode = DP1). 3. **Pin sessions to a prefill rank** (`--session-affinity prefill`). This was the largest router lever for multi-turn traffic in the teammate's runs: +12.1 % at 3P1D C144, +2.15 % output and TTFT -14 % at P8D8 C80. Turning affinity off in an aggregated deployment cost -70 %. Do not pin decode sessions: that made persistent hot ranks. 4. **Fix accounting lifetimes before formulas (R1).** Release the prefill reservation when the prefill response completes, not when decode ends. - +5.44 % at P8D8 C80, where prefill was the bound (teammate). - Noise (-1.0 %) at 3P1D C144, where decode was near saturation. Kept anyway. 5. **Balance the decode by in-flight token demand, not by request count (R2, child `router-r2-decode-demand`).** - +6.6 % on our PP4 + DPA4 stack at C80 (34,288 -> 36,543 tok/s/chip). - It pays only when decode KV binds. 6. **Avoid trading a large cached prefix for a small queue gain.** Every load-balancing prefill score tried lost: R4 effective work -31.3 % output; a Dynamo-style first-pick score -2.45 %. The tiered-cache directory and the decode hit credit gave no gain. 7. **A/B router policies with one binary and a switch.** Screen them in shadow mode first.

## Source and conditions

Original recorded handoff: `router`. The selected records are in [summary.json](items/result/summary.json). The source locator and digest identify the prior evidence projection.

- [Recorded environment](items/env/environment.md)

- [Recorded procedure](items/command)

## Selected measured result

- [Qualified source experience router-dp-rank-affinity-router-02](../../../../../../graph/routes/router-dp-rank-affinity.json). Source locator: line:143 (router-02).

## Procedure

**Knobs (Infera Rust router; launched as `python3 -m infera.server --router-backend rust ...`).**

| knob | value in the 48k stack | leg | what it does | evidence |
|---|---|---|---|---|
| `--router-policy kv-aware` | on | both | cost(rank) = -w x cached-prefix blocks + distinct active blocks + recent blocks (recent decays x0.97 per pick) | code-read (teammate) |
| `--kv-prefill-overlap-weight` | 20 | prefill | weight of prefix hits vs load; the router global default is 1.0 | code-read + startup Config line |
| `--kv-decode-overlap-weight` | 2 | decode | inert when decode publishes no KV events (decode started with `--no-enable-kv-events`) | code-read (teammate) |
| `--session-affinity prefill` (env `INFERA_SESSION_AFFINITY=prefill`) | on, TTL 3600 s (`INFERA_SESSION_AFFINITY_TTL_SECS=3600`) | prefill | pins a session to the prefill worker/rank it used last; the first pick uses the legacy score | experiment (teammate) |
| client session header | AIPerf `AIPERF_HTTP_X_SESSION_ID_FROM_CORRELATION_ID` (newer, `x-session-id`) or `AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID=true` (older, `X-Dynamo-Session-ID`) | client | without a session header, affinity has nothing to bind | kit README, teammate |
| `--pd-prefill-guard-release completion` (env `INFERA_PD_PREFILL_GUARD_RELEASE=completion`; default `decode`) | on | prefill accounting | R1: drops the prefill routing reservation when the prefill response body is drained | experiment (teammate) |
| `--decode-input-demand on` (env `INFERA_DECODE_INPUT_DEMAND`; older branch env `INFERA_R2_DECODE_DEMAND`) | on | decode | R2, see child `router-r2-decode-demand` | experiment (ours + teammate) |
| `--pd-dp-rank-affinity` (env `INFERA_PD_DP_RANK_AFFINITY=true/false`; bench wrapper `PD_DP_RANK_AFFINITY=1/0`) | not in the best-stack router's startup Config (off) | decode | constrains decode to the prefill's DP rank; 503 if that rank does not exist | experiment + code-read |
| `INFERA_SESSION_AFFINITY=both` | not used | both | also pins the decode rank at session start | experiment (teammate): hot ranks |
| R3 / R4 / Dynamo first score / decode hit credit (`INFERA_R3_CACHE_TIERS`, `INFERA_R4_PREFILL_WORK`, `INFERA_P_DYNAMO_SCORE`, `INFERA_R2_DECODE_HIT_CREDIT`) | off | prefill / decode | rejected or no gain (sub-item `router-rejected-scores`) | experiment (teammate) |

**Procedure (a suggested order; one variable per run against a named reference).** The checks below are a minimum
bar to keep runs meaningful, not a checklist to polish; skip what does not apply to your shape.
0. **Analyse before spending GPU hours on a new policy.** Router A/B arms are expensive (teammate: ~95 min per
   reused-engine arm). First read the pick code, count the choices each leg actually has, replay or shadow-log the
   candidate picks, and read the per-rank stage metrics (see "Open directions"). Run a GPU A/B only when that analysis
   leaves two named hypotheses that the run can tell apart.
1. **Start from the recipe.** Launch the router with the 48k-stack flags above (`items/command`, step 1). For a symmetric
   rail-isolated fabric without the Mooncake cross-rank fix, add DP-rank affinity (step 2). Otherwise leave it off.
2. **Prove every flag is live.**
   - Grep the router startup `Config { ... }` line for `router_policy`, `session_affinity`, `pd_prefill_guard_release`,
     `decode_input_demand` and the overlap weights.
   - Check the router container env (`docker inspect`) and the binary's `--help` / `strings` for each env name you rely on.
   - Several router knobs were silently dead (sub-item `router-dp-rank-affinity`).
3. **Know what each leg's pick can see.**
   - Does the decode publish KV events? If not, the decode pick is request-count based. Check: per-rank request counts
     are near-equal while per-rank KV usage is uneven.
   - How many prefill workers/ranks are there? With one, prefill policies are no-ops, so runs on them are usually
     wasted.
4. **Measure the baseline per stage and per rank.**
   - prefill queue;
   - miss tokens / cache hit rate;
   - decode `decode_bootstrap` (pre-allocation wait) per DP rank;
   - the prealloc queue and KV usage per rank;
   - TTFT p50/p90, qps and mean ISL.

   This tells which leg binds. Pick the router lever for that leg only:
   - prefill misses or migrations high -> session affinity;
   - prefill accounting stale (P queue high while P GPUs finished) -> R1;
   - decode ranks unequal in KV / bootstrap -> R2 (child).
5. **For a new policy,** first run shadow mode (log the candidate pick next to the dispatched one), then an A/B with the
   same binary and only the switch changed (sub-item `router-ab-method`).

**Decision rule.**
- Keep a router change when the score rises beyond the noise band and the stage it targets moves. Examples: P queue
  for R1; misses/hit share for affinity; per-rank `decode_bootstrap` for R2.
- Compare at a similar mix (mean ISL) and prefix hit share; note it when they differ.
- Treat a prefill score that raises miss tokens as a strong warning sign, even if it fills prefill batches or lowers
  ITL: on GLM-5.2 those were wasted recompute and a starved decode.
- If two or three router changes in a row land inside the noise band, stop tuning the router and re-diagnose the
  binding stage (see "Open directions").
- The noise band: replicates on the same node pair (4+4 cross-node, llr14 config) ±0.8 % (single-run pair up to 1.6 %) at C80, teammate ±3.5 %, node-to-node up to ~9-10 % (`noise-replicates`).

## Applicability

Use the exact context and applicable correctness/measurement boundary in the retained evidence. Required controls supply comparison context; they carry the selected solution's scope and measurement constraints.
