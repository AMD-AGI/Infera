# Establish a comparable operating point

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:all` `bottleneck:capacity` `method:sweep` `workload:agentic`

## Bracket the throughput cliff

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:all` `bottleneck:capacity` `method:concurrency` `method:goodput` `model:glm-5-2` `engine:sglang`

**Indication.** A higher concurrency improves survivor ITL/TPOT while
total tokens per GPU or completed turns fall. Queue time, KV use and
failures start to co-move. Closed-loop request mix can also shift the score.

**Differential.** At a real cliff, long requests hold decode allocation while
queued or waiting for transfer. Their failures shrink the survivors' batch
and improve latency percentiles measured only on survivors. When request
mix changes, throughput can move with mean input length at similar
completion rates and queues. A first warm-up window where requests produce
one token can skew decode metrics while the server compiles shapes or
changes cache state.

**Intervention.** Take the below-knee, candidate-knee and above-knee points.
Align warm-up, window and request completion policy. Measure input and
output separately, cache-hit input, completed turns/s, context bands,
failures and per-rank request ages. Compare whole-window and bounded
steady windows, and require a repeat near the boundary. Use the
[original analysis toolkit](../../../../handoffs/_pd-archive/assets/handbook/handoffs/analysis-toolkit/README.md).

**Historical evidence.** GLM-5.2 SGLang on MI355X moved through C40/C48,
C56, C72–C80, C96 and C104 as layout and runtime changed. The C112 single run reached 45,668 tok/s/chip, down 6.3% versus the
best C104 single run of 48,713 and 5.3% versus the C104 mean of 48,204. In a separate early v0.5.19 C40 to C96 sweep, device hit fell
93.9% to 11.5%, the 1,800 s KV timeout disproportionately dropped long
requests, and observed ITL/TPOT improved in survivors. The C104 result
was timing-only and the exact stack failed real-acceptance correctness.
[Recorded sweep](../../../../handoffs/_pd-archive/assets/handbook/handoffs/concurrency-sweep/README.md) ·
[Correctness failure](../../../../handoffs/_pd-archive/assets/handbook/handoffs/best-stack-garble/README.md)

**Coupling and stop.** Record both the fixed-concurrency marginal effect and
the change in best operating point. After a capacity, allocation, cache
or step change, sample around both peaks and re-diagnose each binding role.
Advance after the best point repeats and meets mission gates.

## Preserve a trustworthy reference

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:all` `bottleneck:correctness` `method:measurement` `method:ab`

Match the published recipe's effective image bytes, model precision, engine
flags, GPU count and placement, workload and control behavior. Record the
fresh or reused stack run class. A fresh launch has different graph, JIT
and tier state from a second run on the same process. The original optimization
compared fresh A1 with fresh A1, warm A2 with warm A2, then used bracketed
runs when allocation variation approached the measured effect.
[Warm-stack protocol](../../../../handoffs/_pd-archive/assets/handbook/handoffs/warm-stack-protocol/README.md) ·
[Reference gap analysis](../../../../handoffs/_pd-archive/assets/handbook/handoffs/gap-analysis-vs-reference/README.md)

| Situation | Comparison |
| --- | --- |
| Change is below expected noise | Repeat incumbent and candidate in controlled order. Re-label if the delivered mix, time window or placement differs. |
| Capacity or step improvement changes the frontier | Record fixed-load and re-swept peak numbers. Tie the decision to the matched diagnostic and to the qualified peak. |
| Source uses an aggregated layout or another engine | Check the resource mechanism locally. Classify aggregate, PD and approximate evidence separately. |
| Unclear evidence | Retain the source payload, scope and validation type. Plan one run that discriminates between the top alternatives. |
