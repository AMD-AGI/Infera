# Serving optimization workflow

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:all` `method:intake` `method:sweep` `method:goodput` `method:experimentation` `method:packup`

## 1. Agree on the objective

Reuse answers already given. Ask the remaining questions as a short selection with editable defaults and exact values where needed.

| Question | Options and details to confirm |
| --- | --- |
| 1. What are we serving? | Select the exact model and weight revision and precision, SGLang or vLLM with a version constraint, and PD or colocated. Record the router and KV transport when constrained. |
| 2. What should improve? | Choose maximum total, input or output tok/s/chip, TTFT, TPOT at an agreed concurrency, or a named operator. Capture the workload, load contract, latency percentiles, goodput and correctness gates. |
| 3. When should we stop? | Propose reaching 130% of an eligible InferenceX score (1.30×, a 30% improvement) for maximum throughput. Confirm it with the user or record their override. Offer a specific threshold or a time-boxed search. Agree on a plateau rule and a fallback if the public reference is incomparable or absent. |
| 4. What can we spend? | Wall-clock time, token or dollar budget, GPU-hours, and the maximum simultaneous experiments. Confirm the effective Claude effort and ultracode within that budget. |
| 5. Where can we run? | Nodes, GPU type and count, allocation or reservation, allowed containers and ports, weight location or authorized download destination, artifact filesystem and deletion policy. |

Write a metric contract before comparing numbers. Report the exact workload, observation window, warm-up exclusion, offered versus completed requests, failures and timeouts, and latency percentiles. For maximum total throughput on a fixed-size PD deployment, divide the serving harness's measured input plus output tokens over the observation window by wall time in seconds and the total allocated serving accelerators across **both** pools. Record how the harness counts cached input, retries and requests that cross the time window. Fix that policy across A/B runs. Include every serving replica used to deliver the reported score, even when some were lightly loaded. Keep input, output and total rates separately and use the same GPU or chip unit as the comparison.

Define goodput with an SLO-qualified request or token rate and state the valid denominator and threshold. For example, a request qualifies when it completes correctly within the agreed TTFT and TPOT limits. Record arrival rate, offered load, completion rate and qualifying rate together. Raw throughput from an SLO failure, correctness regression or unstable queue cannot become the best admissible run. For latency objectives, hold the agreed concurrency or arrival process fixed and compare the named percentile under the same correctness and failure gates.

## 2. Research, then plan

1. Use the [Wiki](../../README.md) and its [tag index](../../tags.md) first, then ask the Agent System prior-work skill for supplementary relevant tasks or handoffs from an allowed, configured private Knowledge repository. Check the [project and session policy](../../README.md#knowledge-sources-and-project-settings) before any private lookup and record it in the mission. Public deployments, upstream documentation and the Wiki provide the starting point. Evaluate prior evidence by model architecture, engine commit, GPU, topology, workload, date and validator status.
2. Collect the three model sources. Read an official technical report, paper or blog, the model publisher's Hugging Face config and inference code, and the applicable `modeling_*.py` implementation in Transformers. Record revisions and gaps. Verify what the deployed engine actually dispatches. Read model metadata without fetching the weights during research. Use the [model and hardware reference](../../utils/model-and-hardware.md) to record attention family and KV dimensions, experts and routing, quantization, graph support, memory capacity and relevant interconnect.
3. Inventory the GPU allocation, storage mount and available space, driver and fabrics, Docker, tool versions and Agent System. Check available engine/router configurations and benchmark contracts. Use the [preflight](../../utils/preflight.md) after workspace setup to prove that tools can run in their actual contexts.
4. Sketch a hypothesis from expected prefill work, decode memory and compute, KV transfer and scheduling. Write the plan with a resource cap, start recipe, falsifiable experiments, decisions and evidence gates. Hand sketches to independent teammates if it expedites review.
5. Create the dedicated worktree and artifact folders after the plan. Clone or prepare only the required Infera, SGLang or vLLM, Mooncake and AITER revisions. Run the [optimization initializer and prompt procedure](../../prompts/README.md#initialize-the-workspace-and-task-book) to merge the backed-up `CLAUDE.md` instructions and create or extend `mission.md`. Fill the actual agreement and read both files, validate preflight, apply the [O11y mission refresh configuration](../../prompts/README.md#refresh-the-mission-every-20-minutes) when available, and assign the first experiments. Use Serena and the pinned revisions to follow configuration values into worker, scheduler, model runner and backend code.

## 3. Choose an initial launch recipe

Search in this order. Record the source revision, exact recipe, hardware and image digest and every difference from the intended workload.

| Priority | Source | Action |
| --- | --- | --- |
| 1 | InferenceX recipe for the target engine and the same serving mode | Restore the recipe and its engine and transport pins, then check model precision, topology and harness equivalence. |
| 2 | Official engine handbook or recipe for the same serving mode | Use the matching model and hardware recipe where available. Capture configuration and dependencies before adapting any settings. |
| 3 | InferenceX recipe for the same engine and the other serving mode | Use it as an adaptation reference. Re-establish the launch, transport, denominator and baseline in the requested mode. |
| 4 | Official engine recipe for the other serving mode | Apply the same adaptation gates. Treat connector, handoff, graph and worker-role behavior as fresh checks. |
| 5 | No usable recipe | Mark automated bring-up unsupported by this workflow. Record the search and the missing prerequisites. |

Use the [public deployment example](../../../../examples/sglang_1p1d_glm5.2/README.md) for a clean bring-up sequence. Pin the relevant InferenceX run or config and inspect the engine's matching guide. [InferenceX recipe catalog](https://github.com/SemiAnalysisAI/InferenceX/blob/main/inferencex-e2e/configs/CONFIGS.md) · [SGLang deployment cookbook](https://docs.sglang.io/cookbook/intro) · [vLLM recipes](https://recipes.vllm.ai/)

A recipe can seed launch even when its public score is ineligible as a reference. Compare only aligned model weights or precision, accelerator, workload digest, tool-turn and chat semantics, metric accounting, concurrency or request-rate policy and goodput gates. Record the comparable reference and pinned evidence. If none qualifies, agree on a measured local baseline and target before claiming improvement.

## 4. Bring up and measure the baseline

1. Launch an isolated container deployment. Check role registration, GPU and rank placement, model and tokenizer identity, and the expected KV transport. Run the [two-request smoke](../reference/validation.md#routine-iteration) through the router. Record the completion and needle result. Save strict testing for a designated milestone or the final handoff.
2. Warm the same graph shapes, GEMM configurations and caches used by the measured workload. If graph capture or compilation is slow, use a bounded startup deadline, often around 30 minutes when expected, and observe server logs, GPU activity and recent build directory changes before deciding whether progress has stopped. A responsiveness check and the agreed deadline still govern a restart.
3. Run and retain the stock launch under profiler-off conditions. Tune GEMM or verify an available tuned config on representative shapes and precisions if the selected backend exposes a compatible tuner. Pin configuration artifacts and compare to stock on correctness, shape-weighted latency and effective backend dispatch. Return to the same serving run to verify whether the tuned configuration helps. Preserve the original baseline with its provenance, then choose the best eligible starting configuration for diagnosis.
4. Fix the harness, request mix, pacing, warm-up, observation window, cache state and restart policy. Save resolved argv, image digest, revisions, GPU/port allocation, environment variable names and benchmark output. Repeat the baseline or bracket later candidates with it when variance or machine contention is material.

## 5. Repeat the experiment and optimization loop

**Tags** `scope:di` `goal:max-tput` `kind:workflow` `stage:all` `method:experiment-loop` `method:bottleneck-localization` `method:ab` `method:sweep`

Start with the verified baseline, the initial concurrency bracket and the
mission's stopping conditions. Maintain the leading optimization candidate, the most recent strictly
qualified milestone, and a separate queue of hypotheses. Keep the comparison
record for each tested concurrency. A round can end with a keep, reject, neutral, invalid or open
verdict. Every verdict changes the state of the next round.

```mermaid
flowchart TD
  baseline[Verified baseline and first sweep] --> experiment[Collect a discriminating observation]
  experiment --> analyze[Localize the binding stage and check alternatives]
  analyze --> choose[Rank directions by evidence and expected gain per cost]
  choose --> optimize[Implement the smallest change and verify dispatch]
  optimize --> test[Compare with the control and re-sweep if needed]
  test --> decision{Repeat within the mission budget?}
  decision -->|Yes: keep, reject, neutral, invalid or open| experiment
  decision -->|Stopping rule applies| qualify[Qualify and package the final champion]
```

1. **Experiment and measure.** Collect the shortest observation that can
   narrow the problem. For a throughput cliff, compare a stable point below
   the knee, its highest admissible neighbor and a point beyond it. Save
   completed turns/s, input and output lengths, cached input tokens,
   successful and failed cohorts, time-window boundaries and rank-level
   queues. Load changes can change the delivered workload mix even with a
   fixed seed. Rerun with a common warm-up and document initial cache and
   graph state when this confounds the comparison.
2. **Analyze and eliminate alternatives.** Map measurements to counters,
   roles, queues and code on the *effective* build. Use phase timings or
   matched-population Little's law to find where time accumulates. Separate
   P scheduler wait, prefill compute, D allocation, sender work, transport,
   D running and CPU or router delays. Compare per-rank distributions before
   blaming a cluster-wide capacity limit. Investigate queue semantics,
   sampled spans, upstream fixes and feature dispatch before spending on a
   broad run. State the leading hypothesis and a plausible rival.

   Use the following reusable observations as needed by the current
   hypotheses, available data and budget. Choose, repeat or combine these
   diagnostic methods in the order supported by the evidence.

   | Measurement | Decision enabled by the observed comparison |
   | --- | --- |
   | Actual scored request cohort, success count, input/output lengths, effective concurrency and GPU denominator | Separate delivered-load and score-contract changes from serving efficiency. |
   | P and D queue/head-of-line residence, P fresh-compute tokens and host/GPU hit mix, D KV headroom and running occupancy | Locate the binding stage and recognize capacity-driven or cache/scheduler feedback across the two legs. Calculate stage-local mean residence and closure on matching populations. |
   | Rank-local or synchronized busiest-rank cadence by request/context bins, graph modes and acceptance | Distinguish batch/shape shifts, rank skew, mixed prefill/recompute, graph misses and actual per-step cost. |
   | Aligned steady profile union, measured hardware queue, CPU gaps, active kernel and collective worksets | Separate exposed device work, overlap loss, host synchronization, transfer and profiler perturbation. |
   | Effective flags and source guard, verified patch/launch identity, stage-only fixed load, warmed matched controls | Verify the proposed mechanism and isolate rival implementation, deployment or environment explanations. |

   For a closed-loop workload, reconcile achieved request rate with actual
   concurrent occupancy and time spent in client/tool waits, TTFT and
   decode. Observe the P and D service curves across a concurrency sweep.
   Increasing cache misses can raise P service time, increase queue delay,
   lengthen reuse distance and produce further misses. Confirm this feedback
   with fresh-token counts and queue observations before choosing a cache or
   scheduling change. A nonempty queue alone supplies a hypothesis.
3. **Choose candidate directions and discriminators.** Consult the
   [Graph](../../README.md#find-candidate-solutions) with the possible causes suggested by
   the [trace analysis](../../tasks/trace-analysis/README.md),
   [queue diagnosis](../../tasks/queue-residence/README.md) or other
   diagnostic observations. Use `route.py diagnostics --tag stage:d` to
   find relevant diagnostic Tasks and `route.py candidates --cause CAUSE`
   to look up solutions for each plausible cause. Open the relationships
   with `route.py show ID`. Consider several candidates and their source
   Handoffs, necessary controls and documented applicability limits. Compare preconditions
   against this deployment. State the expected movement of the diagnostic
   signal and mission metric, a weakening observation, and the cheapest
   measurement that can discriminate among the alternatives.
   Include independent hypotheses and candidate actions derived from the
   current evidence, authorized private knowledge and upstream research,
   including causes and solutions the Graph has yet to cover. Apply the
   same experimental and evidence contracts to these candidates.
   Translate an operator or stage improvement to the current closed-loop
   objective before investing. For a weight-bandwidth-bound operator use
   its actual bytes per rank and the best measured bandwidth of a matching
   workset to estimate the floor. For communication use actual message
   sizes and measured link/collective rates. Bound the gain by exposed
   elapsed time from the real profile and the currently binding P/D
   service curve. Calibrate the estimate with measured component-to-serving
   elasticity where available. Re-rank based on likely mechanism, attainable
   gain, uncertainty, experiment duration and mission value. A candidate
   below the current local noise range needs a more sensitive component
   test, a stronger control bracket or a justified combined experiment.
   For source-qualified experiences tagged `evidence:handoff-missing`,
   read the recovery record that `route.py show ID` prints with each such
   experience: its original run, missing material and the locations checked.
   Start from the recorded observed mechanism and recover the compatible
   deployment and controls with the relationship's action Task
   (`solution.task`) before a new expensive experiment.
4. **Optimize and prove engagement.** Apply the chosen solution Task or
   Workflow with its specific inputs, using
   [serving-experiment](../../tasks/serving-experiment/README.md) to record
   a new deployment and measurement. Change one variable against the
   current control. Declare interactions and test separate arms before
   claiming a bundle's attribution. Inspect the effective command, backend
   and shape dispatch, then use representative fake-input, in-process or
   instrumented tests when they can answer the question. For kernel work,
   reserve independent real-shaped validation cases and compare clean
   anchors before sending the candidate to end to end.
5. **Re-experiment and update.** Use a profiler-off A/B at the same load for
   attribution. Match cache state, image, placement and workload timestamp
   policy, and bracket by repeating the baseline if drift or variance makes
   the result ambiguous. Run the lightweight smoke on the effective configuration, then record the measured gain and its status. Promote a result for reuse only after the milestone validation.
   Re-sweep after an effective topology, capacity, precision, cache-policy
   or step-time change, then locate the bottleneck at the new peak. Maintain
   both the same-load comparison and the best admissible operating-point
   comparison. Open another round with the updated champion and findings.

### Use evidence to change direction

| Round verdict | Champion | Next experiment |
| --- | --- | --- |
| Kept | Advance the tuning candidate when smoke passes and the change clears the noise band with comparable goodput and errors. Require strict validation for a milestone or final result. | Re-bracket concurrency and re-localize before ranking the next lever. A large structural win frequently moves the binding stage. |
| Neutral | Retain the incumbent and record the measured range. | Retry only when a tighter window, better control or changed bottleneck creates a new decision. |
| Rejected | Restore the incumbent and keep the negative outcome with the exact trigger. | Follow the competing hypothesis or check an explicitly recorded interaction before reopening. |
| Invalid | Recover the original comparison boundary. Record no-effect dispatch, profiler-on throughput, authentication, or non-comparable hardware as invalid for the claim. | Repair the instrumentation or choose a matched replay. Point to the original run instead of overwriting it. |
| Open | Retain the best qualified configuration and separate promising evidence from a decision. | Identify the missing metric, workload or acceptance gate and estimate its cost. |

The historical GLM-5.2 optimization reviewed first-order structural options after
about three consecutive one-variable results within roughly twice the noise
band, or after about five scored trials regardless. Use it as a trigger to
check the remaining headroom, balance P:D allocation, evaluate TP/EP/DPA/DCP,
or spend reserved time on a discriminating new topology. Use the current
optimization's estimated noise and budget when setting thresholds. Follow
[discriminator and scoring rules](../reference/evidence.md) and the
[original ordered tuning procedure handoff](../../handoffs/glm-5-2/tuning-flow/README.md).

Record hypothesis, rival, control, expected signal, run start/end, effective
config, outcome, evidence pointers and the next question through the
[o11y writer skill](../../../tools/skill/agent-sys-o11y-writer/SKILL.md).
Delegate the measurement and the independent evaluation when they can run in
parallel. Retain the source and qualified evidence before workspace cleanup.

## 6. Qualify, stop and package

The target, approved budget, plateau condition or blocking correctness issue
can end the loop. When a baseline already satisfies the target, close only
if the mission permits a threshold-only check. Otherwise continue the agreed
optimization work within the budget and record that the numeric target was
already satisfied.

Requalify the exact final stack with real speculative acceptance where
applicable. Include known-answer requests that cross prefill chunk and cache
reuse boundaries, and features or ranks affected by the optimization. Keep
forced acceptance in timing evidence. Report best qualified and
timing-only results separately with their concurrency and repetitions.
When a failure disqualifies the candidate, fall back to the best previously
qualified stack or reopen the correctness branch of the loop.

Close with the original baseline, the current champion, changes and rejected
alternatives, restart and warm-up contract, evidence limitations and a
portable launch command. Run
[experiment-result-packup](../../../tools/skill/experiment-result-packup/SKILL.md)
and [handoff packup](../../../tools/skill/agent-sys-handoff-packup/SKILL.md).
The [native workflow](README.md) records the accepted baseline, iterative
evidence and final qualification. The [original PD AgentX archive](../../handoffs/_pd-archive/README.md)
preserves the historical procedures and handoffs. Use the
[experiment review task](../../tasks/agentx_experiment_review/README.md)
when handing off recorded comparisons for others to reuse.
