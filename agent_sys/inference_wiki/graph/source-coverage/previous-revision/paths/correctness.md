# Speculative decoding and serving correctness

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `bottleneck:correctness` `method:mtp` `method:ab`

## Tune speculative depth and graph coverage

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:d` `stage:p` `bottleneck:capacity` `bottleneck:kernel` `bottleneck:correctness` `method:mtp` `method:gpu-graphs` `arch:mtp`

**Question.** Does the change increase real accepted output per second
without adding a capacity or quality regression?

Measure accepted target tokens per iteration and total draft/verify/
extend time. A depth can reduce step cost and graph allocation while
reducing accepted tokens. Verify both sides of the speculative KV path,
including P draft seeding, map shape-based eager fallbacks and measure
peak scratch after graph capture. Test precision and depth separately
before attributing a bundle.

In the GLM-5.2 simulated comparison, K3 lowered step time from 55.3 to
44.6 ms and verify graph memory from 10.5 to 7.5 GB. Simulated throughput
went from 44,432 to 46,565 (+4.8%) using historical fixed accept lengths
2.99 versus 3.61. An AgentX-like synthetic sample measured lower native
acceptance for both depths. Another historical real-coding sample exceeded
both forced values. Treat the historical gain as a timing and cost hypothesis for
your deployment. Verify the real acceptance curve on target request
distributions and compare at matched shape and load.
[MTP depth evidence](../../../../handoffs/_pd-archive/assets/handbook/handoffs/mtp-depth/README.md) ·
[Acceptance measurement](../../../../handoffs/_pd-archive/assets/handbook/handoffs/acceptance-measurement/README.md)

## Treat a correctness failure as a decision

**Tags** `scope:di` `goal:max-tput` `kind:path` `stage:p` `stage:d` `stage:kv` `bottleneck:correctness` `bottleneck:communication` `method:pp` `method:all-reduce` `method:validation`

Test the exact champion with native acceptance, deterministic controls,
short and long prompts across chunk boundaries, cache hits and misses,
uneven ranks, and paths that change dispatch. Track outputs and model
quality separately from successful request count and HTTP status.

The historical C104 GLM-5.2 stack produced a timing-only mean of
48,204 tok/s/chip over three runs. A preceding stack in the same
optimization branch caught 10 garbled outputs in 200 prompts using real
acceptance on another node pair. The producer/consumer
investigation implicated a PP non-final-chunk KV read before its producer
event, with a separate short-prompt custom AR hazard. Overlap removal
cost 14.4% relative to a two-run timing-only C104 control averaging 48,408. A synchronization patch was tested
on a different node pair and its isolated throughput cost remained
unmeasured. The recorded alternatives reached a lower operating range
and have their own correctness and timeout limits.
[Full garble handoff and regression commands](../../../../handoffs/_pd-archive/assets/handbook/handoffs/best-stack-garble/README.md) ·
[Original correctness gates](../../../../handoffs/_pd-archive/assets/handbook/handoffs/correctness-gates/README.md)

When a candidate fails, preserve the failed arm, fall back to a qualified
configuration, and narrow the failing condition. Reduce the number of
changed switches, isolate chunk boundaries and sender/receiver ownership,
and test single-variable toggles. For a rare fault, run the control long
enough to expose its time distribution. The recorded index-share MAF
was tied to a stale-backend idle padding path with the ROCm debug agent
and shape-specific traces.
[Idle-rank fault investigation](../../../../handoffs/_pd-archive/assets/handbook/handoffs/index-share-maf/README.md)
