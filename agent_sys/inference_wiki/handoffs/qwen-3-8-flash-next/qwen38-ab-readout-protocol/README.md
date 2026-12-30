# Qwen3.8-Flash-Next SGLang AgentX FAST A/B readout protocol with noise, two-signal and KFD-eviction controls on MI455X

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:analysis` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:all` `method:ab-control` `method:experiment-review` `method:measurement`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Readout rules for FAST AgentX A/B pairs on a shared node, with the runs that show each rule operating: the same-configuration spread, a second signal (the decode token rate, dtr), a guard against KFD queue evictions of the scheduler process, a same-day control after a node event and a replicate before a new best. The record keeps the A/A, same-day control and confound-guard comparisons only and makes no lever claim.

## Run and environment

Qwen3.8-Flash-Next (Quark MXFP4) on SGLang, one aggregated TP1 instance on one AMD Instinct MI455X GPU (gfx1250) per run, image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, four SGLang fork stacks (A-D, with variants B3, D+a and D+ab) defined in the [recorded environment](content/items/env/environment.md). InferenceX AgentX FAST: a 1,200 s window with one warmup per lane, a fresh server per point, MTP timed at simulated acceptance 2.32. 20 runs from 2026-12-21 to 2026-12-25 on two shared nodes, node-a and node-b; every node-b run used GPU 3.

## Results

AgentX total tok/s/GPU under the FAST protocol (1,200 s window, one warmup per lane) with simulated acceptance 2.32 for timing; not comparable with official 3,600 s results. The verdicts are those of the readout, not lever claims.

- Same-GPU A/A pairs on node-b, run 2 against run 1: +0.17 % (916,075.85 / 917,617.23, c384, morning of 2026-12-24), -1.82 % (934,829.07 / 917,814.06, c384, evening), +1.37 % (928,738.47 / 941,459.52, c384, night) and -0.76 % (634,503.32 / 629,658.45, c256). Their dtr moved -0.04 %, -0.81 %, +0.11 % (derived) and -0.64 %. Verdict: noise.
- KV-full edge, three GPUs of node-a (c192, admission 192): 390,903.51 / 369,296.47 / 371,785.14, n=3 sd ~3.1 %. Directional: GPU offset and window noise are mixed.
- Same-day control after a node reboot: 917,145.70 against the morning pair mean 916,846.54 (+0.03 %), dtr -0.18 % against morning run 2. Verdict: no drift.
- Two signals: another stack against that control read score -0.45 % but dtr +0.53 %. Verdict: no slowdown shown.
- Eviction-free dtr overshoot: score +0.18 %, plain dtr +0.23 %, eviction-free dtr +1.69 %; the candidate's 49 eviction-overlapping 1 s slices averaged ~5,370 decode tok/s against ~8,020 elsewhere. Verdict: noise; the eviction-free dtr is a check, not a verdict.
- KFD eviction guard, no verdict when the arms' eviction shares differ by more than 1 point: 2.556 % vs 1.145 % of benchmark wall (score -0.75 %), and on the scored window 0.009 % vs 1.933 % (c384 vs c416, -2.16 %) and 0.004 % vs 7.657 % (c256 vs c288, -5.87 %; an initial rejection was corrected to inconclusive). The campaign's own window shares (2.441 % and 7.899 %) also counted warmup evictions. Verdict: not judged.
- Correctness: no claim. Real-acceptance gates that cover some of the example stacks belong to their lever Handoffs; the stack with both scheduler ranking options passed InferenceX GSM8K 0.9788 / 0.9788 at client concurrency 192 and needles 50/50 at 16k-200k tokens (concurrency 4).

## Reproduction

`sh content/items/command` replays the saved evidence on CPU with Python and `jsonschema`. For a new pair, follow How to run in the [native evidence record](content/README.md): both arms as fresh-server FAST points on the same GPU, a 1 Hz KFD `evicted_ms` series of the scheduler process, `content/items/code/dtr_evfree.py` for the plain and eviction-free dtr, and an eviction share counted on the scored interval (item 10 of the [native record's Watch out](content/README.md#watch-out); the bundled tool's share also counts warmup evictions).

## Limitations

The band rests on four same-GPU A/A pairs, one same-day control and one cross-GPU triple, not on a designed noise study, and the 1-point and +0.5 % / +0.25 % thresholds were chosen rather than derived. The eviction share is a guard, not a model of the loss, and the cause of the evictions was not established. A single-run lever gain that failed its replicate and the single-run pair that motivated the dtr are withheld because both are lever deltas. The device-timer mechanism A/B, used when an effect sat inside the band, is withheld here because it carries a lever conclusion. One lever rejection that read the decode rate across a PDI change is withheld, because it is a lever verdict that did not follow these rules. The campaign applied the 1-point rule to a share that also counted warmup evictions; a cold-start recipe pair it withheld that way was inside the rule on the scored interval and is not shown.

## Evidence

- [Native evidence record](content/README.md)
- [Structured result](content/items/result/summary.json)
- [Recorded environment](content/items/env/environment.md)
- [Readout tool](content/items/code/dtr_evfree.py)
- [Source manifest](SOURCE.json)
