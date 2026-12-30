# Qwen3.8-Flash-Next SGLang AgentX FAST A/B readout protocol with noise, two-signal and KFD-eviction controls on MI455X

## Purpose

State the readout rules that decided A/B verdicts in the Qwen3.8-Flash-Next MI455X campaign, with the runs that show each rule operating. On a shared node a FAST AgentX score pair can move by more than a lever's effect. From the afternoon of 2026-12-24 a pair was judged only after four checks: the same-configuration spread, the decode token rate, the KFD eviction share of each arm and a replicate. This record keeps the A/A, same-day control and confound-guard comparisons only. Each carries its readout verdict; none carries a lever conclusion.

## Tree position

- Parent: `qwen-3-8-flash-next`.
- Children: none.
- Edges: none in this projection. The campaign's A/B verdicts from 2026-12-23 on used these rules.

## Propose reason

**Observed.** On one GPU of node-b, A/A pairs (two runs of one configuration each) moved by 0.17 % on the morning of 2026-12-24 and by 0.76-1.82 % from that evening into the night. A c416 run read -2.16 % in score against c384 while its eviction-free decode rate read +1.31 %. A c288 run read -5.87 % against c256 while its eviction-free decode rate read +5.22 %. In both, the scheduler process's KFD queue evictions on the scored interval came to 1.9-7.7 % of the window (Watch out 10), against under 0.01 % in their controls.

**Competing explanations** for a 1-6 % delta:
1. the change itself;
2. FAST window noise: the score is about 99 % input tokens of completed requests (907,398 of 916,076 tok/s/GPU in morning A/A run 1, derived from its client result), and two configurations complete different request sets within the 1,200 s window, because a lane's next trace depends on timing;
3. interference from the shared node: KFD queue evictions of the scheduler process during the window. They rose while other users' servers ran on the same host; their cause was not established.

**Controls that separate them:**
- A/A replicates of one point on the same GPU size explanation 2.
- A same-day control of the reference point after a node event shows drift.
- The decode token rate (dtr) counts decode work per second, whichever requests complete.
- A 1 Hz series of the scheduler's KFD `evicted_ms` gives each arm's eviction share over the scored window (the evicted time of the increments whose eviction windows overlap a scored 1 s slice), and an eviction-free dtr over the 1 s slices that overlap no eviction.

## How to run

`sh items/command` validates `items/result/summary.json` and recomputes every delta from the recorded run values. It needs Python with `jsonschema`, replays saved evidence and does not touch a GPU.

To read out a new pair (one GPU per arm, no fabric):
1. Run both arms as FAST AgentX points, each on a fresh server, on the same GPU of the same node and one variable apart. From the AgentX start, sample the scheduler process's KFD eviction time at 1 Hz into `kfd_evict_1hz.csv` (`epoch_s,evicted_ms`; see the [recorded environment](items/env/environment.md)). Keep other jobs of your own off the node during the AgentX window.
2. Take each score from the client result, `request_metrics.throughput.per_gpu.total_tput_tps`.
3. Run `python3 -I items/code/dtr_evfree.py $RUN_A $RUN_B`. The tool reads each run's `agentx_fast_c*/aiperf_artifacts/server_metrics_export.json` and `kfd_evict_1hz.csv`. It prints the dtr (the `sglang:realtime_tokens{mode=decode}` rate), the eviction-free dtr over the slices that overlap no `(t - 2 s, t + 1 s]` eviction window, an eviction share and B vs A in percent. Its eviction share is the campaign metric: every increment of the series from the AgentX start, warmup included, divided by the scored 1 s slices. Without a series the tool keeps every slice, and it reads a header-only series as 0 %. For the 1-point rule, count only the increments whose eviction windows overlap a scored slice (Watch out 10). The dtr is comparable only at the same prefill-decode interval (PDI), MTP depth and forced acceptance; multiplied by 108 it is on the campaign's approximate score scale.
4. Apply the rules below. Log the score, plain dtr, eviction-free dtr and the scored-interval eviction share with every verdict.
5. Replicate a candidate before declaring a best. After a node event or a recipe change, re-run the reference point the same day.

## Result

AgentX total tok/s/GPU of FAST runs (1,200 s window, one warmup per lane, simulated acceptance 2.32; not comparable with official 3,600 s results). Run labels, node aliases and source locators are in [the structured result](items/result/summary.json); the dtr and eviction values come from the pair readouts and, for the scored-interval shares, from the recount listed in the source manifest. Stacks A-D are defined in the [recorded environment](items/env/environment.md).

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Class | Readout verdict |
|---|---:|---:|---:|---|---|
| `aa-c384-morning` | 916,075.85 (1) | 917,617.23 (1) | +0.17 % | matched | noise; stack C A/A, dtr -0.04 % |
| `same-day-control-c384` | 916,846.54 (2) | 917,145.70 (1) | +0.03 % | matched | no drift after a node reboot; dtr -0.18 % |
| `aa-c384-evening` | 934,829.07 (1) | 917,814.06 (1) | -1.82 % | matched | noise; stack D+a A/A, dtr -0.81 % |
| `aa-c384-night` | 928,738.47 (1) | 941,459.52 (1) | +1.37 % | matched | noise; stack D+ab A/A, dtr +0.11 % (derived) |
| `aa-c256-host-budget` | 634,503.32 (1) | 629,658.45 (1) | -0.76 % | matched | noise; stack D A/A at HiCache 140 GB, dtr -0.64 % |
| `kv-edge-three-gpus` | 390,903.51 (1) | 370,540.80 (2) | -5.21 % | directional | noise at the KV-full edge on three GPUs; n=3 sd ~3.1 % |
| `two-signal-disagree` | 917,145.70 (1) | 913,035.62 (1) | -0.45 % | matched | no slowdown shown; dtr +0.53 % |
| `evfree-overshoot` | 831,607.83 (1) | 833,106.17 (1) | +0.18 % | directional | noise; plain dtr +0.23 %, eviction-free dtr +1.69 % |
| `evict-origin-pair` | 793,546.85 (1) | 787,594.09 (1) | -0.75 % | directional | not judged; eviction 2.556 % vs 1.145 % of benchmark wall |
| `evict-c416-vs-c384` | 917,617.23 (1) | 897,809.89 (1) | -2.16 % | operating-point | not judged; eviction share 0.009 % vs 1.933 % of the scored window (campaign share 2.441 %, warmup included) |
| `evict-c288-vs-c256` | 715,235.88 (1) | 673,279.74 (1) | -5.87 % | operating-point | not judged; eviction share 0.004 % vs 7.657 % of the scored window (campaign share 7.899 %, warmup included) |

The rules, as the campaign applied them:

1. **Noise band.** On the same GPU of node-b, in four A/A pairs (each two runs of one configuration), run 2 read +0.17 % (morning of 2026-12-24), -1.82 % (evening), +1.37 % (night) and -0.76 % (c256, evening to night) in score against run 1, and -0.04 %, -0.81 %, +0.11 % and -0.64 % in dtr. At the KV-full edge (stack A, c192, admission 192) three replicates on three GPUs of node-a had sd ~3.1 %. The campaign's stop rule ends a branch after about three consecutive one-knob runs that each move less than twice the band.
2. **Two signals.** A verdict needs the score and the plain dtr to move the same way. The pre-registered decider of 2026-12-24 encodes "beat by both signals" as dtr >= +0.5 % AND a higher score. When the signals disagree, no verdict follows: stack D against the same-day stack C control read score -0.45 % but dtr +0.53 % (qps 10.564 against 10.65), so no engine slowdown is shown.
3. **Eviction-free dtr is a check, never a verdict on its own.** In `evfree-overshoot` the candidate's 49 one-second slices that overlap an eviction window averaged ~5,370 decode tok/s, against ~8,020 elsewhere; the control had 16 such slices at ~8,720 (averages derived from slice totals in the source). With those slices dropped, the candidate read +1.69 % in eviction-free dtr against +0.23 % in plain dtr. From 2026-12-24 00:01 UTC lane decisions used two signals; the first such rule required eviction-free dtr >= +0.5 % AND plain dtr >= +0.25 %, with eviction shares within 1 point.
4. **Eviction confound rule (1 point).** A pair whose arms' KFD eviction shares differ by more than 1 percentage point gets no verdict. The rule comes from `evict-origin-pair` (2.556 % vs 1.145 % of benchmark wall, 1.41 points apart). It was applied to the c416 run (plain dtr -0.53 %, eviction-free dtr +1.31 %) and to the c288 run (plain dtr -0.32 %, eviction-free dtr +5.22 %), where the first "rejected" record (03:40 UTC) was corrected to inconclusive. Count the share on the scored interval (Watch out 10).
5. **Same-day control.** After the node reboot of 2026-12-24 (09:13 UTC) and the move to the fork-head recipe, the morning reference point was re-run (start 16:51 UTC). It read +0.03 % against the morning pair mean and dtr -0.18 % against morning run 2.
6. **Replicate before a best.** Until the morning of 2026-12-24, single runs did update the best: morning A/A run 1 was recorded as the best at 03:55 UTC while its replicate was still running. From the afternoon of 2026-12-24 no single run updated the best. Evening A/A run 1 was recorded as a gain with no best update; its replicate read 1.82 % lower and the record was corrected to inconclusive. The night pair (928,738.47 / 941,459.52, +1.37 %) became the best only after its replicate.

Correctness: no claim. All scores use simulated acceptance 2.32. The real-acceptance gates that cover some of these stacks belong to their lever Handoffs; for example, the stack with both scheduler ranking options passed InferenceX GSM8K 0.9788 / 0.9788 at client concurrency 192 and needles 50/50 at 16k-200k tokens (concurrency 4).

## Environment

See the [recorded environment](items/env/environment.md) for the model, image, workload, node aliases, the SGLang and aiter commits of each stack and the serving point. Every run here is FAST with simulated acceptance 2.32, one aggregated TP1 SGLang instance on one MI455X GPU.

## Watch out

1. Each example has one run per arm, apart from the A/A pairs. The band comes from four same-GPU A/A pairs and one same-day control on node-b and one cross-GPU triple on node-a, not from a designed noise study. The 1-point and +0.5 % / +0.25 % thresholds were chosen, not derived. Re-measure them on another node or at another operating point.
2. On the same GPU of node-b the morning A/A pair moved by 0.17 % and the evening and night pairs by 0.76-1.82 %. Whether the band changed during the day or the morning pair was small by chance is not established (one pair per point in time). A morning A/A does not certify an evening pair.
3. The eviction share is a guard, not a model of the loss. Morning A/A run 1 had 0.224 % on the scored interval (0.883 % with warmup evictions counted) against run 2's 0.009 %, and the pair agreed within 0.17 % in score and 0.04 % in dtr.
4. The eviction-free dtr drops the slices around evictions. When those slices are slow, it favours the arm with more of them, as in `evfree-overshoot` (one observed case; the general direction is inferred). Use it to confirm a change that is also in the plain dtr.
5. The dtr is valid only at the same PDI, MTP depth and forced acceptance. PDI or depth changes need qps and score with replicates.
6. The 1 Hz KFD series exists from 2026-12-23 20:16 UTC on, so earlier pairs have no eviction-free readout. For `evict-origin-pair` the sampler kept only start and end values, so its shares are of benchmark wall time; later shares are of the scored 1 s-slice window, and the two do not match (the c416 run: 1.754 % of benchmark wall, 1.933 % of the scored window; the campaign's 2.441 % divided warmup-inclusive evictions by that window).
7. The KV-edge replicates ran on three different GPUs, so their 5.21 % mixes GPU offset with window noise; the row is directional. The second run alone was 5.53 % below the first (derived; the source rounds it to -5.5 %).
8. The eviction cause was not established. For the c416 run, 20 of 32 eviction increments fell within [-5, +3] s of a GPU job start or end recorded by the GPU lock, against 46 % of all seconds, and the five largest increments had no job edge nearby. The campaign's own mitigation was to keep its other GPU jobs off the node during an AgentX window.
9. The eviction-origin lever pair was later repeated at c320 without the eviction confound; that repeat is a lever comparison and is withheld here. The eviction rows show the guard operating; they are not evidence that the 1-point threshold is right.
10. **Count evictions on the scored interval.** The campaign's window share, and the share that `items/code/dtr_evfree.py` prints, divide every increment of the series from the AgentX start, warmup included, by the scored 1 s slices, so numerator and denominator cover different intervals. A recount after the campaign, from the archived 1 Hz series and the runs' server exports, counted only the increments whose `(t - 2 s, t + 1 s]` windows overlap a scored slice: the c416 run reads 1.933 % (campaign 2.441 %) and the c288 run 7.657 % (campaign 7.899 %), against 0.009 % and 0.004 % in their controls, 1.925 and 7.654 points apart, so both pairs stay outside the 1-point rule. Morning A/A run 1 reads 0.224 % (campaign 0.883 %). A cold-start recipe pair that the campaign also withheld, 1.14 points apart under its share, was 0.86 points apart on the scored interval and is not shown here. Apply the 1-point rule to the scored-interval share.

## Feed back

- **Disposition:** method in use from 2026-12-23 (dtr as the second signal; the 1-point rule that evening), 2026-12-24 00:01 UTC (two-signal lane rule) and the afternoon of 2026-12-24 (replicate before a best). In this record it gave three not-judged verdicts, one no-slowdown verdict and one no-drift verdict, and it required a replicate before the night pair became the best.
- **Confidence:** medium. The rules and their examples are first-hand. The thresholds are judgement calls, and the same-GPU band varied from 0.17 % to 1.82 % within one day. The campaign applied the 1-point rule to a share that also counted warmup evictions; the c416 and c288 pairs stay outside the rule on the scored interval, and the eviction-origin pair's shares are of benchmark wall time (Watch out 6 and 10).
- **Transfer:** shared-node FAST AgentX A/B pairs on engines that export a realtime decode-token counter, on hosts that expose the scheduler process's KFD `evicted_ms`. Size the band again at the new operating point first.
- **Next discriminator:** interleaved A/A/B/B arms on one GPU across a day, logging the eviction series and the co-tenant jobs, would size the band and test whether the eviction share predicts score loss. An A/A on an exclusive node would separate co-tenant effects from window composition.
- **Retired:** single-run bests (from the afternoon of 2026-12-24) and the eviction-free dtr as a sole signal.

## Sources

Run values, locators and original SHA-256 digests are in `items/result/summary.json`; each run's client result, or its run summary where no client result was archived, is copied under `items/result/raw/`. The pair readouts, the scored-interval recount, notes, ledger lines and tools behind the dtr and eviction values are listed with their digests in the [source manifest](../SOURCE.json). Paths are relative to the private campaign archive `qwen38-mi455x-agentx/`.
