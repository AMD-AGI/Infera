# Qwen3.8-Flash-Next KernelForge decode kernels on the SGLang fork head (one MI455X, AgentX FAST)

## Purpose

Record the end-to-end effect of three KernelForge decode kernels for Qwen3.8-Flash-Next MXFP4 on one MI455X (SGLang TP1, aggregated, InferenceX AgentX FAST). The kernels were switched on together over the SGLang fork commit that carried xiaobochen-amd/sglang#67, #69 and #70:

- the Gated DeltaNet (GDN) ReplaySSM state commit after MTP verify, as a row-layout commit;
- the Qwen Sparse Attention (QSA) sparse decode for token rows of 256 and more;
- the hyper-connection (HC) decode mix for rows 640 to 768.

The operator-level and in-process measurements of each kernel are kept as context for the bundle. The GDN commit and the QSA decode were later merged as fork PRs #78 and #77.

## Tree position

- Parent: `qwen-3-8-flash-next`.
- Children: none. Edges: none published.
- Related public record: [fork round-3 adoption](../../pdx-qwen38-fork-stack-adoption/README.md). It measures the exact PR code of #77 and #78 against their gated ports on a later fork head.
- Tags: `agentx`, `qwen3.8-flash-next`, `sglang`, `mi455x`, `layout:aggregated`.

## Propose reason

**Observed symptom.** A served profile at c192 on an earlier reference stack ranked hyper-connection at 19.9 %, GDN at 19.6 %, MoE at 16.1 % and QSA sparse attention at 13.8 % of served GPU time. The largest single operator was the GDN ReplaySSM compact commit: 8.0 % of served compute, 7.29 ms once per decode iteration, with no overlap with other kernels.

**Competing explanations.**

1. The decode operators are slow, so an operator saving converts to throughput.
2. The point is bound elsewhere (device-KV admission, the prefill-decode cadence or host transfers), so operator savings convert only partly.
3. Fork kernels landing in parallel cover the same operators, so a campaign kernel is worth something only while it beats the current fork head.

**Controls that separate them.**

- Each Forge kernel was re-measured independently on a sealed workset: interleaved A/B in one process, held-out cases, an fp32 or fp64 oracle.
- A fixed-batch in-process A/B gave an in-model signal for the GDN commit and the HC mix.
- Before porting, each kernel was timed head to head against the fork head's kernel at the served shapes.
- End to end, the three kernels were switched on over the fork head on the same GPU with two runs per arm. A step-cost fit of the server logs checked where the time moved.

Explanation 1 predicts an end-to-end gain with the decode cost falling and the EXTEND cost unchanged. Explanation 2 predicts operator savings that do not reach the score. Explanation 3 predicts a head-to-head loss against the fork head.

## How to run

Run `sh items/command` from this content directory with a Python that has `jsonschema`. It validates `items/result/summary.json` against the schema and recomputes the comparison from the recorded run values. It is CPU-only.

For a live reproduction:

- pin the image, model, trace and harness listed in the [recorded environment](items/env/environment.md);
- build the control from fork commit 0c57aa3e62 with fork PRs #71 to #75 (the PR form of the host-only Mamba checkpoints and the FP8 QSA indexer) and the aiter fork overlay 52d40d10;
- add the GDN row commit and the QSA sparse decode from fork PRs #78 and #77. The HC decode mix was never proposed as a PR, so the exact candidate tree cannot be rebuilt from public code;
- serve with the command and environment in `items/result/raw/server-1.txt` and run InferenceX AgentX FAST at client concurrency 288 on one GPU, two runs per arm;
- gate the exact command with real acceptance (GSM8K chat 5-shot at c192 and the multi-needle set) before using the score.

## Result

AgentX total tok/s/GPU, FAST (1,200 s window, one warmup per lane), MTP acceptance simulated at 2.32 for timing.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `decode-kernels-on-pr70-head` | 674,814.40 (2) | 698,963.08 (2) | +3.58 % | directional | node-c GPU 1, c288, PDI 8; three kernels together |

- **Runs.** Control: s6 671,267.06 and its PR-tree form s6pr 678,361.74. Candidate: s6k 693,094.82 and its exact replicate 704,831.34. All four used the same GPU and server command.
- **Second signal.** A step-cost fit over 10 s server-log windows, r19 against r18, with 90 % circular block-bootstrap intervals, gives a decode cost per request-step of x0.921 [0.904, 0.940] at batch 128. The EXTEND cost per new token did not move (10.85 against 10.94 us).
- **Engagement.** The HC decode mix engages only at decode batches 160 to 192. Those batches held 13.1 % of the candidate's decode log lines.

**Correctness gate and scope.** All throughput runs used simulated acceptance. The gates ran with real acceptance: InferenceX lm-eval GSM8K chat, 5-shot, 1,319 questions at client concurrency 192, plus 40 multi-needle prompts of 16k to 160k tokens.

| Stack | Covers | GSM8K strict / flexible | Needle |
|---|---|---|---|
| s6k, the candidate's exact configuration | candidate | 0.9765 / 0.9765 | 40/40 |
| s6, the r18 configuration | control s6 | 0.9795 / 0.9788 | 40/40 |
| exact PR code of #77 and #78, on a later fork head | the PR-head form of two of the kernels (the merged commit added review fixes) | 0.9750 / 0.9742 | 40/40 |

No gate ran on the s6pr tree as such.

**Operator-level and in-process context.** These are first-hand campaign measurements, not serving results.

| Kernel | Operator level | In-process | Later fork heads |
|---|---|---|---|
| GDN ReplaySSM row commit (#78) | 7.157 to 1.703 ms per decode iteration against the stock commit (4.20x, buckets 176-192 weighted for c256, timer that keeps the captured inputs alive). 2.28-2.34x faster than #70's tiled commit at batch 96-192, for example 1.48 against 3.42 ms per call at batch 160. All 23 correctness cases at the incumbent's SNR (worst 55.27 / 55.43 dB, gate 54 dB). | Whole decode step -12.1 % to -15.2 % at batch 176-192 on the earlier base. The two arms ran on different GPUs; the spans that do not use the commit were 0.7-2.0 % worse in the candidate arm. | Still selected on gfx1250 at fork head fd490bb5. |
| QSA sparse decode, iteration 4 (#77) | 0.595-0.602x of the time of fork PR #62's launch on VERIFY and DRAFT_EXTEND at 704-768 rows. On the #70 head 0.562-0.574x of the head default per call: -0.69 / -0.97 / -1.11 ms per decode iteration at batch 96 / 128 / 160. 54.7-55.1 dB against an independent fp32 oracle (gate 45 dB). | Not run. | From fork PR #79 on, a block-gather kernel takes its graph VERIFY and DRAFT_EXTEND calls from 24 rows up. |
| HC decode mix, rows 640-768 (no PR) | 25.5-26.1 against 34.6-35.4 us per call at 704-768 rows (1.336-1.386x). On the #70 head 0.915-0.977 of the per-site time at 388-768 rows. | VERIFY step -0.19 / -0.37 ms in the two low-noise scenarios, against about -0.9 ms predicted from the operator saving. | Lost to the fused HC site of fork PR #76 at every VERIFY row (1.084-1.458 of its per-site time). |

**What each kernel changes** (code reads of the campaign kernels):

- The row commit tiles each state row in the checkpoint's K-contiguous layout, runs one wave per program and folds the update in fp32. It is not bitwise equal to the stock or tiled commit; its error against the exact fp32 fold equals theirs.
- QSA iteration 4 keeps an online maximum with lazy rescale and has no data-dependent path, so its time relative to the prior launch is the same on VERIFY and DRAFT_EXTEND.
- The HC kernel applies the scale and SiLU on the up kernel's activation load. The down projection stays on hipBLASLt, and the combine and the next norm stay outside the operator.

**Boundary.** One-variable ladder steps for the GDN commit and the QSA decode ran on an earlier tree with operator-level correctness only, so they are not published as results. The same holds for the kernel bundles on other fork heads, the prefill-kernel round and two later decode-side kernels: they were neutral, negative, cross-GPU, bundled without a covering gate or below the FAST noise band.

## Environment

[Recorded environment](items/env/environment.md): model, image, harness, node aliases and the fork and aiter commits of each arm. All runs use one regime: FAST 1,200 s, one warmup per lane, simulated acceptance 2.32, TP1, `--max-running-requests 192`, HiCache 450 GB, c288, PDI 8.

## Watch out

1. **Score every served call path.** The first delivered QSA kernel was scored on VERIFY only. Its fixed-reference fast path sent 25 % of the MTP-layer programs to an exact second pass (counted with a mirror of the kernel's window test, derived), so DRAFT_EXTEND ran at 1.17-1.22x of the time of fork PR #62's launch. Iteration 4, which has no data-dependent path, was shipped instead.
2. **Graph-replay timers must keep the captured inputs alive.** The first timing harness kept neither the captured callable nor its row tensors. Later allocations reused that memory, the graph read other tensors as indices, two diagnostics aborted with GPU memory faults in the harness's own processes, and the first 4.06x figure for the GDN commit was replaced by the 4.20x measured with the fixed method. Keep every captured function and tensor referenced until its graph is reset, and check that both arms end in the same state in every timed block.
3. **Check the operator boundary, not only the kernel.** The HC up kernel was faster than #76's at 768 rows (11.8 against 13.7 us), but the site still lost: #76 removed the separate combine and norm, which cost 15-19 us per site on the campaign's path.
4. **Operator savings convert only partly.** The HC decode mix delivered 0.2-0.4 of its predicted in-process saving, and it engages only at decode batches of 160 and more.
5. **Re-check engagement after every fork rebase.** From #79 on, the QSA sparse decode is still in the tree but is never reached. A gated kernel can stop running without an error.
6. **The bundle has no per-kernel attribution.** The three kernels switched together, and the step-cost fit attributes time to decode and EXTEND, not to kernels.
7. **The in-process GDN A/B ran on two GPUs.** Read its -12.1 % to -15.2 % with a cross-GPU bias of 0.7-2.0 %.
8. **The row commit relaxes the bitwise contract.** It matches the incumbent's error against the exact fp32 fold but is not bitwise equal to it. How much of its speed comes from that looser contract was not measured.
9. **Read the public branches and open PRs for the same operator before launching a campaign.** Later rounds of this campaign started against colleague kernels for the same operators that were already public.

## Feed back

- **Disposition: kept on this head.** The bundle paid +3.58 % with a gate on its exact configuration.
  - The GDN row commit was merged as xiaobochen-amd/sglang#78 and is still selected on gfx1250 at fork head fd490bb5.
  - The QSA sparse decode was merged as #77 and has been bypassed since #79.
  - The HC decode mix was retired when #76 fused the HC site.
- **Confidence: medium for the bundle.** Two runs per arm on one GPU, an agreeing step-cost fit and a gate on the exact configuration. One node and one GPU; the control pair mixes two forms of the same tree. No per-kernel end-to-end attribution is published.
- **What transfers.** The procedure:
  - seal a workset that scores every served call mode, weighted by served time;
  - re-measure independently, with graph timers that keep their captured inputs alive;
  - run an in-process fixed-batch A/B and a head-to-head against the newest fork kernel before porting;
  - measure end to end on one GPU with replicates, read a second signal, and gate the exact configuration with real acceptance.

  The kernels and the percentages belong to gfx1250, these fork commits and the FAST protocol.
- **Next discriminators.**
  - One-kernel end-to-end steps on the current fork head, each with a gate on its exact configuration.
  - A campaign at a fused operator boundary, scored on served-time weights and compared in one process with the newest fork head's kernels: an HC site that includes the combine and the next norm, or a GDN verify that includes the convolution (fork PR #79 already runs the convolution inside its verify).

## Sources

Run values with their archive locations and original SHA-256 are in `items/result/summary.json`. Projections, gate outputs, campaign reports and the step-cost fit are listed in the [source manifest](../SOURCE.json). Source paths are relative to the private campaign archive (Knowledge PR #24).
