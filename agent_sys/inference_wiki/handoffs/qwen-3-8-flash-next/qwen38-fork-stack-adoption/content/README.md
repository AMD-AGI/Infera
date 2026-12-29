# Qwen3.8-Flash-Next fork round-3 kernels adopted on one MI455X (AgentX FAST)

## Purpose

Record the adoption of the fork owner's round-3 kernel work, xiaobochen-amd/sglang#79 together with xiaobochen-amd/aiter#28, into the max-throughput Qwen3.8-Flash-Next MXFP4 configuration on one MI455X (SGLang TP1, aggregated, InferenceX AgentX FAST). The record also keeps a reproduction check: the exact PR code of two campaign kernels, fork PRs #77 and #78, serves as their gated ports did.

## Tree position

- Parent: `qwen-3-8-flash-next`.
- Children: none. Edges: none published.
- Related public record: [Forge decode kernels on the fork head](../../qwen38-forge-kernels/README.md), where #77 and #78 were measured as gated kernels.
- Tags: `agentx`, `qwen3.8-flash-next`, `sglang`, `mi455x`, `layout:aggregated`.

## Propose reason

**Observed symptom.** While the campaign carried private kernels and switches, the SGLang fork branch moved three times (fork PRs #67, #69 and #70, then #76, then #79), and the aiter fork overlay moved from 52d40d10 to f0324c5c (aiter #27) to 7c7a32bb (aiter #28). Each fork head touched operators for which the campaign had a private kernel or switch.

**Questions.** Which tree to serve, and whether a score jump after a tree swap is the fork's code.

**Competing explanations for a score jump.**

1. The new fork code.
2. Campaign patches carried on top of it.
3. Node and GPU offsets and run-to-run noise on shared hosts.
4. FAST-window composition: which requests complete inside the 1,200 s window.

**Controls that separate them.**

- One tree swap on one GPU with a byte-identical server command and two runs per arm.
- Second signals that window composition does not drive (decode token rate, per-bucket decode pass time and a fixed-batch in-process A/B), and qps compared at equal mean input length.
- The KFD queue-eviction share of each run, counted over the same interval as the time it is divided by, with no verdict when the two arms differ by more than 1 point.
- A run of the exact PR code against the gated ports it replaced.
- A real-acceptance gate on the adopted code.

## How to run

Run `sh items/command` from this content directory with a Python that has `jsonschema`. It validates `items/result/summary.json` against the schema and recomputes both comparisons from the recorded run values. It is CPU-only.

For a live reproduction of the adopted point:

- pin the image, model, trace and harness listed in the [recorded environment](items/env/environment.md);
- use SGLang fork `mi455_qwen38` at fd490bb5, where fork PR #80 adds 33 of the campaign's GEMM table rows to #79 and a CPU replay of the table merge gives the same merged tables as the measured tree. The measured tree itself was 8f7332a62f plus two GEMM-row CSV files, which are not published here;
- load the aiter fork at 7c7a32bb (aiter #28) as an overlay ahead of the image's aiter;
- serve with the command and environment in `items/result/raw/server-1.txt`, which sets no campaign-private switch, and run the client command there at concurrency 384;
- read qps, decode token rate and the KFD eviction shares next to the score, and gate the exact command with real acceptance.

## Result

AgentX total tok/s/GPU, FAST (1,200 s window, one warmup per lane), MTP acceptance simulated at 2.32 for timing.

| Comparison | Control mean (n) | Candidate mean (n) | Delta | Evidence class | Boundary |
|---|---:|---:|---:|---|---|
| `fork-round3-s8ng` | 839,722.24 (2) | 916,846.54 (2) | +9.18 % | directional | node-b GPU 3, c384, PDI 10; fork tree and aiter overlay swapped together |
| `exact-pr-code-equals-ports` | 758,654.89 (1) | 757,068.59 (2) | -0.21 % | matched | node-c GPU 1, c288, PDI 8; reproduction check, score-neutral by design |

**Adoption of fork round 3 (`fork-round3-s8ng`).**

- **Runs.** Control, the previous best stack s7mgx4b: 839,650.72 and 839,793.76 (spread 0.02 %). Candidate s8ng: 916,075.85 and 917,617.23 (spread 0.17 %).
- **Only the code differs.** The server command is byte-identical in all four runs. In the environment only the aiter overlay path changes, and the five campaign-private switches of the control are absent; r52 also had a log-only admission-log switch on.
- **Evictions.** KFD queue evictions took 0.465 % and 0.002 % of the control runs' benchmark wall time and 0.650 % and 0.006 % of the candidate runs', inside the 1-point rule.
- **Second signals** (r57 against r55_final unless stated):
  - qps 10.663 against 9.765 at equal mean input length (85,644 against 85,487 tokens);
  - decode token rate +9.09 % plain and +9.12 % eviction-free;
  - decode-EXTEND cycle 321.74 to 284.08 ms, decode passes per second 29.705 to 34.169;
  - decode pass time per batch bucket -2.4 to -5.7 ms in every bucket from 72 to 168 (slice method);
  - in-process fixed-batch A/B, arms A B A' B' on GPU 1 of node-b, s7mgx4b against s8n: decode iteration 17.00 to 15.11 ms (-11.1 %) at batch 136 and 18.35 to 16.10 ms (-12.3 %) at batch 160; VERIFY -1.79 / -2.13 ms; 16k EXTEND chunk -4.65 % / -4.5 %. Every effect is larger than the within-arm spread.
- **What fork PR #79 changes** (its description and an archived code read; per-family shares of the gain were not measured):
  - QSA: page-gather decode scores for VERIFY and DRAFT_EXTEND rows, and a block-gather decode attention kernel that takes the graph VERIFY and DRAFT_EXTEND calls from 24 rows up;
  - HC mix: nine commits, among them tile stores, earlier weight loads, a reduce without lane exchange, two programs per WGP, wider up tiles and split down columns for few rows;
  - GDN: chunk tables built from host lengths with one pinned copy instead of a device read-back, the GDN extend captured in the prefill graphs, and the convolution run inside the verify;
  - GEMM table rows for the LM head and the PLE, MTP, QSA indexer and GDN projections;
  - Mamba state copies with more blocks in flight, and Mamba states restored before the KV layers.

**Reproduction check (`exact-pr-code-equals-ports`).** Control s7k, gated ports of the GDN row commit and the QSA sparse decode: 758,654.89. Candidate s7prq, the exact PR heads of #77 and #78 without gates: 757,332.49 and its exact replicate 756,804.68. The -0.21 % sits inside the spread of the runs on that GPU at this point (756.8k to 758.7k). The check shows that the PR code serves as the gated ports did; it is not a speed claim.

**Correctness gate and scope.** All throughput runs used simulated acceptance. The gates ran with real acceptance: InferenceX lm-eval GSM8K chat, 5-shot, 1,319 questions at client concurrency 192, plus multi-needle prompts.

| Stack | Covers | GSM8K strict / flexible | Needle |
|---|---|---|---|
| s8n = s8ng without the two GEMM-row CSV files; same server command and aiter overlay | the adopted fork code | 0.9803 / 0.9803 | 50/50 (16k-200k) |
| fork head fd490bb5 (fork PR #80, 33 of the rows in-tree) plus a shortest-prefill-first ranking-reuse scheduler change, later proposed as fork PR #83 (`SGLANG_OPT_SPF_RANK_REUSE`); aiter 7c7a32bb; same server command | a superset tree that contains the rows | 0.9788 / 0.9788 | 50/50 (16k-200k) |
| s7mgx4b with debug checks and the admission log on | the control stack | 0.9803 / 0.9795 | 50/50 |
| s7prq, the r28n configuration | the exact PR code of #77 and #78 | 0.9750 / 0.9742 | 40/40 (16k-160k) |

When the GEMM rows were tuned, each row was bitwise equal to the kernel it replaced on the earlier aiter overlays; that equivalence was not re-checked on aiter 7c7a32bb.

**Boundary.** The other steps on the path from the campaign's private tree to this pair (earlier fork heads, campaign kernels and switches, GEMM-row pairs, a node move) are not published as results: they are cross-GPU or cross-node, eviction-confounded, bundled without a covering gate, score-neutral or below 1 %. Values along that path are not additive.

## Environment

[Recorded environment](items/env/environment.md): model, image, harness, node aliases and the fork and aiter commits of each arm. All runs use one regime: FAST 1,200 s, one warmup per lane, simulated acceptance 2.32, TP1, `--max-running-requests 192`, HiCache 450 GB with host-only Mamba checkpoints.

## Watch out

1. **Only same-GPU pairs measure a step size.** In this campaign node-b ran about 7 % faster per decode iteration than node-c on the same code, cause not attributed. Do not chain values across GPUs or nodes.
2. **The score alone cannot judge a code swap.** A change in timing changes which requests complete inside the 1,200 s window: a bitwise GEMM-row change ran faster per decode pass while its score stayed flat. Read the decode token rate and the per-bucket decode pass time next to the score, and keep the score as the headline.
3. **KFD queue evictions on a shared node confound pairs.** Give no verdict when the two arms' eviction shares differ by more than 1 point, and count evictions over the same interval as the time they are divided by (the scored window, or the whole benchmark wall as here), never warmup evictions over the scored window. The eviction-free decode rate alone can mislead the other way, because the dropped slices need not be typical.
4. **The adopted code's own gate ran without the two GEMM-row CSV files.** Their own effect on the #79 head was never measured. The +9.18 % covers #79, aiter #28 and the rows together, against a control that carried the same rows.
5. **GEMM table merges are silent.** All CSV files of a table are concatenated in sorted path order, the first in-tree row per key wins, and a later duplicate is skipped without an error. After #79, 15 of the campaign's 21 bf16 keys were taken by the fork's own rows. Replay the merge after every rebase.
6. **Confirm the aiter overlay a run actually loaded** before comparing aiter revisions: an older copy of the campaign's runner, found before use, would have dropped it silently.
7. **Concurrency was not re-swept cleanly on the adopted stack.** A later run at c416 was eviction-confounded and gave no verdict.

## Feed back

- **Disposition: kept.** The adopted stack became the serving base. The five campaign-private switches were dropped; the campaign kernel that #79 kept, the GDN row commit of #78, stays in the tree.
- **Adoption rule this record supports** (inferred from the recorded decisions):
  - adopt a fork head after a same-GPU pair against the current best and a real-acceptance gate on the exact serving command;
  - keep a private kernel only while it wins a head-to-head on that head;
  - check that the exact PR code reproduces its gated port before relying on the PR.
- **Confidence: high for the #79 step.** Two runs per arm on one GPU, a byte-identical server command, agreeing qps, decode token rate, pass-bucket and in-process signals, and eviction shares inside the rule. The reproduction check is score-neutral by design.
- **What transfers.** The procedure: one tree swap per step on one GPU, work-rate signals next to the score, the eviction-share rule, an exact-PR-code run and a GEMM-table merge replay. The step size belongs to these commits, gfx1250, the FAST protocol and these shared nodes.
- **Next discriminators.**
  - s8n against s8ng on one GPU, to isolate the GEMM rows on the #79 head.
  - A concurrency re-sweep on the adopted stack with eviction shares inside the rule.

## Sources

Run values with their archive locations and original SHA-256 are in `items/result/summary.json`. Projections, gate outputs, readouts, the in-process A/B and the code reads are listed in the [source manifest](../SOURCE.json). Source paths are relative to the private campaign archive (Knowledge PR #24).
