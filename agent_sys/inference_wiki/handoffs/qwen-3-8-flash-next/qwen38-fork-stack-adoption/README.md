# Qwen3.8-Flash-Next SGLang and aiter fork round-3 kernels adopted on one MI455X (AgentX FAST)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:d` `stage:p` `bottleneck:kernel` `method:ab` `method:reproduction`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Measure the adoption of the fork owner's round-3 kernel work, xiaobochen-amd/sglang#79 together with xiaobochen-amd/aiter#28, into the max-throughput Qwen3.8-Flash-Next MXFP4 configuration on one MI455X, and check that the exact PR code of two campaign kernels (fork PRs #77 and #78) serves as their gated ports did.

## Run and environment

One aggregated SGLang TP1 instance per MI455X (gfx1250). Adoption pair: GPU 3 of node-b, client concurrency 384, `--prefill-decode-interval 10`; control = fork commit 7a7f5ca1cd with 48 GEMM table rows, five campaign-private kernel switches and the aiter fork overlay f0324c5c; candidate = fork commit 8f7332a62f (#79) with the same GEMM-row files and the aiter fork overlay 7c7a32bb (aiter #28), no private switch, byte-identical server command. Reproduction check: GPU 1 of node-c, c288, `--prefill-decode-interval 8`. All runs: InferenceX AgentX FAST, `--max-running-requests 192`, HiCache 450 GB, MTP acceptance simulated at 2.32 for timing. Details are in the [recorded environment](content/items/env/environment.md).

## Results

- **Adoption of fork round 3.** Control 839,650.72 and 839,793.76, mean 839,722.24 AgentX total tok/s/GPU; candidate 916,075.85 and 917,617.23, mean 916,846.54. Delta +9.18 %, two runs per arm on the same GPU with a byte-identical server command. The class is directional because the sglang tree and the aiter overlay swapped together and the private switches were dropped; the gain is credited to xiaobochen-amd/sglang#79 and xiaobochen-amd/aiter#28.
- **Second signals.** qps 10.663 against 9.765 at equal mean input length (85,644 against 85,487 tokens); decode token rate +9.09 % plain and +9.12 % eviction-free; KFD eviction shares of benchmark wall time (AgentX start to end, warmup included in both terms) 0.465 % / 0.002 % (control) and 0.650 % / 0.006 % (candidate), inside the 1-point rule. In a fixed-batch in-process A/B the decode iteration fell 11.1 % at batch 136 and 12.3 % at batch 160, and a 16k EXTEND chunk 4.65 % and 4.5 %.
- **Reproduction check.** Gated ports of the GDN row commit and the QSA sparse decode 758,654.89; exact PR heads of #77 and #78 757,332.49 and 756,804.68, mean 757,068.59; -0.21 %, matched and score-neutral by design.
- **Correctness.** Real-acceptance gate (InferenceX lm-eval GSM8K chat, 5-shot, c192) on the adopted fork code without the two GEMM-row files, same server command and aiter overlay: 0.9803 / 0.9803, multi-needle 50/50 at 16k-200k tokens. A later gate on a superset tree with the rows in-tree (fork head fd490bb5, fork PR #80, plus a scheduler change later proposed as fork PR #83) passed 0.9788 / 0.9788 and 50/50. The exact PR code of #77 and #78 passed 0.9750 / 0.9742 and 40/40.
- **Protocol boundary.** FAST 1,200 s window with one warmup per lane and simulated acceptance 2.32 for timing; not comparable with official 3,600 s results.

## Reproduction

`sh content/items/command` validates the recorded evidence on CPU: schema, source references and the comparison arithmetic. A live reproduction uses SGLang fork `mi455_qwen38` at fd490bb5, whose merged GEMM tables equal those of the measured tree by a CPU replay of the merge (the measured tree was 8f7332a62f plus two GEMM-row files that are not published here), the aiter fork at 7c7a32bb as an overlay, the server command, environment and client command in `content/items/result/raw/server-1.txt`, InferenceX AgentX FAST at c384 on one GPU with two runs per arm, and a real-acceptance GSM8K plus multi-needle gate on the exact command.

## Limitations

- The +9.18 % covers #79, aiter #28 and the campaign's GEMM rows together, against a control that carried the same rows and five private switches; the parts are not attributed, and the rows' own effect on the #79 head was never measured.
- The adopted code's own gate ran without the two GEMM-row files; the rows are covered only by the later superset gate.
- One GPU of a shared node; KFD queue evictions vary between runs, and concurrency was not re-swept cleanly on the adopted stack.
- The pair used HiCache 450 GB, about 1.7 times a per-GPU host-memory budget of 264.98 GB on the measured four-GPU node ([per-GPU host-memory budget](../qwen38-host-pool-memory-budget/README.md)).
- The other steps from the campaign's private tree to this pair (earlier fork heads, campaign kernels and switches, GEMM-row pairs, a node move) are withheld: cross-GPU or cross-node, eviction-confounded, bundled without a covering gate, score-neutral or below 1 %.

## Evidence

- [Native evidence record](content/README.md)
- [Structured result](content/items/result/summary.json)
- [Recorded environment](content/items/env/environment.md)
- [Original source and publication inventory](SOURCE.json)
