# Qwen3.8-Flash-Next KernelForge decode kernels on the SGLang fork head (one MI455X, AgentX FAST)

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:d` `bottleneck:kernel` `method:kernel-forge` `quality:operator-validated` `main-kernel:gated-deltanet` `main-kernel:qsa-sparse-attention` `main-kernel:hyper-connection`

**Primary evidence** [Native evidence record](content/README.md)

**Producing task** [AgentX experiment review](../../../tasks/agentx_experiment_review/README.md).

## Purpose

Measure three KernelForge decode kernels for Qwen3.8-Flash-Next MXFP4, switched on together over the SGLang fork commit that carried xiaobochen-amd/sglang#67, #69 and #70: the Gated DeltaNet (GDN) ReplaySSM row commit, the Qwen Sparse Attention (QSA) sparse decode for token rows of 256 and more, and the hyper-connection (HC) decode mix for rows 640 to 768. The operator-level and in-process measurements of each kernel are kept as context.

## Run and environment

SGLang fork `mi455_qwen38` at 0c57aa3e62 with the host-only Mamba checkpoint and FP8 QSA indexer patches and the aiter fork overlay 52d40d10; one aggregated TP1 instance on one MI455X (gfx1250), GPU 1 of node-c for all four runs. InferenceX AgentX FAST at client concurrency 288, `--max-running-requests 192`, `--prefill-decode-interval 8`, HiCache 450 GB, MTP acceptance simulated at 2.32 for timing. Details are in the [recorded environment](content/items/env/environment.md).

## Results

- **Throughput.** Control: the fork head without the three kernels (s6) 671,267.06 and its PR-tree form (s6pr) 678,361.74, mean 674,814.40 AgentX total tok/s/GPU. Candidate: the same head with the three kernels gated on (s6k) 693,094.82 and its exact replicate 704,831.34, mean 698,963.08. Delta +3.58 %, two runs per arm on the same GPU and server command. The class is directional: the control pair mixes the tree and its PR-tree form, and the three kernels switched together.
- **Second signal.** A step-cost fit of the server logs (r19 against r18) gives a decode cost per request-step of x0.921 [0.904, 0.940] at batch 128, with the EXTEND cost per new token unchanged (10.85 against 10.94 us).
- **Correctness.** Real-acceptance gate on the candidate's exact configuration (InferenceX lm-eval GSM8K chat, 5-shot, c192): strict 0.9765, flexible 0.9765; multi-needle 40/40 at 16k-160k tokens. The control s6 configuration passed 0.9795 / 0.9788 and 40/40. The exact PR code of two of the kernels (fork PRs #77 and #78) passed 0.9750 / 0.9742 and 40/40 on a later fork head.
- **Protocol boundary.** FAST 1,200 s window with one warmup per lane and simulated acceptance 2.32 for timing; not comparable with official 3,600 s results.
- **Context.** The GDN row commit is 4.20x faster than the stock commit and 2.28-2.34x faster than #70's tiled commit at batch 96-192; the QSA decode needs 0.562-0.574x of the head default's time per call; the HC decode mix needs 0.915-0.977 of #70's per-site time. Per-kernel tables are in the [native evidence record](content/README.md).

## Reproduction

`sh content/items/command` validates the recorded evidence on CPU: schema, source references and the comparison arithmetic. A live reproduction needs the pinned image, the fork commits and the aiter overlay in the environment record, the candidate's server command and environment in `content/items/result/raw/server-1.txt`, InferenceX AgentX FAST at c288 on one GPU with two runs per arm, and a real-acceptance GSM8K plus multi-needle gate on the exact command. The GDN commit and the QSA decode are public as fork PRs #78 and #77; the HC decode mix was never proposed as a PR.

## Limitations

- The three kernels switched together, so no per-kernel end-to-end attribution is published. Earlier one-variable ladder steps ran on trees with operator-level correctness only and are withheld.
- One node and one GPU with two runs per arm; the control pair mixes two forms of the same tree, and the PR-tree form has no gate of its own.
- KFD queue-eviction shares were not recorded for these runs; the second signal (the step-cost fit) is the guard against an eviction artifact.
- The result belongs to this fork head. From fork PR #79 on, a block-gather kernel takes the QSA sparse decode's calls from 24 rows up, and the HC decode mix lost to the fused HC site of fork PR #76; only the GDN row commit is still served.
- The prefill-kernel round, two later decode-side kernels and the kernel bundles on other fork heads are withheld: they were neutral, negative, cross-GPU, bundled without a covering gate or below the FAST noise band.

## Evidence

- [Native evidence record](content/README.md)
- [Structured result](content/items/result/summary.json)
- [Recorded environment](content/items/env/environment.md)
- [Original source and publication inventory](SOURCE.json)
