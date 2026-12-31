# Environment (GPU validation 2026-11-25; packed 2026-12-14)

Captured from the kit's own records (`kit/VALIDATION.md`, `kit/vllm_inproc/tool3_spec_step/PARITY_tool3_vllm.md`,
`kit/vllm_inproc/tool2_perop/PARITY_tool2_vllm.md`, the shipped `result_maintainer.json` / `engine_resolved_maintainer.json`
files) and from the sibling vLLM KF packup's environment.md; not re-probed. Gap between the runs and this write-up:
19 days; this handoff was written on a workstation without GPUs.

## Hardware
- Node A (one cluster node, 8x AMD Instinct MI355X, gfx950), 2026-11-25.
- tool3: bench container on GPUs 0,1 (DP2 TP1); server reference container on GPUs 2,3.
- tool2: GPUs 4-7 (points used DP2 TP1 on two of them).
- GAP: host amdgpu driver, GPU firmware, CPU / RAM were not captured.

## Software
| item | value | source |
|---|---|---|
| image tag | `infera-vllm-dsv41:0007cd8087f1-nightly-9c1d45c2` | `result_maintainer.json` `pinned_image` |
| image id asserted by the kit | `sha256:51ceb17daa7d00c40a9978fd7c98337ffc3cb538719422fcdd9c085c1329db37` | `tool3_spec_step/scripts/create_container.sh` `PINNED_DIGEST`; VALIDATION.md |
| image build | local build derived from Infera commit `0007cd8087f1fefd447a3ade75994f6c7d172fe8` (rebuilt by the [shared DSv4.1 vLLM image recipe](../../../../../../../handoffs/deepseek-v4-1-flash/dsv41-original-pd-queue-sweep/content/items/code/README.md)), base `vllm/vllm-openai-rocm:nightly-9c1d45c21836370104d4eb51d3b46eda20719c47@sha256:694108707f333787b1041caa0e948dd18b86f2450365a94e38819f026275ee32`; no registry digest. The 2026-11-26 build of the same tag has image id (config digest) `sha256:57ab3dc0e10f873d117f6c7d581737d3f80c5b6062d25ef38c167163f79d9326`, manifest digest `sha256:d84e65c8173d3f9264796eeb1834f6fc748df8e4fe14f795eb965a33ced0b5c1` (a containerd-store node reports the manifest digest as `.Id`; from the uncommitted 11-27 `scripts/cluster-a/cluster-a.env`, not shipped) | vLLM KF packup environment.md (infera `maintainer/dsv41_kf_20261120/dsv41_kf_20261120.packup_20261201/environment.md`) |
| vLLM | `0.34.0rc1.dev897+g9c1d45c21` | `result_maintainer.json` `pinned_vllm` |
| torch / ROCm | 2.13.0+rocm10.0.0 / 10.0.0 | vLLM KF packup environment.md (same image lineage) |
| triton / flydsl | 3.8 / 0.4.2 | same, second-hand |
| model | DeepSeek-V4.1-Flash (475 GB checkpoint), local copy on node A, mounted read-only at `/models/DeepSeek-V4.1-Flash` | VALIDATION.md |
| kit | infera commit `02a3ff5f880bb4be0e228e682e2f9b6a4557637a` (2026-12-01), path `maintainer/inproc_bench_20261125/` (133 shipped files, each equal to the commit's blob; 9 uncommitted working-tree files left out); GPU validation ran the tree of commit `fd11618b9` (2026-11-25) | `git log` 2026-12-14 |

## Engine configuration (resolved, `engine_resolved_maintainer.json` of `v3_A_u173k_c448`)
- DP2 TP1, no expert parallel (MoE experts sharded over DP x TP), aiter MoE, fp8_e4m3 KV, mxfp4 indexer with sparse
  logits, block size 128, FULL_DECODE_ONLY graphs up to 1728, max-model-len 1048576, gpu-memory-utilization 0.95,
  Engram CPU offload, prefix caching off.
- DSpark K=5, probabilistic drafts, synthetic rejection sampling, synthetic acceptance length 3.51 -> rates
  [1, 1, 0.51, 0, 0], adaptive verification off.
- KV: 450,560 blocks per rank with graphs (486,276 eager), 6 KV cache groups (4 SWA window 128 with 32-token blocks,
  1 compressed MLA + indexer with 128-token blocks, 1 compressor-state ring) (PARITY_tool3_vllm.md).
- Env: `kit/vllm_inproc/tool3_spec_step/presets/dsv41_decode.env` (the decode leg's env minus PD / Mooncake / serving /
  GEM-allocator knobs).
