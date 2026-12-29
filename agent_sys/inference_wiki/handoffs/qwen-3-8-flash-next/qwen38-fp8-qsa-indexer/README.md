# Qwen3.8-Flash-Next SGLang FP8 QSA indexer cache on MI455X adds 3.0 % device KV

**Tags** `agent_sys_type:handoff` `kind:handoff` `main_propose:e2e` `evidence:historical` `scope:aggregated` `layout:aggregated` `goal:max-tput` `workload:agentic` `engine:sglang` `model:qwen-3-8-flash-next` `hardware:mi455x` `moe:routed` `attention:gated-deltanet` `attention:qsa` `parallel:tp1` `deployment:single-node` `stage:d` `bottleneck:capacity` `main-kernel:indexer` `method:precision` `method:fp8` `method:rocm`

**Primary evidence** [Historical evidence projection](content/README.md)

**Producing task** Historical informal execution; reusable [Task](../../../tasks/serving-experiment/README.md).

## Purpose

Free device KV on Qwen3.8-Flash-Next by storing the Qwen Sparse Attention (QSA) compressed indexer cache in FP8 e4m3 instead of BF16, enable that path on ROCm gfx1250, and record how far the real-acceptance gates cover this precision change.

## Run and environment

SGLang team fork `xiaobochen-amd/sglang` (branch `mi455_qwen38`), one aggregated TP1 instance per MI455X GPU (gfx1250), image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, admission 192. Capacity pair: fork head 318e07c8 with the HC threshold patch and the FP8 indexer patch (merged later as fork PR #75), device Mamba pool 768, HiCache 40, flag off and on. Candidate stack for the gates: the same head with host-only Mamba checkpoints (pre-merge form of fork PR #74), KernelForge decode-kernel ports and the FP8 indexer. See the [recorded environment](content/items/env/environment.md).

## Results

- Device KV tokens at boot: 19,882,368 with the BF16 indexer cache and 20,485,888 with `--qsa-indexer-dtype fp8_e4m3` (+603,520, +3.035 %) on one tree and knob set; the sizing formula predicted 20,485,696. Both the target and the MTP draft pools log the float8_e4m3fn indexer dtype. The per-token cell shrinks from 14,144 to 13,728 bytes, so the gain is about 3.03 % of any pool size (derived).
- ROCm enablement: guard accepts HIP, fp8 tensors reach the fused JIT kernels as uint8 views, and the store encodes OCP e4m3 with `v_cvt_pk_fp8_f32` clamped to +-448; merged as fork PR `xiaobochen-amd/sglang#75` with a gfx1250 platform check.
- Real-acceptance gates: InferenceX lm-eval GSM8K chat (concurrency 192) 0.9803 without and 0.9788 with the flag, multi-needle 40/40 in both arms; on the full candidate stack GSM8K 0.9765 and needle 40/40; on a later deployable config GSM8K 0.9780 strict / 0.9773 flexible and needle 50/50 up to 200k tokens.
- Protocol boundary: capacity is a boot readout; serving runs of this stack used InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32 for timing, not comparable with official 3,600 s results; correctness comes from the real-acceptance gates, which cover the candidate stack. [Structured observations](content/items/result/observations.json).

## Reproduction

Use a tree with fork PR `xiaobochen-amd/sglang#75`, add `--qsa-indexer-dtype fp8_e4m3`, and check at boot one float8_e4m3fn indexer dtype line per pool and device KV about 3.03 % above a BF16 boot with the same settings. Gate with real acceptance (GSM8K chat and a long-context multi-needle test, flag off against on, then on the serving stack). Steps: [Reproduce](content/README.md#reproduce).

## Limitations

- Throughput deltas are withheld because the two recorded score comparisons used one run per arm and sat inside the campaign's same-config FAST spread.
- The gates sit at their ceiling for indexer precision (GSM8K selects every index block; needle 40/40 in both arms), and the offline FP8-versus-BF16 top-512 agreement at long context was never measured.
- The flag also stores the MTP draft layer's index cache in FP8 (one dtype line per pool); state this draft-layer precision change wherever the configuration is reported.
- Capacity was measured on one tree and knob set; the operator-level test results come from the source README without archived raw logs.

## Evidence

- [Historical evidence projection](content/README.md)
- [Structured observations](content/items/result/observations.json)
- [Recorded environment](content/items/env/environment.md)
- [Boot without the flag](content/items/artifacts/001-boot-bf16-indexer.txt) and [with the flag](content/items/artifacts/002-boot-fp8-indexer.txt)
- [Candidate-stack boot](content/items/artifacts/010-candidate-stack-boot.txt) and [GSM8K](content/items/artifacts/011-candidate-stack-gsm8k.txt)
- [Enablement and gate notes](content/items/artifacts/016-enablement-and-gate-notes.txt)
- [Source provenance and digests](SOURCE.json)
