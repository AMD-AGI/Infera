# FP8 QSA indexer cache on MI455X adds 3.0 % device KV

Recorded historical evidence; no additional experiments were run during publication.

## Result

**Change.** `--qsa-indexer-dtype fp8_e4m3` stores and scores the compressed Qwen Sparse Attention (QSA) index keys of the 12 target layers and the one MTP draft layer, and the index query, in e4m3 with no scale instead of BF16. Attention K/V stay FP8. The per-token device cell shrinks from 14,144 to 13,728 bytes (target K+V 12,288, target indexer 768, draft K+V 1,024 and draft indexer 64 bytes before the change), so the token gain is a fixed ratio of about 3.03 % of whatever pool the other settings leave (derived; [KV sizing notes](items/artifacts/017-kv-sizing-notes.txt)). It is a precision change of the indexer only.

**Capacity.** Two real-acceptance gate servers on one tree and knob set (fork head 318e07c8 with the HC threshold patch and the FP8 indexer patch, device Mamba pool 768, HiCache 40, four kernel switches), differing only in the flag and its HIP opt-in variable:

| Boot readout | Flag off | Flag on |
|---|---:|---:|
| Device KV tokens | 19,882,368 | 20,485,888 (+603,520, +3.035 %) |
| Indexer cache dtype, target and draft pools | torch.bfloat16 | torch.float8_e4m3fn |

The sizing formula had predicted 20,485,696 tokens ([boot without the flag](items/artifacts/001-boot-bf16-indexer.txt), [boot with the flag](items/artifacts/002-boot-fp8-indexer.txt), knob lines [off](items/artifacts/003-boot-bf16-indexer-knobs.txt) and [on](items/artifacts/004-boot-fp8-indexer-knobs.txt)). The full candidate stack booted with 21,720,640 device KV tokens and FP8 dtype lines on both pools ([boot](items/artifacts/010-candidate-stack-boot.txt)).

**ROCm enablement.** On the pinned tree the flag failed loudly: a CUDA-only guard refused HIP, and past the guard the JIT tensor check rejected fp8 ("Dtype value [float8_e4m3fn] not in the allowed options: [uint8]") because `fp8_e4m3_t` is a plain byte on ROCm; the generic store would have been an integer conversion. The patch lets the guard accept HIP, hands fp8 tensors to the fused indexer-prep JIT kernels as uint8 views, and encodes OCP e4m3 with `v_cvt_pk_fp8_f32` (round to nearest even, clamped to +-448, NaN kept). The merged form, fork PR `xiaobochen-amd/sglang#75`, replaces the opt-in variable with a gfx1250 platform check. The source README reports CPU guard tests 10/10 on the patched tree (the unpatched tree fails exactly the 3 opt-in tests) and 0 mismatches in 669,824 elements between the fused fp8 store and torch's e4m3 cast ([enablement and gate notes](items/artifacts/016-enablement-and-gate-notes.txt)).

**Real-acceptance gates.** All passed:

| Gate | Stack | GSM8K chat 5-shot, concurrency 192 | Multi-needle |
|---|---|---|---|
| Flag off | Boot-pair tree and knobs | 0.9803 +- 0.0038 | 40/40, 16k-160k |
| Flag on | Same tree and knobs | 0.9788 +- 0.0040 | 40/40, 16k-160k |
| Full candidate stack | Host-only Mamba checkpoints, KernelForge ports and the FP8 indexer, HiCache 200 | 0.9765 +- 0.0042 | 40/40, 16k-160k |
| Later deployable config | Candidate stack at HiCache 450, prefill-decode interval 10 | 0.9780 strict, 0.9773 flexible | 50/50, 16k-200k |

GSM8K values are strict match (strict equals flexible except where both are given). Evidence: [GSM8K off](items/artifacts/005-gsm8k-bf16-indexer.txt), [GSM8K on](items/artifacts/006-gsm8k-fp8-indexer.txt), [needle off](items/artifacts/007-needle-bf16-indexer.txt), [needle on](items/artifacts/008-needle-fp8-indexer.txt), candidate stack [knobs](items/artifacts/009-candidate-stack-knobs.txt), [GSM8K](items/artifacts/011-candidate-stack-gsm8k.txt) and [needle](items/artifacts/012-candidate-stack-needle.txt), later config [GSM8K](items/artifacts/013-later-stack-gsm8k.txt), [needle](items/artifacts/014-later-stack-needle.txt) and [knobs](items/artifacts/015-later-stack-knobs.txt).

**Protocol boundary.** Capacity comes from boot logs. Serving runs of this stack used InferenceX AgentX FAST (1,200 s window, one warmup per lane) with simulated MTP acceptance 2.32 for timing, not comparable with official 3,600 s results; correctness rests on the real-acceptance gates above, which cover the full candidate stack. No throughput delta is part of this record.

[Structured observations](items/result/observations.json)

## Environment

SGLang team fork `xiaobochen-amd/sglang` (branch `mi455_qwen38`), image `rocm/sgl-dev:v1.0.1-rocm101-mi45x-20261220`, model `amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8`, one aggregated TP1 instance per MI455X GPU (gfx1250), admission 192. Trees, knobs, gates and node aliases: [recorded environment](items/env/environment.md).

## Reproduce

1. Use a tree that contains fork PR `xiaobochen-amd/sglang#75` (on gfx1250 no opt-in variable is needed), or apply the same three changes: guard, uint8 views, OCP e4m3 store.
2. Add `--qsa-indexer-dtype fp8_e4m3` to the server command.
3. At boot, check one "QSA compressed indexer cache dtype: torch.float8_e4m3fn" line per pool (target and draft) and device KV tokens about 3.03 % above a BF16 boot with the same settings.
4. Gate with real acceptance: InferenceX lm-eval GSM8K chat and a long-context multi-needle test, flag off against flag on, then on the full serving stack.

## Limitations

- Throughput deltas are withheld: the two recorded AgentX score comparisons used one run per arm and sat inside the campaign's same-config FAST spread.
- The gates cannot see indexer precision well: GSM8K prompts (about 1k tokens) sit below the indexer's 2,048-token selection budget, so every block is selected, and the needle tests passed at their ceiling in both arms. The offline FP8-versus-BF16 top-512 agreement at 100k context was never measured; a long-context regression below the needle test's resolution would go unnoticed.
- The flag also stores the MTP draft layer's index cache in FP8 (one dtype line per pool); state this draft-layer precision change wherever the configuration is reported.
- Two FP8 writers follow different overflow rules: the indexer store saturates at +-448, while the FP8 KV store writes NaN above 464 ([precision notes](items/artifacts/018-precision-notes.txt)).
- Capacity was measured on one tree and knob set. The operator-level test results are reported in the source README without archived raw logs.

## Evidence

- [Boot without the flag](items/artifacts/001-boot-bf16-indexer.txt) and [with the flag](items/artifacts/002-boot-fp8-indexer.txt)
- Boot knob lines [off](items/artifacts/003-boot-bf16-indexer-knobs.txt) and [on](items/artifacts/004-boot-fp8-indexer-knobs.txt)
- GSM8K [off](items/artifacts/005-gsm8k-bf16-indexer.txt) and [on](items/artifacts/006-gsm8k-fp8-indexer.txt); needle [off](items/artifacts/007-needle-bf16-indexer.txt) and [on](items/artifacts/008-needle-fp8-indexer.txt)
- Candidate stack [knobs](items/artifacts/009-candidate-stack-knobs.txt), [boot](items/artifacts/010-candidate-stack-boot.txt), [GSM8K](items/artifacts/011-candidate-stack-gsm8k.txt) and [needle](items/artifacts/012-candidate-stack-needle.txt)
- Later config [GSM8K](items/artifacts/013-later-stack-gsm8k.txt), [needle](items/artifacts/014-later-stack-needle.txt) and [knobs](items/artifacts/015-later-stack-knobs.txt)
- [Enablement and gate notes](items/artifacts/016-enablement-and-gate-notes.txt)
- [KV sizing notes](items/artifacts/017-kv-sizing-notes.txt)
- [Precision notes](items/artifacts/018-precision-notes.txt)
- [Structured observations](items/result/observations.json)
- [Recorded environment](items/env/environment.md)

[Source manifest](../SOURCE.json)
