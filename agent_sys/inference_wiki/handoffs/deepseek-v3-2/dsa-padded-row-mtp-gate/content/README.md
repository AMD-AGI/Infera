# DSA padded-row correction under DP MTP

Recorded historical evidence; no additional experiments were run during publication.

## Result

Unpatched base reaches padded decode row mismatch and fails. Patched head reaches padded DECODE and DRAFT_EXTEND_V2, completes native GSM8K 0.951 (threshold 0.935), AL 3.07. Independent CPU contract tests 12 pass versus baseline 10 expected failures, 2 unpadded controls pass.

[Structured result](items/result/summary.json)

## Environment

DeepSeek-V3.2 on 8×MI355X, SGLang PR 33059 head ab4407a57c against main base 23c6442cde, ROCm image rocm/sgl-dev:v0.5.23-rocm10-mi35x-20261101, DP/MTP EAGLE 3/1/4, max-running 512, graph-max-bs 16.

## Reproduce

Use original SGLang #33059 diff and registered CPU regression on the tested production indexer method. Reproduce actual padded DP rank DECODE and DRAFT_EXTEND at the recorded MTP configuration, check true valid-row count and reference native gate on the target model.

## Limitations

Functional DSA support/correctness proof for aggregated DP/MTP. No DI serving speedup or untested model claim.

## Evidence

- [gpu-validation.txt](items/result/source/gpu-validation.txt)
- [PR33059-validation.md](items/result/source/PR33059-validation.md)
- [test_dsv32_dp_mtp_maintainer.py.txt](items/code/test_dsv32_dp_mtp_maintainer.py.txt)

[Source manifest](../SOURCE.json)
