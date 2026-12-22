# OffloaderV2 measured prefill capacity with native output gates

Recorded historical evidence; no additional experiments were run during publication.

## Result

Prefill KV tokens/rank without offload 2,541,376, with G8K1 2,717,696 (+6.9%), G3K1 3,092,288 (+21.7%), G2K1 3,378,496 (+32.9%). Raw native correctness reports each pass 23/23 for ofs0c, ofg3c, ofg2c (smoke, sampled/greedy needles and long-prefix facts).

[Structured result](items/result/summary.json)

## Environment

GLM-5.2-MXFP4, SGLang v0.5.21 on MI355X, colocated P4D4 with TP4/DP4 DPA on each leg. Prefill mem 0.90, CPU expert groups, one expert group onload per group and prefetch step 1. Patched is_shuffled metadata preservation used in all offload arms.

## Reproduce

Use the documented OffloaderV2 CPU mode with --offload-group-size 8, 3, or 2; --offload-num-in-group 1; --offload-prefetch-step 1. Preserve the tested prefill expert-weight metadata patch. Check loaded weight size and prefill KV pool/rank, then run the original 23-case native suite against the deployed configuration. Compare the reference and chosen offload config on the same workload before claiming a serving gain.

## Limitations

Validated capacity and native output correctness only for the stated groups. G4 is not included: its later native gate (ofg4c) was 22/23 because one sampled 128k needle stopped at max_tokens, the same pattern as the no-offload reference cx90 (22/23), so no offload defect is established. G8 synthetic C48 A1/A2 effects had opposite signs; G3/G2 follow-up scores lack a matched same-node high-concurrency reference. Offload increases H2D demand and need not improve service rate; no independent max-throughput gain established.

## Evidence

- [offload-capacity-table.txt](items/result/source/offload-capacity-table.txt)
- [ofs0c-gate.json](items/result/source/ofs0c-gate.json)
- [ofg3c-gate.json](items/result/source/ofg3c-gate.json)
- [ofg2c-gate.json](items/result/source/ofg2c-gate.json)
- [ofg4c-gate.json](items/result/source/ofg4c-gate.json)
- [0001-offloader-carry-is_shuffled.diff](items/code/0001-offloader-carry-is_shuffled.diff)

[Source manifest](../SOURCE.json)
