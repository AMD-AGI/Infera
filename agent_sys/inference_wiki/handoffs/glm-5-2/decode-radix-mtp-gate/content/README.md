# Decode radix reuse with EAGLE and native accuracy checks

Recorded historical evidence; no additional experiments were run during publication.

## Result

Stock decode radix+MTP rejected; patched startup enabled radix and KV events. Two real-output GSM8K (1319 prompts, concurrency64) strict 0.9682 random few-shot and 0.9757 fixed few-shot. Router cache probe hit 169/170 blocks on second request and zero after decode-only flush; all semantic probe answers correct. Same-image C40 reference 20,779→21,410 total tok/s/GPU (+3.0%), one run each, no scored errors. Decode cache-hit requests 0→89%, transfer wait 11,181→10,045 ms.

[Structured result](items/result/summary.json)

## Environment

GLM-5.2, two MI355X nodes with TP4/DP4 DPA on each leg, EAGLE 5/1/6, CAR disabled, prefill HiCache, chunk 8192/rank, fp8 KV page64, SGLang v0.5.19-derived image nextnfix-hicache-decrad. Actual output gates use native acceptance. C40 score uses synthetic AL3.61, 3600s, same image and allocated pair.

## Reproduce

Apply the original SGLang EAGLE topk=1 decode-radix permission and Infera wrapper/harness flags. Set SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1 on decode and enable KV events; verify actual engine dispatch and router subscriptions. Run original gate_probe and InferenceX full native GSM8K both random/fixed few-shot. For C40 compare same-image A (ChunkCache) and B (radix), retaining source 3600s AL3.61.

## Limitations

Raw initial probe pass=false on token-exact prefix equality only; even two no-reuse controls differed across DP ranks, semantic answers were correct, and full GSM8K passed threshold. No bitwise identity claim. +3% single C40 pair should be repeated to size throughput; earlier +8.1% versus a different image is confounded.

## Evidence

- [native-gates.txt](items/result/source/native-gates.txt)
- [same-image-comparison.txt](items/result/source/same-image-comparison.txt)
- [b-gate.json](items/result/source/b-gate.json)
- [gsm8k-random.json](items/result/source/gsm8k-random.json)
- [gsm8k-fixed.json](items/result/source/gsm8k-fixed.json)
- [a-chunkcache-score.json](items/result/source/a-chunkcache-score.json)
- [b-radix-score.json](items/result/source/b-radix-score.json)
- [01-sglang-decode-radix-allow-eagle.patch](items/code/01-sglang-decode-radix-allow-eagle.patch)
- [02-infera-decode-radix-spec-opt-in.patch](items/code/02-infera-decode-radix-spec-opt-in.patch)
- [gate_probe.py.txt](items/code/gate_probe.py.txt)

[Source manifest](../SOURCE.json)
