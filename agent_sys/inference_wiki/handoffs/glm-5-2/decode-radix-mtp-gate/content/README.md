# Decode radix reuse with EAGLE and native accuracy checks

Recorded historical evidence; no additional experiments were run during publication.

## Result

Stock decode radix+MTP rejected; patched startup enabled radix and KV events, and the router subscribed to all four decode DP ranks. Two real-output GSM8K (1319 prompts, concurrency 64) strict 0.9682 random few-shot and 0.9757 fixed few-shot; 95.1% of fixed few-shot requests reused a decode prefix. Router cache probe hit 169/170 blocks on second request and zero after decode-only flush; all semantic probe answers correct.

[Structured result](items/result/summary.json)

## Environment

GLM-5.2, two MI355X nodes with TP4/DP4 DPA on each leg, EAGLE 5/1/6, CAR disabled, prefill HiCache, chunk 8192/rank, fp8 KV page 64, SGLang v0.5.19-derived image nextnfix-hicache-decrad. Actual output gates use native acceptance.

## Reproduce

Apply the original SGLang EAGLE topk=1 decode-radix permission and Infera wrapper/harness flags. Set SGLANG_EXPERIMENTAL_DECODE_RADIX_SPEC=1 on decode and enable KV events; verify actual engine dispatch and router subscriptions. Run original gate_probe and InferenceX full native GSM8K both random/fixed few-shot.

## Limitations

Raw initial probe pass=false on token-exact prefix equality only; even two no-reuse controls differed across DP ranks, semantic answers were correct, and full GSM8K passed threshold. No bitwise identity claim. Compatibility and accuracy gates only; single-run serving comparisons established no throughput gain and are not retained.

## Evidence

- [native-gates.txt](items/result/source/native-gates.txt)
- [b-gate.json](items/result/source/b-gate.json)
- [gsm8k-random.json](items/result/source/gsm8k-random.json)
- [gsm8k-fixed.json](items/result/source/gsm8k-fixed.json)
- [01-sglang-decode-radix-allow-eagle.patch](items/code/01-sglang-decode-radix-allow-eagle.patch)
- [02-infera-decode-radix-spec-opt-in.patch](items/code/02-infera-decode-radix-spec-opt-in.patch)
- [gate_probe.py.txt](items/code/gate_probe.py.txt)

[Source manifest](../SOURCE.json)
