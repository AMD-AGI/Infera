# DeepSeek-V4.1-Flash evidence

**Tags** `kind:index` `model:deepseek-v4-1-flash` `attention:swa` `attention:csa2` `moe:routed`

- [All DeepSeek-V4.1-Flash Handoffs](../../INDEX.md#deepseek-v4-1-flash)
- [C320 served baseline](../../deepseek-v4-1-flash/dsv41-c320-baseline/README.md)
- [Calibrated server profile](../../deepseek-v4-1-flash/dsv41-calibprof-c320-decode/README.md)
- [Operator worksets](../../deepseek-v4-1-flash/dsv41-decode-worksets-kfcap/README.md)
- [End-to-end decode kernel optimization](../../../workflows/decode-kernel-optimization/README.md)

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag model:deepseek-v4-1-flash
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:deepseek-v4-1-flash
```

## Expert experiment examples

- [DeepSeek-V4.1 Flash k39 f05 serving](../../deepseek-v4-1-flash/llying-dsv41-k39-f05-serving/README.md)
- [DeepSeek-V4.1 Flash vLLM K39 score, queue and step replay](../../deepseek-v4-1-flash/llying-dsv41-k39-trace-step-replay/README.md)
- [DeepSeek-V4.1 Flash original pd queue sweep](../../deepseek-v4-1-flash/llying-dsv41-original-pd-queue-sweep/README.md)
- [DeepSeek-V4.1 Flash warmed MoE A/B/A comparison replay](../../deepseek-v4-1-flash/llying-dsv41-moe-aba-comparison-replay/README.md)
- [DeepSeek-V4.1 Flash engram cross leg capacity](../../deepseek-v4-1-flash/llying-dsv41-engram-cross-leg-capacity/README.md)
