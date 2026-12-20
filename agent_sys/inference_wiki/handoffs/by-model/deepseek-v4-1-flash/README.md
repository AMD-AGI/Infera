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
