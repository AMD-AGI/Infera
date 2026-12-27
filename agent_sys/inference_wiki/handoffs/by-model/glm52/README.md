# GLM-5.2 evidence

**Tags** `kind:index` `model:glm-5-2` `attention:dsa` `attention:mla` `moe:routed`

- [All GLM-5.2 Handoffs](../../INDEX.md#glm-5-2)
- [Queue and stage diagnosis](../../glm-5-2/bottleneck-localization/README.md)
- [Qualified sparse MLA operator improvement](../../glm-5-2/kf-campaign-sparse-mla/README.md)
- [P8D8 GEM KV registration](../../glm-5-2/glm52-p8d8-gem-kv/README.md)
- [Decode operator workset](../../glm-5-2/workset-glm52-decode/README.md)
- [Actual native serving-record example from the C104 writeback quota study](../../glm-5-2/hicache-backup-quota-c104/README.md)
- [Repeated vLLM P4D4 C152 deployment](../../glm-5-2/vllm-p4d4-c152-reproduction/README.md)
- [Public SGLang deployment recipe](../../../../../examples/sglang_1p1d_glm5.2/README.md)

```sh
python3 agent_sys/inference_wiki/utils/route.py diagnostics --tag model:glm-5-2
python3 agent_sys/inference_wiki/utils/route.py candidates --tag model:glm-5-2
```
