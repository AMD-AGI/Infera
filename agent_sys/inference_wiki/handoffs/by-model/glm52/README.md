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

## Expert experiment examples

- [GLM-5.2 vLLM per-role queue and residence closure with Little's law](../../glm-5-2/glm-vllm-rank-queue-little-law/README.md)
- [GLM-5.2 SGLang PD stage residence closure at C80 and C112](../../glm-5-2/glm52-pd-residence-c80-c112-closure/README.md)
- [GLM-5.2 SGLang-main GPU active spans and exclusive communication from traces](../../glm-5-2/glm-sglmain-actual-gpu-span-analysis/README.md)
- [GLM-5.2 SGLang HCA rail conservation root-cause analysis of KV transfer loss and destination-pinned HCA fan-in matrices](../../glm-5-2/glm52-hca-rail-conservation-rca/README.md)
