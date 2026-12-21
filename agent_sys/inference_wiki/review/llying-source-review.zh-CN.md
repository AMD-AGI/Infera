# llying 专家知识第一轮扩充审阅

基于 #272 的既定 Wiki 协议，逐项核对作者的三个原始 Git 快照以及 Knowledge #21/#23。下表用原始记录、实战执行和 Graph 关系三种实际计数口径呈现本轮工作。

| 来源范围 | 已盘点 | 说明 |
| --- | ---: | --- |
| GLM 历史 SGLang | 11,599 个文件条目 | 与 PR23 历史来源相符，450 个历史相关 row 完成审查（含混合时期记录） |
| GLM vLLM / SGLang-main | 5,267 个文件条目 | 221 个近期或跨时期 row、117 个后续文件增量、395 个结果目录前缀、155 个去重后的数字 score 组 |
| DSv4.1 vLLM | 5,105 个文件条目 | 207 个研究 row、205 个后续文件增量、92 个原始运行目录、63 个 benchmark command 记录 |
| 合计 | 21,971 个文件条目 | 按原始 Git blob 去重为 17,630 个内容对象。PR21+23 共 861 个研究 row，17 个 GLM row 跨时期共同引用。 |

目录、命令文件、重复采样和草稿假设行均有重叠，实际独立经验以相同 run、对照和 source digest 去重。整库按照文件和草稿索引盘点，对准已收录及候选实战人工核对源数据、有效 gate、主要纠偏以及缺失项。未达到发布条件的剩余源记录保留在现有排除审阅。

## 本轮增量

| 指标 | 数量 |
| --- | ---: |
| 新增标准 Handoff | 95 |
| 新增 Graph 关系 | 52 |
| 复核的原有 llying 经验 | 67 |
| 新增来源记录 | 156 |
| 其中有效解法来源 | 129 |
| 其中诊断/辅助来源 | 27 |
| 合格实测而完整 Handoff 缺失 | 64 |

缺失清单和持续恢复机制见 [graph/missing-handoffs.json](../graph/missing-handoffs.json)。该标签适用于经过实测且有效的经验，原具体部署或完整 Handoff 尚未定位。独立未实测方向遵循既有 `unverified_by_experiment` 规则。

## 草稿来源覆盖闭合

逐个核对 861 个原研究行与公开来源账本、排除审阅表。一行可能包括多个实际运行或同时记录有效组件、诊断观测和未达到发布条件的优化主张。

| 来源 | 原研究行 | 仅关联已收录证据 | 同时关联收录证据及排除范围 | 仅排除 | 未定位处置 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Knowledge #21 | 207 | 32 | 29 | 146 | 0 |
| Knowledge #23 | 654 | 57 | 99 | 498 | 0 |
| 合计 | 861 | 89 | 128 | 644 | 0 |

第一次来源复核补齐 14 个来源记录中遗漏的 52 个引用，覆盖 46 个源行。本次专项复核进一步逐项核对两个 PR 的 91 个增益归因条目、原实验分支中的实际有效范围和可能误筛的研究行。补入正向经验、明确仍需验证的限定范围，并修正原排除理由。独立点评仍按实际 run 和实测范围去重。

[第二轮筛选复核](llying-filter-followup.zh-CN.md) 展示复核前后的来源统计、全部增益归因项的审核、重新资格化的经验以及剩余待证实范围。

下表列出同时关联已收录证据与未采纳的具体范围。G 编号对应[排除审阅表](excluded-optimizations.zh-CN.md)。

| 原研究行 | 公开保留的来源记录及类型 | 对应排除范围 |
| --- | --- | --- |
| `pr21-D1` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0850 |
| `pr21-D17` | [llying-dsv41-vllm-flydsl-sparse-mla-c33](../graph/source-coverage/llying-original.json)（解法证据）、[llying-dsv41-vllm-router-topk-c32](../graph/source-coverage/llying-original.json)（解法证据） | G0857 |
| `pr21-D27` | [llying-dsv41-mori-mxfp4-dispatch](../graph/source-coverage/llying-original.json)（解法证据） | G0868 |
| `pr21-G11` | [llying-dsv41-host-process-thp-suppression](../graph/source-coverage/llying-original.json)（解法证据） | G0167、G0876 |
| `pr21-G5` | [llying-dsv41-kfd-event-alignment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0892 |
| `pr21-G8` | [llying-dsv41-kfd-event-alignment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0894 |
| `pr21-H23` | [llying-dsv41-engram-cross-leg-capacity](../graph/source-coverage/llying-original.json)（解法证据） | G0177、G0911 |
| `pr21-M1` | [llying-dsv41-prefill-critical-path-k92](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0927 |
| `pr21-M13` | [llying-dsv41-prefill-critical-path-k92](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0184、G0930 |
| `pr21-M15` | [llying-dsv41-prefill-fp4-dispatch-aba72388](../graph/source-coverage/llying-original.json)（解法证据） | G0185、G0931 |
| `pr21-M16` | [llying-dsv41-prefill-fp8-combine-aba72385](../graph/source-coverage/llying-original.json)（解法证据） | G0186、G0932 |
| `pr21-M17` | [llying-dsv41-prefill-fp8-combine-aba72385](../graph/source-coverage/llying-original.json)（解法证据） | G0187、G0933 |
| `pr21-M18` | [llying-dsv41-decode-shared-expert-aux](../graph/source-coverage/llying-original.json)（解法证据） | G0188、G0934 |
| `pr21-M24` | [llying-dsv41-large-batch-column-overlap-74895](../graph/source-coverage/llying-original.json)（解法证据） | G0195、G0941 |
| `pr21-M3` | [llying-dsv41-rccl-message-shape-microbench](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0197、G0945 |
| `pr21-M5` | [llying-dsv41-prefill-split-ag-rs-e20](../graph/source-coverage/llying-original.json)（解法证据） | G0198、G0951 |
| `pr21-M7` | [llying-dsv41-prefill-shared-expert-aux](../graph/source-coverage/llying-original.json)（解法证据） | G0200、G0953 |
| `pr21-M9` | [llying-dsv41-prefill-critical-path-k92](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0955 |
| `pr21-O16` | [llying-dsv41-mori-p2p-bounded-combine](../graph/source-coverage/llying-original.json)（解法证据） | G0203、G0963 |
| `pr21-O2` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0966 |
| `pr21-O5` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0973 |
| `pr21-O8` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0976 |
| `pr21-P1` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0977 |
| `pr21-P18` | [llying-dsv41-prefill-critical-path-k92](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0984 |
| `pr21-P2` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0986 |
| `pr21-P40` | [llying-dsv41-prefill-critical-path-k92](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1005 |
| `pr21-P7` | [llying-dsv41-original-pd-queue-sweep](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1008 |
| `pr21-P8` | [llying-dsv41-prefill-graph-kv-headroom](../graph/source-coverage/llying-original.json)（解法证据） | G0214、G1009 |
| `pr21-U15` | [llying-dsv41-large-batch-column-overlap-74895](../graph/source-coverage/llying-original.json)（解法证据） | G0219、G1021 |
| `pr23-CA27` | [llying-glm52-hicache-writeback-effective-capacity](../graph/source-coverage/llying-original.json)（解法证据） | G1050 |
| `pr23-CA32` | [llying-glm52-pd-residence-c80-c112-closure](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1056 |
| `pr23-CA36` | [llying-glm52-prefill-writeback-fence-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1060 |
| `pr23-CA48` | [llying-glm-sglmain-target-dense-online-fp8](../graph/source-coverage/llying-original.json)（解法证据）、[llying-glm52-historical-dense-fp8-capacity](../graph/source-coverage/llying-original.json)（解法证据） | G0227、G1072 |
| `pr23-CA55` | [llying-glm-vllm-prefill-host-tier-capacity](../graph/source-coverage/llying-original.json)（解法证据） | G0233、G1080 |
| `pr23-CA64` | [llying-glm-vllm-gem-vmm-device-copy](../graph/source-coverage/llying-original.json)（解法证据） | G0235、G1087 |
| `pr23-CA68` | [llying-glm-vllm-activation-cap-2048](../graph/source-coverage/llying-original.json)（解法证据） | G0237、G1091 |
| `pr23-CA69` | [llying-glm-vllm-decode-kv-budget-097](../graph/source-coverage/llying-original.json)（解法证据） | G0238、G1092 |
| `pr23-CA71` | [llying-glm-vllm-target-indexer-mxfp4](../graph/source-coverage/llying-original.json)（解法证据） | G0239、G1094 |
| `pr23-DC11` | [llying-glm52-tokenizer-process-saturation-diagnosis](../graph/source-coverage/llying-original.json)（解法证据） | G1106 |
| `pr23-DC25` | [llying-glm52-decode-rank-step-fit](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1121 |
| `pr23-DC27` | [llying-glm52-kernel-cost-roofline-review](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1123 |
| `pr23-DC29` | [llying-glm52-e10-capacity-pressure-observation](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1124 |
| `pr23-DC31` | [llying-glm52-kernel-cost-roofline-review](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1127 |
| `pr23-DC4` | [llying-glm52-decode-rank-step-fit](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1134 |
| `pr23-DC46` | [llying-glm52-sparse-mla-split-pool-decode](../graph/source-coverage/llying-original.json)（解法证据） | G0246 |
| `pr23-DC5` | [llying-glm52-dsa-backend-triton-pd](../graph/source-coverage/llying-original.json)（解法证据） | G0248 |
| `pr23-DC61` | [llying-glm52-kernel-cost-roofline-review](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1155 |
| `pr23-DC62` | [llying-glm52-kernel-cost-roofline-review](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1156 |
| `pr23-DC78` | [llying-glm-vllm-step-fit-and-rank-balance](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1168 |
| `pr23-DC83` | [llying-glm-vllm-packed-ag-component](../graph/source-coverage/llying-original.json)（解法证据） | G0255、G1172 |
| `pr23-DC87` | [llying-glm-vllm-target-indexer-mxfp4](../graph/source-coverage/llying-original.json)（解法证据） | G1175 |
| `pr23-DC9` | [llying-glm52-tokenizer-process-saturation-diagnosis](../graph/source-coverage/llying-original.json)（解法证据） | G1178 |
| `pr23-DC91` | [llying-glm-sglmain-actual-gpu-span-analysis](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1179 |
| `pr23-DC93` | [llying-glm-sglmain-rocm700a-three-arm](../graph/source-coverage/llying-original.json)（解法证据） | G0259、G1181 |
| `pr23-DC94` | [llying-glm-sglmain-target-dense-online-fp8](../graph/source-coverage/llying-original.json)（解法证据） | G1182 |
| `pr23-KV10` | [llying-glm52-hca-rail-conservation-rca](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1189 |
| `pr23-KV11` | [llying-glm52-destination-hca-pinned-matrix](../graph/source-coverage/llying-original.json)（解法证据）、[llying-glm52-hca-rail-conservation-rca](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1190 |
| `pr23-KV15` | [llying-glm52-pd-residence-c80-c112-closure](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1194 |
| `pr23-KV19` | [llying-glm52-decode-session-cache-affinity](../graph/source-coverage/llying-original.json)（解法证据） | G1198 |
| `pr23-KV33` | [llying-glm52-mooncake-same-node-rdma-loopback](../graph/source-coverage/llying-original.json)（解法证据） | G0263 |
| `pr23-KV4` | [llying-glm52-hca-rail-conservation-rca](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1220 |
| `pr23-KV5` | [llying-glm52-hca-rail-conservation-rca](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1228 |
| `pr23-KV51` | [llying-glm-vllm-serial-mooncake-admission](../graph/source-coverage/llying-original.json)（解法证据） | G1230 |
| `pr23-KV54` | [llying-glm-vllm-gem-vmm-device-copy](../graph/source-coverage/llying-original.json)（解法证据） | G1232 |
| `pr23-KV59` | [llying-glm-vllm-kfd-eviction-event-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1237 |
| `pr23-KV6` | [llying-glm52-hca-rail-conservation-rca](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1238 |
| `pr23-KV65` | [llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1243 |
| `pr23-ME16` | [llying-glm52-effective-concurrency-alignment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1254 |
| `pr23-ME25` | [llying-glm52-effective-concurrency-alignment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1264 |
| `pr23-ME26` | [llying-glm52-effective-concurrency-alignment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1265 |
| `pr23-ME34` | [llying-glm52-native-quality-error-attribution](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1274 |
| `pr23-ME48` | [llying-glm52-decode-rank-step-fit](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm52-kernel-cost-roofline-review](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1289 |
| `pr23-ME53` | [llying-glm52-pp8-c208-reference](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1295 |
| `pr23-ME62` | [llying-glm-vllm-gate-acceptance-outlier-analysis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1305 |
| `pr23-ME65` | [llying-glm-vllm-gate-acceptance-outlier-analysis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1308 |
| `pr23-ME66` | [llying-glm-vllm-kfd-eviction-event-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1309 |
| `pr23-ME68` | [llying-glm-vllm-c1-qualified-deployment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1311 |
| `pr23-ME69` | [llying-glm-vllm-c1-qualified-deployment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1312 |
| `pr23-ME73` | [llying-glm-vllm-packed-ag-component](../graph/source-coverage/llying-original.json)（解法证据） | G1317 |
| `pr23-ME76` | [llying-glm-sglmain-actual-gpu-span-analysis](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1320 |
| `pr23-ME77` | [llying-glm-sglmain-actual-gpu-span-analysis](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1321 |
| `pr23-PF1` | [llying-glm52-pd-residence-c80-c112-closure](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1324 |
| `pr23-PF18` | [llying-glm52-sglang-shortest-prefill-first](../graph/source-coverage/llying-original.json)（解法证据） | G1333 |
| `pr23-PF2` | [llying-glm52-pd-residence-c80-c112-closure](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1335 |
| `pr23-PF22` | [llying-glm52-sglang-pp4-microbatch-reduction](../graph/source-coverage/llying-original.json)（解法证据） | G0271、G1338 |
| `pr23-PF26` | [llying-glm52-prefill-writeback-fence-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1342 |
| `pr23-PF30` | [llying-glm52-pp-nonfinal-kv-event-fix](../graph/source-coverage/llying-original.json)（解法证据） | G0274 |
| `pr23-PF35` | [llying-glm52-prefill-writeback-fence-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1352 |
| `pr23-PF43` | [llying-glm52-kernel-cost-roofline-review](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm52-pp8-c208-reference](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1361 |
| `pr23-PF47` | [llying-glm-vllm-rank-queue-little-law](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm-vllm-router-tokenization-rca](../graph/source-coverage/llying-original.json)（解法证据） | G0280、G1365 |
| `pr23-PF51` | [llying-glm-vllm-composed-threshold-topk-deployment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1370 |
| `pr23-PF52` | [llying-glm-vllm-rank-queue-little-law](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1371 |
| `pr23-PF54` | [llying-glm-vllm-prefill-smaller-microbatch](../graph/source-coverage/llying-original.json)（解法证据） | G0282、G1372 |
| `pr23-PF55` | [llying-glm-vllm-composed-threshold-topk-deployment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1373 |
| `pr23-PF56` | [llying-glm-vllm-composed-threshold-topk-deployment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0283、G1374 |
| `pr23-PF68` | [llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1387 |
| `pr23-PF69` | [llying-glm-sglmain-fp4-prefill-row-stride](../graph/source-coverage/llying-original.json)（解法证据） | G0288、G1388 |
| `pr23-PF70` | [llying-glm-sglmain-actual-gpu-span-analysis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1390 |
| `pr23-PF71` | [llying-glm-sglmain-fp4-logits-cta-budget](../graph/source-coverage/llying-original.json)（解法证据） | G0289、G1391 |
| `pr23-PF73` | [llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1392 |
| `pr23-RT1` | [llying-glm52-pd-residence-c80-c112-closure](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1395 |
| `pr23-RT12` | [llying-glm52-router-decode-token-demand](../graph/source-coverage/llying-original.json)（解法证据） | G1398 |
| `pr23-RT18` | [llying-glm52-prefill-session-cache-affinity](../graph/source-coverage/llying-original.json)（解法证据） | G1404 |
| `pr23-RT20` | [llying-glm52-decode-session-cache-affinity](../graph/source-coverage/llying-original.json)（解法证据） | G1407 |
| `pr23-RT24` | [llying-glm52-p8d4-headroom-and-unpin](../graph/source-coverage/llying-original.json)（解法证据） | G1411 |
| `pr23-RT30` | [llying-glm52-decode-rank-step-fit](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1418 |
| `pr23-RT31` | [llying-glm52-decode-rank-step-fit](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1419 |
| `pr23-RT35` | [llying-glm52-decode-request-weight-fit](../graph/source-coverage/llying-original.json)（解法证据） | G0295、G1423 |
| `pr23-RT38` | [llying-glm-vllm-serial-mooncake-admission](../graph/source-coverage/llying-original.json)（解法证据） | G0296、G1426 |
| `pr23-RT39` | [llying-glm-vllm-router-tokenization-rca](../graph/source-coverage/llying-original.json)（解法证据） | G0297、G1427 |
| `pr23-RT40` | [llying-glm-vllm-rank-queue-little-law](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm-vllm-router-tokenization-rca](../graph/source-coverage/llying-original.json)（解法证据） | G0298、G1429 |
| `pr23-RT41` | [llying-glm-vllm-rank-queue-little-law](../graph/source-coverage/llying-original.json)（诊断/辅助观测）、[llying-glm-vllm-router-tokenization-rca](../graph/source-coverage/llying-original.json)（解法证据） | G1430 |
| `pr23-RT42` | [llying-glm-vllm-router-nofile-limit](../graph/source-coverage/llying-original.json)（解法证据） | G0299 |
| `pr23-RT44` | [llying-glm-vllm-engine-dp-rank-selection](../graph/source-coverage/llying-original.json)（解法证据）、[llying-glm-vllm-step-fit-and-rank-balance](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0300、G1433 |
| `pr23-RT46` | [llying-glm-vllm-decode-kv-weighted-engine-lb](../graph/source-coverage/llying-original.json)（解法证据）、[llying-glm-vllm-step-fit-and-rank-balance](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1435 |
| `pr23-RT47` | [llying-glm-vllm-step-fit-and-rank-balance](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0301、G1436 |
| `pr23-RT8` | [llying-glm52-pd-residence-c80-c112-closure](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1449 |
| `pr23-RT9` | [llying-glm52-prefill-router-guard-release](../graph/source-coverage/llying-original.json)（解法证据） | G0307、G1450 |
| `pr23-SH28` | [llying-glm52-pp8-c208-reference](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G0313、G1471 |
| `pr23-SH46` | [llying-glm-sglmain-steady-profile-correction](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1491 |
| `pr23-ST24` | [llying-glm52-disable-custom-allreduce-quality](../graph/source-coverage/llying-original.json)（解法证据） | G0319、G1514 |
| `pr23-ST40` | [llying-glm52-native-quality-error-attribution](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1530 |
| `pr23-ST74` | [llying-glm-vllm-kfd-eviction-event-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1565 |
| `pr23-ST75` | [llying-glm-vllm-kfd-eviction-event-diagnosis](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1566 |
| `pr23-UP11` | [llying-glm52-tokenizer-process-saturation-diagnosis](../graph/source-coverage/llying-original.json)（解法证据） | G1584 |
| `pr23-UP56` | [llying-glm-vllm-c1-qualified-deployment](../graph/source-coverage/llying-original.json)（诊断/辅助观测） | G1629 |
| `pr23-UP62` | [llying-glm-vllm-packed-ag-component](../graph/source-coverage/llying-original.json)（解法证据） | G0328、G1635 |
| `pr23-UP67` | [llying-glm-sglmain-target-dense-online-fp8](../graph/source-coverage/llying-original.json)（解法证据） | G0329、G1640 |

有效实战以现行 Graph 为准。排除表保留未验证的独立归因、配置泛化或未达到政策边界的具体范围。

## 重审旧来源排除条目

| 原来源 ID | 上次排除理由 | 本轮处置 | 关联证据 |
| --- | --- | --- | --- |
| `pr21-D17` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 仅未资格化范围保留在排除表 | [llying-dsv41-vllm-flydsl-sparse-mla-c33](../graph/source-coverage/llying-original.json) [llying-dsv41-vllm-router-topk-c32](../graph/source-coverage/llying-original.json) |
| `pr21-H23` | 来源未确立可采用的成功优化方案或适用正确性验证；已记录的观察不足以证明实际效果。 | 仅未资格化范围保留在排除表 | [llying-dsv41-engram-cross-leg-capacity](../graph/source-coverage/llying-original.json) |
| `pr23-CA14` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-decode-radix-mtp-compatibility](../graph/source-coverage/llying-original.json) |
| `pr23-CA16` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-decode-hicache-mtp-host-restore](../graph/source-coverage/llying-original.json) |
| `pr23-CA39` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-hicache-eviction-headroom](../graph/source-coverage/llying-original.json) |
| `pr23-CA67` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm-vllm-decode-prefix-cache-preemption](../graph/source-coverage/llying-original.json) |
| `pr23-CA68` | 原 GLM SGLang 2048 token 容量候选未找到该具体配置的适用独立正确性门槛；其他已验收的容量方案仍保留。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-activation-cap-2048](../graph/source-coverage/llying-original.json) |
| `pr23-CA71` | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-target-indexer-mxfp4](../graph/source-coverage/llying-original.json) |
| `pr23-DC15` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-topk-v2-stock-path](../graph/source-coverage/llying-original.json) |
| `pr23-DC17` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-prefill-seeds-draft-kv](../graph/source-coverage/llying-original.json) |
| `pr23-DC46` | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-sparse-mla-split-pool-decode](../graph/source-coverage/llying-original.json) |
| `pr23-DC5` | 旧引擎或组合比较未提供该有效候选的适用正确性门槛记录。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-dsa-backend-triton-pd](../graph/source-coverage/llying-original.json) |
| `pr23-DC83` | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-packed-ag-component](../graph/source-coverage/llying-original.json) |
| `pr23-DC87` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-target-indexer-mxfp4](../graph/source-coverage/llying-original.json) |
| `pr23-DC93` | 同节点控制被作废，部分开关实际未生效；组合效果无法可靠归因。 | 仅未资格化范围保留在排除表 | [llying-glm-sglmain-rocm700a-three-arm](../graph/source-coverage/llying-original.json) |
| `pr23-DC94` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 仅未资格化范围保留在排除表 | [llying-glm-sglmain-target-dense-online-fp8](../graph/source-coverage/llying-original.json) |
| `pr23-KV11` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 仅未资格化范围保留在排除表 | [llying-glm52-destination-hca-pinned-matrix](../graph/source-coverage/llying-original.json) |
| `pr23-KV24` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-mr-chunk-alignment-recovery](../graph/source-coverage/llying-original.json) |
| `pr23-KV29` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-pp-nonfinal-kv-event-fix](../graph/source-coverage/llying-original.json) |
| `pr23-KV33` | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-mooncake-same-node-rdma-loopback](../graph/source-coverage/llying-original.json) |
| `pr23-KV44` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-gem-pointer-rail-identity](../graph/source-coverage/llying-original.json) |
| `pr23-ME73` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-packed-ag-component](../graph/source-coverage/llying-original.json) |
| `pr23-PF10` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-dsa-backend-triton-pd](../graph/source-coverage/llying-original.json) |
| `pr23-PF24` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-prefill-seeds-draft-kv](../graph/source-coverage/llying-original.json) |
| `pr23-PF30` | 源对照没有测得显著效果，无法支持独立传输优化。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-pp-nonfinal-kv-event-fix](../graph/source-coverage/llying-original.json) |
| `pr23-PF38` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-hicache-eviction-headroom](../graph/source-coverage/llying-original.json) |
| `pr23-PF54` | 未见该小增益候选的直接适用质量验证；独立阶段 timing 不等于质量合格的服务方案。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-prefill-smaller-microbatch](../graph/source-coverage/llying-original.json) |
| `pr23-PF69` | 存在已知数值、输出或实际质量门槛问题，当前记录不足以证明正确有效。 | 仅未资格化范围保留在排除表 | [llying-glm-sglmain-fp4-prefill-row-stride](../graph/source-coverage/llying-original.json) |
| `pr23-RT12` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 仅未资格化范围保留在排除表 | [llying-glm52-router-decode-token-demand](../graph/source-coverage/llying-original.json) |
| `pr23-RT18` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 仅未资格化范围保留在排除表 | [llying-glm52-prefill-session-cache-affinity](../graph/source-coverage/llying-original.json) |
| `pr23-RT24` | 该独立来源行未对应本轮已接受的正确有效实战；保留私有原始资料供后续审核。 | 仅未资格化范围保留在排除表 | [llying-glm52-p8d4-headroom-and-unpin](../graph/source-coverage/llying-original.json) |
| `pr23-RT42` | 确认了文件描述符瓶颈，所建议的独立修复未进行有效服务实验。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm-vllm-router-nofile-limit](../graph/source-coverage/llying-original.json) |
| `pr23-RT9` | 并发、节点或配置组合存在混杂，缺少足以支持该项优化的成功可比控制。 | 仅未资格化范围保留在排除表 | [llying-glm52-prefill-router-guard-release](../graph/source-coverage/llying-original.json) |
| `pr23-ST32` | 与已有资料重复，未形成独立已验收的新增优化证据。 | 已纳入相应实测范围，移出旧来源排除行 | [llying-glm52-pp-nonfinal-kv-event-fix](../graph/source-coverage/llying-original.json) |
| `pr23-UP62` | 源资料记录为无明确收益、无效或负向实战，不纳入公开优化证据。 | 仅未资格化范围保留在排除表 | [llying-glm-vllm-packed-ag-component](../graph/source-coverage/llying-original.json) |

对于混合结论，保留旧未验证部分的排除原因，已实测有效的组件、容量、正确性或诊断结果按其测量边界收录。同一试验涉及多个假设行时复用同一经验评分。

## 缺失 Handoff 的逐项定位

当前 64 条合格实测缺完整原始 Handoff 或部署记录。完整可检索登记见 [graph/missing-handoffs.json](../graph/missing-handoffs.json)。

| Graph 关系 | 实战点评 | 原始 run | 尚缺的材料 |
| --- | --- | --- | --- |
| [decode-dep8-fused-megamoe-recipe](../graph/routes/decode-dep8-fused-megamoe-recipe.json) | `pr21-O21` | X/014 AMD recipe, X/023 custom A4W4 MoRI FP4/P2P | Exact X/014 and X/023 score/step/gate exports absent; precise author-reported bins, recipe arms and queue gate definitions survive. |
| [decode-disable-custom-allreduce](../graph/routes/decode-disable-custom-allreduce.json) | `pr23-ST24` | v0521-dcar-200, v0522-dcar-200, later corrected PP4/TP8 stock recipe | Original bisect/v0521-dcar-200 and v0522-dcar-200 JSONL probes are not tracked; source exact counts and later validated configuration retained. Complete per-arm quality Handoff absent. |
| [decode-full-graph-coverage](../graph/routes/decode-full-graph-coverage.json) | `pr21-D4` | D/010 first, D/045 k08, D/050 warm c30 tail, D/060 k10, A/020 c30, A/110 k10 | Original D/010, D/045, D/050 warm tail and k10 formal/controls score/step/gate raw directories; queue configs and report survive. |
| [decode-merge-same-input-gemms](../graph/routes/decode-merge-same-input-gemms.json) | `pr23-DC49` | GEMM merge microbench tuned 11-11 03:36–04:00, 62 unit tests | Original bench/out/gemm_merge_tuned.log, tune/tuned_merge.csv, unit-test output and linked full native run are absent. |
| [decode-moe-gemm2-column-overlap](../graph/routes/decode-moe-gemm2-column-overlap.json) | `llying-dsv41-large-batch-column-overlap-74895` | E1 cr-E1-010-aba2-dmo-rope-1214T1846, AUS u15 vs u16 same job37789 nonfirst | Original E1 p1 raw workload result and gate traces; u15/u16 exact AgentX export, active dispatch logs and first-commit quality files. Source report and published original exact table retained. |
| [decode-moe-mxfp8-dispatch](../graph/routes/decode-moe-mxfp8-dispatch.json) | `llying-dsv41-decode-mxfp8-dispatch` | a02-c1-c768, a04-c6-c768, c30 gate | Exact original independent dispatch unit-test stdout and graph-only control timing absent. Full a02/a04 serving runs cannot be admitted because P numerics were wrong. |
| [decode-moe-pack-aiter-collectives](../graph/routes/decode-moe-pack-aiter-collectives.json) | `llying-glm-dec11-packed-ag-microbench` | a42-packed-historical, agpack-12111729, out-71278-26d8ae0e | Dec11 source `results/agpack-12111729/` isolated microbench raw output and run config not in pinned tree; original clean-nightly `results/pack71278-glm52/` performance run outputs absent. Latest test kit/actual unit results and earlier separate historical a42 run survive. |
| [decode-mori-bounded-p2p-combine](../graph/routes/decode-mori-bounded-p2p-combine.json) | `pr21-O16` | job398411, O/020 k62c, O/030 k61 | Original two-GPU unit and O/020,O/030 complete log directories absent, precise source timing and surviving configs available. |
| [decode-mori-fp4-dispatch](../graph/routes/decode-mori-fp4-dispatch.json) | `pr21-D27` | job398411, O/020 k62c, O/030 k61 | Original job398411 unit-test stdout and O/020,O/030 raw serving exports/gate logs not retained; source report gives exact qualified test and measured tables. |
| [decode-prewarm-allocator-reserve](../graph/routes/decode-prewarm-allocator-reserve.json) | `pr21-D11` | E/080 k23, A/170, A/200, u12 #69230 | E/080 k23 and A/170/A/200 exact run logs, allocator memory snapshots and upstream 55-minute run directory. Allocation treatment code and source table survive. |
| [decode-shared-expert-aux-overlap](../graph/routes/decode-shared-expert-aux-overlap.json) | `pr21-M18` | a01-b5-c768, a02-c1-c768, c30 gate, E/150 k24, E/170 k32 | Exact corrected E/150 and E/170 full original logs/step exports absent. Old raw D-only observations are retained but belong to an invalid P full-stack epoch. |
| [decode-sparse-mla-split-pool](../graph/routes/decode-sparse-mla-split-pool.json) | `pr23-DC46` | 71a–71e sparse_split2g operator microbench | Original bench/out/sparse_split2g*.log and bench/out/asm_run*/ assembly artifacts are absent; implementation, bench and measured summary survive. |
| [decode-tokenizer-worker-scaling](../graph/routes/decode-tokenizer-worker-scaling.json) | `pr23-DC9` | t2a-best C144 / C176, t4d-tok4 C144 / C176 | Exact original process CPU sampler stream is absent; numerical summary, source sampler and deployments retained. Existing diagnostic Handoff is real but cannot substitute for the omitted complete CPU experiment trace. |
| [dp-graph-variant-bound-sync](../graph/routes/dp-graph-variant-bound-sync.json) | `pr23-ST59` | N replay audit 17920, dense-heavy replay audit 19712 | Original main replay/audit event stream, corresponding exact probe outputs and run launch mapping are absent. Only measured summary and related code persist. |
| [dsv41-vllm-flydsl-sparse-mla](../graph/routes/dsv41-vllm-flydsl-sparse-mla.json) | `llying-dsv41-c33-flydsl-sparse-mla` | burst4 c33 unit, D/040 k07 bundle, A/080 k07 bundle | Original FP64 unit output, captured workset and D/040/A/080 result/gate files. |
| [dsv41-vllm-router-topk-single-kernel](../graph/routes/dsv41-vllm-router-topk-single-kernel.json) | `llying-dsv41-c32-router-topk` | burst4 c32 unit, D/040 k07 bundle, A/080 k07 bundle | Actual unit output logs / input tensors and D/040/A/080 original scores, step exports and gate output. Source report and scripts/queue remain. |
| [hicache-writeback-evict-headroom](../graph/routes/hicache-writeback-evict-headroom.json) | `pr23-CA39` | llr37-v3 C104, E1 c104-1027T2133, E1 repeat c104-1028T0204 | Raw per-request capped-pool correctness gate logs and original complete E1 client exports are absent; processed experiment outputs, trace attribution and measured gate summary survive. |
| [hip-graph-intercept-queue](../graph/routes/hip-graph-intercept-queue.json) | `pr21-G17` | 2-rank repro default vs disabled vs classic, e01, e02, e05, e06b | Original 2-rank `analysis/dlk` reproducer execution logs for 59k and 37k steps are not committed; production run packs survive and support narrower clean-run stability projection. |
| [host-cache-pin-own-slot](../graph/routes/host-cache-pin-own-slot.json) | `pr23-CA62` | J1b-u19-pin-measure, J4-main2-u19 | Actual J1b `u19-pin-measure` stdout/measurements, J4 unit output and exact captured run environment missing; test kit and direct experiment results survive in source report. |
| [host-cache-shared-pool](../graph/routes/host-cache-shared-pool.json) | `pr21-O20` | X/014, X/019 | X/014 and X/019 raw score, control, exact gate output, per-rank cache metrics and full launch commands. Queue and allocator prototype retained. |
| [host-umbp-pool-longterm-pin](../graph/routes/host-umbp-pool-longterm-pin.json) | `pr21-O19` | X/013, X/014, 3GiB container unit | Unit copy-test stdout and exact X/013/014 full raw artifacts absent from tracked files; source report and exact queue/implementation survive. |
| [host-vmm-kfd-eviction](../graph/routes/host-vmm-kfd-eviction.json) | `pr21-G10` | kfdprobe-311256, hangE hang4-r4-hipvmm-vmm-1125T1110 | Original per-method probe stdout/eviction numeric file from job 311256 missing (only host.txt). hangE UMBP telemetry available but no clean complete serving result. |
| [moe-custom-allgather-reduce-scatter](../graph/routes/moe-custom-allgather-reduce-scatter.json) | `pr23-DC90` | 71125-glm-clean-R1, 71125-glm-clean-R2, 71125-dsv3-two-nodes, 71125-1217-test-handoff | Original clean-nightly GLM and DSv3 performance and accuracy logs/configs, plus final GPU test rerun output absent. Source PR body contains exact paired measured table, pinned image and quality results, while test handoff supplies a distinct future validation kit. |
| [moe-decode-fp4-dispatch](../graph/routes/moe-decode-fp4-dispatch.json) | `pr21-M29` | burst 383120, burst 383131, E/190, E/200, F/020, F/025 | Original E/200, F/025, controls and burst unit output/result directories. Later f05 k39 real serving pack exercises this configuration as part of a bundle. |
| [moe-decode-fp4-dispatch](../graph/routes/moe-decode-fp4-dispatch.json) | `pr23-UP61` | optin71277-c0e35334, clean71277-swapped-nightly, out-71277-0a51b892 | Actual clean-nightly on/off serving run logs, effective deployment configs, per-step/gate outputs missing for cited historical performance pairs; final raw unit logs and detailed PR result tables survive. |
| [moe-dp-ep-shared-expert-localization](../graph/routes/moe-dp-ep-shared-expert-localization.json) | `pr23-DC77` | J8-main-U17, DeepSeek-V3-69616-cross-check | Actual main J8 deployment, run-specific gate results, and later DSv3 original correctness/generation run records missing. r9 is separate historical original run and cannot serve as a direct Handoff for these experiences. |
| [moe-dp-ep-shared-expert-localization](../graph/routes/moe-dp-ep-shared-expert-localization.json) | `pr23-UP48` | J8-main-U17, DeepSeek-V3-69616-cross-check | Actual main J8 deployment, run-specific gate results, and later DSv3 original correctness/generation run records missing. r9 is separate historical original run and cannot serve as a direct Handoff for these experiences. |
| [moe-gemm2-tile-retune](../graph/routes/moe-gemm2-tile-retune.json) | `pr21-M27` | dmv2 ABAB operator series | Exact dmv2 numerical and timing logs absent, source summary and actual correctness-filtered script retained. |
| [moe-gemm2-tile-retune](../graph/routes/moe-gemm2-tile-retune.json) | `pr21-P27` | captured-input GEMM2 interleaved variants (30–48 rounds) | Original captured tensor dumps and per-round timing/output stdout were not located; analysis table and scripts survive. |
| [moe-graph-bucket-remap](../graph/routes/moe-graph-bucket-remap.json) | `pr21-M28` | burst 382566, E/180, F/010, F/020 | Actual microbenchmark timing output and F/E raw run data and gates; table file survives. |
| [moe-megamoetp-tuning](../graph/routes/moe-megamoetp-tuning.json) | `pr23-DC52` | real-weight MegaMoeTP A/B, M2 mt/npp sweep 69a5x, TP8 graph mt4 q2, q3 order-balanced follow-up | The original real-weight microbench/sweep result logs (`bench/out/megatp_sweep.jsonl` and corresponding real-weight log) and named per-arm moe_bybs trace output are not tracked. Some gate and summarized trace outputs survive. |
| [moe-megamoetp-tuning](../graph/routes/moe-megamoetp-tuning.json) | `pr23-DC54` | real-weight MegaMoeTP A/B, M2 mt/npp sweep 69a5x, TP8 graph mt4 q2, q3 order-balanced follow-up | The original real-weight microbench/sweep result logs (`bench/out/megatp_sweep.jsonl` and corresponding real-weight log) and named per-arm moe_bybs trace output are not tracked. Some gate and summarized trace outputs survive. |
| [moe-persistent-shared-expert-prefill](../graph/routes/moe-persistent-shared-expert-prefill.json) | `pr21-M11` | I/025, I/035, H/040, H/055 | I/035 and H/055 output and control raw directories and full step/gate data. |
| [moe-prefill-activation-a4w4](../graph/routes/moe-prefill-activation-a4w4.json) | `pr21-M14` | R1 pd1p1d-c768-r1-capacity-1123T2103, R4 pd1p1d-c768-r4-a4w4p-1123T2327, R5, R21 | Raw R21 removal test/control absent; R4/R1 raw gate and command evidence survive, R4 does not have a valid complete AgentX score. |
| [mooncake-destination-affinity](../graph/routes/mooncake-destination-affinity.json) | `pr21-O18` | M0 job 402294, rail-destaff, ib_write_bw traffic-class 104 | Original M0 transfer test job and per-rail raw outputs, ib_write_bw commands/stdout and provider counter logs not retained in branch path history. |
| [mooncake-hip-dmabuf-selection](../graph/routes/mooncake-hip-dmabuf-selection.json) | `pr23-KV23` | E0, b1 bring-up | Original E0 startup crash log and post-change process/log identity are not in the tracked bundle. Full paired reproduction evidence is missing. |
| [mooncake-mr-chunk-limit](../graph/routes/mooncake-mr-chunk-limit.json) | `pr23-KV24` | mr_align_test[1-3], correct-v2 | Standalone registration probe raw stdout and original specific failing startup logs are not in the tracked snapshot. Successful deployment metadata, real gate and scripts remain. |
| [mtp-depth-tuning](../graph/routes/mtp-depth-tuning.json) | `pr21-S3` | E/020 k11, A/110 k10, A/140 k11 | Original A/140, A/110 and E/020 metrics, steplogs and gate files. |
| [mtp-depth-tuning](../graph/routes/mtp-depth-tuning.json) | `pr21-S4` | E/080 k23, E/090 k24, A/210 k23, A/220 k24, A/250 k24 repeat | Exact original run exports and gate files absent; report and exact queue/arm definitions survive. |
| [prefill-chunk-size-increase](../graph/routes/prefill-chunk-size-increase.json) | `pr21-P11` | E/120 k23, E/130 k27, E/140 k28 | Exact E/120, E/130 and E/140 deployment/score logs absent; report and queue files survive. |
| [prefill-chunk-size-increase](../graph/routes/prefill-chunk-size-increase.json) | `pr21-P12` | E/210, F/025, F/030, E/220, F/060 | Original E/210, E/220, F/025, F/030 and F/060 score exports/step logs/gate logs; retained later AUS f05 reproduction is separate. |
| [prefill-communication-stream-create](../graph/routes/prefill-communication-stream-create.json) | `pr21-U11` | pr-commtorch, commhigh, noaux-fix, u12/old full comparisons | Original warm same-session timing/trace files and gated full deployment score/control logs. |
| [prefill-fp4-activation-passthrough](../graph/routes/prefill-fp4-activation-passthrough.json) | `pr21-P37` | c15 single-GPU and DP2 unit tests | Original unit output logs and captured tensors, exact command output and comparison data beyond the cited report. |
| [prefill-fp4-indexer-cta-budget](../graph/routes/prefill-fp4-indexer-cta-budget.json) | `pr23-PF71` | fp4logits-units, tk2 multi-request operator bench, tkb gate | The exact mounted patches-fp4idx-tk2 fp4_index_hip.py implementation and original multi-request benchmark stdout are absent from the pinned source tree. Actual single-shape stdout, benchmark code, configurations, explicit multi-request result table in the run log and native gate survive. |
| [prefill-fused-q-rope](../graph/routes/prefill-fused-q-rope.json) | `pr21-P17` | burst1/005, A/040, A/060 | Actual unit timing and accuracy stdout plus original quiet A/060 run detailed exports; B/030 retained summary lacks clean component delta. |
| [prefill-hicache-writeback-policy](../graph/routes/prefill-hicache-writeback-policy.json) | `pr23-CA27` | a1-wt2 C176, a1-wb C176, a3-wt native host restore, a4-wb-m092 native host restore | Exact 2P1D 00:21 and 00:43 retrieval gate JSON and native probe transcript are untracked. Source retained exact numerical gate summary, paired deployment/results and independently corroborating aggregate raw gate. A native cache-policy experience is verified but the exact 2P1D Handoff cannot be complete. |
| [prefill-long-token-threshold](../graph/routes/prefill-long-token-threshold.json) | `pr21-P33` | J/010, J/020, J/030, J/040, J/060 | J/030 and J/060 raw formal score exports, head/tail control exports, gate outputs and realized engine traces. Queue and arm files survive. |
| [prefill-moe-fp4-dispatch](../graph/routes/prefill-moe-fp4-dispatch.json) | `llying-dsv41-prefill-fp4-dispatch-aba72388` | cr-UB2-060-aba-72388-dmo-1214T1011/p1 | Original p1 a1/b/a2 service logs, workload JSON, all 1319 gate output and exact per-arm timestamps in cr-UB2-060-aba-72388-dmo-1214T1011 absent from tracked history. Exact report numbers and config/spec remain. |
| [prefill-moe-fp8-combine](../graph/routes/prefill-moe-fp8-combine.json) | `llying-dsv41-prefill-fp8-combine-aba72385` | cr-UB1-060-aba-72394-72385-1214T1015/p2 | Original 060 p2 A1/B/A2 actual benchmark/gate output, server metrics and per-arm clock timestamps absent. Report and implementation tests/spec remain. |
| [prefill-mxfp4-quant-runtime-shape](../graph/routes/prefill-mxfp4-quant-runtime-shape.json) | `pr21-P14` | a04-c6-c768, a07-c8-c768, d03-c15-p4pass-c832-n04 | Original standalone quantizer test stdout and complete validated novel-M benchmark logs are absent; source reports measured result and actual test script. Early profile summaries survive but their complete serving runs are invalid. |
| [prefill-pipeline-microbatch-reduction](../graph/routes/prefill-pipeline-microbatch-reduction.json) | `pr23-PF22` | pp4-c88 16k, pp4-ck8k-c88 8k, corrected #210 PP4 native recipe | No matched post-draft-fix 16k-vs-8k deployment/gate pair. Historical original configs and aggregate metrics exist, separately validated 8k production configuration; old score not a complete qualified E2E optimization Handoff. |
| [prefill-pp-nonfinal-kv-event](../graph/routes/prefill-pp-nonfinal-kv-event.json) | `pr23-ST32` | clean-k5 async length-scan, async+v3, PP-overlap+v3, full llr35+v3 gate, c104-1027T1635 | The original controlled correctness gate per-request outputs and waiter12/13 log files are absent. Final 3600s serving deployment artifacts and patch survive, plus detailed measured test report. |
| [prefill-shortest-first](../graph/routes/prefill-shortest-first.json) | `llying-dsv41-scheduler-lookahead-prefetch-t4r` | E18 off, T4R-020 new implementation | Original T4R020 and E18 actual score, queue, active patch and gate archives plus per-arm start/end; available source reports, queue and unit results summaries. |
| [prefill-shortest-first](../graph/routes/prefill-shortest-first.json) | `pr21-P32` | B/020 cr-020-k01-spfla-c896-1202T1105, B/040 baseline rerun, A/050 | Detailed A/050 raw directory and separate burst gate result file are absent; B/020 and B/040 original run summaries/compare/step metrics survive. Reconstruct B comparison only and retain A/050 as source-qualified corroboration. |
| [prefill-shortest-first](../graph/routes/prefill-shortest-first.json) | `pr23-PF18` | a1-wb C176, a1-spf C176, corrected #210 PP4 native recipe | No exact matched FCFS/SPF comparison retained after native draft-KV fix. Historical measured queue output exists, and corrected stock recipe separately validates the same policy. No complete quality-qualified E2E Handoff for the old comparison. |
| [prefill-split-moe-collectives](../graph/routes/prefill-split-moe-collectives.json) | `llying-dsv41-prefill-split-ag-rs-e20` | E20/010, E20/020, E19/010-030 as applicability evidence, T4R-030 cross-node removal | Original E20 arm data, packet snapshots and per-load JSON; E19 actual arm launch/log/score/quality; T4R-030 and warm u16 controls; exact source reports, queue files and unit result summary remain. |
| [prefill-upstream-patch-active-path-check](../graph/routes/prefill-upstream-patch-active-path-check.json) | `pr21-U16` | 12/13 pr_ab3 A/B and A/A, 12/14 followup | Original 12/13 paired benchmark exports and 12/14 main ABA result directories. Later preliminary 44d result fragments retained but not substitute for accepted conditions. |
| [prefill-upstream-patch-active-path-check](../graph/routes/prefill-upstream-patch-active-path-check.json) | `pr21-U9` | pr/rsplit, pr/auxpriority, pr-noaux, pr-commtorch | Original necessity/sufficiency measurement output directories and actual stream instrumentation logs. |
| [rdma-traffic-class-diagnostic](../graph/routes/rdma-traffic-class-diagnostic.json) | `pr21-O18-traffic-class-microbench` | M0 job 402294, rail-destaff, ib_write_bw traffic-class 104 | Original M0 transfer test job and per-rail raw outputs, ib_write_bw commands/stdout and provider counter logs not retained in branch path history. |
| [router-decode-request-token-weight](../graph/routes/router-decode-request-token-weight.json) | `pr23-RT35` | baseline no-HIP C104, c104-1105T1105 DP400k, v2 K3 C88, v2 DP400k K3 C88 | No actual per-weight native gate record or full request-level result for selected C104/C88 comparison in pinned tree; score output, configuration and separate native engine gate retained. C88 exact per-arm score file absent, source report states same-node comparison. |
| [router-decode-session-affinity](../graph/routes/router-decode-session-affinity.json) | `pr23-RT20` | campaign-b2-radix C80, campaign-b3-decode-affinity C80 | Slurm preemption interrupted final standard aggregate export, end-of-run engine identity and resource snapshots and tail of diagnostics. Full native per-affinity output evaluation absent. Recovered client and exact observed component results, passed baseline/preflight and independent D-radix gate remain. |
| [serving-concurrency-bracket](../graph/routes/serving-concurrency-bracket.json) | `pr21-O9` | c30/k08/k10 sweep C896-C960, k39 F/060 c1152, AUS f05 | Exact Crusoe sweep C928/C960/C1024/C1152 source run dirs and gate/control logs for each original epoch. The retained AUS runs support separate reproduction/diagnosis. |
| [sglang-rocm700a-maxlen-gather](../graph/routes/sglang-rocm700a-maxlen-gather.json) | `llying-glm-sglmain-rocm700a-20261217` | D71-1217-crusoe-A-arm1, D71-1217-crusoe-A-arm2, D71-1217-crusoe-B-arm1, D71-1217-crusoe-B-arm2, D71-1217-crusoe-retry-arm1, D71-1217-crusoe-retry-arm2 | Original arm-specific runtime/config snapshots, exact launch kit, raw score/runner output, correctness and per-step log files for D71. |
| [vllm-worker-arg-parser-compatibility](../graph/routes/vllm-worker-arg-parser-compatibility.json) | `pr23-UP46` | J1b-infera-v034, J1b-infera-py, J5-precommit | J1b raw direct-TCP and CI test output (original deployment/validation packup), runtime environment snapshot and added regression-test output; precise original commands/source report retained. |

## 实际重放的关键诊断样例

- [DS 五点并发 sweep](../handoffs/deepseek-v4-1-flash/llying-dsv41-original-pd-queue-sweep/README.md) 的直接 vLLM server CSV 按 P/D rank 重算队列 residence 和 pooled histogram。
- [DS K39](../handoffs/deepseek-v4-1-flash/llying-dsv41-k39-trace-step-replay/README.md) 的 95,475 条真实 profiling 请求精确复算 820,846.26158 tok/s/GPU，并回放 P/D step fit。
- [GLM 历史 SGLang C80/C112](../handoffs/glm-5-2/llying-glm52-pd-residence-c80-c112-closure/README.md) 的实际 joined cohort 与 rank means 完成 occupancy 闭合。
- [GLM vLLM s9](../handoffs/glm-5-2/llying-glm-vllm-rank-queue-little-law/README.md) 的 120 组逐 rank 原始监控采样验证 vLLM 队列/counter 诊断。
- [GLM 实际 GPU trace](../handoffs/glm-5-2/llying-glm-sglmain-actual-gpu-span-analysis/README.md) 验证设备 elapsed union、idle 与通信 exposed span 算术并明确历史预热窗口。
- [DS warmed A/B/A](../handoffs/deepseek-v4-1-flash/llying-dsv41-moe-aba-comparison-replay/README.md) 复算实际来源的两项正向组件对照及 drift。

## 版本与维护

原始分支的 revision、公开投影的 sha256 与原始 source locator 保存在 [llying 来源账本](../graph/source-coverage/llying-original.json) 及各 Handoff 的 SOURCE.json 中。下次 Knowledge repo 纳入这些素材时可沿用原实际运行身份和 digest 进行增量去重。完整失败试验保留在原始私有素材，公开审阅仅记范围及原因。
