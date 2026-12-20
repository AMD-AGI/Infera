20: | 10 | [fork#16](https://github.com/llying-001/vllm/pull/16) | 我们 | 叠在 #15 上：每层 MoE 的 4 次 all-gather 打包成 1 次 | 不改（逐位一致） | v0.34 +0.7%（中位步长 39.0 → 38.0 ms） | +564 | **6（新 kernel，细看）** | #15 合入后开 |
21: | 11 | [fork#17](https://github.com/llying-001/vllm/pull/17) | 我们 | DSA indexer decode 的精确 Triton top-k | 不改选中的值（并列时选哪个可能不同） | v0.34 +1.4%（每次 105–186 → 约 70 µs）；716 万行生产数据逐行精确 | +709 / −9 | **7（新 kernel，最大，细看）** | 开上游 PR；先补 nightly 单项 A/B |
22: 
23: 不在镜像里：fork#7（vLLM 内部 DP 均衡的 KV 权重）11-30 已关闭，decode 的 DP rank 由 Infera 路由选。
24: 
25: ### 共同的验证（11 个补丁一起，C1 系列 = 本表 + 不生效的 #7）
26: 
27: - 单测（C1 镜像，1 × MI355X）：#15–#17 的三个新测试文件 77 个通过；`test_naive_dp_ep_dbo.py` 10、`test_rocm_paged_mxfp4_indexer.py` 55、
28:   `test_rocm_aiter_mla_sparse_metadata_sync.py` 83 个通过（原版 nightly 同样的文件也全过）。
29: - 端到端：GLM-5.2-MXFP4 P4D4（prefill TP1 × PP4，decode DP4，MTP 4），InferenceX AgentX C152、3600 s，四次 70,672 / 70,209 / 70,647 / 70,122 tok/s/GPU，
30:   最大差 0.8%，与 crusoe 上 v0.34 + 覆盖层的最好配置（71,061）持平。
31: - 精度（InferenceX eval，真实接受，C152）：GSM8K 全量 0.9682 / 0.9719（阈值 0.90）；AL 门禁 3.254 / golden 3.33（0.977，通过）。
32: - 11-30 Infera PR 的镜像（去掉 #7）：11 个补丁都能应用，镜像内相关单测通过；端到端复验见该 PR。
33: 
34: **缺口（转上游前要补）**：#15 / #16 / #17 的单项收益是在 v0.34 覆盖层版本上测的，nightly 上只测了合起来的效果，没有逐项 A/B；
35: 上游 reviewer 多半会要单项数据（一个 PR 一组 on / off，同一节点、同一镜像，C152 各一轮即可）。
