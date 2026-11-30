# GLM-5.2 P4D4（Infera + vLLM）aus 集群：总结（11-27 至 11-29）

计划见 `PLAN.zh-CN.md`，执行过程与问题见 `LOG.zh-CN.md`，复现见 `kit/README.zh-CN.md`，下一步的 Pareto 方案见 `PARETO-PLAN.zh-CN.md`。
成绩都是 C152、MTP 草稿 4（合成接受 3.33）、3600 s；除注明外各跑一次。

## 1. 结果

| 阶段 | 配置 | 节点 | tok/s/GPU | 交互 p50 / p90 | ITL p50 / p90（ms） | GSM8K（C152） | AL / golden 3.33 |
|---|---|---|---|---|---|---|---|
| 参考 | crusoe a49（v0.34 + 覆盖层） | crusoe v3-017 | 71,061 | 72.2 / 61.5 | 13.9 / 16.2 | — | — |
| B | a49 原样复现（`replay/`） | n04-29 | 69,682（−1.9%） | 71.5 / 59.4 | 14.0 / 16.8 | 0.9689 | — |
| C | **C1**：nightly de7cf7f8 + 12 个上游 / fork PR，4 次（3 个节点） | n04-25 / n04-29 / n10-29 / n04-29 | 70,672 / 70,209 / 70,647 / 70,122，**均值 70,412** | ~70.1 / 59.9 | ~14.3 / 16.7 | 0.9682 / 0.9719 | 3.254（pass） |
| D | C1 + THP-off + decode GEMM 调优表 | n04-29 | 69,744 | 69.5 / 59.6 | 14.4 / 16.8 | 0.9727 | 3.277（pass） |
| E | D 去掉 GEMM 调优表 | n04-29 | 70,455 | 69.3 / 59.6 | 14.4 / 16.8 | （同 C1） | |
| F | C1，decode rank 由 Infera 路由选，W=125,000（2 次）/ 250,000 | n04-29 / n02-21 / n04-29 | 70,989 / 68,577 / 70,211 | ~70.2 / 60.1 | ~14.2 / 16.6 | （同 C1） | |
| — | C1 在 C168 | n02-21 | 62,839（越过拐点） | 74.2 / 63.5 | 13.5 / 15.8 | | |

## 2. 结论

1. **复现对齐**：a49 在 aus 上比 crusoe 低 1.9%，在 3% 的标准内。
2. **只用上游 / fork PR 的 nightly（C1）达到 crusoe 最好配置的水平**，GSM8K 与 AL 门禁通过（MTP 草稿层保持 FP8）。
   12 个补丁都是对应 PR 的原样 diff：他人的上游 PR 3 个（vllm-project/vllm #61985、#69540、#68845）、我们已开的上游 PR 1 个（#69616）、fork PR 8 个（llying-001/vllm #7、#11–#17），详见 `patches/PATCHES.md`。
   C1 四次最大差 0.8%，其中 n10-29 不用 GEM：节点差异与 GEM / 非 GEM 的差别都在 1% 以内。
3. **不能上游的项没有收益**：GEMM 调优表、THP-off 在 nightly 上测不出作用，去掉不损失（E 70,455、C1 均值 70,412、D 69,744）。
4. **decode rank 改由 Infera 路由选不损失性能**：加请求数权重（W=125,000，约一个平均输入长度）后与引擎选打平（两次均值 −0.9%，W=250,000 −0.3%，都在波动内）；
   只按输入 token（W=0）低约 0.7%，原因是各 rank 生成量不均（最多 / 平均 1.039 对 1.015）；计入输出增长（B1）补不回来，不需要。
5. **C152 已是吞吐最高点**：decode KV 打满 72–78% 的时间、TTFT 均值 8 s 多；C168 吞吐 −11%，瓶颈转到 prefill。
6. **集群**：amdgpu 6.19（n04-25 / n04-29）上 dma-buf 与 peer memory 注册都会把显存记两次账，用 GEM；6.16（n02-21 / n10-29）上 peer memory 正常，不用 GEM；与用户的规则一致。单节点 PD 走 RDMA 回环。
7. **测试方法与 InferenceX 一致**：吞吐口径相同；eval 用 InferenceX 自己的 lm-eval GSM8K（全量、并发 = 计分并发）与 AL 门禁；客户端用 InferenceX main 的 agentx-harness。

## 3. 推荐配置（kit）

C1 镜像（`docker/build.sh series-C1.txt`），kit 变体 `F-B0`，`DECODE_REQUEST_WEIGHT=125000`：decode 按 DP rank 注册、由 Infera 路由选 rank（与 Infera + sglang 一致）。
11-30：由 vLLM 选 rank 的路径（AMD-AGI/Infera#250、llying-001/vllm#7）已关闭，分支上 revert 了 #250 的提交；沿用一贯的路由选 rank。
C1 镜像里仍带着这两处代码，但 F-B0 不开（不设 `INFERA_VLLM_DP_ENGINE_LB`、不传 `--data-parallel-lb-kv-weight`），结果就是路由选 rank 的。
正式的复现 recipe 已整理成 Infera PR（`examples/vllm_p4d4_glm5.2` + `deploy/docker/Dockerfile.vllm.glm52`，镜像不含 #7）。

## 4. 交付物

| 内容 | 位置 |
|---|---|
| 复现 kit（#210 风格） | `kit/`（`env.sh`、`engine/up.sh`、`run.sh`、`eval.sh`、`agentx.sh`、`variants/`、`README.zh-CN.md`） |
| nightly 镜像与补丁 | `docker/Dockerfile.nightly`、`docker/build.sh`、`patches/`（`PATCHES.md`、`series-C0/C1.txt`、每个 PR 的原样 diff） |
| crusoe a49 原样回放 | `replay/`（`assemble.sh`、`aus.patch`、`item_a49.sh`） |
| fork PR | llying-001/vllm #11–#17（含 GPU 验证数据）；llying-001/Infera `llying/router-decode-dp-rank`（B1，实验表明不需要，未开 PR） |
| 节点检查 | `probe/probe_node.sh`、`results/probe-*` |
| 结果 | `results/B-a49`、`C-C1`、`D`、`E`、`F` |

## 4b. Pareto 扫点（11-29 至 11-30，方案 `PARETO-PLAN.zh-CN.md`，结果 `results/pareto/README.zh-CN.md`）

| 并发 | C152 | C128 | C96 | C64 | C48 | C32 | C16 |
|---|---|---|---|---|---|---|---|
| tok/s/GPU | 70,989 | 65,496 | 56,611 | 43,508 | 31,673 | 22,500 | 10,581 |
| 交互性 p90 | 60.1 | 61.4 | 74.6 | 81.9 | 90.8 | 97.5 | 111.8 |

- 配置：F-B0、decode DP4、草稿 4；路由请求权重 W：C128 及以上 125,000，C96 及以下 1,000,000（不饱和段加大 W 让 rank 更均衡，C96 / C48 交互性 p90 +2.8% / +1.3%）。
- 与 InferenceX 上的 sglang mix 交接在交互性 p90 约 100–105：以下 P4D4 吞吐/GPU 是 mix 的 1.5–3 倍，以上（C16 及更低）用 mix。
- 草稿 5 / 6（C32）只换来交互性 p90 +1.5%、吞吐 +0.5–0.8%，在波动附近，沿用草稿 4。
- decode TP4 正式轮出现 GPU Hang 并使 n02-21 卡死（需管理员处理），暂停。

## 5. 遗留与下一步

- n02-21：11-29 12:55 UTC 起 GPU Hang 后卡死、被 NHC drain，是否报管理员（附该时段内核日志）由用户决定；decode TP4 是否单独排查（`--disable-custom-all-reduce` 重试已备好，`holder/parked/`）由用户决定。
- 上游：fork PR 何时转为 vllm-project/vllm 的正式 PR，用户看完 `patches/REVIEW.zh-CN.md` 后决定；#15 / #16 / #17 在 nightly 上还没有逐项 A/B。
- InferenceX 规定 GLM-5.2 只接受 SGLang 提交（`docs/MODELS.md` "Engine submission policy"），本 recipe 只作内部参照；网站默认排名用 E2E normalized interactivity p90（`results/pareto` 有参考列）。
- n04-29 曾有一次预热 70 分钟（最后一个请求未返回），之后各轮正常，未查清。
- 作业 37014 三次被抢占（batch QOS），计分点各损失一次，已在执行器里处理（每个任务一个点、换节点自动改投）。
