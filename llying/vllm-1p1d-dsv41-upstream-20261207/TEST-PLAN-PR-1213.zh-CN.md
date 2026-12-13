# 上游 PR 的验证数据：方案（12-13 草案，待确认）

## 1. 要求（12-13 16:31 用户）

每个 PR 的描述提供 #71125（bug fix）/ #71277（perf gain）那样的数据：**最新 main 与 main + 本 PR 的精度、性能对比**；
PR 不依赖其他 PR 时单独测，必须叠在其他 PR 上时只叠它必要的依赖。

## 2. 参照 PR 的数据形式（#71125 / #71277，实读）

- **环境说明**：最新 ROCm nightly 镜像（例 `vllm/vllm-openai-rocm:nightly-<sha>`）；核对镜像里被改文件与 PR 的基准一致（md5）；
  PR 组只把 PR 的文件只读挂载进同一镜像，其他一切相同。两组同时跑在节点两半（GPU 0–3 / 4–7），第二轮交换。
- **精度**：GSM8K 全量 1,319 题 5-shot（InferenceX `infx.bench eval` 或 `lm_eval`），带标准误；有 MTP 时加接受长度门。
- **性能**：`vllm bench serve`：长上下文 decode（如 104 × 65,536 入 / 4,096 出，取全部请求都在 decode 的窗口内的步长 p50/p90）、
  random 1k/1k 多个并发（TPOT / ITL p50、输出 tok/s），两轮。必要时跨模型复查。
- **单元测试**：镜像 + PR 文件，命令与 pytest 汇总行。
- 改动只在开关打开时生效的，两组用同一套文件、只差开关（#71277 的做法）。

## 3. 现状（实查）

- 8 个 PR 的描述都有单元测试；没有一个有"main vs main + PR"的端到端精度 / 性能对比，多个写着 "will follow"。
- 最新 nightly：`nightly-5a571ad7f7cbdfbd64085ec3302778e4de522409`（12-13，比镜像基准 899943466 新 516 个提交）。
- 在 5a571ad7 上按依赖挑提交（登录节点模拟）：

| PR | 必要依赖 | 在 5a571ad7 上 |
|---|---|---|
| #72381 辅助流优先级 | 无 | 干净 |
| #72384 UVA 用 HIP VMM | 无 | 冲突：`vllm/v1/worker/gpu/buffer_utils.py`（代码） |
| #72385 FP8 combine（+ 跟进修复 bef7f914f1） | 无 | 冲突：`.buildkite/test_areas/distributed.yaml`（只有 CI 配置） |
| #72388 MXFP4 dispatch（DSV4.1 窗口） | #71277（其前两个提交） | 干净 |
| #72389 草稿模型不用 a4w4 | 无 | 干净 |
| #72394 3 段切分（+ 通信流修复） | #70331（第三方，PR 叠在其上） | 干净 |
| #72396 最短 prefill 优先 | 无 | 冲突：`tests/v1/core/test_scheduler.py`（测试） |
| #72397 UMBP 预取 | #72396 | 同上 |
| 融合 Q RoPE（vLLM，未开 PR） | aiter#7997（rebase 版，aiter 侧两文件） | 干净 |

有冲突的 PR：测试时在本地解决；PR 分支本身需要合入 main（merge，不 force-push），更新 PR 前先给你看。

## 4. 每个 PR 的测试设计（草案）

模型统一用 DeepSeek-V4.1-Flash（MI355X，单节点 `vllm serve`，两组各占半个节点）；与我们 1P1D 配方相同的关键参数（fp8 KV、
`--moe-backend aiter`、DSpark k=2 等），每项只改该 PR 相关的开关。

| PR | 两组 | 负载（`vllm bench serve`） | 精度 | 预期 |
|---|---|---|---|---|
| #72381 | main / main + PR（开关开） | 1k/1k 多并发（默认阈值 256 token 以下共享专家走辅助流，即 decode）；P 侧 32k 预填充 | GSM8K + DSpark 接受长度 | 未知；1P1D 修复后 P 单引擎开关开 / 关同速（443 / 444 ms） |
| #72384 | 同一套文件，只差开关 | 1k/1k（确认无回退）；UVA 用户态锁页内存量与 KFD 撤队列计数 | GSM8K | 性能不变，锁页内存从 GB 级降到百 MB 级 |
| #72385 | 同一套文件，只差开关；DP2，`allgather_reducescatter` | 长 prompt 预填充为主（AITER 自定义 RS 不接管的大小） | GSM8K（有损，必须测） | P 侧 combine 字节约减半 |
| #72388 | main + #71277 / main + #71277 + PR（开关开） | 长上下文 decode、1k/1k、预填充 | GSM8K + 接受长度 | decode / 预填充 MoE 层变快 |
| #72389 | main / main + PR（a4w4 开关开） | 1k/1k | GSM8K + DSpark 接受长度（关键） | 草稿模型回到 a8w4 后接受长度恢复 |
| #72394 | main + #70331 / main + #70331 + PR（含修复） | 长 prompt 预填充吞吐（P 单引擎同类负载）、长上下文 decode（确认 decode 不受影响） | GSM8K | 预填充 MoE 重叠 |
| #72396 | main / main + PR（策略开） | 混合长短 prompt 的 TTFT p50/p90 | GSM8K | 短请求 TTFT 下降 |
| #72397 | main + #72396 / main + #72396 + PR | 需要 UMBP 连接器（P/D）；AgentX 类负载 | GSM8K | 待定 |
| 融合 Q RoPE | main + aiter 覆盖 / 再 + PR | 长 prompt 预填充 | GSM8K | P 满步 −3%（1P1D 实测） |

## 5. 资源估计

每个 PR：两组同时起服务约 20–30 分钟 + 两轮负载约 1 小时 + GSM8K 约 20 分钟，约 2 小时 × 1 个节点；9 项共约 18 节点小时，
两个节点约 1–1.5 天。先做差距最明确、对配方最重要的：#72394（含修复）、#72385、#72388，再做其余。

## 6. 待确认

见对话中的问题。
