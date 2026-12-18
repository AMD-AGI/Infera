# SGLang 1.0 nightly 上 GLM-5.2-MXFP4 P4D4 的基线与有效优化项（截至 12-09，D69）

对象：Infera + SGLang，GLM-5.2-MXFP4，MI355X 单节点 P4D4（prefill TP1 × PP4，decode TP4 + attention DP4），InferenceX AgentX，3600 s，
MTP K3，模拟接受率 2.99（`SGLANG_SIMULATE_ACC_LEN`），tok/s/GPU。过程与依据见同目录 `RUNLOG.zh-CN.md`（D 编号）。

## 一、基线（新 nightly 镜像，不加性能 patch）

- 镜像：`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203`（SGLang commit `22b626be16`），封装为
  `infera-sglang:main-rocm10-mi35x-20261203-mc86079da0-infd144ac1f`（`image/Dockerfile.main`）。只加了 crusoe 集群跑 PD 必需的两个
  基础设施 PR：Mooncake [#5584](https://github.com/kvcache-ai/Mooncake/pull/5584)（HipGemAllocator，HIP VMM 导入，OPEN）、
  sglang [#50938](https://github.com/sgl-project/sglang/pull/50938)（`SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`，OPEN）。
- 配置：`config/B0.env`（`RECIPE=main`，草稿发布精度，K3，DP 均衡 W=0，InferenceX 每角色内存上限）。
- 结果（C104）：B0 **45,494**（v3-072）；另一台 v3-026 上 43,865 / 45,380；C120 43,844。同节点对照 R（PR #235 旧 recipe）53,537。

## 二、有加速效果的优化项（按叠加顺序）

| 步骤 | 内容 | 来源 | 结果（tok/s/GPU） | 同节点增益 |
|---|---|---|---|---|
| B0best | decode DP 均衡 W=400k + `prefill_complete` 晚分配 | 上游已有功能，只改参数 | C104 46,542 / 46,337 | 约 +2–5% |
| + ix | #47897 Gluon paged MQA logits + #47872 Triton top-k（decode） | 上游 PR（组内，OPEN） | C104 49,850 | **+7.1%** |
| + p | #52629 Gluon prefill logits | 上游 PR（OPEN） | C104 49,980 | 约 +0.3%（小） |
| + g | #48302 attention-DP 各 rank 用同一 graph 变体，MoE gather 走 aiter MAX_LEN；同一步 decode `SGLANG_USE_ROCM700A` 由镜像默认 1 改为 0 | 上游 PR（OPEN），手工移植 + 环境变量 | C104 51,951 | **+3.9%**（两者合计；crusoe 三臂补测：主要来自 `ROCM700A=0`，#48302 本身吞吐测不出，见下方更正与 D71） |
| + dfp8 | 目标层 dense 在线 FP8（逐通道，hipBLASLt） | 自研 patch | C104 54,008 / 54,030；C136 55,541 | **+4.0%**（decode KV +7.7%） |
| + fp4idx | MXFP4 indexer K cache（目标层 FP4、草稿层 FP8） | 上游 #53424（12-10 已合入）+ 自研 PD / HiCache / GLM 适配 | C136 57,107 / 57,657 | **+7.7%** |
| + tk | FP4 prefill logits 行步长按 256 对齐，走快速 packed top-k | 自研 patch | C136 59,336 / 59,166 | **+3.3%** |
| + smla | prefill sparse MLA 用紧凑 KV（≤ 2 GB，32 位偏移） | 自研 patch | C136 59,633 | **+2.9%** |
| + fp4d | decode MoE 输入先量化成 MXFP4，每层一次打包 all-gather | 自研 patch（vLLM 思路移植） | C136 59,113 | **+2.0%** |
| **当前最佳** | tk + smla + fp4d 组合 | — | **C136 60,475**（v3-066） | 相对 tk +3.2% |

- 从 dfp8 起并发由 C104 提到 C136。当前最佳比 B0 高约 33%，比 R 高约 13%。
- 每项都过了门禁：GSM8K 96.9–97.5%，冷长前缀（16k / 66k / 130k，顺序 + 4 路并发）48/48；自研项还在日志里确认了生效标记。
- 跨节点差异约 2–4%，上表增益都是同节点成对比较。tok/s/GPU 里输入 token 约占 99%，各次运行完成请求的平均输入波动约 ±2%（D66），所以小于约 2% 的差异要结合 qps、TTFT、decode 单请求速度判断。

## 三、各项的配置与 patch 文件

路径相对本目录。`patches/` 下每个目录是挂进容器的整文件（与包内路径一致，挂到 `/sgl-workspace/sglang/python/sglang/...`），`*.diff` 是对镜像 commit `22b626be16`（或上一层 patch）的差异。

| 项 | 配置 | 开关 | patch / PR |
|---|---|---|---|
| B0best | `config/B0best.env` | `DECODE_REQUEST_WEIGHT=400000`；两侧 `--disaggregation-decode-allocation-policy=prefill_complete` | 上游已有 |
| ix | `config/B0bestix.env` | decode `SGLANG_DSA_TOPK_TRITON=1` | sglang [#47897](https://github.com/sgl-project/sglang/pull/47897)、[#47872](https://github.com/sgl-project/sglang/pull/47872)（OPEN）；`patches/patches-ix/sglang-47897-47872-on-22b626be16.diff` |
| p | `config/B0bestixp.env` | prefill `SGLANG_USE_GLUON_DSA_PREFILL_LOGITS=1` | [#52629](https://github.com/sgl-project/sglang/pull/52629)（OPEN）；`patches/patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff` |
| g | `config/B0bestixpg.env` | decode `SGLANG_USE_ROCM700A=0`（不是空操作：镜像 Dockerfile 设了 `ENV SGLANG_USE_ROCM700A=1`） | [#48302](https://github.com/sgl-project/sglang/pull/48302)（OPEN，`dp_attn.py` 手工移植）；`patches/patches-ix3/sglang-47897-47872-52629-48302-on-22b626be16.diff` |
| dfp8 | `config/B0bestixpggdf.env` | 两侧 `SGLANG_GLM_DENSE_FP8=1` | 自研：`patches/patches-dfp8/quark.py`、`sglang-glm-dense-online-fp8-on-22b626be16.diff` |
| fp4idx | `config/B0bestixpggdf-fp4idx.env` | 两侧 `--enable-dsa-fp4-indexer` | 基础 [#53424](https://github.com/sgl-project/sglang/pull/53424)（12-10 合入）；自研适配：`patches/patches-fp4idx/`（9 个文件）、`sglang-fp4idx-on-22b626be16.diff`、`README.md` |
| tk | `config/B0bestixpggdf-fp4idx-tk.env` | 无开关 | 自研：`patches/patches-fp4idx-tk/kernels/ops/attention/dsa/fp4_index_hip.py`、`sglang-fp4idx-tk-on-fp4idx.diff` |
| smla | `config/B0bestixpggdf-fp4idx-tk-smla.env` | prefill `SGLANG_SMLA_RAGGED_PREFILL=1` | 自研：`patches/patches-smla/`（`dsa_backend.py`、`triton_sparse_mla.py`，原文件在 `orig-22b626be16/`）、`sglang-smla-ragged-prefill-on-22b626be16.diff` |
| fp4d | `config/B0bestixpggdf-fp4idx-tk-fp4d.env` | decode `SGLANG_HIP_DP_ROUTED_MXFP4_GATHER=1` | 自研：`patches/patches-fp4dispatch/`（4 个文件）、`sglang-fp4dispatch-on-22b626be16.diff`、`README.md` |
| **最佳组合** | **`config/B0bestixpggdf-fp4idx-tk-smla-fp4d.env`** | 以上全部 | — |

## 四、补充说明

- pgg 配置里的 `SGLANG_HIP_DP_FUSED_PAD_GATHER`、`SGLANG_HIP_DP_MASK_PAD_TOPK` 对 GLM 都是空操作（前者只在 DeepSeek-V4 的 `moe_transport` 里调用，后者只在 EP > 1 时起作用，D60），那一步的收益全部来自 #48302。
  **更正（12-17）**：这一步 before / after 同时改了两样：加 #48302，以及 decode `SGLANG_USE_ROCM700A` 从镜像默认的 1 改成 0（MoE gather / 合并从 SUM_LEN 的 RCCL + all-reduce 换成 MAX_LEN 的 aiter all-gather + reduce-scatter，每步约 −2 ms）。两者各自的贡献没有分开测过：旧 recipe 分步是补丁 +1.3%、`ROCM700A=0`（同时 `DRAFT_MOE_FP8=0`）+2.6%；#48302 只在 `ROCM700A=1` 下测过（约 1%），`ROCM700A=0` 下的增量未测，见 `ANALYSIS-48302-ROCM700A.zh-CN.md`。
  **12-17 crusoe 三臂实测（kit 部署，同节点，D71）**：`ROCM700A=0` 单独 +6.1% / +8.1% / +6.1%（三台节点），decode 单步省 3.4–6.5 ms，正确性通过；MAX_LEN 下 #48302 吞吐 −1.6% / −0.9%（噪声内），单步省 0.4–2.0 ms。这一步的收益主要来自 `ROCM700A=0`。
- 测过但没有收益、未采用：W=125k、tk2 的 CTA 预算、prefill 分块 4096、MTP K4、PP 层划分、decode aiter sparse MLA；aiter / tilelang 作为 prefill 后端、`--pp-async-batch-depth 2` 依据历史记录排除（D43 / D44 / D65 / D66）。
- 上游状态（12-17 查询）：已合入的只有 #53424；#47897、#47872、#52629、#50938、Mooncake #5584 仍为 OPEN；#48302 于 12-18 关闭（吞吐测不出收益，D72），这一步的收益靠 decode 设 `SGLANG_USE_ROCM700A=0`，不需要这个 PR。自研的 dfp8、fp4idx 的 PD / HiCache 适配、tk、smla、fp4d 还是 patch 状态，尚未提 PR。
- 已知问题：decode 偶发 GPU 越界断言（约 20 次计分里 3 次，线索见 D68 / D69）；高并发下 decode KV 顶满后 retract 时 GPU OOM（C152，D51）。
