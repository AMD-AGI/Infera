# 四个上游 vLLM PR 的原理讲解（#71125、#71277、#71278、#69616）

写给第一次接触这部分代码的读者。先讲 4 个 PR 共用的背景（第 0 章），再逐个讲 PR（第 1–4 章），最后用一张图说明它们的关系（第 5 章）。
数字都以 GLM-5.2 为例。各 PR 的状态和验证细节见 `REVIEW.zh-CN.md` §11，PR 描述原文见 `../upstream-validate/`。

---

## 第 0 章：背景知识

### 0.1 MoE 是什么

普通模型里，每个 token 都要过同一个前馈网络（FFN）。MoE（Mixture of Experts，混合专家）把一个 FFN 换成很多个小 FFN，每个小 FFN 叫一个"专家"。每个 token 只选其中几个专家来算：

```
                 ┌─ 专家 0
                 ├─ 专家 1
token ─> 路由器 ─┼─ ...         路由器给每个 token 挑 8 个专家（topk=8）
（6144 维）      ├─ 专家 255     结果 = 8 个专家输出的加权和
                 └─ 共享专家     每个 token 都要算的那个专家（"shared expert"）
```

GLM-5.2：一共 78 层，其中 75 层是 MoE 层；每层 256 个路由专家加 1 个共享专家；每个 token 选 8 个路由专家；hidden size = 6144。

路由器对每个 token 输出两样东西：

- `topk_ids`：选中了哪 8 个专家，例如 `[3, 17, 42, ...]`；
- `topk_weights`：这 8 个专家各自的权重。

### 0.2 多卡怎么分工：DP、TP、EP、PP

| 名词 | 含义 | 类比 |
|---|---|---|
| **DP**（数据并行） | 每张卡处理不同的请求，权重各放一份 | 4 个窗口，各自接待各自的客人 |
| **TP**（张量并行） | 一个矩阵切成几块，每张卡算一块，算完再合并 | 一道大题几个人分着算 |
| **EP**（专家并行） | 256 个专家分给几张卡，每张卡只放一部分完整的专家 | 每个窗口只会几项业务 |
| **PP**（流水线并行） | 按层切，每张卡放连续的几十层 | 流水线上的几道工序 |

下面以 recipe（Infera #256）的实际配置为准，数字取自 GLM-5.2 的 `config.json` 和 recipe 的引擎参数。

#### 0.2.1 GLM-5.2 的结构

```
输入 token ─> embedding（词表 154,880 × 6144）
   ├─ 第 0–2 层：attention + 普通 FFN（dense，中间维 12,288）
   ├─ 第 3–77 层（75 层）：attention + MoE
   │     attention：MLA + DSA 稀疏注意力（64 个头，q_lora 2048，kv_lora 512，每个 token 只看 indexer 选出的 2,048 个历史 token）
   │     MoE：路由器 + 256 个路由专家（每个专家中间维 2,048）+ 1 个共享专家，每个 token 选 8 个路由专家
   ├─ 第 78 层：MTP 草稿层（结构同 MoE 层，用来一次猜后面几个 token；它的专家是 BF16）
   └─ LM head（6144 × 154,880）─> 下一个 token 的概率
hidden size = 6144（每个 token 在层与层之间传的向量长度）
```

一个 MoE 专家就是一个小 FFN：`6144 ─(gate/up)→ 2×2048 ─(激活)→ 2048 ─(down)→ 6144`。

#### 0.2.2 P4D4：prefill 和 decode 分开部署（PD 分离）

recipe 是一台 8 卡机器，4 张卡做 prefill，4 张卡做 decode。KV cache 由 Mooncake 从 prefill 卡传到 decode 卡：

```
            ┌──────────── prefill（GPU 0–3）────────────┐         ┌──────────── decode（GPU 4–7）─────────────┐
请求 ──路由─>│ 一个引擎，PP4 × TP1（流水线并行）            │ ─KV──> │ 4 个引擎副本，DP4 × TP1（数据并行）         │──> 输出
            │ GPU0：第 0–19 层   GPU1：第 20–39 层          │ Mooncake│ 每张卡各自服务一批请求，MoE 层跨 4 卡协作   │
            │ GPU2：第 40–59 层  GPU3：第 60–77 层          │         │                                              │
            └──────────────────────────────────────────────┘         └──────────────────────────────────────────────┘
```

- **prefill（`--pipeline-parallel-size 4`）**：按层切成 4 段，每张卡放完整的 20 层左右（包括这些层的全部 256 个专家），
  卡与卡之间只传一段段的 hidden state。**prefill 的 MoE 层没有跨卡通信**，所以这 4 个 PR 都不影响 prefill。
- **decode（`--data-parallel-size 4 --tensor-parallel-size 1`，没有 `--enable-expert-parallel`）**：4 张卡各自接一部分请求。
  下面讲的都是 decode。

#### 0.2.3 decode 每一层的权重和激活怎么切

以一个 decode 步为例：4 张卡各服务 26 个请求，开 MTP 时每个请求每步要验证 4 个 token，所以每张卡每步 104 个 token，4 张卡合计 416 个。

| 部分 | 权重怎么放 | 激活（每张卡） | 跨卡通信 |
|---|---|---|---|
| embedding、LM head | 每张卡一份完整的 | 自己的 104 个 token | 无 |
| attention（含 indexer） | 每张卡一份完整的 | 自己的 104 个 token，KV cache 只存自己的请求 | 无 |
| 第 0–2 层 dense FFN | 每张卡一份完整的 | 自己的 104 个 token | 无 |
| **第 3–77 层 MoE** | **每个专家（含共享专家）沿中间维切成 4 份，每张卡放 256 个专家各自的 1/4（中间维 2048 → 512）**；路由器每张卡一份 | **全部 416 个 token** | **进 MoE 前 all-gather，出 MoE 后 reduce-scatter** |
| MTP 草稿层（第 78 层）的 eh_proj、attention | 每张卡一份完整的（草稿层自己的 KV cache，DSA indexer 保持 FP8，见 #72480） | 自己的 token | 无 |
| **MTP 草稿层的 MoE** | **和目标层一样切 4 份**（专家是 BF16，用 `AiterUnquantizedExperts`） | 全部 4 张卡的 token | **all-gather + reduce-scatter**，每跑一次草稿就一组 |
| 草稿层的 embedding、LM head | 和目标模型共用同一份 | — | 无 |

MoE 层这样切，是因为 vLLM 在 DP > 1 又没开 EP 时，会把 MoE 当成 "TP = DP × TP = 4" 来切（`FusedMoEParallelConfig.make` 里的
`flatten_tp_across_dp_and_pcp`；启动日志："Detected DP deployment with no --enable-expert-parallel. Falling back to AllGather+ReduceScatter
dispatch/combine"）。attention 是各算各的（DP），MoE 是 4 卡合起来算（TP）。

一个 MoE 层里数据怎么流动：

```
                 GPU4            GPU5            GPU6            GPU7
attention 输出   x0[104×6144]    x1[104×6144]    x2[104×6144]    x3[104×6144]
路由（本地算）   ids0/w0[104×8]  ids1/w1         ids2/w2         ids3/w3

① all-gather（dispatch）：每张卡拿到全部 416 个 token 的 x、ids、w
                 X[416×6144]     X[416×6144]     X[416×6144]     X[416×6144]

② 每张卡对全部 416 个 token、各自选中的 8 个专家，用自己那 1/4 的中间维计算：
   X ─(gate/up 的 1/4：6144→2×512)→ 激活 ─(down 的 1/4：512→6144)→ 部分和 P_r[416×6144]
   真正的结果 = P_4 + P_5 + P_6 + P_7（中间维切开了，down 投影的结果要四份相加）

③ reduce-scatter（combine）：四份部分和相加，每张卡只拿回自己那 104 行
                 y0[104×6144]    y1[104×6144]    y2[104×6144]    y3[104×6144]
```

**一个 decode 步里，MoE 通信一共发生多少次**（MTP 草稿 k 个 token；验证时用 k=3，recipe 用 k=4）：

```
一个 decode 步
├─ 目标模型前向（验证）：每个请求 1+k 个 token（例：每卡 26 请求 × 4 = 104）
│    └─ 75 个 MoE 层，每层一组 all-gather + reduce-scatter            → 75 组
└─ 草稿层前向 k 次（猜下一步的 k 个 token）
     ├─ 第 1 次 = draft extend（vLLM 代码里叫 draft prefill，`_prefill`）：
     │    对验证批次的全部 1+k 个位置再跑一遍草稿层（被拒绝的位置也跑，保持形状固定、能进 CUDA graph），
     │    把本步新确认的 token 写进草稿层的 KV cache，并采样出第 1 个草稿 token。每卡 104 个 token，4 卡合计 416 个
     └─ 第 2…k 次 = draft decode（`_multi_step_decode`）：每个请求 1 个 token（每卡 26 个，4 卡合计 104 个）
          └─ 每次 1 个 MoE 层，一组 all-gather + reduce-scatter     → 共 k 组
合计每步 75 + k 组。#71277 / #71278 不作用在草稿层上：草稿层的专家是 BF16，不是 MXFP4。
draft extend 的 416 个 token 落在 #71277 的 129–2048 窗口里，但专家类型不满足；draft decode 的 104 个 token 本身也低于 129。
draft extend 和 draft decode 都各有自己的 CUDA graph（启动日志里的 "Capturing prefill CUDA graphs" 就是 draft extend 的），
每个请求的 token 数相同（uniform），所以 #71125 对两者都生效。
开 EP 时，草稿层的融合共享专家同样会被标记错（#69616）。
```

这和普通 TP 的 "FFN 后 all-reduce" 是同一个道理；只是每张卡只需要自己 token 的结果，所以用 reduce-scatter 代替 all-reduce，
省掉不需要的那 3/4。

每个 MoE 层每张卡要发出的数据（每个 token）：

| 通信 | 不开 #71277 | 开 #71277 |
|---|---|---|
| all-gather：hidden | 6144 × 2 B = 12,288 B（BF16） | 3,072 + 192 = 3,264 B（MXFP4 + scale） |
| all-gather：ids + weights | 9 × 4 + 9 × 4 = 72 B（第 9 列是融合进来的共享专家，见第 4 章） | 同左 |
| reduce-scatter：部分和 | 12,288 B（BF16） | 同左 |

#### 0.2.4 为什么不用 EP + all-to-all

你记得的没错：大规模 EP 通常用 all-to-all（DeepEP、MoRI 这类 kernel）。三种做法对比如下：

| 做法 | 专家怎么放 | 一个 token 怎么走 | vLLM 里怎么开 |
|---|---|---|---|
| **A. TP-MoE + AG/RS（recipe 用的）** | 每个专家切成 4 份，每卡 1/4 | 发给所有卡；每卡算所有专家的 1/4；RS 相加 | DP>1 且不开 EP（默认） |
| B. EP + AG/RS | 每卡放 64 个完整专家 | 发给所有卡；每卡只算落在自己身上的专家；RS 相加 | `--enable-expert-parallel`（all2all 后端默认仍是 AG/RS） |
| C. EP + all-to-all | 每卡放 64 个完整专家 | 只发给"它选中的专家所在的卡"；算完再按原路发回 | `--enable-expert-parallel --all2all-backend mori`（或 DeepEP） |

all-to-all 的优势是"只发给需要的卡"。专家分散在很多卡、很多节点上时，一个 token 只命中其中少数几张卡，这样能省下大量带宽。
但在我们这台单机 4 卡的 decode 上，这个优势几乎不存在：

- **一个 token 几乎会命中每张卡。** 每卡 64 个专家，token 选 8 个，某张卡一个都没被选中的概率约为 (192/256)^8 ≈ 10%，
  平均要发给 3.6 张卡（其中一张是自己）。all-to-all 发出的数据量和 all-gather 基本一样，还要多做 token 重排和元数据交换。
- **负载更均衡。** A 方式每张卡都算所有被选中专家的 1/4，工作量天然相等；B、C 方式下，热门专家所在的卡会更忙，一步的时间由最慢的卡决定。
- **能用上更快的路径。** A 方式可以用 AITER 的融合共享专家，也可以在 FULL CUDA graph 里用 AITER 自定义 AG/RS（第 1 章）；
  MoRI 不支持融合共享专家（会直接断言拒绝）。
- **实测**（11-18，`vllm-decode-trackA-20261118/README.zh-CN.md` §3.2，GLM-5.2 DP4 MTP3，长上下文 decode 每步 p50）：

  | 配置 | 每步 |
  |---|---|
  | A：非 EP，加 aiter AG/RS 等优化（recipe 采用） | **49.77 ms** |
  | B：EP + AG/RS + 融合共享专家（修好 #69616 的 bug 后），同样的优化 | 50.82 ms |
  | B：EP + AG/RS，关闭融合共享专家 | 54.49 ms |
  | C：EP + MoRI all-to-all（修好两处接入问题后） | 54.85 ms（修之前 63.56 ms） |

  所以单机 decode 用的是 A。#69616 的 bug 就是在试 B 的时候发现的：EP + AG/RS + 融合共享专家输出乱码。

多节点、每张卡只放很少专家、或者 batch 很大时，C 才更划算。DSV4.1 那边的大 EP 部署（DP8 + EP）走的就是这类 all-to-all。

### 0.3 vLLM 里这部分代码的结构

```
FusedMoE 层（每个 MoE 层一个）
 └─ modular kernel（FusedMoEKernelModularImpl）  ← modular_kernel.py
     ├─ prepare_finalize：负责通信
     │    MoEPrepareAndFinalizeNaiveDPEPModular  ← naive_dp_ep.py
     │      prepare()  = 量化（可选）+ dispatch（all-gather）
     │      finalize() = combine（reduce-scatter）
     └─ experts：负责计算
          AiterExperts（AMD 的 AITER 融合 MoE kernel） ← rocm_aiter_moe.py

dispatch 的调用链：
prepare() → get_ep_group().dispatch()            ← parallel_state.py（GroupCoordinator）
          → device_communicator.dispatch()        ← cuda_communicator.py（CudaCommunicator）
          → all2all_manager.dispatch()            ← all2all.py（AgRsAll2AllManager）
          → dp_group.all_gatherv([张量列表])        ← cuda_communicator.all_gatherv
               ├─ 条件满足 → AITER 自定义 all-gather（快）
               └─ 否则     → RCCL（AMD 版的 NCCL）
```

### 0.4 CUDA Graph：为什么"捕获时的决定"很重要

decode 每一步要发射几千个 GPU kernel，CPU 一个个发射太慢。CUDA Graph 的做法是把整串 kernel 录下来，之后一次性回放：

```
捕获（启动时，每种 batch 形状录一次）：
  Python 正常执行 → 每个 kernel 被"录"进 graph，不真正执行

回放（运行时，每个 decode 步）：
  graph.replay() → GPU 直接按录好的顺序执行，Python 代码一行都不跑
```

推论：所有 Python 里的 `if` 判断都只在捕获时执行一次。比如"这次 all-gather 用 AITER 还是 RCCL"，捕获时选了哪个，之后每次回放就永远是哪个。

vLLM 的 Model Runner V2 有两种 graph 模式：

- **FULL**：整个前向录成一个 graph。decode 用这个。
- **PIECEWISE**：分段录，中间夹着 eager（不录、直接执行）的部分。

**uniform batch**：batch 里每个请求的 token 数一样。纯 decode 步就是这样：每个请求 1 个 token，开了 MTP 则是 1+3 个。

---

## 第 1 章：#71125，让 AITER 快速通信重新生效

### 1.1 背景：#48247 加过一个快速通道

RCCL 是通用的通信库，每次调用的固定开销不小。AMD 的 AITER 库提供了一个**自定义 all-gather / reduce-scatter**：通过 GPU 之间的 P2P 显存直接读写，一个 kernel 就做完，小消息时快很多。

但它有使用条件：各卡的数据量必须相同，而且必须在 FULL graph 里。所以 #48247 加了一个判断：

```python
# cuda_communicator.py: _can_use_aiter_ag_rs()（#48247 原来的写法）
if ctx.cudagraph_runtime_mode != FULL:  return False
bd = ctx.batch_descriptor
return bd is not None and bd.uniform        # ← 关键：要求 batch_descriptor.uniform
```

### 1.2 Bug：换成 Model Runner V2 之后，这个条件永远不成立

| | Model Runner V1（已删除） | Model Runner V2（现在） |
|---|---|---|
| uniform 记在哪 | `batch_descriptor.uniform` | `BatchExecutionDescriptor.uniform_token_count` |
| FULL 捕获时 forward context 里的 `batch_descriptor` | 有，并且标了 uniform | **没有**（是 None） |

结果是 `bd is None`，判断永远返回 False，所以捕获时永远选 RCCL，快速通道从未被录进 graph。也就是说，所有在 ROCm 上开 DP 的 MoE 模型，都悄悄损失了这部分性能。

### 1.3 修法

在捕获 FULL graph 时，额外标记一下"这次捕获的是 uniform batch"，让通信层能读到：

```
CudaGraphManager.capture()                         ← cudagraph_utils.py
  for desc in 要捕获的形状:
      with torch.cuda.graph(...),
           full_cudagraph_capture(uniform = desc.uniform_token_count is not None):   ← 新增
          forward(FULL)
              └─ ... → all_gatherv
                    └─ _can_use_aiter_ag_rs():
                          return capturing_uniform_full_cudagraph()   ← 改为读这个标记
```

- `forward_context.py`：新增 `full_cudagraph_capture()`，在捕获期间设一个标记；`capturing_uniform_full_cudagraph()` 用来读它。
- 标记用模块全局变量，没用 ContextVar，因为 DBO（双 micro-batch）会在别的线程里跑捕获，ContextVar 跨线程看不到。

效果：纯 decode 的 FULL graph 录进的是 AITER 快速通道；prefill 和混合 batch 仍然走 RCCL，和 #48247 的设计意图一致。

### 1.4 为什么不放进模型目录

这个判断发生在 graph 捕获和通信层，模型代码根本走不到；而 #48247 本来就对所有模型生效。修在公共代码里，所有 DP 的 MoE 模型都受益。

### 1.5 数据

| 模型 | 部署 | 效果 |
|---|---|---|
| GLM-5.2 | DP4 + MTP | 长上下文 decode 每步 −2.4% / −3.3% |
| DeepSeek-V3（交叉验证） | DP8 × TP1（官方 recipe） | 1k/1k c128：TPOT −10.6%，吞吐 +9.2% |

两个模型的 GSM8K 都没有变化。日志里出现 `Using AITER custom AG/RS` 说明生效了。

---

## 第 2 章：#71277，先压缩再传输（MXFP4 dispatch）

### 2.1 MXFP4 是什么

MXFP4 是一种 4 bit 的浮点格式：每 32 个数共用一个 8 bit 的缩放因子（e8m0 scale），每个数本身只占 4 bit。

```
BF16：  [x0 x1 x2 ... x31]  每个 16 bit = 64 字节
MXFP4： [scale]（1 字节）+ [x0 ... x31]（每个 4 bit = 16 字节）= 17 字节
```

GLM-5.2-MXFP4 的专家权重是 MXFP4，计算时激活值（token 的 hidden state）也要先量化成 MXFP4，才能和权重相乘（W4A4）。

### 2.2 原来的流程浪费在哪

```
原来：每卡 BF16 hidden ──all-gather(BF16)──> 所有 token 的 BF16 ──AITER kernel 内部量化成 MXFP4──> 计算
                         ↑ 每个 token 6144 × 2 = 12,288 字节

#71277：每卡先量化成 MXFP4 ──all-gather(MXFP4)──> 所有 token 的 MXFP4 ──AITER 跳过量化──> 计算
                         ↑ 每个 token 3,072（数值）+ 192（scale）= 3,264 字节，只有原来的 1/3.8
```

为什么结果完全一样？量化是逐行（逐 token）做的，一个 token 的量化结果只取决于它自己。所以"先量化、再 gather"和"先 gather、再量化"得到的字节完全相同。单测在 GPU 上逐字节验证过，和 AITER 内部量化的结果一致。

### 2.3 只在 129–2048 个 token 时启用

AITER 的 MoE kernel 按 token 数选不同实现：

- ≤128 个 token：用只接受 BF16 输入的 kernel，没法吃预量化的数据；
- 129–2048 个 token：用 MXFP4 输入的 kernel，输入已经是 MXFP4 时会跳过量化。

所以只在这个窗口内启用。判断用的是所有卡加起来的 token 数，保证每张卡做出相同的决定，否则 all-gather 两边对不上。

### 2.4 两道开关（12-09 按 reviewer 意见改的，方案 A）

```
条件 1：用户开环境变量 VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1（默认关）
条件 2：模型声明 FusedMoEConfig.allow_mxfp4_dispatch = True
        └─ 目前只有 deepseek_v32/amd/model.py 在 GLM-5.x（model_type="glm_moe_dsa"）时声明
条件 3：experts 是 AITER 的 MXFP4 W4A4 kernel
三个条件都满足才启用
```

- 代码留在公共层，因为它改的是 dispatch 和 AITER kernel 之间的交互，和具体模型无关。
- 模型开关保证没验证过的模型不受影响。这是 reviewer 的担心：改了公共代码，却只在一个模型上测过。

### 2.5 数据

GLM-5.2 decode 每步 −1.9% ~ −3.1%，1k/1k 的 ITL −3.2% ~ −3.8%，精度不变。

---

## 第 3 章：#71278，四次传输合成一次（打包）

### 3.1 问题：一次 dispatch 其实要 gather 4 个张量

#71277 之后，每层 dispatch 要 all-gather 4 个张量：

| 张量 | 每个 token 的大小 |
|---|---|
| MXFP4 数值 | 3,072 B |
| scale | 192 B |
| topk_ids（9 个 int32） | 36 B |
| topk_weights（9 个 float32） | 36 B |

`all_gatherv` 收到 4 个张量的列表时，两条路径的行为不同：

```
走 RCCL：   group_start()  gather1 gather2 gather3 gather4  group_end()
            → 4 个合并成 1 次通信，本来就只有一次开销

走 AITER：  custom_all_gather(1)  custom_all_gather(2)  custom_all_gather(3)  custom_all_gather(4)
            → 4 个独立 kernel，每个都要做一次跨卡同步，开销是 4 倍
```

### 3.2 修法：打包成每个 token 一行

```
一个 token 打包成一行（约 3,344 字节）：
[ 3072 B 数值 | 192 B scale | 36 B ids | 36 B weights | 补齐到 16 的倍数 ]
          ↓ 一次 all-gather
所有 token 的行 ──拆包──> 4 个张量（逐字节和原来一样）
```

打包和拆包用两个 Triton kernel，拷贝是逐比特精确的，所以专家拿到的输入和原来完全相同。

### 3.3 关键：它的收益依赖 #71125

只有走 AITER 自定义 all-gather 时才有 4 次同步可省，而 AITER 路径要靠 #71125 才能用上。实测结果：

- 有 #71125 时：decode −1.1% ~ −1.2%；
- 没有 #71125 时：+0.4%，因为全走 RCCL，打包只是白白多了两次拷贝。

### 3.4 两轮 review 改了什么

| 时间 | reviewer 的意见 | 修改 |
|---|---|---|
| 12-09（私下） | 打包路径 `return` 得太早，跳过了 #69616 在 `prepare()` 末尾加的修正 | 打包改成在原来 dispatch 的位置进行，之后的步骤两条路径共用 |
| 12-10 | ① 只有真走 AITER 时才该打包；② 不要直接取通信层内部的 manager | 新增 `get_ep_group().dispatch_packed(打包函数, token 数)`：由通信层判断这次 gather 会不会逐个张量走 AITER；不会就返回 None，打包函数也不执行 |

12-10 的调用链（与 0.3 节的 dispatch 对应）：

```
prepare()
  └─ get_ep_group().dispatch_packed(pack, num_tokens)      ← GroupCoordinator（parallel_state.py）
       └─ device_communicator.dispatch_packed(...)          ← 基类默认返回 None
            └─ all2all_manager.dispatch_packed(...)          ← 基类默认返回 None；AgRsAll2AllManager 实现
                 ├─ dp_group.device_communicator.all_gatherv_is_per_tensor(sizes)
                 │     CUDA：各卡 token 数相同时传 None，再问 _can_use_aiter_ag_rs()（与 all_gatherv 同一条件）
                 ├─ False → 返回 None（不调用 pack）→ prepare() 走原来的 4 个张量 dispatch
                 └─ True  → all_gatherv(pack())，一次 gather
```

---

## 第 4 章：#69616，共享专家被算错的 bug

### 4.1 什么是"融合共享专家"

共享专家每个 token 都要算。AITER 有个优化：把共享专家当成第 257 个专家，直接拼到 topk 里，这样一个 kernel 就能把路由专家和共享专家一起算完。

```
topk_ids:  [ 3, 17, 42, 88, 101, 150, 200, 255 | 256 ]
             └────── 8 个路由专家 ──────────┘   └ 共享专家（第 9 列）
```

### 4.2 开 EP 时，每个 token 的共享专家只能有一张卡算

开 EP 后，每张卡都有一份共享专家。如果每张卡都算，结果相加后就成了 N 倍。所以 AITER 用一个规则做标记：

```
第 i 行 token 的第 9 列：
    i % ep_size == 本卡编号  →  写真实 id 256（这张卡负责算）
    否则                     →  写屏蔽值（不算）
```

当所有卡上的 token 都相同时（TP+EP），这个规则正确，每个 token 恰好被一张卡算一次。

### 4.3 Bug：DP 的 all-gather 把标记搬错了

DP 下每张卡的 token 不同。标记是在 all-gather 之前按本卡的局部行号打的，gather 之后行号变了，标记却跟着 token 原样搬了过来：

```
EP=2，两张卡，每卡 2 个 token

gather 前（按局部行号打标记）：
  rank0: a0（行0，0%2==0 → 真实）   a1（行1 → 屏蔽）
  rank1: b0（行0，0%2≠1  → 屏蔽）   b1（行1，1%2==1 → 真实）

all-gather 后，两张卡看到的都是：
  [ a0:真实, a1:屏蔽, b0:屏蔽, b1:真实 ]

结果：
  rank0 算 a0、b1 的共享专家；rank1 也算 a0、b1 的共享专家
  → a0、b1 被算了 2 次（reduce-scatter 再把两份相加 → 数值翻倍）
  → a1、b0 一次都没算（缺了共享专家）
```

所以模型输出乱码。GLM-5.2 和 DeepSeek-V3 的 GSM8K 都接近 0 分。

### 4.4 修法

gather 之后，按 gather 后的全局行号重新打标记：

```
gather 后的行号：  a0=0   a1=1   b0=2   b1=3
rank0（j%2==0）：  a0 真实、b0 真实
rank1（j%2==1）：  a1 真实、b1 真实
→ 每个 token 恰好被一张卡算一次 ✓
```

代码就是 `naive_dp_ep.py` 的 `prepare()` 在 dispatch 之后调用 `localize_fused_shared_expert_ids()`，重写第 9 列。

### 4.5 影响和数据

影响 DeepSeek V3/R1、Kimi、GLM-5.x 这类开融合共享专家的模型，在 DP + EP + AG/RS 下都会出错：

| | smoke | GSM8K |
|---|---|---|
| main（GLM-5.2） | 0/5，乱码 | 跑不完（输出失控） |
| 修复后（GLM-5.2） | 5/5 | 0.968 |
| main（DeepSeek-V3） | 0/5 | 0.002 |
| 修复后（DeepSeek-V3） | 5/5 | 0.94 |

我们的 recipe 在 decode 时不开 EP，所以不受影响。这是在研究共享专家时顺手发现的上游 bug。

---

## 第 5 章：四个 PR 的关系

```
每个 MoE 层的 dispatch：

 [量化]──────>[gather 哪几个张量]──────>[用什么通信]──────>[gather 之后]
 #71277：       #71278：                  #71125：            #69616：
 先量化成       4 个张量打包成 1 个        让 AITER 快速        修正共享专家
 MXFP4，        （只在走 AITER 时）        all-gather 重新      的标记
 字节数 ÷3.8                               在 FULL graph 里     （正确性）
                                           生效

依赖关系：
 #71278 叠在 #71277 上（代码依赖），收益依赖 #71125
 #69616 和 #71278 改的是同一个 prepare()，现在合入顺序随意
 #71125、#69616 彼此独立
```

| PR | 类型 | 一句话总结 |
|---|---|---|
| #71125 | 修性能回归 | AITER 快速通信在 Model Runner V2 下从未生效，现在恢复了 |
| #71277 | 可选优化 | 先压缩再传输，传输量降到 1/3.8，只对 GLM-5.x 开放 |
| #71278 | 可选优化 | 4 次传输合成 1 次，只在走 AITER 通信时才做 |
| #69616 | 修正确性 | DP+EP 下共享专家被算 2 次或 0 次，导致输出乱码 |
