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


### 0.5 naive_dp_ep 是什么，以及同级别的其他 dispatch/combine 实现

`naive_dp_ep.py` 是 vLLM 里 MoE dispatch/combine 的一种实现：

- **naive（朴素）**：不看路由结果，**每张卡把自己的全部 token 发给所有卡**（all-gather），算完用 reduce-scatter 合并并送回原卡。
  反面是"按路由发送"（routed all-to-all）：一个 token 只发给它选中的专家所在的卡。
- **dp_ep**：DP>1 时使用，开不开 EP 都走这条路。不开 EP（recipe）时每卡用 1/4 的专家中间维算全部 token；开 EP 时每卡只算落在自己专家上的部分。

用户可见的名字是 `--all2all-backend allgather_reducescatter`。早期叫 `"naive"`，现在这个名字已废弃，传入会被自动改成 `allgather_reducescatter`，
只有文件名保留了旧叫法。它是 **`auto` 的默认结果**（不满足 NVLink 单边通信条件时都选它），ROCm 上默认一律是它。
文件里有两个类：`...NaiveDPEPModular`（先路由，再传 topk_ids/weights；recipe 用这个）和 `...NaiveDPEPMonolithic`（传 router logits，在接收卡上再路由）。

同级别的实现都在 `vllm/model_executor/layers/fused_moe/prepare_finalize/`，由 `--all2all-backend` 选择：

| 文件 | `--all2all-backend` | 通信方式 | 适用场景 |
|---|---|---|---|
| `no_dp_ep.py` | 不涉及，DP=1 时使用 | **不做 dispatch**，每张卡本来就有全部 token | 纯 TP（如 TP8），MoE 后做 TP all-reduce |
| **`naive_dp_ep.py`** | `allgather_reducescatter`（`auto` 默认） | **all-gather + reduce-scatter**，不按路由 | DP>1，单机、卡数少；**recipe** |
| `alltoall_batched.py` | `alltoall_batched` | 按路由的 all-to-all，PyTorch `all_to_all_single`，固定容量 | 不依赖专用库的 EP 参考实现 |
| `deepep_ht.py` | `deepep_high_throughput` | DeepEP 高吞吐 all-to-all（NVLink + RDMA） | NVIDIA 多机 EP，大 batch / prefill |
| `deepep_ll.py` | `deepep_low_latency` | DeepEP 低延迟 all-to-all（dispatch 可传 FP8） | NVIDIA 多机 EP，decode |
| `deepep_v2.py` | `deepep_v2` | DeepEP v2 统一接口 | NVIDIA |
| `mori.py` / `mori_epv2.py` | `mori` / `mori_high_throughput` / `mori_low_latency` | **AMD MoRI** all-to-all（支持 FP4 / MXFP8 dispatch，#59596、#61962） | **ROCm 上的 EP**；11-18 单机实测不如 naive 快 |
| `flashinfer_nvlink_one_sided.py` / `two_sided.py` | `flashinfer_nvlink_one_sided` / `two_sided` | FlashInfer NVLink all-to-all | NVIDIA 单机 EP；满足条件时 `auto` 选它 |
| `nixl_ep.py` | `nixl_ep` | NIXL EP kernel | NVIDIA 多机 |
| `mooncake_ep.py` | `mooncake_ep` | Mooncake EP 后端 | 多机 EP |
| `moonep.py` | `moonep` | Moonshot MoonEP（BF16 验证版） | 实验性质 |
| `passthrough.py` | `passthrough` | prepare/finalize 不通信，专家 kernel 自己负责 EP 通信 | 自带通信的专家实现 |
| `batched.py` | 不单独作为后端 | 把 token 重排成"按专家分批"的格式，不涉及通信 | 给需要这种格式的 kernel 用 |

总结：单机、DP、卡数少时 naive（AG/RS）最简单，还能用上 AITER 融合共享专家和 AITER 自定义 AG/RS；多机、大 EP 时 DeepEP、MoRI 这类按路由的
all-to-all 更省带宽。ROCm 上实际可选的基本只有 naive 和 MoRI，GLM-5.2 单机 decode 实测 naive 更快（49.77 ms 对 54.85 ms，见 0.2.4）。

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


### 1.6 为什么 AITER 自定义 AG/RS 要求"各卡数据量相同"和"在 FULL graph 里"

**AITER 自定义通信的工作方式**（`aiter/dist/device_communicators/custom_all_reduce.py`，v0.1.29）：它不经过 RCCL，而是让每张卡的 kernel
通过 xGMI 直接读写其他卡的显存（P2P），再用一块共享的"信号缓冲区"做跨卡同步。要直接读别的卡的显存，前提是对方的缓冲区地址已经通过
IPC（`hipIpcGetMemHandle`）共享给了所有卡，即"注册"过。输入有两种处理方式：

| 方式 | 做法 | 什么时候用 |
|---|---|---|
| registered（零拷贝） | 捕获 CUDA graph 时记下每次通信用到的输入地址；捕获结束后（`capture()` 退出时的 `flush_graph_buffers`）所有卡交换这些地址的 IPC 句柄。回放时对方直接读原始输入 | 只在 graph 捕获里可行，因为只有那时输入地址才固定下来、能提前交换 |
| unregistered（拷贝） | 先把输入拷进一块启动时就注册好的输入池（input pool），对方再从池里读 | eager 也能用，代价是多一次拷贝，而且受池大小限制 |

**"各卡数据量相同"是 API 层面的硬限制。** vLLM 用的 `custom_all_gather(inp)` 只接收本卡的一个张量，输出形状固定为 `卡数 × 本卡行数`
（`_allgather_out_shape`），没有"每张卡各有多少行"这个参数，所以只能处理各卡行数相同的情况。DP 下 eager 步骤里各卡 token 数通常不同
（`sizes` 不是 None），只能交给支持不等长的 RCCL `all_gatherv`。FULL graph 是按 DP 对齐后的相同 token 数捕获的，正好满足这个条件。

**"在 FULL graph 里"是 vLLM 的选择（#48247），不是 AITER 的硬限制。** AITER 在 eager 下也能走拷贝路径。#48247 只在"FULL graph + uniform batch"
里启用，原因有三：

1. **收益集中在 decode。** decode 每步每层的通信量很小，RCCL 的固定开销占比大；零拷贝的自定义 kernel 在这里收益最大。
   prefill / 混合步的消息大、本来就是 eager，CPU 发射开销盖过了这点差别。#48247 原文：只在 uniform batch 上启用，"Mixed batches still use NCCL/RCCL"。
2. **零拷贝需要固定地址。** 只有 graph 捕获时才能提前交换输入地址；eager 只能走多一次拷贝的路径。
3. **所有卡必须同时走同一条路。** 自定义通信靠共享信号同步，只要有一张卡走 AITER、另一张走 RCCL，就会互相等待而卡死。
   FULL graph 在捕获时一次性决定，而且所有卡捕获的形状相同，决定一定一致；回放时不再执行 Python，不会出现分歧。

PIECEWISE 也被排除，因为通信可能落在分段之间的 eager 部分，或者各卡大小不同。

**一个和 #71278 直接相关的发现。** #48247 写的是 "AITER doesn't have a grouped AG"，但 AITER 现在有 `custom_all_gatherv(inps, sizes)`：
**一次 kernel 启动、一次跨卡同步，最多收 4 个张量，还支持各卡行数不同**，eager 下也可以走拷贝路径。这正是 #71278 想达到的效果，
而且不需要在 vLLM 里写 pack/unpack 的 Triton kernel。vLLM 的 `all_gatherv` 目前没有用它，仍是对列表里每个张量各调一次 `custom_all_gather`。
11-18 在 BF16 hidden 的情况下测过一次：`allgatherv<4>` 48.0 µs，比分开调用（34.5 + 2 × 4.8 = 44.1 µs）还慢。
换成 MXFP4 之后行宽变了，需要重新测量。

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


### 2.6 理论依据与参考：为什么只量化 dispatch 的 hidden states

| 通信 | 每 token 字节 | #71277 是否处理 | 原因 |
|---|---|---|---|
| all-gather：hidden states | 12,288 B（BF16） | ✅ 改成 MXFP4（3,264 B） | **不引入任何新误差**（见下） |
| all-gather：topk_ids | 36 B（9 个 int32） | ❌ | 整数编号，没有量化可言；可改成 int16 / uint8 省字节，不涉及精度 |
| all-gather：topk_weights | 36 B（9 个 FP32） | ❌ | 量化会改变结果，且只占约 0.3% 的字节 |
| reduce-scatter：部分和 | 12,288 B（BF16） | ❌ | 量化**一定引入新误差**（见下） |

**dispatch 为什么无损。** 关键不是"量化后误差小"，而是**这次量化本来就要做，只是挪了位置**：

1. checkpoint 规定专家是 W4A4，第 1 个 GEMM 的输入必须动态量化成 MXFP4。原来由 AITER kernel 在 gather 之后做。
2. MXFP4 每 32 个数共用一个 scale，6144 是 32 的倍数，所以一组永远在同一行（同一个 token）内，量化逐行独立：
   `Q(拼接(x0, x1, x2, x3)) = 拼接(Q(x0), Q(x1), Q(x2), Q(x3))`。all-gather 就是"拼接"，所以先量化再 gather 和先 gather 再量化，字节完全相同。
3. 单测在 GPU 上逐字节验证过（M = 129–2048，与 AITER 的 `fused_dynamic_mxfp4_quant_moe_sort` 一致）。

**reduce-scatter 为什么不能照搬。** 它做的是相加，量化和加法不能交换：`Q(P0+P1+P2+P3) ≠ Q(P0)+Q(P1)+Q(P2)+Q(P3)`；而且 combine 之后直接以 BF16
加回残差，后面没有"本来就要做"的量化。在这里量化是新的有损操作，误差会在 75 层里累积，必须按新量化方案做精度评估。
（工作树 `upstream/vllm-up-fp8comb` 有一个 "Opt-in FP8 combine for the all-gather/reduce-scatter all2all backend" 的实验分支，结果尚未整理。）

**参考：**

| 参考 | 关系 |
|---|---|
| DeepSeek-V3 技术报告（arXiv 2412.19437）"低精度通信" | 把 MoE up-projection 前的激活量化成 FP8 再 dispatch，combine 保持 BF16 以保证精度——**dispatch 量化、combine 不量化**，与我们一致 |
| DeepEP | 低延迟模式 dispatch 传 FP8，combine 传 BF16 |
| OCP Microscaling (MX) Formats 规范 v1.0 | 定义 MXFP4（每 32 个元素一个 e8m0 scale）；"逐行量化、与拼接可交换"由此推出 |
| vLLM 已有做法 | ① `naive_dp_ep.py` 的 `_quantize_and_setup_dispatch`：FP8 / NVFP4 等不延迟量化的专家**本来就先量化再 dispatch**，只有 AITER 延迟量化（`defer_input_quant=True`）才传 BF16；② MoRI 的 FP4 dispatch（#59596）、MXFP8 dispatch（#61962） |
| 有损 reduce 的参考 | vLLM `VLLM_ROCM_QUICK_REDUCE_QUANTIZATION`（AITER / QuickReduce 的量化 all-reduce），默认关闭、需主动打开；做 combine 量化应按这一类设计和验证 |

**来历：** v0.34 调优时（GLM 挖掘文档 G25 "FP4 dispatch"）发现 AITER 在 gather 之后才量化，参照 MoRI FP4 dispatch 和 vLLM 的"先量化再 dispatch"，
搬到了 naive AG/RS 路径上，当时 A/B +0.6%。

**还能继续挖的空间：** ids 改 uint8 / int16、weights 改 BF16（每 token 72 B → 约 27 B，dispatch 的 1–2%，适合和 #71278 一起做）；
combine 改 FP8 / MXFP8（有损，需完整精度评估）；combine 的 reduce 与后续 RMSNorm 融合（无损，省 kernel 和读写）。

### 2.7 拆开 AITER 的"量化 + 排序"融合，会不会增加开销

AITER 融合 MoE 在专家 GEMM 之前有一个准备 kernel `fused_dynamic_mxfp4_quant_moe_sort`，把两件事放在一起做：
① BF16 → MXFP4 量化；② 按"每个 token 分到哪些专家"重排 scale。之后才是专家 GEMM，GEMM 从显存读已经量化好的 MXFP4。
**所以默认流程里量化本来就不在 GEMM 里**，#71277 没有拆掉任何 GEMM 融合。

```
默认（gather 后量化）：
  all-gather BF16（416 行 × 12,288 B）
  → fused_dynamic_mxfp4_quant_moe_sort（416 行量化 + 排序，1 个 kernel）→ stage1 GEMM ...

#71277（gather 前量化）：
  per_1x32 量化（只对本卡 104 行，1 个 kernel）
  → all-gather MXFP4（416 行 × 3,264 B）
  → mxfp4_moe_sort_fwd（只排序 scale，1 个 kernel）→ stage1 GEMM ...
```

| | 默认 | #71277 |
|---|---|---|
| GEMM 之前的 kernel 数 | 1 个（融合） | 2 个 → **多 1 次启动** |
| 量化计算量 | 每卡都量化全部 416 行（4 卡做了 4 份重复工作） | 每卡只量化自己的 104 行，**1/4** |
| all-gather 字节 | ≈ 5.1 MB | ≈ 1.4 MB，**1/3.8** |
| 专家 GEMM | 读同样的 MXFP4 | 同左 |

代价是每层多一次 kernel 启动、量化和排序不能共用一次读写；decode 在 CUDA graph 里回放，没有 CPU 发射开销，代价在几 µs 量级。
token 少时（topk 9 时 ≤227 行）AITER 自己也不用融合 kernel，而是拆成量化 + 排序两步，所以拆开的流程本身就是 AITER 的正常路径之一。

**净效果：** 端到端 A/B（只差 #71277 开关）每步 −1.9% ~ −3.1%，多次方向一致，多出来的启动已包含在内。
**尚未做：** kernel 级拆分（通信省多少、量化从 416 行降到 104 行省多少、单独排序和多一次启动花多少），需要用 profiler 抓开关前后的 decode trace 对比。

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
| #69616 | 修正确性 | DP+EP 下共享专家被算 2 次或 0 次，导致输出乱码（**12-14 已合入**） |

---

## 第 6 章：每部分的精度，以及在哪里做量化 / 精度转换

### 6.1 三个来源决定了每部分的精度

| 来源 | 内容 |
|---|---|
| ① checkpoint（`GLM-5.2-MXFP4`，Quark 量化） | 全局规则：权重 MXFP4（FP4 e2m1 + 每 32 个一个 e8m0 scale，静态），激活 MXFP4（每 32 个一组，**运行时动态**量化）。**排除**（保持 BF16）：lm_head、第 0–2 层 dense FFN、所有 attention 投影（q_a / q_b / kv_a / kv_b / o）、indexer（wq_b / wk / weights_proj）、路由器 `mlp.gate`、整个第 78 层（MTP 草稿层）。所以 checkpoint 里只有**第 3–77 层的路由专家和共享专家**是 MXFP4 |
| ② recipe 的 `--quantization-config`（加载时在线量化） | 第 0–77 层的 `fused_qkv_a_proj`（q_a 和 kv_a 合并）、`q_b_proj`、`o_proj`、`indexer.wq_b`，以及第 0–2 层 dense FFN 的 `gate_up_proj` / `down_proj` → **`fp8_per_channel`**：权重在加载时从 BF16 量化成 FP8（每个输出通道一个 scale），激活在运行时动态量化成 FP8（每个 token 一个 scale）。忽略：第 78 层及以后、`kv_b_proj`、路由器 |
| ③ 引擎参数 | `--kv-cache-dtype fp8_e4m3`（KV cache FP8）；`--attention-config '{"indexer_kv_dtype":"mxfp4"}'`（indexer K cache MXFP4，#61985） |

### 6.2 精度地图（decode；prefill 的权重和量化规则相同）

`→` 表示发生了精度转换。

```
token id ─> embedding [BF16] ─> hidden [BF16]
│
├─ 第 0–2 层
│   attention（同下）
│   dense FFN：激活 BF16 →(每 token 动态量化) FP8 ─> GEMM（权重 FP8 per-channel，②）─> 输出 BF16
│
├─ 第 3–77 层（75 层）
│   ┌ attention（每卡完整权重）
│   │   fused_qkv_a_proj：激活 BF16 → FP8（动态）× 权重 FP8（②）─> BF16
│   │   q_b_proj：同上（②）
│   │   kv_b_proj：权重 BF16（MLA 的吸收矩阵）
│   │   attention 的 query：BF16 → FP8（`fused_q`，因为 KV cache 是 FP8）
│   │   KV cache 写入：BF16 → FP8 e4m3（③）；sparse MLA kernel 读 FP8
│   │   indexer（只有 21 个目标层有，其余层复用别层选出的 token）：
│   │     wq_b 权重 FP8（②）；wk / weights_proj 权重 BF16
│   │     indexer query：BF16 → MXFP4（#61985；默认是 FP8）
│   │     indexer K cache 写入：BF16 → MXFP4（#61985，每 token 68 B；默认 FP8 是 132 B）
│   │   o_proj：激活 BF16 → FP8 × 权重 FP8（②）─> BF16
│   └ MoE
│       路由器：权重 BF16 ─> topk_ids [int32]、topk_weights [FP32]
│       dispatch（all-gather）：
│         默认：传 BF16 hidden（每 token 12,288 B）
│         #71277：先在本卡 BF16 → MXFP4（`quantize_mxfp4_for_dispatch`，每 token 3,264 B），再传 MXFP4
│         #71278：把 MXFP4 数值、scale、ids、weights 按字节打包成一行再传（不改变任何精度）
│       专家计算（AITER 融合 MoE，权重 MXFP4，①）：
│         第 1 个 GEMM 的输入：BF16 → MXFP4（AITER kernel 内部的 `fused_dynamic_mxfp4_quant_moe_sort`；
│                                  若 #71277 已经量化过，则跳过这一步，直接用传过来的 MXFP4）
│         gate/up GEMM ─> 激活函数 ─> 中间结果 → MXFP4（AITER 内部）─> down GEMM ─> 部分和 BF16
│       combine（reduce-scatter）：BF16 部分和相加，还给各卡
│
├─ 第 78 层 MTP 草稿层（①② 都不量化，全 BF16）
│   eh_proj、attention 投影、专家（`AiterUnquantizedExperts`）都是 BF16
│   KV cache 仍是 FP8（③ 对所有层生效）
│   indexer K cache：#61985 默认也会变成 MXFP4；recipe 用 #72480 / fork#12 让草稿层保持 FP8（InferenceX 要求草稿保持发布精度）
│
└─ 最后的 norm ─> lm_head [BF16]（和草稿层共用）─> logits ─> 采样
```

### 6.3 汇总：哪里改变了精度、由谁引入

| 位置 | 转换 | 权重 / 激活 / 缓存 | 由谁引入 |
|---|---|---|---|
| 路由专家、共享专家（第 3–77 层） | 权重 MXFP4 | 权重（离线，静态） | checkpoint ① |
| MoE 第 1 个 GEMM 的输入 | BF16 → MXFP4 | 激活（运行时动态） | checkpoint ① 的规则，默认由 AITER kernel 在 gather 之后做 |
| 同上，提前到 gather 之前 | BF16 → MXFP4 | 激活 | **#71277**（只改位置，字节完全一样） |
| MoE dispatch 的打包 | 不改精度，只改传输格式 | — | **#71278** |
| attention 投影、indexer wq_b、前 3 层 dense FFN | 权重 BF16 → FP8 per-channel | 权重（加载时，在线） | recipe ② |
| 上面这些层的输入 | BF16 → FP8 per-token | 激活（运行时动态） | recipe ② |
| attention 的 query | BF16 → FP8 | 激活 | KV cache 为 FP8 时的 vLLM 默认行为 |
| KV cache | BF16 → FP8 e4m3 | 缓存 | 引擎参数 ③ |
| indexer query、indexer K cache（目标层） | BF16 → MXFP4（默认 FP8） | 激活 / 缓存 | **#61985** |
| indexer K cache（MTP 草稿层） | 保持 FP8 | 缓存 | **#72480 / fork#12** |
| prefill → decode 的 KV 传输 | 不转换，按 FP8 KV / MXFP4 indexer K 原样传 | — | Mooncake（两边格式必须一致，所以 #72480 对 prefill、decode 用同一规则） |

#71125、#69616、#58710、#69540、#68845、#60909 都不涉及精度。

---

## 第 7 章：recipe 依赖的其他 PR

recipe 镜像（Infera #256）在 nightly de7cf7f8 上按 `deploy/docker/patches/vllm_glm52/series.txt` 打 11 个补丁，Mooncake 打 3 个。

### 7.1 状态（12-25 查）

| 补丁 | 上游 PR | 状态 |
|---|---|---|
| MXFP4 indexer K cache | [#61985](https://github.com/vllm-project/vllm/pull/61985)（whx-sjtu） | open，**12-21 转为 ready for review**，已 rebase、无冲突，`ready`；CI 全过（#112270）；还没有人 review，差 1 个 approve |
| 草稿层 indexer 保持 FP8 | [#72480](https://github.com/vllm-project/vllm/pull/72480)（我们） | open，draft，**有冲突**（`needs-rebase`）；叠在 #61985 的旧提交上，#61985 12-21 已重写成一个提交，需要我们 rebase；12-10 之后没有动静 |
| 去掉 `seq_lens` 的 D2H 同步 | [#58710](https://github.com/vllm-project/vllm/pull/58710)（NickLucche） | open，**12-21 dllehr-amd 解了冲突并 approve**，`ready`；CI 12-21 通过（#112135），但之后又合了 main，当前 head 还没跑 CI（7.4.6） |
| CPU KV 层 LRU 去掉堆重建 | [#69540](https://github.com/vllm-project/vllm/pull/69540) | **已合入**（11-30），v0.35.0 已包含 |
| CPU 命中区间合并 | [#68845](https://github.com/vllm-project/vllm/pull/68845) | **已合入**（12-03），v0.35.0 不含 |
| 融合共享专家 DP+EP 修复 | [#69616](https://github.com/vllm-project/vllm/pull/69616)（我们） | **已合入**（12-14，shen-shanshan 合入），v0.35.0 不含 |
| AITER AG/RS 在 FULL graph 里生效 | [#71125](https://github.com/vllm-project/vllm/pull/71125)（我们） | open，`ready`，无冲突；没有 approve，12-18 请了 njhill（CUDA graph 部分）和 khluu、Harry-Chen（`.buildkite` 部分），没有回复；CI #111617 只挂 CPU-Qwen4Exp Model Tests（12-18 时 main 上也挂） |
| 锁页主机缓冲按精确大小分配 | [#60909](https://github.com/vllm-project/vllm/pull/60909)（lobo235） | open，仍是 **CHANGES_REQUESTED**（Etelis，12-12）；作者 12-14、12-21 两轮都已改完，12-23 解了冲突，等 Etelis 重新 review。CPU KV 层那一半拆给了 [#69254](https://github.com/vllm-project/vllm/pull/69254)（open，**12-25 改了设计，不再覆盖我们的 PP4 配置**，见 7.7） |
| MoE dispatch 前量化成 MXFP4 | [#71277](https://github.com/vllm-project/vllm/pull/71277)（我们） | open，已 approve（shen-shanshan，12-09），冲突 12-17 已解；12-17 Fangzhou-Ai 开了 auto-merge。还差：`.buildkite` 的 CI owner approve（12-18 请了 khluu、Harry-Chen，没有回复）、当前 head 的 CI（上次 #111777 通过，之后又合了 main）。Copilot 的 3 条测试意见未回复，重写的测试在本地（`0a51b892`），未 push |
| MoE dispatch 打包 | [#71278](https://github.com/vllm-project/vllm/pull/71278)（我们） | open，`ready`；12-17 已 push 第二轮 review 的改动并解了冲突，CI 全过（#111654）；没有 approve，等 shen-shanshan 再看，也需要 `.buildkite` 的 CI owner approve；叠在 #71277 上，要等它先合 |
| DSA indexer decode 的 Triton top-k | 不提上游（fork#17） | 只在 AgentX 这类长且长度差异大的上下文上有收益 |
| Mooncake：写入时优先用目标卡本地的网卡 | [Mooncake#4540](https://github.com/kvcache-ai/Mooncake/pull/4540)（我们） | **已合入**（11-19，在 v0.3.14 之后；还没有包含它的通用正式版） |
| Mooncake：RDMA ACK 超时可配置 | [Mooncake#4541](https://github.com/kvcache-ai/Mooncake/pull/4541)（我们） | **已合入**（11-26；同上） |
| Mooncake：v0.3.14 上编译 #4540 需要的 include | — | 换到包含 #4540 的 Mooncake 版本后去掉 |

**合入条件**【main 的 ruleset】：至少 1 个 approve；改了 `.buildkite/**` 的还要 CI owner 团队 approve；必过检查是 DCO、pre-commit、pre-run-check 和 `buildkite/ci/pr`，都看当前 head。
所以 mergify 每次把 main 合进分支后，`buildkite/ci/pr` 都要重新跑一次才能合入（#58710、#71277 现在就缺这一项）。

**下次重建镜像时**【12-25，对 main `4294943e` 用 `git apply --check` 检查】：

- 可以去掉：#69540、#68845、#69616（用 12-14 之后的 nightly；只用 v0.35.0 的话，后两个还要带）；
- 要换成新版：`61985-mxfp4-indexer-kcache-glm5.diff` 已不能应用，改用 #61985 现在的 diff（能直接应用，fork#12 能直接叠在上面）；
- 能直接沿用：fork#11（#58710）；
- 要重新 rebase：fork#14（#60909 带 KV 层的版本），已不能应用（`cpu/gpu_worker.py` 在 main 上已经没有了）；
- 没有检查：#71125、#71277、#71278 和 fork#17 的补丁；
- 3 个 Mooncake 补丁：换到包含 #4540、#4541 的 Mooncake 后去掉。最新的通用正式版仍是 v0.3.14（11-03），两个都不含（`npu-v0.3.14.post1` 只含 #4540），现在只能从 main 编译。

### 7.2 #61985：MXFP4 indexer K cache

**背景：DSA 稀疏注意力。** GLM-5.2 每层 attention 不看全部历史 token，而是先用一个轻量的 **indexer** 给所有历史 token 打分，
只挑分数最高的 2,048 个做真正的 MLA attention。indexer 也有自己的 K cache：每个历史 token 存一个 128 维的 key。

```
新 token 的 indexer query ─┐
                           ├─> 和所有历史 token 的 indexer key 打分（logits）─> top-2048 ─> 只对这 2,048 个做 MLA attention
indexer K cache（每 token 一个 128 维 key）─┘
```

**改了什么。** 默认 indexer K cache 是 FP8：每 token 128 B 数值 + 4 B scale = 132 B。#61985 在 gfx950 上改成 MXFP4：
64 B 数值 + 4 B scale = 68 B。indexer query 也改成 MXFP4，打分 kernel 直接吃 MXFP4。

**效果。** decode 卡能多存约 2.9% 的 KV，prefill → decode 的传输字节少约 2.8%。打开方式：`--attention-config '{"indexer_kv_dtype":"mxfp4"}'`。

**实现。** `models/deepseek_v32/amd/rocm.py` 按层判断是否用 MXFP4；复用并修改 #58671（DeepSeek-V4.1，09-29 合入）已有的 `v1/attention/backends/mla/rocm_paged_mxfp4_indexer.py`
（K cache 的分页布局、decode 调度）和对应的打分 / top-k 算子；`fused_q` 在 `index_q_mxfp4` 时把 indexer query 量化成 MXFP4。

**状态（12-25）。** 12-21 作者 rebase 到 main `979bef9d`、压成一个提交（`0ba55e4e`），转为 ready for review；同日 shen-shanshan 加 `ready`，作者 `/ci run`，
12-22 重试 2 个失败的任务后全部通过（head `acdd7d87`）。还没有人 review。PR 写明草稿层单独设精度不在本 PR 里，所以 #72480 仍然需要。
作者在新 head 上的数据【实测，whx-sjtu，GLM-5.3，MI355X TP4，每点一次】：KV cache token 数 +3.1%；128K/1K、8 并发的平均 TPOT 41.15 → 40.07 ms（−2.6%）；8K/1K 和 GSM8K（0.904 / 0.901）在波动以内。

### 7.3 #72480（fork#12）：MTP 草稿层的 indexer 保持 FP8

**问题。** #61985 只看全局开关，对 MTP 草稿层也会改成 MXFP4。InferenceX 要求草稿层保持发布时的精度。

**改了什么。** 新增 `AttentionConfig.draft_indexer_kv_dtype`（`"auto"` | `"fp8"`，默认 `"auto"`，即跟随 `indexer_kv_dtype`，保持 #61985 原来的行为）。
设成 `"fp8"` 时，`rocm.py` 判断当前层是不是草稿层：架构是 MTP，或者层号 ≥ 目标模型的层数（GLM-5.2 是第 78 层）。草稿层就保持 FP8。
prefill 和 decode 用同一个规则，所以 Mooncake 握手时比较的每层 KV 格式一致。

**recipe 用法。** `--attention-config '{"indexer_kv_dtype":"mxfp4","draft_indexer_kv_dtype":"fp8"}'`。

**状态（12-25）。** draft，有冲突，head `6c1b42de`（12-07）。分支里带着 #61985 的旧提交，要 rebase 到 #61985 的新 head；#61985 合入后再转 ready。

### 7.4 #58710（fork#11 是它的 rebase 版）：去掉每步一次的 GPU→CPU 同步

一句话：AITER 稀疏 MLA 每步构建元数据时，为了算一个"要不要重建工作分配表"的指纹，把 `seq_lens` 从 GPU 读回 CPU，这一读让异步调度退化成串行。
#58710 的做法：长上下文时用 CPU 上已有的长度上界算指纹，结果和精确值完全相同，于是不再读 GPU。

#### 7.4.1 原理：异步调度为什么怕一次 `.cpu()`

vLLM 的一步分两半：CPU 准备（调度、拼 batch、构建 attention 元数据、发射 CUDA graph），GPU 执行。
异步调度让 CPU 在 GPU 跑第 N 步时就准备第 N+1 步。v0.34 阶段测量时异步调度是开着的；nightly 上 recipe 没有设这个参数（`async_scheduling` 默认 `None`，由 vLLM 自动决定）【代码：`config/scheduler.py`】。

```
异步调度正常时：CPU 一直领先，GPU 不停
CPU: [准备 N+1]               [准备 N+2]               [准备 N+3]
GPU: [======= 执行 N =======][====== 执行 N+1 ======][====== 执行 N+2 ======]
```

把 GPU 张量读到 CPU（`.cpu()`、`.item()`、`.tolist()`）是一次阻塞的 D2H 拷贝（ROCm trace 里是 `hipMemcpyWithStream`）。
它在 GPU 队列里排在第 N 步后面，CPU 必须等第 N 步跑完才能拿到数据：

```
准备 N+1 的中途做了一次 seq_lens.cpu()：
CPU: [准备 N+1 前半]······阻塞等待······[后半 + 发射 N+1]
GPU: [======= 执行 N =======]      ←── 空闲 ──→      [====== 执行 N+1 ======]
                            ↑ 第 N 步做完拷贝才完成；CPU 接着做后半，这段时间 GPU 没活干
```

每步都多出一段"CPU 准备后半"的 GPU 空闲，两边从重叠变成串行。

**为什么精确的 `seq_lens` 只在 GPU 上。** 开 MTP 时，第 N 步的草稿被接受了几个，要等 GPU 上的拒绝采样做完才知道。
CPU 准备 N+1 时只能假设"草稿全被接受"，得到一个上界 `seq_lens_cpu_upper_bound`；精确值在 GPU 上。
不开投机解码时，这个上界就是精确值【代码：`v1/attention/backend.py` 里该字段的说明】。

#### 7.4.2 原理：稀疏 MLA 的元数据为什么要 `seq_lens`

GLM-5.2 的 MLA 是稀疏的（7.2 节）：每个 query token 只看 indexer 选出的最多 `topk = 2048` 个历史 token。
所以每个 token 实际参与 attention 的 KV 长度是 `min(可见的历史长度, 2048)`。

AITER 的 persistent MLA decode kernel 需要一张**工作分配表**（`work_meta_data`、`work_indptr`、`reduce_*` 等），说明每个 CU 处理哪些 token 的哪一段 KV。
这张表由 `get_mla_metadata_v1` 在 GPU 上算；它的输入 `paged_kv_indptr`（每个 token 稀疏 KV 长度的前缀和）也是在 GPU 上由 `seq_lens` 算出来的，不需要 CPU 知道长度。

为了不每步都重算这张表，#42982 加了一个**主机侧指纹**：形状没变就跳过 `get_mla_metadata_v1`。简化后的代码【代码：`ROCMAiterMLASparseMetadataBuilder.build()`】：

```python
with gpu_sync_allowed():
    seq_lens_cpu = common_attn_metadata.seq_lens[:num_reqs].cpu().numpy()   # ← 每次 build 一次 D2H
metadata_key = (
    num_tokens, max_query_len, num_heads,
    np.minimum(seq_lens_cpu, topk).tobytes(),                # 截断到 topk 的长度
    np.minimum(seq_lens_cpu - query_lens, topk).tobytes(),   # 截断到 topk 的上下文长度
    query_lens.tobytes(),
)
if metadata_key != self._prev_metadata_key:
    get_mla_metadata_v1(...)                                 # 形状变了才重算分配表
```

也就是说，**这次 D2H 拷贝只是为了算指纹**。`gpu_sync_allowed()` 表示"这是有意的同步"（`VLLM_GPU_SYNC_CHECK` 检查时放行）。
main 上这两行仍在（`rocm_aiter_mla_sparse.py:1188-1189`，main `4294943e`，12-25）。

#### 7.4.3 原理：为什么一个上界就够

关键是 `min(·, topk)`：长度超过 2048 以后，具体是多少不影响指纹。

设 CPU 上界为 U，真实长度为 S，已知 U − slack ≤ S ≤ U（slack 是上界最多多算的 token 数，见 7.4.4）。
如果每个有 query 的请求都满足 `U − query_len − slack ≥ topk`，那么真实上下文 `S − query_len ≥ topk`：
真实值和上界截断后都等于 `topk`；`seq_lens` 比上下文更长，截断后也都等于 `topk`。两种算法得到同一个指纹，所以不用读 GPU。

例子（decode，MTP 3，每个请求本步 4 个 query token，slack = 12，算法见 7.4.4）：

| batch 里的请求 | 上下文上界 U − 4 | 最小值 − 12 ≥ 2048？ | 结果 |
|---|---|---|---|
| A（5 万）、C（12 万） | 50,000 / 120,000 | 是 | 用上界算指纹，不读 GPU |
| A、B（1,500） | 50,000 / 1,500 | 否 | B 截断后的值取决于真实长度，退回 `.cpu()` |

AgentX 的上下文绝大多数远长于 2,048，所以 decode 几乎总是前一种情况。不开投机解码时 slack = 0，上界就是精确值，总可以用。

**不改数值。** 指纹相同时，走上界和走精确值的后续行为完全一样（同样复用或同样重算分配表），输出逐位不变【代码推理】。

#### 7.4.4 实现：改了哪些代码

只改 `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py`（加测试共 +130 / −3）【代码：PR diff】：

1. `__init__` 里算余量 slack：

   ```python
   self._seq_lens_ub_slack = (
       2 * spec_config.num_speculative_tokens * vllm_config.max_concurrent_batches
       if spec_config is not None else 0
   )
   ```

   代码注释：余量要覆盖所有在途 batch 的"待修正的拒绝"和"起草步"，两者各最多 `num_speculative_tokens` 个，所以是 2 × 草稿数 × 在途 batch 数。
   `max_concurrent_batches` 在异步调度时是 PP 大小 + `async_scheduling_depth` − 1【代码：`config/vllm.py`】。
   recipe 的 decode：PP 1、depth 默认 2 → 在途 2 个 batch；MTP 3 时 slack = 2 × 3 × 2 = 12，MTP 4 时 16【推算，假设异步调度打开】。
2. 新函数 `_metadata_key_seq_lens(common_attn_metadata, query_lens)` 决定指纹用哪种长度：
   - 没有 query 的行（padding）不影响分配表，统一记 0；整批都是 padding 时直接返回全 0，不读 GPU；
   - 有上界时：若 slack = 0，或"最短的上下文上界 − slack ≥ topk"，直接返回上界；
   - 否则退回原来的 `with gpu_sync_allowed(): seq_lens[:num_reqs].cpu()`。
3. `build()` 里原来的两行 `.cpu()` 换成调用这个函数，指纹的其余部分不变。

没有改的：分配表仍在 GPU 上算；指纹变化时照常重算；开投机解码且 batch 里有短上下文请求时仍然同步。

新测试：`test_persistent_metadata_key_from_upper_bound`（5 组 slack / 上界偏移 × 有无 padding 行，检查是否发生 D2H、指纹是否和精确值相同）、
`test_metadata_key_without_queries_does_not_sync`。

**v0.34 上还有另一处同步。** v0.34 上指纹变化、重算分配表之后还有一次 `synchronize()`（#47404 加的），#66400（11-09 合入）已在 main 上去掉，de7cf7f8 上也没有了
（`PATCHES.md` 第 7 条）。所以在 nightly 上，#58710 处理的是剩下的唯一一处。

#### 7.4.5 数据

| 谁测的 | 环境 | 测的是什么 | 结果 |
|---|---|---|---|
| 作者 NickLucche | 只有 CPU（去掉平台限制、打桩） | 单测 | 7 个通过；关掉上界路径时两个"不同步"的用例失败。PR 写明作者没有 ROCm 硬件，需要别人在硬件上验证 |
| 我们（v0.34 阶段） | 1 台 MI355X，GLM-5.2-MXFP4 P4D4（prefill TP1 × PP4，decode DP4，MTP 3，吞吐用合成接受长度 2.99），AgentX 104 会话（上下文 1 万–95 万 token）、3600 s | v0.34.0 + 我们自己的 sync skip 覆盖层（**同时去掉了上面那处 `synchronize()`**，余量固定为 32），前后各一次 | 见下表 |
| yuzhouo7（12-10，PR 评论） | 8 × MI308X（gfx942），GLM-5.3、FP8 KV、TP8、MTP 5 | **他们自己的变体**（同样的饱和判断，只用于纯 decode batch，另外复用 `paged_kv_indptr`），不是本 PR 的 diff | 见下 |
| 我们（12-01） | nightly de7cf7f8 + fork#11 | 单测 | 不带补丁 74 过 / 9 挂（挂的是新用例），带补丁 83 / 83 过；没有单独做性能 A/B（AgentX 端到端已包含）【REVIEW §10】 |

**我们 v0.34 阶段的测量**【实测，我们，各一次；`llying/vllm-pd-opt-20261123/README.zh-CN.md` 0.01–0.02 节、`COMMENT-vllm-58710.md`（留言稿，未发）】：

| | 补丁前（a0） | 补丁后（a1） |
|---|---|---|
| decode GPU 忙碌率（4 个 rank 的 trace） | 83–92% | 99.7% |
| 每步 GPU 空闲 | 4–8 ms | 约 0.15 ms |
| 每步阻塞的 `hipMemcpyWithStream` | 4 次 | 0 |
| 发射 graph 时 CPU 领先 GPU（p50） | 0.06 ms | 76 ms |
| 吞吐（tok/s/GPU） | 45,337 | 49,476（+9.1%） |
| TTFT 均值 | 6.56 s | 4.60 s |
| ITL p50 | 16.9 ms | 16.3 ms |

- 为什么每步 4 次：v0.34 上 MTP 3 的起草器在每个起草步都重新构建这个 backend 的元数据，一步 = 目标模型 1 次 + 起草 3 次 = 4 次 `build()`、4 次拷贝。
- 补丁前 py-spy 看到 decode worker 93% 的采样停在 `seq_lens[:num_reqs].cpu()` 这一行；补丁后 worker 在等下一步的调度，瓶颈回到 GPU。
- **注意**：+9.1% 是两处同步一起去掉的效果。nightly 上只剩 #58710 这一处，它单独的收益**没有测**。

**yuzhouo7 的 gfx942 数据**【实测，yuzhouo7，PR 评论】：在长上下文 decode 里，95% 的这类同步（73,992 次中的 70,128 次）发生在"每个请求都已超过 topk"的步，
也就是可以跳过的步（他们的提示词都 ≥ 8K，所以这不代表混合负载的比例）。同一次开机 A → B → A：

| 场景 | 每步耗时 A → B |
|---|---|
| batch 1，8K 提示 | 19.0 → 17.5 ms（−8.0%） |
| 8 并发，8K | 33.0 → 32.2 ms（−2.4%） |
| 8 并发，64K | 36.9 → 35.4 ms（−4.0%；测量窗口短，作者说仅供参考） |

#### 7.4.6 PR 状态（12-25 查）

| 项 | 状态 |
|---|---|
| 状态 | open，非 draft；label `rocm`、`ready`；无冲突 |
| review | **已 approve**（dllehr-amd，12-21） |
| CI | #112135 在 `5ad0c96e` 上通过（12-21）；当前 head 还没有 `buildkite/ci/pr` 结果，这是必过检查，要重新 `/ci run` |
| head | `3c3cba78`（12-24，mergify 合 main） |

经过：

- 09-25 提出。它是 NVIDIA 版 #58684（同一作者，09-27 合入）的 ROCm 对应。
- 10-08 dllehr-amd（AMD）提了 3 条意见：① 只按 `num_speculative_tokens` 留余量，不够覆盖多个在途 batch，建议改成 `2 × num_spec × max_concurrent_batches`；
  ② 没有任何 query 时直接返回；③ 没有 query 的行归零。10-12 作者全部采纳（"余量大了会更常退回 D2H，但能保证正确"），force-push。
- 10-25 作者 `/ci run`，机器人先把 main 合进分支（得到 head `6331e45c`）。
- 11-09 再次冲突：同一天 #66400 合入，它新加的测试 `test_build_skips_metadata_aiter_ignores` 断言"persistent 元数据构建会读设备上的 `seq_lens`"，和本 PR 正好相反。
- 12-01 我们留言：附 MI355X 上的正确性结果（GSM8K 0.97，MTP 接受长度门禁通过），说明测试冲突怎么解，请作者 rebase，请 dllehr-amd 再看。没有回复。
- 12-10 yuzhouo7（#69254 的作者）贴了上面的 gfx942 数据帮助推动，并表示 rebase 后愿意在 MI308X 上跑 PR 分支。没有回复。
- 12-21 dllehr-amd 直接在 PR 分支上合了 main，解了测试冲突和新的 pre-commit 规则，然后 approve（"g2g as long as it passes CI"）、加 `ready`、`/ci run`，CI 通过。
- 12-22 到 12-24 mergify 每天把 main 合进分支一次，之后没有人再触发 CI，也没有合入。

#### 7.4.7 和 recipe 的关系

- recipe 带的 `58710-rebased-seq-lens-sync-skip.diff` = fork#11（llying-001/vllm#11，draft）= 本目录 `patches/vllm/llying-001-11-58710-rebased-de7cf7f8.diff`。
- **fork#11 相对上游 PR 差在哪**【12-25 比对 head `3c3cba78`】：`vllm/` 下的代码相同，只差行号和一处 docstring 的反引号。#66400 加的测试 `test_build_skips_metadata_aiter_ignores`
  解法不同：它原来断言 `bool(host_reads) == uses_persistent`（用 persistent 元数据就会读设备）；fork#11 改成 `assert not host_reads`，上游 12-21 保留断言，改为在测试里不给上界（`seq_lens_cpu_upper_bound=None`）。
  镜像只应用 `vllm/` 下的文件（`series.txt` 的规则），所以镜像里的代码就是上游 PR 的代码。
- 生效位置：decode（MTP + 异步调度 + 长上下文）。prefill 端没有分析，也没有测。
- 换新 nightly 时：#58710 合入之前**不能去掉**。fork#11 的 diff 截至 12-25 仍能直接应用到 main。
- 后续：不用再拿 fork#11 另开 PR 了；只差在当前 head 上重跑 CI，然后合入。

### 7.5 #69540：CPU KV 层的 LRU 淘汰不再整堆重建（已合入）

一句话：CPU KV 层满了要按 LRU 淘汰旧 chunk。原来的最小堆隔一段时间要把所有可淘汰 chunk 重建一遍，chunk 到百万量级时调度器线程每次卡零点几秒到几秒。
#69540 换成一个不需要重建的有序索引，淘汰顺序完全不变。
CPU KV 层的整体结构、主机内存的问题见 `patches/CPU-KV-HOST-MEMORY.zh-CN.md`（第 2 节；本 PR 在第 5 节 A 组）。

#### 7.5.1 原理：CPU KV 层和 LRU 淘汰

prefill 的 `OffloadingConnector` 把算好的 KV 按 chunk 存进主机内存（recipe：1.9 TB，`CPUOffloadingSpec`，`eviction_policy=lru`），新请求前缀命中时再搬回 GPU。
一个 chunk 就是一个 GPU block（`blocks_per_chunk` 默认 1），recipe 里是 64 个 token（`--block-size 64`）【代码：`offloading/config.py:107`】。

层满了，存新 chunk 之前要先淘汰旧的。这件事在调度器线程里做：`CPUOffloadingManager` 调 `LRUCachePolicy.evict(n, protected)`。
正在拷贝的 chunk（引用计数 > 0）不可淘汰，不在候选里。

LRU 用一个 **rank** 表示新旧：rank 越小越旧，越先淘汰【代码：de7cf7f8 `vllm/v1/kv_offload/cpu/policies/lru.py`】：

- rank 是二元组 `(大号, 小号)`，大号来自全局递增的计数器 `_next_rank`；
- 请求结束（`on_request_finished`）时，把它用过的所有 chunk 按"尾部先、头部后"的顺序重新编号（`_update_recency`），所以同一个请求里尾部比头部先被淘汰，公共前缀留得更久；
- 请求进行中（`on_request_access`）给临时 rank `(请求号, −位置)`；
- 有 retention lease 的 chunk（#70026，11-26 合入）排在没有 lease 的后面。完整的排序键是 `(retained, rank, key)`，最小的先淘汰。

例子：

```
可淘汰 chunk：a(3)  b(5)  c(9)  d(12)          括号里是 rank 的大号
请求 R 结束，它用过 a（头部）、b（尾部）→ 尾部先编号：b → 13，a → 14
新顺序：c(9) < d(12) < b(13) < a(14)
evict(2) → 淘汰 c、d
```

#### 7.5.2 旧实现：懒删除的最小堆，以及整堆重建

旧代码把可淘汰 chunk 放在 `heapq` 最小堆 `_heap` 里，元素是 `(retained, rank, key)`。堆不支持"改某个元素的值"，所以改 rank 用**懒删除**：

- 直接 push 一个新元素，旧元素留在堆里作废；
- `evict` 弹出元素时用 `_is_current` 检查它是否还有效（还可淘汰，rank 和 retained 都和当前一致），作废的直接丢掉。

代价是作废元素越积越多，所以有两处**整堆重建**：遍历全部可淘汰 chunk，重新建元组、`heapify`，耗时和可淘汰 chunk 数 E 成正比。

1. `_maybe_compact_heap`：堆长度 ≥ 2E 时重建（`mark_evictable`、`evict`、lease 变化之后都会检查）；
2. `_update_heap`：一次要改 rank 的 chunk 数 ≥ max(64, E/4) 时直接重建（代码注释：这时线性重建比逐个 push 便宜）。

```
E = 几十万到几百万个可淘汰 chunk
_rebuild_heap():  [(retained, rank, key) for key in 全部可淘汰 chunk]  →  heapify
                  纯 Python，E 个元组；期间调度器线程停住
```

PR 概述说每次 0.5–2 s；作者 200 万 chunk 的回放里最长约 3 s（7.5.4）。
调度器线程停住时，新请求不能准入，下一步不能调度，GPU 出现空闲间隙。
长会话的请求结束时，一次要给上千个 chunk 发新 rank（10 万 token 约 1,560 个 64-token chunk），每个都 push 一个新元素；作废元素攒到和有效元素一样多（堆长 ≥ 2E）就重建一次。
作者的服务测试里，每小时重建 54 次（7.5.4）。

#### 7.5.3 新实现：每个 key 只有一份的有序索引

【代码：PR diff，`lru.py`；main 上这几个类后来被 #74033 原样移到 `cpu/policies/eviction_index.py`】

- 按 retention 分成两个索引：`self._indexes = (没有 lease 的, 有 lease 的)`；`_evictable` 从 `set` 改成 `dict[key → retained]`，记住 key 在哪个索引里。
- 每个 `_EvictionIndex` 由两部分组成：
  - `tail`：`OrderedDict[key → rank]`。新 rank 比索引里所有 rank 都大时，直接追加到末尾，O(1)。
    `on_request_finished` 发的新 rank 都来自递增计数器，所以都走这里；
  - `sorted_entries`（`_SortedEntries`）：放不能追加到末尾的条目（例如请求进行中的临时 rank）。
    它是"分段的有序列表"：若干个有序子列表加上每段的最大值；插入和删除先二分找段、再在段内二分，段长超过 1,024（2 × `_SUBLIST_LOAD`）就一分为二。
- 改 rank = 先 `discard` 旧条目（从 `tail` 删是 O(1)；从有序列表删是两次二分），再 `add` 新条目。
  **索引里每个 key 只有一份**，没有作废元素，也就不需要重建。
- `evict(n)`：先遍历没有 lease 的索引、再遍历有 lease 的；每个索引内部用 `heapq.merge(sorted_entries, tail)` 把两部分按 `(rank, key)` 归并成升序，
  跳过 `protected`，凑够 n 个就停。凑不够时返回 `None`，不改任何状态。

```
一个 _EvictionIndex（某一个 retention 类别）
  sorted_entries: [(2,a) (4,b) … ≤1024 个] [ … ] [ … ]   ← 分段有序，二分插入 / 删除
  tail:           (13,x) (14,y) (15,z) …                  ← 只在末尾追加，O(1)
  淘汰顺序 = merge(sorted_entries, tail)，严格按 (rank, key) 升序
```

**为什么淘汰顺序和原来完全一样。** 旧堆每次弹出的是有效元素里 `(retained, rank, key)` 最小的；
新实现先按 `(rank, key)` 升序遍历 retained = False 的全部，再遍历 retained = True 的全部，这正是 `(retained, rank, key)` 的字典序（False < True）。
key 唯一，不会并列；`protected` 两边都跳过。
PR 的差分测试把同一串随机操作（存、访问、钉住 / 解钉、lease 变化、淘汰、请求结束）同时喂给旧堆实现和新实现，每一步都比对淘汰结果和状态。

**一处修正。** 中间一个版本 `evict(-1, …)` 会淘汰 1 个 chunk；最终版 n ≤ 0 时返回空，和旧堆一致，并加了回归测试（提交 `fc0d568a`）。

**代价。** 每次更新都要维护有序结构，所以 `complete_store`、`prepare_load` 的总 CPU 时间变多（作者 200 万 chunk 回放：3.82 → 7.47 s、3.62 → 5.94 s）；
但策略的总 CPU 时间下降，秒级停顿消失（见下）。

#### 7.5.4 数据

**作者 dorado269 的 CPU 回放**【实测，dorado269，PR 描述】：同一串操作喂给新旧实现，每步的淘汰和存储结果都相同。

| 回放 | 指标 | 旧（堆） | 新（索引） |
|---|---|---|---|
| 200 万 chunk、7,000 个请求（rebase 后） | `on_request_finished` 最长 | 3.008 s | 0.289 s（1/10.4） |
| 同上 | `complete_load` 最长 | 3.077 s | 0.109 s（1/28.2） |
| 同上 | 策略总 CPU 时间 | 86.5 s | 55.5 s（−35.8%） |
| 50 万 chunk、2,000 个请求（rebase 前） | `prepare_store` 最长 | 0.475 s | 0.053 s |
| 同上 | `on_request_finished` 最长 | 0.472 s | 0.052 s |
| 同上 | 策略总 CPU 时间 | 11.1 s | 8.2 s（−26.1%） |

**作者的 MI355X 服务 A/B**【实测，dorado269】：TP4 / EP4，带滑窗注意力的大 MoE 模型，agentic 多轮 trace，58 个并发会话，1 小时计分，CPU 层 1,024 GiB，同一节点。

| | `prepare_store` 最长 | `on_request_finished` 最长 | 每小时重建 | ≥ 0.5 s 的 GPU 空闲间隙（每小时合计） | 吞吐（相对堆） |
|---|---|---|---|---|---|
| 堆（main） | 2.90 s | 2.87 s | 54 次，共 110.6 s | 183.8 s | 1.000 |
| 本 PR（3 次） | 0.68 s | 0.81 s | 0 | 65.0 / 101.8 / 91.4 s | 1.041 / 1.014 / 1.031 |

作者的结论：三次均值比堆的 6 次均值高 2.1%，在这个负载约 4% 的波动以内，不算作吞吐收益。

**我们**【实测，我们，v0.34 阶段，各一次；`llying/vllm-pd-opt-20261123/README.zh-CN.md` 11-26 的 a41 条】：#69540 和 #68845 一起作为覆盖层，叠在当时最好的配置上：
吞吐 58,901 → 59,070 tok/s/GPU（+0.3%，节点间波动以内），TTFT 均值 2.26 → 2.13 s、p90 4.07 → 3.73 s，prefill 排队约 0.56–0.70 → 0.34 s。
#69540 没有单独测，我们也没有统计自己的重建次数。

**我们的规模。** v0.34 笔记按每个 chunk 约 3.5 MB 估算，1.9 TB 约 50 万个 chunk【推算】，和作者 50 万 chunk 的回放同一量级：
旧实现单次最长约 0.5 s，新实现约 0.05 s【推算，按作者回放类比】。

#### 7.5.5 PR 状态

**已合入**：11-30 12:24 UTC，shen-shanshan approve（没有文字意见）、加 `ready` 后合入，合入提交 `b3655725`。

经过：11-24 提出 → 11-26 #70026（有 retention lease 的 chunk 后淘汰）合入后冲突 → 11-27 作者 rebase，把两类 retention 的排序并进索引 →
11-30 再 rebase 到 main `1b9e16f8`（head `fc0d568a`，作者注明改动和 `f4966668` 相同）并 `/ci run` → 当天合入。PR 页面上没有逐行的 review 意见。

合入之后：#74033（Huxc2020，12-17 orozery 合入）把 `_SortedEntries`、`EvictionIndex` 原样移到 `cpu/policies/eviction_index.py`，不改行为；
#73611（同一作者，12-17 合入）把同样的索引用到 ARC 策略。recipe 用 LRU，和 ARC 无关。

#### 7.5.6 和 recipe 的关系

- `69540-cpu-lru-no-heap-compaction.diff` 是 11-27 的 `gh pr diff`（head `f4966668`），和 PR 现在（合入版 `fc0d568a`）的 diff 逐字节相同（12-18 比对）。
  所以镜像里的 `lru.py` 就是合入的版本。
- de7cf7f8（11-27）不含它；11-30 之后的 nightly 都含。**换新 nightly 时去掉这个补丁**（代码已在，补丁会应用失败）。
- 只影响 prefill（只有 prefill 有 CPU 层），不改数值，和主机内存怎么分配无关（`CPU-KV-HOST-MEMORY.zh-CN.md` 第 5 节把它归在 A 组"簿记开销"）。

### 7.6 #68845：CPU 命中的相邻区间合并后再统计来源（已合入）

一句话：请求命中 CPU 层后，调度器要统计"命中的 token 各来自哪一层"。原来每个 chunk 生成两个端点再排序、扫描；
#68845 先把首尾相接、来自同一层的 chunk 合成一段，端点从 2N 个降到 2 个，结果不变。
**它不改加载本身**：加载任务本来就是每个请求一个。本节旧版写的"合并成一次加载"不准确（`CPU-KV-HOST-MEMORY.zh-CN.md` 第 5 节 A 组里的同一说法也应按本节理解）。

这里的"层"指存储层级（tier：GPU、主机内存、对端、磁盘），不是模型层。CPU KV 层的整体结构见 `patches/CPU-KV-HOST-MEMORY.zh-CN.md` 第 2 节。

#### 7.6.1 原理：一次 CPU 命中在调度器里怎么变成加载任务

prefill 调度器准入一个新请求时，`OffloadingConnector` 的调度器侧（`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py`）做这几步【代码】：

```
① get_num_new_matched_tokens()     按 block hash 查 CPU 层：前缀里有多少 token 在 CPU 层（"外部命中"）
② 核心调度器给这些 token 分配 GPU block
③ update_state_after_alloc()        对每个 KV cache group、每个要加载的 chunk：
                                      · key 加进 keys_to_load
                                      · 记一条 (起点 token, 终点 token, key) 到 req_status.load_key_ranges
                                    然后 manager.prepare_load(keys) 钉住这些 chunk，
                                    为整个请求生成【一个】TransferJob（源：CPU chunk，目的：GPU block）
④ get_external_cache_hit_sources()  统计命中的 token 各来自哪一层（给按来源的缓存命中指标用）
⑤ build_connector_meta()            把本步所有 load job 发给 worker，worker 用 DMA 拷贝
```

加载任务每个请求只有一个，但 ③、④ 都是**逐 chunk 的 Python 循环**。recipe 一个 chunk 是 64 个 token，10 万 token 的命中在每个 group 里约 1,560 个 chunk【推算】。
Python 里每处理一个 chunk 都要建元组、查字典、调函数；按作者 140K 命中的数据，#68845 在 ④ 里省掉的部分每个 chunk 约 1 µs（8,750 个 chunk 省了约 9 ms）【推算】，
几千个 chunk 就是毫秒级。这些都在调度器线程的准入路径上。

④ 由核心调度器在准入时调用（`v1/core/sched/scheduler.py`），条件是统计打开（`collect_stats` 为真才会创建 `connector_prefix_cache_stats`）。
recipe 没有加 `--disable-log-stats`，所以每个有 CPU 命中的请求准入时都会跑一次【代码】。
prefill 用的是 `MultiConnector`，它把这个调用转给实际负责加载的子 connector，也就是 `OffloadingConnector`【代码：de7cf7f8 `multi_connector.py:539`】。

#### 7.6.2 原理：命中来源怎么统计（扫描线）

输入是 `load_key_ranges` 里每个 chunk 的 `[lo, hi)` 和它的来源层；输出是 `{来源: token 数}`，总和必须等于命中的 token 数。规则【代码：函数的 docstring】：

- 先把区间裁到这次接受的命中窗口 `[start, end)`；
- 不同 group 的区间会重叠（同一段 token 在每个 group 里各有一个 chunk）；重叠处记为**最外层**
  （`CacheHitSource.outermost`，离 GPU 最远的那层，顺序是 DEVICE < HOST < P2P < DISK < EXTERNAL_UNSPECIFIED）；
- 没有区间覆盖的 token（例如滑窗层不加载的旧历史）记为 `external_unspecified`。

实现是**扫描线**：每个区间变成两个端点事件 `(lo, +1, 来源)`、`(hi, −1, 来源)`，全部排序后从左往右扫；
每到一个端点，就把上一段的长度记给"当前活跃的来源里最外层的那个"。

```
每个 chunk 一个区间：   HOST[0,64)  HOST[64,128)  HOST[128,192)  …
端点事件（2N 个）：     (0,+1,H) (64,−1,H) (64,+1,H) (128,−1,H) (128,+1,H) …
排序 2N 个元组，再逐个端点扫描（每个端点都要在 Counter 里找活跃来源、取最外层）
```

N 个 chunk 就是 2N 个 Python 元组的构造、排序和扫描。作者的例子：16K token、每个 chunk 16 token → 1,024 个 chunk → 2,048 个端点。

#### 7.6.3 改法：首尾相接、同一层的区间先合并

【代码：PR diff，只改 `OffloadingConnectorScheduler.get_external_cache_hit_sources`，加测试共 +26 / −2】在生成端点之前加一段"合并连续段"（简化）：

```python
run_start = run_end = start
run_source = EXTERNAL_UNSPECIFIED
for lo, hi, key in req_status.load_key_ranges:
    # 裁到 [start, end)：改成两个 if，省掉 max() / min() 两次调用
    if lo < start: lo = start
    if hi > end: hi = end
    if lo >= hi: continue
    source = 这个 key 的来源                   # 每个 key 仍然查一次
    if lo == run_end and source == run_source:
        run_end = hi                          # 正好接上、同一层：只延长当前段
        continue
    events += 当前段的两个端点                  # 否则结束当前段，开始新段
    run_start, run_end, run_source = lo, hi, source
events += 最后一段的两个端点
# 之后的排序和扫描不变
```

一个请求里 1,024 个同一层、首尾相接的 chunk → 1 段 → 2 个端点（再加原有的终点哨兵）。

要保持不变的东西，以及为什么能保持：

| 情况 | 结果为什么不变 |
|---|---|
| token 归属（各层的数量、总和） | 只合并首尾正好相接、来源相同的两段；扫描线在接点处原来就是"−1 再 +1"，两个事件之间长度为 0，合并前后每个 token 看到的活跃来源完全相同 |
| 多个 group 重叠 | 下一个 group 的区间从窗口起点重新开始，`lo < run_end`，不算"正好接上"，作为独立的段进入扫描，重叠处仍取最外层 |
| 稀疏区间（中间有空洞） | 有空洞时 `lo > run_end`，不合并，空洞仍记 `external_unspecified` |
| 混合层（如 HOST、DISK 交错） | 来源不同不合并；交错越多能省的越少，但结果仍对 |
| 先裁剪再合并 | 判断"接上"用的是裁剪后的端点 |

新增两个测试用例（命中窗口 `[4, 16)`）：`adjacent-same-source-ranges`（三段相接的 host → host 12）、
`clipped-adjacent-run-with-overlapping-tier`（相接的 host 段中间叠了一段 disk → host 8、disk 4）。

#### 7.6.4 数据

**作者 Alex-ai-future**【实测，PR 描述】：基线 `d1ad1088`，补丁 `665b9aae`；新旧方法交替跑 21 对（另有 2 对预热不计），取中位数。

| 模式 | 负载 | 旧 → 新 |
|---|---|---|
| 调度器（只用 CPU 的合成调度负载，16 token 一个 block，测一次 `schedule()` 准入） | 4 个 16,384 token 的 CPU 命中 | 22.81 → 15.19 ms（−33.4%） |
| 同上 | 1 个 140,000 token 的命中 | 25.41 → 16.16 ms（−36.4%） |
| `LLM.generate()`（Qwen3-0.6B，1 张 H100，GPU KV 和 CPU 层各 8 GiB；不是 HTTP 服务） | 4 个 16,384 token 的请求，冷 prefill 之后再命中 host | 240.89 → 236.50 ms（−1.8%），21 对里每一对都更快 |

作者说明：这个结果适用于"单一层级、高命中"的负载；每批 65,536 个 token 记为 host 命中，输出 token 和冷 prefill 一致。

**我们**：没有单独测。和 #69540 一起作为 v0.34 覆盖层，合计 +0.3%（波动以内，见 7.5.4）。
v0.34 阶段的单测里，覆盖层版本和 v0.34.0 原实现在 3,000 组随机区间上结果一致【实测，我们，`llying/vllm-pd-opt-20261123/README.zh-CN.md`】。

**推到我们的场景**【推算，未测】：recipe 的 chunk 是 64 token，是作者 16 token 的 4 倍，同样长度的命中 chunk 数只有作者的 1/4，能省的时间大致也按比例缩小：
作者 140K 命中每次准入省约 9 ms，我们约 2 ms 量级（有几个 group 就乘几）。

#### 7.6.5 PR 状态

**已合入**：12-03 04:43 UTC，orozery approve（没有文字意见）、加 `ready` 后合入，合入提交 `b3a1796a`。

经过：11-20 以 draft 提出 → 12-01 我们留言（MI355X 上 GLM-5.2 PD、1.9 TB CPU 层、agentic 负载下在用，GSM8K 0.97、MTP 接受长度门禁通过，问作者是否转 ready）→
同日作者转 ready 并请求 review → 12-02 冲突后 rebase → orozery 加 `ready`、`/ci run` → 12-03 合入（head `7d6f65f3`）。PR 页面上没有逐行的 review 意见。

#### 7.6.6 和 recipe 的关系

- `68845-coalesce-adjacent-hit-ranges.diff` 是 11-27 的 `gh pr diff`（head `665b9aae`，当时还是 draft）。和合入版相比，合并逻辑逐行相同，只差上下文：
  de7cf7f8 上来源查找是 `self.manager.get_load_source(key, req_context)`，合入时的 main 上已改为读 `req_status.load_sources`（别的 PR 的改动）。
- de7cf7f8 不含它；12-03 之后的 nightly 都含。**换新 nightly 时去掉这个补丁**。
- 只影响 prefill 的准入路径，不改数值，和主机内存分配无关（A 组）。

### 7.7 #60909（fork#14 用的是它带 KV 层的第一个提交）：锁页主机缓冲按精确大小分配

**问题。** PyTorch 的锁页内存分配器（caching host allocator）会把每块内存向上取整到 2 的幂。1.9 TB 的 CPU KV 层按 2 的幂取整会多占大量主机内存，
甚至分配不出来。

**改了什么。** 新增 `empty_pinned()`，按精确大小分配锁页内存。fork#14 里它在 `utils/pinned_memory.py`；PR 现在的版本把它移到了 `utils/host_memory.py`，只用于 CPU offload 的权重。

**分歧。** 作者在最新版本里去掉了 CPU KV 层那一半，交给 #69254 用"共享注册内存"的办法解决，所以 recipe 仍用带 KV 层的旧版本（fork#14）。
原理、各相关 PR、依赖关系和后续计划（统一分配器）见专门文档 `patches/CPU-KV-HOST-MEMORY.zh-CN.md`；那里也更正了此处原来"注册内存会被 KFD 撤销"的理由。

**状态（12-25）。**

- **#60909**：12-12 Etelis 要求修改；12-14 作者照改，12-20 Etelis 又提 2 条测试意见，12-21 改完；12-23 解了冲突（head `8817cfb6`），现在无冲突，等 Etelis 重新 review。
  没有 `ready`，作者合入的 PR 也不到 4 个，所以 `pre-run-check` 失败，这个 head 没有跑 CI。
- **#69254**：12-25 改了设计（head `4244040c`）：只对**各 TP rank 完全相同（replicated）**的 KV，每个 CPU socket 共享一份；其他情况在 ROCm 上和 main 一样，每个 worker 用私有缓冲。无冲突，没有 approve，Etelis 在持续 review。
- **对 recipe 的影响**【代码推理】：我们的 prefill 是 PP4 × TP1，不满足 replicated 条件（要求 PP = 1），所以 #69254 合入后我们仍走私有缓冲，按 2 的幂取整的问题还在。
  在 `empty_pinned()` 用到私有 KV 层之前（#60909 合入后的跟进 PR，或 #53042 讨论的统一分配器），**fork#14 不能去掉**。

### 7.8 fork#17：DSA indexer decode 的精确 Triton top-k（不提上游）

**问题。** indexer 打完分后要从每行几十万个分数里挑出 top-2048。AITER 的 top-k 每行用一个 workgroup，一步的耗时取决于最长的那一行；
上下文到几十万 token 时，它占了 indexer 的大部分时间。

**改了什么。** 4 个 kernel：先估一个阈值（约留 4k 个候选）→ 扫一遍收集候选 → 在候选里精确选出第 k 个 → 排序。结果和原来一样是精确的 top-k。

**为什么不提上游。** 每次调用有约 52 µs 的固定开销。只在 AgentX 这类上下文很长且长度差异很大的负载上有收益（约 +2%），
在普通负载上慢 1–3%。recipe 开着它，默认关闭。

### 7.9 Mooncake #4540 / #4541（已合入）：prefill → decode 的 KV 传输

**背景。** MI355X 的 ionic 网卡是"按轨隔离"的：`ionic_k` 只能连到对端的 `ionic_k`。decode 端网卡往 GPU 显存写数据时如果被反压，会在内部丢包。

- **#4540**（`MC_RDMA_WRITE_PREFER_DEST_NIC=1`）：写对端 GPU 时，用对端拓扑里离目标 GPU 最近的那张网卡（同名网卡），避免跨 PCIe 写入引起的反压丢包。
- **#4541**（`MC_IB_TIMEOUT`）：RDMA 的 ACK 超时原来写死为 67 ms，丢包重传时会被误判为链路断开。改成可配置，recipe 用 18（约 1.07 s）。
