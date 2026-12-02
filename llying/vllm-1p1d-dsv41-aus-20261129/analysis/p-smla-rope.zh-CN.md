# Prefill sparse MLA 自己做 Q 的 RoPE + fp8 转换（vllm#67800 + aiter#7997 回移植）

日期 2026-12-02，AUS。只做了代码准备，没有跑 GPU。镜像 infera-vllm-dsv41:054985cc1e03-nightly-9c1d45c2
（vLLM 9c1d45c2，aiter v0.1.29）。vLLM 源码 `src-snapshots/vllm-9c1d45c2`，下文路径都相对它。
对应 vllm-feature-survey #6。

## 结论

- **适用，已实现**：我们的 P 正好走这条路径，PR 的代码在我们的配置下能被执行到（见第 3 节）。
  - 模块 `w/instr/p_smla_rope.py` + `.pth`（`VPD_P_SMLA_ROPE=1`）。
  - aiter 部分放在 `w/instr/vendor/aiter7997-b7c8a1cc/`（附 SOURCE.txt）。
  - arm：`w/arms/k02-psmla-rope.sh`（c30 + 本模块，只开 P）。
  - 单测：`w/scripts/p_smla_rope_test.{py,sh}`。
- **预期收益**：P 满步（16,384 token/rank）每层约省 0.18–0.21 ms，43 层合计约 8–9 ms，占约 271 ms 满步的 ~3%。
  端到端主要体现在 TTFT。c896 吞吐由 D 决定，最多 +0.3–1%。
- **数值**：不是逐位一致。PR 测得约 1e-8 的 q 码差 1 个 e4m3 步长，gsm8k 0.9719 vs 0.9727，在噪声内。arm 要用 GATE=1 跑。
- **先决条件**：先跑单测 `scripts/p_smla_rope_test.sh`，必须 PASS 才上 arm。

## 1. 两个 PR 做了什么

**vllm#67800**（open，head d22d4f6d，作者 Fangzhou-Ai）："Fuse the Q RoPE + fp8 cast into the sparse-MLA attention kernel"。

- 原路径（plain per-tensor fp8 KV，`--kv-cache-dtype fp8_e4m3`）：
  1. 每层先调 `fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert`。它读 bf16 q [N, H, 512]，
     对第 448–511 列做 GPT-J RoPE，乘 1/q_scale，写出一份 fp8 q，同时插入 KV。
  2. 然后 aiter `sparse_mla_fwd` 读这份 fp8 q。
- 新路径（步长 ≥ `VLLM_ROCM_FUSE_Q_ROPE_MIN_TOKENS`，默认 2048）：
  1. 只调 KV 插入 `fused_deepseek_v4_kv_rope_insert`。这是同一个 kernel 的 KV 分支，PCP 分支本来就在用它。
  2. 把原始 bf16 q 交给 aiter，并传入 `q_rope_positions` / `q_rope_cos_sin_cache`。
- 改动的文件：
  - `deepseek_v41/attention.py`：新增能力 `fuses_q_rope_in_attention`。fp8 分支在融合步只插 KV，然后返回原始 q。
  - `deepseek_v41/amd/rocm.py`：每层的阈值，以及 `_q_rope_fusion_min_tokens` 门控（plain fp8、aiter sparse MLA、
    kill switch、用 `inspect.signature` 探测 aiter 是否支持）。
  - `deepseek_v4/amd/rocm.py`：`_plain_fp8_sparse_mla` 按 q 的 dtype 分派，bf16 q 带上 `q_rope_*`。
  - `_aiter_ops.py`：`triton_sparse_mla_fwd` 透传这几个参数，带这些参数的调用跳过 FlyDSL，dots 默认用 fp8。
  - `envs.py`：新增两个环境变量。
- PR 的实测（DEP8 MI355X）：
  - 每个 attention 块 7473 → 6968 µs。其中 Q pass 748 → 24 µs，attention 本身 +245 µs。
  - 隔离微基准：32K token/rank 时每层省 355–422 µs。
  - AgentX 吞吐 +0.8%，单次运行，在噪声内。

**aiter#7997**（open）："sparse_mla_fwd: optional fused Q RoPE + fp8 cast for the gfx950 fp8 kernel"。

- 改了两个 Python 文件，没有 C++：
  - `aiter/ops/triton/attention/sparse_mla.py`：新增参数和 `_check_q_rope_fusion` 检查。
  - `aiter/ops/triton/_gluon_kernels/gfx950/attention/sparse_mla_fp8.py`（Gluon kernel）：新增 `Q_RAW` 变体，
    在第一次 KV gather 之后加载 bf16 q，在寄存器里做 RoPE、乘 1/q_scale、饱和后转 e4m3。
- 限制：只支持 gfx950、fp8_scalar cache、`qk_rope_head_dim=0`、kv_lora_rank 512、dot_precision fp8、
  不能有 has_invalid / skip_reduce，heads 只能是 8/16/32/64/128。不满足时会 raise。

**aiter 源码的来源**：

- ROCm 组织的 API 被 SAML 挡住，本机也不能用 curl。PR 分支 `gluon-sparse-mla-fused-q-rope` 在作者 fork
  （`Fangzhou-Ai/aiter`）里有公开镜像，commit b7c8a1cc（11-15，单个 commit，基线是 main 95d21128）。
  用 `gh api .../contents?ref=` 原样取下。
- vllm#67800 写的是"installed aiter 0.1.29 with only the two cleaned aiter attention files substituted"，
  和这个 commit 的两个文件对得上。但**无法确认 b7c8a1cc 就是 PR 当前的 head**：fork 镜像可能滞后，
  可能还有后续的 "cleaned" 推送。

**基线是否和镜像一致**：

- 这两个文件在 main 上最后一次改动是 #7429（11-05），在 PR 之前。
- 基线 blob（25452413… / f40bee49…）和 aiter 0.1.28.post1（`bench_agentx/vllm-trackA-20261118/src/aiter`）完全相同。
  镜像的 aiter 是 tag v0.1.29（`docker/Dockerfile.rocm_base`），比它新，所以几乎可以肯定也相同。
- 没有找到 v0.1.29 本身的源码快照。`src-snapshots/aiter-*` 里只有 fused_moe.py，没有 sparse_mla。
  因此模块在运行时会再核对一次镜像里这两个文件的 blob，不一致就不启用。

## 2. 映射到我们的代码（9c1d45c2 快照 = PR 的改动前版本）

| PR 改动 | 快照位置 | 回移植做法 |
|---|---|---|
| attention.py 的 fp8 分支：融合步只插 KV | `deepseek_v41/attention.py:1132` `DeepseekV4Attention._fused_qnorm_rope_kv_insert`（fp8 分支在 1265 行） | 在 `DeepseekV41ROCMAiterMLAAttention` 上包一层同名方法：满足条件时调 `fused_deepseek_v4_kv_rope_insert`，然后返回 q；否则走原方法 |
| rocm.py 的阈值和门控 | `deepseek_v41/amd/rocm.py:587` `__init__`（`_use_aiter_sparse_mla`、`_plain_fp8_kv`） | 改为每次调用时检查（`_why_not`）：≥2048 token、metadata 是 dict、plain fp8 + aiter、非 PCP、gfx950、不在 capture、各种 shape/dtype/连续性，以及 kernel 可用 |
| `_plain_fp8_sparse_mla` 按 dtype 分派 | `deepseek_v4/amd/rocm.py:184`，由 `deepseek_v41/amd/rocm.py:29` import，在 1543 行调用 | 替换 v41 rocm 模块里的全局名：bf16 q 调 aiter#7997 的 `sparse_mla_fwd`，参数和 `triton_sparse_mla_fwd` 一样，但不走 FlyDSL；fp8 q 走原函数 |
| `_aiter_ops` 透传、envs | `_aiter_ops.py:4059` | 不改，直接调 aiter。阈值用 `VPD_P_SMLA_ROPE_MIN_TOKENS`（默认 2048） |
| aiter 两个文件 | 镜像 aiter 0.1.29 | 用私有模块名（`_vpd_aiter7997_*`）从 vendor 目录加载，**不覆盖**镜像的 aiter；加载 sparse_mla.py 时临时把 Gluon 模块名指向 vendored 版本 |

失败时的回退：

- 加载失败（blob 不符、找不到文件、import 出错）：打一行日志，Q pass 照旧。
- 融合调用抛异常：用原 op 的 Q-only 模式（slot_mapping 为空，和 PCP 分支的用法一样）把这一次的 q 转成 fp8，再走原函数。
  之后整个进程都关闭融合。
- attention 里没有 collective，所以两个 rank 各自回退也不会让 DP 失步。

## 3. 在我们的配置下能否执行到

按 e06b（c30）的 prefill.cmd / prefill.log 核对：

- `--kv-cache-dtype fp8_e4m3`，`VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=True`，MI355X（gfx950）。
  - 如果 aiter sparse MLA 被关掉，`_register_plain_fp8_kv_scales` 会直接 raise。我们的 P 能起来，
    说明 `_use_aiter_sparse_mla=True`。
  - KV connector 是 Mooncake（`canonical_kv`）+ UMBP，不算 foreign writer。
  - decode 侧的分析（decode-kernel-backports）也确认 `_plain_fp8_sparse_mla` 就是 aiter Gluon 的
    `_sparse_mla_fp8` kernel。
- TP1 / DP2：每 rank 64 个 head × 512，在 kernel 支持的 heads 里。PCP 关闭。
- attention 输出：gfx950 上 `_alloc_attn_out` 给出 MXFP8 + 逆 RoPE，prefill 和 decode 都传 positions。
  这正是 aiter#7997 测试覆盖的 `inv_rope_mxfp8` 组合。
- compilation mode NONE，cudagraph NONE，eager：Python 层的 patch 一定生效，不涉及 capture。
- P 满步 16,384 token/rank（LOG：cadence 约 271 ms），≥2048 的阈值在满步上一定满足。
  小步（<2048）保持原路径。
- 其他组件：
  - DSpark 的 context KV 插入有自己的代码（`dspark.py:_insert_context_kv`），不受影响。
  - draft 层的 attention 如果经过这个类，同样按步长和 dtype 一致处理。
  - Engram、MoE TP2/DP 和 attention 无关。
  - `sparse_mla_shard_q` 只用于 deepseek_v32 / 通用 MLA，不在 v41 路径上。
- 混合步里的 decode 行（P 上很少见）：`_forward_decode` 也传 positions，
  和 PR 一样按 dtype 统一走融合 kernel。

## 4. 预期收益

- Q pass 是 HBM-bound。16k token × 64 head × 512：读 1 GiB bf16，写 0.5 GiB fp8，约 0.3–0.35 ms/层。
- attention 改读 bf16 q 后会变慢一些。PR 在 DEP8 上看到 +245 µs/块，净省 355–422 µs/层（@32K）。
- 按 token 数线性折算到 16K：约 0.18–0.21 ms/层，43 层约 8–9 ms/满步，约 −3%。
- P 峰值显存每层少一份 fp8 q（16k 时 0.5 GiB 临时张量）。
- 打折因素：
  - 引擎里 Q pass 本来就和 compressor / indexer 的 aux stream 并行。省掉它后，重叠关系会变。
    参考 MoE 分块的教训：微基准 6–8%，引擎里只有 2%。所以实际可能低于 3%。
  - c896 的吞吐由 D 决定，端到端主要看 TTFT。
- 单测 D 段会给出我们 shape 下实测的每层节省和 ×43 的估计。以单测数字为准，再决定是否排 arm。

## 5. 风险

1. **vendored 版本**：b7c8a1cc 可能不是 aiter#7997 的最终版（"cleaned kernel"）。如果 PR 后来又改过 kernel，
   我们跑的是旧版。数值由单测 B 段把关。
2. **不是逐位一致**：q 码偶尔差 1 个 e4m3 ulp，MXFP8 输出可能因此翻一个舍入。必须 GATE=1（gsm8k）。
3. **Gluon 首次编译**：每个 worker 第一次遇到 ≥2048 token 的步时，要编译 raw-q 的两个变体
   （只有 SWA / 两个列表），耗时可能数秒，会拉高那一步的 TTFT。profile / dummy run 没有 metadata，不会预热。
   容器里的 Triton cache 不持久，所以每次起栈都要重新编译。
4. **Triton / Gluon 兼容性**：PR 声称在 aiter 0.1.29 上验证过，kernel 里有 Triton 3.8 的兼容垫片。
   镜像的 Triton 能编译基线版本，新增的 `gl.split/join/fma` 等能否编译要靠单测确认。
5. **私有模块加载**：依赖 vendored `sparse_mla.py` 用绝对名 import `_sparse_mla_fp8`。加载时会临时替换
   sys.modules 里那一个名字，执行完立刻恢复，并校验绑定的确实是 vendored kernel。
   如果镜像的 aiter 已经带了 `q_rope_positions`（以后的镜像），就直接用镜像自带的。
6. **和其他方案的关系**：
   - 和 c27（`nvfp4_ds_mla` KV）互斥：那是 uint8 cache，不走 fp8 分支，本模块不会生效。
   - 和 #65146（HIP mega-attention prefill）互斥：它不在镜像里。
   - D 不设环境变量，vendored 文件也不覆盖 aiter，所以 c33（D 的 FlyDSL decode）不受影响。
7. **门控差异**：PR 允许 CUDA graph capture；我们在 capture 时保持原路径（P 不 capture，没有影响）。
   阈值用的是整步 token 数 q.shape[0]，和 PR 相同。

## 6. 怎么测

1. 单测（1 GPU，镜像内，只挂载 `w/`，不挂 /perf_apps）：
   `srun --jobid=<job> --overlap -w <node> -N1 bash /shared_nfs/liyingli/vllm-pd-dpsk/w/scripts/p_smla_rope_test.sh s1`
   - GPU 默认 2，用 `GPUS=3` 等改。可传 `NS=... TIME_NS=... REPS=...`。
   - 日志在 `w/logs/p-smla-rope/s1.log`。
   - 各段内容：
     - A：patch 和 kernel 加载。
     - B：2048/8192/16384 token × CSA/SWA-only × MXFP8/bf16。检查 SWA cache 逐位一致；输出误差在 2^-3 / 2^-7 × max|ref| 以内（aiter 自测的界），
       行余弦 ≥ 0.999。
     - C：阈值、profile run、故障回退（Q 码逐位一致）。
     - D：8k/16k 的 insert + attention 计时，原路径 vs 新路径，以及 ×43 的估计。
2. 单测 PASS 且 D 段每层确实省 ≳0.1 ms 后，跑 arm：`arms/k02-psmla-rope.sh`（GATE=1）。
   - 两个 rank 的 prefill.log 里都应该出现：
     - `[p_smla_rope] patched ...`
     - `fused Q RoPE sparse_mla_fwd from vendored /opt/vpd/aiter7997-b7c8a1cc`
     - `fused Q RoPE sparse MLA call 1: q (N, 64, 512) ... MXFP8 out True`
   - 不应出现 `not usable` 或 `failed`。`keeps the separate Q pass` 只应出现在 profile run（`no metadata`）上。
   - 和 c30 比较：P 满步拟合（@0.5 Mtok）、16,384 token 步的 cadence、TTFT、gsm8k。
