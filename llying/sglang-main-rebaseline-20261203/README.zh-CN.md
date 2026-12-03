# Infera + SGLang P4D4（GLM-5.2-MXFP4）：PR #235 recipe 在最新 SGLang main 上的上游化状态、镜像选择与 baseline 复现方案（2026-12-03，纸面分析）

目的：最终要发布到 InferenceX，引擎必须原样运行，所以 PR #235 recipe 里的每个补丁都必须先进 SGLang / aiter / Mooncake 上游。
本文做三件事：
1. 列出 PR #235 当时的镜像和补丁；
2. 逐项对照**最新 SGLang main**，判断它已在 main（以及如何开启）、上游还 open，还是上游没有；
3. 选一个新的基础镜像（ROCm 7.2 / 7.2.4 / 10），并给出在新镜像上重做 baseline 的方案。

本文只读代码和 PR，没有跑任何实验；镜像也没有在登录节点拉取，所有拉取和运行都放在第 5 节的计算节点作业里。

核对基准：
- SGLang main `303484f3`（2026-12-03 09:10 UTC），最新 release tag 是 `v1.0.0`（11-30）；
- aiter main `43688772`（12-03）；
- Mooncake main（12-03）；
- InferenceX main `1e6dd5b`（12-02）；
- PR / issue 状态都是 12-03 用 `gh` 查的。

"在 main"一律指源码里确实有对应实现，不只是标题对得上。

---

## 0. 结论

1. **当时的版本**：
   - SGLang 基础镜像 `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`（`0.5.22.dev20261018+g8dee3f6bdb`），ROCm 7.2.0，Triton 3.7.0；
   - Mooncake 用 `faae8dd4` 重编，加两个 RDMA diff；
   - Infera 在镜像里固化了 9 个补丁脚本 / diff；
   - kit 另外挂载 5 个整文件补丁、KF overlay（3 个 kernel 组）和 2 份 aiter GEMM 调优表（第 1 节）。

2. **最新 main 的情况**：

   **(a) 已在 main，不用补丁，多数也不用再设开关：**
   - DSA indexer 的 DP 行数（#33059）、rank 不一致路径的 host 同步（#46830）、KV metrics 不阻塞（#46820）、PP 中间级 embedding（#21194）、absorb-BMM 配置（#49732）；
   - **PP 下非末块的 KV 等待事件**：#54238，12-01 合入，取代我们的 `pp-chunk-wait` 和 v0522 非末块补丁；
   - **HiCache 回写的 block quota**：#48042，12-02 合入，现在是默认值，不用再设 `SGLANG_HICACHE_BACKUP_BLOCK_QUOTA`；
   - **gfx950 稀疏 MLA 的 split-K decode plan**：#47278，即 KF sparse MLA，11-25 合入，默认开启；
   - FP8 草稿 MoE 的修复（#45800，但 InferenceX 不允许用）；
   - decode radix + EAGLE（#40857）；
   - **`prefill_complete` 支持 PP prefill**：#45337，11-28 合入；
   - 空闲 rank 跳过 indexer（#46822）。
   - 另外，`SGLANG_USE_ROCM700A=0` 不用再设：开了投机解码时，main 的 DP gather / combine 默认就是 MAX_LEN + aiter reduce-scatter（`SGLANG_DP_USE_REDUCE_SCATTER` 在 HIP 上默认开）。

   **(b) 上游还 open：**
   - **#48302**：DP rank 之间统一 graph variant。没有它，decode 开 custom all-reduce 会乱码（11-18 在 main 上 A/B：6 轮 271 个乱码）。
   - **#48047**：write_back 淘汰下限，新名字 `SGLANG_HICACHE_WRITE_BACK_MIN_EVICT_TOKENS`。
   - **#47897 / #47872 / #47276**：KF 的 paged MQA logits、单遍 top-k、融合 indexer。
   - #50938：AMD_GEM 显存池，只有 amdgpu 6.19 节点需要。
   - Mooncake #5584 / #5587：GEM 分配器，同样只有 6.19 节点需要。

   **(c) 上游没有：**
   - **KF MXFP4 MoE**：没有 PR；
   - **我们的两份 BF16 GEMM 调优表**：aiter 里的 `glm5_bf16_tuned_gemm.csv` 一行都不重合；
   - Responses API 的 tool 参数补齐：AgentX 不走这个接口，可以不管。

   **(d) 上游已合入，但 SGLang 镜像还没带上：**
   - Mooncake #4540（dest-local rail，11-19）和 #4541（`MC_IB_TIMEOUT`，11-26）都已合入 Mooncake main，但**没有任何 Mooncake release 带上它们**；
   - SGLang `rocm.Dockerfile` pin 的 Mooncake 是 `748af1a5`（11-04），比这两个都早；
   - 要给 SGLang 提一个升级 `MOONCAKE_COMMIT` 的 PR（≥ `87b2f53c`，最好顺带 #5680 的并行提交，11-24）。

3. **镜像选择：推荐 ROCm 10 的 nightly**，`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-<日期>`，日期 ≥ 20261203。同一天的 rocm724 镜像作为对照臂。不再用 rocm720。理由详见第 4 节：
   - **(i) 上游的主线已经是 rocm10**：PR CI 每天在 rocm10 上跑两次，rocm724 / rocm720 只在周末各跑一次；nightly 的 disagg 基准也默认取最新的 rocm10 镜像。
   - **(ii) rocm720 的 aiter 被钉在 10-17 的 `285579b6`**（新 aiter 在它的 torch 2.9 上构建失败），比 rocm10 / rocm724 用的 `581579ab`（11-07）落后 676 个提交，以后只会越差越远。
   - **(iii) 我们 11 月放弃 rocm10 的唯一原因**是 Triton 3.8 编译稀疏 MLA decode kernel 时寄存器溢出（decode −10%）。#47278 给 GLM-5.2 这个形状换了 split-K plan，在 Triton 3.8 上 48–128 行只要 25–56 µs，原来 main 在 Triton 3.7 上是 113 µs，所以这个原因应该已经不存在了。prefill 侧在 Triton 3.8 上的表现没有数据，所以保留 rocm724（Triton 3.7、新 aiter）做对照。
   - **(iv) 和 vLLM 70k 栈对齐**：ROCm 10.0 SDK、Triton 3.8 `669b31ac` 完全相同，两边以后的 kernel 对比没有工具链差异。
   - **(v) InferenceX 11 月以后新加的 MI355X SGLang 配置**（GLM-5.3、Qwen3.8 等）大多用 rocm10。

4. **baseline 方案**（第 5 节）：
   - 先做 **B0**：纯上游 + InferenceX 合规。包括镜像原样、草稿 BF16、decode 关 custom all-reduce、Mooncake 用镜像自带的、HiCache 按规则定量。在 6.16 节点上跑 C104 / C120 / C88，同节点再跑一次 PR #235 原 kit 作参照。
   - 然后每次只加一个尚未上游的项，量出各自值多少，按收益排上游的优先级：#48302 + custom all-reduce、新 Mooncake、#48047、KF 三个 PR、GEMM 表。
   - 同时补一臂 `prefill_complete`（晚分配，见同分支 `vllm-to-sglang-backport-20261202` 3.3 节，现在上游已支持 PP prefill）。

5. **规则更正**：InferenceX `docs/MODELS.md` 第 116–129 行规定，MI355X 每台服务器的 CPU DRAM 上限是 3 TB，按配置用到的 GPU 比例折算。P4D4 用满一台 8 卡，**整个配置可以用 3 TB**。
   - sglang 线之前按"每 4 卡 1,499 GB"把 HiCache 限在每级 250 GB（合计 1 TB），这是理解得太保守了。
   - vLLM 线用 1.9 TB CPU 层是合规的。
   - 节点物理内存约 2.75 TB，实际上限按可锁页的内存定。

---

## 1. PR #235 当时的镜像与补丁

### 1.1 镜像与组件

| 组件 | 版本 | 来源 |
|---|---|---|
| SGLang 基础镜像 | `lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261018`（`0.5.22.dev20261018+g8dee3f6bdb`），digest `sha256:8f7d8034…` | `deploy/docker/Dockerfile.sglang`，Infera main 仍是这个 pin |
| ROCm / Triton / Python | ROCm 7.2.0，Triton 3.7.0（AMD wheel），torch 2.9.1，Python 3.10 | rocm720 风味（`docker/rocm.Dockerfile`） |
| Mooncake | 在镜像里重编 `faae8dd4` + `rdma_dest_local_rail.diff` + `rdma_ack_timeout.diff`（只有设了 `MC_ENABLE_DEST_LOCAL_RAIL` / `MC_IB_TIMEOUT` 才生效） | `deploy/docker/patches/mooncake_cpp/` |
| libionic | 装 `libionic1_54.0-187`（ABI 4），启动时还会注入宿主机的版本 | Dockerfile |
| Infera / router | `pip install .[sglang]`，Rust `infera-router` 在镜像里编 | Dockerfile |

### 1.2 补丁清单（四层）

- **镜像层**（`Dockerfile.sglang`，各补丁的说明见 `deploy/docker/patch.upstream.status.md` 的 "v0.5.22" 表）：
  - `sglang_dsa/patch_dsa_indexer_hip_dp_padded_rows.py`
  - `sglang_dsa/dsa_dp_sync.diff`
  - `sglang_dsa/v0522/dsa_page_table_rows.diff`
  - `sglang_disagg/v0522/patch_prefill_nonfinal_chunk_wait_event.py`
  - `sglang_responses/v0522/patch_responses_unstreamed_tool_args.py`
  - `sglang_rocm/patch_hicache_rocm_staged_write_back.py`
  - `sglang_rocm/v0522/patch_mla_absorb_bmm_default_config.py`
  - `sglang_kv_events/patch_kv_metrics_send_noblock.py`
  - `sglang_pp/v0522/patch_deepseek_v2_pp_embed_dim.py`
  - 另外两项只做断言、不改代码：draft-graph DP vote、NextN fused shared experts；`decode_radix_spec` 在这个基础镜像上是空操作。
- **kit 整文件补丁**（`examples/sglang_pd_glm5.2_agentx/patches/`，用 md5 校验）：`dsa-graph-variant`、`draft-moe-fp8`、`pp-chunk-wait`、`evict-headroom`、`hicache-backup-quota`。
- **KF overlay**（`kf_overlay/yihou_kf/`，只在 decode 上用）：`YIHOU_KF_SPARSE`（sparse MLA）、`YIHOU_KF_INDEXER`（indexer 打分 + top-k）、`YIHOU_KF_MOE`（MXFP4 MoE）。
- **数据文件**：`aiter_csv/yihou_glm52_dpa_bf16_tuned_gemm.csv`（75 行）、`yihou_glm52_ptpc_bf16_tuned_gemm.csv`（49 行）。

---

## 2. 逐项状态（对照 SGLang main `303484f3`）

状态说明：
- **main**：已在 main；
- **main≈**：main 用另一种实现解决了同一个问题；
- **open**：上游 PR 还没合；
- **无**：上游没有，也没有 PR；
- **不需要**：这个场景用不到。

### 2.1 镜像层补丁

| 补丁 | 解决什么 | 上游 | 状态 | 新 baseline |
|---|---|---|---|---|
| `patch_dsa_indexer_hip_dp_padded_rows.py` | HIP paged-MQA 的输出行数按 DP 补齐后的行数算，`lengths` 按真实行数算 | sglang#33059（ours，11-09 合入） | **main** | 不打补丁 |
| `dsa_dp_sync.diff` | 只有部分 DP rank 走的分支里有 `.item()` → DP 集合通信错位、死锁 | #33973 关闭，由 #46830 取代（ours，11-11 合入） | **main** | 不打补丁 |
| `v0522/dsa_page_table_rows.diff` | MTP 下 page table 按请求有一行、top-k 按 token 有一行，触发 shape 断言 | #32209 已关闭；main 的 `dsa_backend.py` 已用 `repeat_interleave` 把 page table 扩到 token 行（1771 / 1803 行），原来的断言已不存在 | **main≈**（推断） | 不打补丁；门禁里加 MTP + DP + 长上下文的覆盖（第 5.3 节） |
| draft-graph DP vote | DP rank 各自决定草稿走 graph 还是 eager → 死锁 | #32196 | **main** | — |
| NextN `fused_shared_experts_architecture` | 草稿层没融合共享专家 | — | **main** | — |
| `v0522/patch_prefill_nonfinal_chunk_wait_event.py` | 非末块的 KV 在 forward 写完之前就被读走 → 长 prompt 结果部分错误 | 非 PP 的 overlap 路径：main 把发送推迟到结果处理之后（`prefill.py` 约 1931 行）；PP 路径：#54238（12-01 合入）给中间块设 `_next_send_wait_event = launch_event` | **main≈** | 不打补丁；**镜像日期必须 ≥ 20261202**（12-02 09:00 UTC 的构建可能刚好在它之后，保险起见用 ≥ 20261203） |
| `patch_responses_unstreamed_tool_args.py` | `/v1/responses` 的 tool 参数没补齐 | 无 PR；main 的 `serving_responses` 仍然没有补齐 | **无** | **不需要**：AgentX 走 chat completions |
| `patch_hicache_rocm_staged_write_back.py` | MLA 与 DSA host pool 的 JIT 门控不一致 → 第一次回写崩溃 | #30350 关闭；main 的 `pool_host` 已改成每个 pool 各自的 `can_use_write_back_jit`（MLA 为 False，DSA 只在 CUDA 上为 True），回写时按 pool 分别处理 | **main≈**（推断，补丁锚点已不存在） | 不打补丁；第 5.3 节的 HiCache 一致性检查覆盖 |
| `patch_mla_absorb_bmm_default_config.py` | absorb-BMM 配置让 Triton 后端 abort | #49732（ours，11-17 合入） | **main** | 不打补丁 |
| `patch_kv_metrics_send_noblock.py` | KV metrics 阻塞发送卡住调度器 | #46820（ours，11-11 合入） | **main** | 不打补丁 |
| `patch_deepseek_v2_pp_embed_dim.py` | PP 中间级没有 embedding → 加载失败 | #21194（11-29 合入；我们的 #47184 关闭） | **main** | 不打补丁；PP4 起栈即可验证 |
| `patch_decode_radix_spec.py` | decode radix + EAGLE | #40857 合入 | **main** | recipe 不用 decode radix |

### 2.2 kit 整文件补丁

| 补丁 | 作用 / 当时收益 | 上游 | 状态 | 新 baseline 怎么做 |
|---|---|---|---|---|
| `dsa-graph-variant` | 每个 DP rank 按全部 rank 的最大序列长度选同一个 decode graph variant，只抓一个 TARGET_VERIFY graph；修好 aiter 集合通信下的乱码，并去掉 `select()` 的 `.item()`。修好后才能用 decode custom all-reduce 和 graph 内 aiter AG/RS：+1.3%（E10），E11 合计 +5.5% | **#48302**（ours，open，REVIEW_REQUIRED，3 个 check 失败，12-03 有更新） | **open** | B0 里 decode **加 `--disable-custom-all-reduce`**（不然在 main 上会乱码，11-18 的 A/B：6 轮 271 个乱码）；B1 臂用 #48302 分支的代码 |
| `draft-moe-fp8` | NextN 草稿 MoE 走 PTPC FP8 | #45800（11-29 合入），开关是 `SGLANG_GLM_NEXTN_MOE_PTPC=1` | **main** | **不开**：InferenceX Check 13 不允许改草稿精度；对外的数按 BF16 草稿算（PR #235 的对应值是 52,830） |
| `pp-chunk-wait` | PP + `SGLANG_PP_COMM_OVERLAP=1` 下，KV 发送等这一块的 forward 完成后再发 | #45524 关闭，由 #54238（12-01 合入）取代 | **main** | `SGLANG_PP_COMM_OVERLAP=1`、`--pp-async-batch-depth 1` 可以直接开；门禁要覆盖长上下文（这是当年乱码的触发条件） |
| `evict-headroom` | write_back 因分配而淘汰时，每次至少腾出 512K token：+2.8%（E1） | **#48047**（ours，open），开关改名为 `SGLANG_HICACHE_WRITE_BACK_MIN_EVICT_TOKENS`（默认 0） | **open** | B0 不开；B3 臂用 PR 分支。注意 11-11 在 main（#46930 之后）上的 A/B 显示 512K 是 −4%，需要重新测 |
| `hicache-backup-quota` | D2H 回写 kernel 用 16 个 workgroup 而不是 2 个：+3.3%（E10） | #48042（ours，12-02 合入）：MLA 的 per-layer / all-layer 传输默认用 MLA block quota | **main** | 不设环境变量（`SGLANG_HICACHE_BACKUP_BLOCK_QUOTA` 在 main 上已经没有）；镜像日期 ≥ 20261203 |

### 2.3 KF overlay 与 aiter 数据文件

| 项 | 上游 | 状态 | 新 baseline |
|---|---|---|---|
| KF sparse MLA（`YIHOU_KF_SPARSE`） | #47278（ours，11-25 合入）：gfx950、64 头、fp8、原始 576 B 行时自动走 split-K decode plan | **main**（默认开） | 不挂 overlay |
| KF indexer 打分（gfx950 paged MQA logits） | **#47897**（open） | open | B4 臂用 PR 分支 |
| KF 单遍 top-k | **#47872**（open），开关 `SGLANG_DSA_TOPK_TRITON`（默认关） | open | B4 臂；**正确性**：KF overlay 版本每行最多 8,192 个候选、没有溢出回退，PR 版本要核对（vLLM 线做过影子比对的方法可以借用） |
| KF 融合 indexer（≤ 48 行） | **#47276**（open） | open | B4 臂（PR #235 当时也没开这一项） |
| KF MXFP4 MoE（`YIHOU_KF_MOE`，只覆盖 TP4 形状 M 97–512） | **没有 PR** | **无** | B0 用 aiter 默认的（aiter 自带 `glm5_fp4_tuned_fmoe.csv`）；要不要做 PR 看 B5 臂的差值 |
| `yihou_glm52_dpa_bf16_tuned_gemm.csv` | aiter 的 `glm5_bf16_tuned_gemm.csv`（311 行）与我们的 75 行**没有一行 (cu_num, M, N, K) 相同**；4 个 (N, K) 形状里有 3 个在上游表里出现过 | **无** | B0 不挂；B5 臂量它值多少，有收益就给 aiter 提 PR |
| `yihou_glm52_ptpc_bf16_tuned_gemm.csv` | 只服务 PTPC 草稿 | **不需要** | 草稿是 BF16，不用 |
| （新）MXFP4 indexer K cache | main 有 `--enable-dsa-fp4-indexer`（#50997，11-18 合入，为 Kimi-K3.1 + DCP 写的；只校验 gfx950） | **main**，GLM-5.2 未验证 | **不进 baseline**。这是全局开关，草稿层也会变成 MXFP4，违反 Check 13；要用得先给草稿层加排除（对应 vLLM fork #12），见 `vllm-to-sglang-backport-20261202` 4.4 节 |

### 2.4 环境变量与参数（kit `worker.sh` / `env.sh`）

在 main 上都存在、含义不变的，照原样用：
- **参数**：`--pp-async-batch-depth`、`--enable-fused-qk-norm-rope`、`--enable-aiter-allreduce-fusion`、`--dsa-prefill-backend` / `--dsa-decode-backend triton`、`--cuda-graph-max-bs-decode`、`--tokenizer-worker-num`、`--hicache-*`、`--schedule-policy shortest-prefill-first`、`--enable-dp-attention`、`--stream-interval`、`--max-prefill-tokens`、`--disaggregation-decode-allocation-policy`；
- **环境变量**：`SGLANG_PP_LAYER_PARTITION`、`SGLANG_PP_COMM_OVERLAP`、`SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`、`SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB`（默认已是 256）、`SGLANG_DP_USE_GATHERV`、`SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK`、`SGLANG_SIMULATE_ACC_LEN / METHOD / TOKEN_MODE`、`SGLANG_DISAGGREGATION_{BOOTSTRAP,WAITING}_TIMEOUT`、`SGLANG_TIMEOUT_KEEP_ALIVE`。

有变化的：

| 原设置 | main 上的情况 | 新 baseline |
|---|---|---|
| decode `SGLANG_USE_ROCM700A=0` | 只剩 `dp_attention.py` 里的一个 workaround。开投机解码时默认就是 MAX_LEN（`_decode_sum_len_fits_custom_all_reduce` 在 `speculative_algorithm` 非空时返回 False），combine 默认用 reduce-scatter（`SGLANG_DP_USE_REDUCE_SCATTER` 在 HIP 上默认开） | 不设 |
| decode `SGLANG_OPT_USE_TOPK_V2=false` | 当时是为了让 KF top-k 接管；main 默认 `True`，另有 `SGLANG_TOPK_V2_MODE`（默认 1） | 不设（没有 KF）；B4 臂按 #47872 的说明设 |
| `SGLANG_HICACHE_BACKUP_BLOCK_QUOTA=16` | 已没有这个变量，#48042 改成了默认值 | 不设 |
| `SGLANG_EVICT_HEADROOM_TOKENS=524288` | 没有；#48047 改名为 `SGLANG_HICACHE_WRITE_BACK_MIN_EVICT_TOKENS` | 不设（B3 臂再设） |
| `SGLANG_GLM_NEXTN_MOE_PTPC=1` | 在 main（#45800） | 不设（Check 13） |
| `index_share_for_mtp_iteration=true`（`--json-model-override-args`） | checkpoint 原值就是 true；当年的空闲 rank 访存错误由 #46822（跳过空闲 rank 的 indexer，12-01 合入）处理 | 不用 override，保持 checkpoint 原值（这也是 InferenceX 认可的"原生"值） |
| `AITER_USE_FLYDSL_MOE_SORTING=1` | aiter 侧的变量，没有在新 aiter 里逐行核对 | 先照设，起栈日志确认是否生效 |
| `--disable-custom-all-reduce`（decode） | 当时 decode 开着 custom all-reduce（依赖 #48302） | **B0 加上**，B1 去掉 |

### 2.5 Mooncake

| 项 | 上游 | 状态 | 新 baseline |
|---|---|---|---|
| `MC_DISABLE_HIP`（同节点不走 HIP 传输） | Mooncake 上游早已有；`748af1a5`（11-04）比 `faae8dd4` 新 | **镜像自带** | `MC_DISABLE_HIP=1` |
| dest-local rail（`MC_ENABLE_DEST_LOCAL_RAIL`） | Mooncake#4540（ours，11-19 合入 `f470fa47`） | **Mooncake main 有，SGLang 镜像没有**（pin `748af1a5`，v0.3.14 也不含） | B0 不设；B2 臂换新 Mooncake |
| `MC_IB_TIMEOUT` | Mooncake#4541（ours，11-26 合入 `87b2f53c`） | 同上 | 同上 |
| 并行批量提交（`MC_BATCH_SUBMIT_THREADS`） | Mooncake#5680（11-24 合入） | 同上 | B2 臂可以一起带上 |
| HIP GEM 分配器（6.19 驱动显存重复计数） | Mooncake#5584 / #5587 + sglang#50938（都 open） | open | baseline 只用 amdgpu 6.16 节点，绕开这个问题 |
| `MC_RDMA_NOTIFY_ENABLED=0` | — | 11-21 的 crusoe A/B 记录：stock Mooncake 上 2P1D / 1P1D 跨节点都要设 | 单节点 P4D4 先不设；冒烟测试出现 notify QP 报错再加 |

**要推的上游动作**：给 SGLang `docker/rocm.Dockerfile` 提 PR，把 `MOONCAKE_COMMIT` 升到 ≥ `87b2f53c`（包含 #4540 / #4541 / #5680），或者催 Mooncake 发 v0.3.15。这是让"新 Mooncake"进入原样镜像的唯一途径。

### 2.6 还需要推动的上游清单（按对 P4D4 的影响排序）

| 优先 | 项 | 仓库 / PR | 当前状态 | 依据 |
|---|---|---|---|---|
| 1 | DP graph variant 统一 | sglang#48302 | open，3 个 check 失败 | 不合入就只能关 custom all-reduce；当时的 E11 合计 +5.5% |
| 2 | Mooncake pin 升级 | 新 PR（sglang `rocm.Dockerfile`） | 未提 | dest-local rail 在跨节点上把传输失败从 51 次降到 0；单节点的收益待 B2 臂量 |
| 3 | KF indexer / top-k | sglang#47897、#47872、#47276 | open | KF 在 decode 合计 +8%（llr5，当时还包含 sparse MLA） |
| 4 | evict headroom | sglang#48047 | open | +2.8%（E1），但 #46930 之后在 main 上是 −4%，要先重测 |
| 5 | KF MXFP4 MoE | 无 PR（aiter 或 sglang） | — | 看 B5 臂 |
| 6 | BF16 GEMM 调优表 | aiter 新 PR | — | llr32 / 35 约 +0.9% × 2；看 B5 臂 |
| — | AMD_GEM（6.19 节点） | sglang#50938、Mooncake#5584 / #5587 | open | 只影响能不能用 6.19 节点 |

---

## 3. 当时的补丁和现在上游实现的差别

上游化过程中，几个补丁的实现方式变了。B0 跑通后要单独确认它们的行为与当时一致：

- **PP 非末块等待**：我们的补丁在 overlap 发送路径上记录一个事件，再由 Mooncake 发送方等待。#54238 改成用 PP 循环的 `launch_event`，非 PP 时则把发送推迟到结果处理之后。语义相同，但时序有差别。
  验证：PP4 + `SGLANG_PP_COMM_OVERLAP=1` + async depth 1 下跑长上下文门禁（16k / 100k needle + GSM8K-in-context），当年的乱码就是在这个组合下出现的。
- **backup quota**：我们的补丁只改了 `pool_host/{mla,dsa}.py` 的回写调用；#48042 改的是 `kvcacheio.py` 的默认 quota，覆盖 per-layer 和 all-layer 两种 MLA 传输。DSA indexer pool 是否也用上了要在 trace 里看。
  验证：prefill trace 里 D2H 回写每次耗时，当时 E10 是 125 ms。
- **KF sparse MLA → #47278**：上游版本去掉了 `ROTATE_IDX`、`BLOCK_HR > 1` 等分支，只在"gfx950、64 头、fp8、原始 576 B 行"时启用，超过 128 行就回到原来的路径。
  我们 K3 时每请求 4 行 verify，每 rank 超过 32 个请求就会超出这个范围。C120 以上要看 decode trace 里实际走的是哪个 kernel。
- **evict headroom → #48047**：开关改了名字，默认 0。main 的 eviction 本身也被 #46930 改过（11-11 在 main 上测 512K 是 −4%），参数要重新扫。
- **draft-graph DP vote / page table 行数**：上游的写法和我们的补丁不同。门禁要覆盖 PD + DP attention + MTP。上游没有这个拓扑的 CI（#32722 加测试的 PR 还 open）。

---

## 4. 镜像选择：ROCm 7.2.0 / 7.2.4 / 10 各自是什么、为什么推荐 rocm10

### 4.1 三条线（SGLang main 的 `docker/rocm.Dockerfile` 与 workflow）

| | rocm720-mi35x | rocm724-mi35x | **rocm10-mi35x** |
|---|---|---|---|
| 基础镜像 | `rocm/pytorch:rocm7.2_ubuntu22.04_py3.10_pytorch_release_2.9.1` | `rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.10.0`，再升到 torch 2.11 | Ubuntu 24.04 + AMD 稳定渠道的 ROCm SDK 10.0.0 wheel（装在 site-packages） |
| Python / torch | 3.10 / 2.9.1 | 3.12 / 2.11 | 3.12 / 2.11.0+rocm10.0.0 |
| Triton | 3.7.0（AMD wheel，`git89002410`） | 3.7.0（同一个 wheel） | **3.8.0 `669b31ac`**（替换 SDK 自带的 `4cff872c`，带 ROCm/triton#963 的 masked async load 修复），与 vLLM nightly 相同 |
| aiter | **`285579b6`（10-17），被钉住**：新 aiter 的 FlyDSL MoE AOT 在 torch 2.9 上 `docker build` 失败 | `581579ab`（11-07） | `581579ab`（11-07） |
| Mooncake | `748af1a5`（三条线相同） | 同 | 同 |
| 特殊设置 | — | `HSA_ENABLE_IPC_MODE_LEGACY=1`（ROCM-21485，IPC 显存泄漏的绕法） | ROCm SDK 不在 `/opt/rocm`，Dockerfile 里做了路径修正 |
| nightly 构建 | 每天 10:00 UTC | 每天 10:00 UTC | 每天 09:00 UTC（排在 7.2 之前） |
| PR CI（`pr-test-amd.yml`） | 只在周日 | 只在周六 | **每天 01:00 / 13:00**，`workflow_dispatch` 默认值 |
| nightly disagg 基准 | — | — | **默认取最新的 MI35x rocm10 镜像** |
| release（v1.0.0） | 发布 | 发布 | 发布 |

### 4.2 我们自己的数据

- **rocm10 的教训**：InferenceX#4629，`dev/pd_opt/glm_5.2_agentx:llying/inferencex-4629-nopatch-20261113/`。
  - `v0.5.23-rocm10-mi35x-20261112` 上 4+4 C80 fast 是 29,933，rocm720-1117 是 33,231（−10%）。
  - 根因：Triton 3.8 编译 `_sparse_mla_fwd_split_dim_kernel` 时，所有 `num_stages=2` 的配置 VGPR 都用满并溢出（如 (64, 4, 2) 从 8 个溢出变成 373 个），单次调用 113 µs → 267–361 µs；再加上各 rank 的 autotune 选出不同配置，造成 NCCL 等待。
- **为什么现在可以重新选 rocm10**：#47278（11-25 合入）给"gfx950、64 头、fp8、top-2048"这种形状加了 split-K decode plan。
  - PR 自测（Triton 3.8，`v0.5.23-rocm10-mi35x-20261112` / `-20261118`），每次调用的耗时：

    | 行数 | 48 | 72 | 96 | 128 | 144 |
    |---|---|---|---|---|---|
    | 原来（µs） | 85.7 | 174.5 | 174.3 | 175.4 | 176.0 |
    | #47278 之后（µs） | 34.7 | 42.7 | 50.9 | 56.1 | 175.3（不在新 plan 范围内，没有变化） |

  - TP8 DP8 端到端 ITL −10.3%。
  - 也就是说，在我们的形状上，新 plan 在 Triton 3.8 上已经比当年 Triton 3.7 上的 113 µs 快一倍以上，原来退化的那个 kernel 不再被调用（每 rank 128 行以内）。
- **还没有数据的部分**：
  1. prefill 侧 `triton_sparse_mla_fwd` 在 Triton 3.8 上的表现。当年只查了 decode，而 PP4 prefill 每级的时间正是被长上下文的 indexer / 稀疏注意力主导。
  2. 超过 128 行（K3 时每 rank 超过 32 个请求）回到老路径时，Triton 3.8 的溢出是否仍在。C136 以上可能碰到。
  这两点都由 rocm724 对照臂（Triton 3.7、aiter 相同）直接回答。

### 4.3 选择与理由

**推荐：`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-<YYYYMMDD>`，日期 ≥ 20261203；同一天的 `v1.0.0-rocm724-mi35x-<同日>` 做对照。**

1. **上游支持度**：rocm10 是 SGLang AMD CI 的主线（每天两次 PR 测试），7.2 系列只在周末各跑一次。
   我们要推上游的 PR（#48302、KF 三个、Mooncake pin）都会先在 rocm10 的 CI 上验证。在同一个风味上做 baseline，PR 里的数据和 CI 才对得上。
2. **aiter 新旧**：rocm720 的 aiter 停在 10-17，落后 676 个提交，以后只会越来越远。
   rocm10 / rocm724 用 11-07 的 aiter，后面要用的 aiter 新 kernel 只会进这两条线，比如 FP4 MQA logits（`--enable-dsa-fp4-indexer`）、MoE 新调优。
3. **Triton 3.8 的问题已经绕开**（4.2 节）；剩下的风险由 rocm724 对照臂兜底。
4. **与 vLLM 70k 栈对齐**：vLLM nightly 是 ROCm SDK 10.0 + Triton 3.8 `669b31ac`，和 sglang rocm10 是同一个 Triton。
   后续"把 vLLM 的 kernel 搬到 sglang"（aiter asm 稀疏 MLA、MXFP4 indexer 等）没有工具链差异。驱动兼容性方面，vLLM ROCm 10 镜像已在 aus 的 6.16 / 6.19 节点上跑过 70k。
5. **InferenceX**：GLM-5.2 MXFP4 的 SGLang 配置现在 pin 的是 `v0.5.23-rocm720-mi35x-20261113`；11 月以后新加的配置大多用 rocm10，例如 `glm5.3-*-mi355x-sglang`（`v0.5.22/23-rocm10-mi35x`）和 Qwen3.8（`v0.5.23-rocm10-mi35x-20261128`），也有用 `v0.5.23-rocm724-mi35x` 的。两种风味都被接受。
6. **不选 rocm720 的另一个理由**：它是 Python 3.10 / torch 2.9。Infera 和 vLLM 线都已在 Python 3.12–3.14，继续停在 3.10 只会增加 Infera 包的兼容负担。

**rocm724 什么时候会胜出**：如果 B0 的 rocm10 对 rocm724 同节点成对比较里 rocm10 慢 > 2%（prefill 或 > 128 行），就用 rocm724，并且把 Triton 3.8 的问题按 `issue-drafts/triton38-sparse-mla-spill.md` 报给 Triton / SGLang（草稿已有）。
rocm724 的 `HSA_ENABLE_IPC_MODE_LEGACY=1` 可能影响 custom all-reduce 的 IPC（B1 臂要看）。

**风险**：
- ROCm 10 的 SDK 装在 site-packages 而不是 `/opt/rocm`。Infera Dockerfile 里有几步依赖 `/opt/rocm*` 的路径，需要核对：找 `libclang`、宿主机 libionic 注入。
- 镜像 tag 是否存在、digest 是多少，要在计算节点上拉取后才能确定（登录节点不拉镜像）。
- `v1.0.0` 之后 nightly 的版本号按最新 tag 生成，应该是 `v1.0.0-rocm10-mi35x-<日期>`。如果当天的 tag 不存在，就往前找，但不能早于 20261203（要包含 #48042）。

---

## 5. 在新镜像上重做 baseline 的方案

### 5.1 镜像构建（在计算节点的作业里做，不在登录节点）

1. 在计算节点上拉 `lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-<日期>` 和同日的 rocm724，记录 digest。在容器里记下：
   - `python -c "import sglang, aiter, triton, torch, mooncake"` 的版本；
   - SGLang 的 git 提交（`sglang.__version__` 里的 `+g<hash>`），确认它在 `f3b82a04`（#54238）和 #48042 的合入提交之后；
   - `strings` 一下 Mooncake 的 `engine*.so`，确认有 `MC_DISABLE_HIP`。
2. Infera 引擎镜像：基于 `deploy/docker/Dockerfile.sglang` 新开一个变体（例如 `Dockerfile.sglang.main`，不改现有文件），做法是：
   - `SGLANG_BASE_IMAGE` 换成上面的镜像，并按 digest 固定；
   - `APPLY_SGLANG_DSA_PATCHES=0`，并去掉 disagg / responses / rocm / kv_events / pp 各补丁步骤（第 2.1 节：都已在 main 或者不需要）；
   - `BUILD_MOONCAKE=0`，用镜像自带的 Mooncake；B2 臂另建一个 `BUILD_MOONCAKE=1 MOONCAKE_GIT_REF=<≥87b2f53c>` 的变体，**且不打 diff**（两个 diff 已在上游）；
   - libionic ABI 4 与 Rust router 照旧；核对 ROCm 10 下 `libclang` 的查找路径。
3. kit：从 PR #235 的 `examples/sglang_pd_glm5.2_agentx/` 复制一份成 `-main` 版本：
   - 去掉 `patches/`、`kf_overlay/`、`aiter_csv/` 的挂载，去掉 `BASE_MD5SUMS` 校验；
   - 环境变量按 2.4 节修改。

### 5.2 B0 配置（纯上游，InferenceX 合规）

| 项 | prefill（TP1 × PP4，GPU 0–3） | decode（TP4 + DPA4，GPU 4–7） |
|---|---|---|
| 并行与批 | `--pp-size 4`，`SGLANG_PP_LAYER_PARTITION=20,20,20,18`，`--disable-overlap-schedule --pp-async-batch-depth 1`，`SGLANG_PP_COMM_OVERLAP=1`，chunk / max-prefill 8192，SPF，mem 0.88，`--disable-custom-all-reduce` | `--tp 4 --dp 4 --enable-dp-attention`，mem 0.95（OOM 时退到 0.93），`--cuda-graph-max-bs-decode 256`，`--tokenizer-worker-num 4`，`--stream-interval 30`，`SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION=8`，**`--disable-custom-all-reduce`** |
| 缓存 | HiCache write_back、kernel IO、page_first。**大小先用 250 GB / 级，与 PR #235 对齐**；B6 臂再按 3 TB 规则加大 | 无 |
| 共同 | FP8 KV，`--dsa-*-backend triton`，max running 256，EAGLE K3（两侧都带），草稿 BF16（不设 PTPC），`index_share_for_mtp_iteration` 用 checkpoint 原值，`--enable-fused-qk-norm-rope --enable-aiter-allreduce-fusion`，`SGLANG_DP_USE_GATHERV=1` | 同左 |
| 传输 | Mooncake（镜像自带），`MC_DISABLE_HIP=1 MC_GID_INDEX=1 MC_MAX_MR_SIZE=1073741824`，8 张 ionic | 同左 |
| router | Infera Rust，kv-aware 20 / 2，session affinity prefill，guard release completion，decode input demand，`--decode-request-weight 400000` | — |
| 计分 | AgentX（InferenceX main 客户端），3600 s，K3 golden 2.99 | — |

节点只用 amdgpu 6.16 的（aus 上 sglang 做过的 n06-25 / n06-33，vLLM 记录里的 n10-29），避开 6.19 的显存重复计数（AMD_GEM 还 open）。
开跑前先做 `probe_node.sh` 式的节点检查。

### 5.3 门禁（每个臂都要过）

- 冒烟 6/6；GSM8K 1,319 题（真实接受率，strict ≥ 0.95）；InferenceX AL 门禁（K3 的 golden 2.99，在 0.95–1.05 内）；
- 长上下文：16k / 100k needle + GSM8K-in-context（PP 非末块等待、page table 行数都靠它）；
- 乱码探针：PR #235 用的 1,000+ 次探针，B0 与 B1 必做；
- HiCache 一致性检查（write_back 下同一个前缀两次的首 token 一致）。

### 5.4 实验臂（同节点成对，每个臂只改一项）

| 臂 | 相对 B0 的改动 | 要回答的问题 | 参考值 |
|---|---|---|---|
| **R**（参照） | PR #235 原 kit + 原镜像（v0.5.22-20261018，补丁 + KF + CSV + FP8 草稿），同一节点 | 节点是否正常，与历史 53,460 是否对齐 | 53,460（单节点 C104，400k） |
| **B0** | — | 纯上游能到多少 | 估计 49–52k（4+4 C104）：PR #235 的 52,830（BF16 草稿）去掉 custom all-reduce（−1.4%，当时的 CAR off 回退值）、KF indexer / top-k / MoE（约 −3–5%）、GEMM 表（约 −1–2%），再加上 #47278 / #48042 / #54238 在 main 上的实现可能带来的差异 |
| B0-724 | 换成同日的 rocm724 镜像 | Triton 3.8 对 prefill / > 128 行的影响 | 差值在 ±1% 以内就选 rocm10 |
| B1 | + #48302 分支，decode 开 custom all-reduce | #48302 的价值（上游优先级 1） | 当时 +1.3–5.5% |
| B2 | + Mooncake ≥ `87b2f53c`，设 `MC_ENABLE_DEST_LOCAL_RAIL=1 MC_IB_TIMEOUT=18` | 单节点 RDMA 回环上值多少 | 未知（跨节点时是可靠性收益） |
| B3 | + #48047，`SGLANG_HICACHE_WRITE_BACK_MIN_EVICT_TOKENS` 扫 0 / 128K / 512K | evict headroom 在新 eviction 实现上还有没有用 | E1 +2.8%；11-11 在 main 上 −4% |
| B4 | + #47897 / #47872（/ #47276）分支 | KF indexer / top-k 的价值 | 当时 KF 合计 +8%（含 sparse MLA） |
| B5 | + KF MoE overlay、+ GEMM 表（分两次） | 没有 PR 的两项值多少，决定要不要提 | GEMM 表约 +1–2% |
| B6 | HiCache 从 250 GB 加大到约 450–600 GB / 级（总量 ≤ 3 TB 且留出主机余量） | 规则更正后的容量收益 | HC500 当时 +1.7% |
| B7 | `--disaggregation-decode-allocation-policy prefill_complete`（两侧都设；PP prefill 已由 #45337 支持） | 晚分配在 P4D4 上是否转正（`vllm-to-sglang-backport-20261202` 3.3 节的 L0） | 10-20 在 2P1D 上 −4%（当时传输 1.4 GB/s） |
| 并发 | B0 与最好的组合各扫 C88 / C104 / C120 | 拐点在哪 | PR #235 是 C104 |

顺序：
1. R → B0 → B0-724，定镜像；
2. 然后 B1 / B2 / B7（结构性的）；
3. 再 B3–B6。

每臂 3600 s 单次，差值小于 1% 当作噪声。
跨节点对之间的差（3–4%）不拿来做结论。每轮都检查两件事：一是长会话 `16b968359e79` 是否跑完（它决定约 3.4% 的分数）；二是计分窗口里有没有 prefill 停顿或 KFD 撤队列（借用 vLLM 线的 `host_telemetry.sh` / `kfd_evict_summary.py`）。

### 5.5 产出

- `results/<臂>/`：分数、门禁结果、decode 步长拟合、prefill / decode 排队、KV 占用拆解（在跑 / 等传输 / 等预分配）；
- 每个上游 PR 一行"在新 main 上值多少"，直接放进对应 PR 的描述，推动 review；
- 新的 `patch.upstream.status.md` 段落（"v1.0.0-rocm10"），以及按 B0 + 已合入项整理的、可提交 InferenceX 的 recipe 草稿。

---

## 6. 待确认

1. 新 baseline 的 router 权重沿用 400k，还是按 vLLM 线的经验分段（C ≥ 128 用 125k，C ≤ 96 用 1M）？B0 先用 400k 与 PR #235 对齐。
2. B6 的 HiCache 上限：节点物理内存约 2.75 TB，prefill 4 个 PP 级加 decode 的主机内存都要留余量。是否按 vLLM 线的 1.9 TB 量级来定？
3. `--enable-dsa-fp4-indexer` 要不要提"草稿层排除"的 PR（让 MXFP4 indexer 能合规地用在 GLM-5.2 上），排在 baseline 之后。
4. 镜像的具体日期 tag，在计算节点拉取后确定，并按 digest 固定。

## 附：数据来源

- PR #235 的 kit 和 Dockerfile：`origin/feat/sglang-pd-glm5.2-agentx`（`deploy/docker/Dockerfile.sglang`、`deploy/docker/patch.upstream.status.md`、`examples/sglang_pd_glm5.2_agentx/`）。
- SGLang main `303484f3`：
  - `docker/rocm.Dockerfile`；
  - `.github/workflows/{release-docker-amd*.yml,pr-test-amd.yml,nightly-amd-mi355x-disagg.yml}`；
  - `python/sglang/srt/{environ.py,arg_groups/pd_disaggregation_hook.py,arg_groups/serving_hook.py,disaggregation/prefill.py,layers/dp_attention.py,layers/attention/dsa_backend.py,mem_cache/pool_host/*.py}`；
  - `python/sglang/kernels/ops/attention/dsa/triton_sparse_mla.py`。
- `dev/pd_opt/glm_5.2_agentx` 分支：
  - `llying/inferencex-4629-nopatch-20261113/`（rocm10 退化的根因、issue 草稿）；
  - `llying/inferencex-5138-infera235-features-20261119/`（11-19 在 `703e763d` 上的逐项核对）；
  - `llying/dp-graph-variant-fix-aus-20261103/`。
- InferenceX main：`inferencex-e2e/configs/amd-master.yaml`、`inferencex-e2e/docs/MODELS.md` 第 116–129 行。
- aiter main：`aiter/configs/model_configs/`。
- Mooncake：#4540 / #4541 / #5680 / #5584 / #5587，release `v0.3.14`。
