# DeepSeek-V4.1-Flash 1P1D AgentX recipe：外部依赖和我们的 PR 总表（12-17）

现在的 recipe（内部叫 u16）是 Infera `llying/dsv41-upstream-wip` 3e836a927 构建的镜像
`infera-vllm-dsv41:3e836a927fe5-nc0e35334-m89994346-p2d4969d1`，再加三组覆盖文件：
- 镜像 = ROCm nightly `c0e35334`（ROCm、torch、aiter、MORI / UMBP、Mooncake、FlyDSL 都用 nightly 自带的）+ vLLM main `899943466`（12-07）重新构建 + `examples/vllm_1p1d_dsv41_flash/vllm-prs.txt` 里的 PR 提交（`deploy/docker/Dockerfile.vllm-main.dsv41`）。
- 覆盖文件（`crusoe-pack/overlay/u16`、`overlay/rope/aiter`）：融合 Q RoPE（vLLM 侧 + aiter 侧）、#72385 的跟进修复、decode MoE combine 重叠（只在 D 上开）。

整体性能（实测，1152 并发 AgentX，约 105 分钟一轮，tok/s/GPU）：
- 这个 recipe 6 轮正式轮（3 台机器，都不是作业首轮）842,331–853,339，均值 847,824。
- 同一台机器上和 k50 的旧镜像各跑一轮：842,331 对 835,496（+0.8%）。k50 的历史范围是 837,729–863,378，已经对齐。
- 把 prefill 调度换成 #73258 + 新版 #72396 / #72397 的版本（表里第 15、16 行的新代码）：856,943（一轮，另一台机器）。

状态都是 12-17 08:xx 用 `gh` 实查的；"和 main 有没有冲突"是本地用 `git merge-tree` 对 main `50e9608daf` 试合的结果。

## 0. 总表

收益一栏的两种测法：
- **两卡 A/B/A**：同一台机器、同一组 2 张卡，依次跑"不带 PR → 带 PR → 不带 PR"，每段重启服务。百分比 = 带 PR ÷ 两次不带 PR 的平均 − 1。prefill = 16384 输入 / 32 输出；decode = 1024 / 1024、并发 64；decode512 = 1024 / 1024、并发 512。
- **整轮 PD**：上面那种 1152 并发的整轮，比的是整轮总吞吐。不同机器之间约有 ±0.65% 的差异。

| # | PR | 作者 | 做什么 | recipe 里怎么用 | 收益（实测，另有注明的除外） | 现在的状态 | 距离合入还要做的事 |
|---|---|---|---|---|---|---|---|
| | **外部依赖** | | | | | | |
| 1 | 基础镜像 | — | ROCm nightly `c0e35334` + vLLM main `899943466` | 镜像的底 | — | — | 底移到包含第 3、4 行的 main（例如 `44d15cc43` 或更新）之后，PR 清单可以删掉那两行；换底要重跑一轮整轮确认 |
| 2 | [vllm#63998](https://github.com/vllm-project/vllm/pull/63998) | luoyuctl | Mooncake：prefill 第一步就生成停止符（请求以 STOPPED 结束）时，也把 KV 发给 D；否则 D 拿不到 KV | 镜像里，无开关 | PD 能正确运行的前提，不是性能项 | 开着，非 Draft；没有维护者 review；CI 被 pre-run-check 挡住（见 §2）；和 main 无冲突；最后更新 12-08。recipe 钉的是 `22c472095f`，现在的头 `da67c5ceda` 只是多合了一次 main | 等维护者 review，不在我们手里；需要的话由你去找 Mooncake 连接器的维护者催 |
| 3 | [vllm#72215](https://github.com/vllm-project/vllm/pull/72215) | whx-sjtu | 提高 libzmq 的 socket 上限，D 同时拉很多 KV 时不再报 EMFILE | 镜像里 | PD 运行的前提 | **已合入**（12-08），main `44d15cc43` 起已包含 | 底移过去后从清单删掉 |
| 4 | [vllm#71195](https://github.com/vllm-project/vllm/pull/71195) | whx-sjtu | ROCm 的 KV 存储带 padding 时，Mooncake 仍按 block-major 识别 | 镜像里 | PD 运行的前提 | **已合入**（12-07），main `44d15cc43` 起已包含 | 同上 |
| 5 | [vllm#69230](https://github.com/vllm-project/vllm/pull/69230) | Ar4ikov | Model Runner V2 + 投机解码：验证步的 logits 计入显存 profiling | 镜像里（用它合过 main 的版本） | 替代以前的显存余量补丁，避免 decode 启动后 OOM；不是性能项 | 开着；作者 11-30 请求 review，至今没有维护者回应；CI 被 pre-run-check 挡住；和 main 无冲突 | 等维护者 review |
| 6 | [vllm#70331](https://github.com/vllm-project/vllm/pull/70331) | fanxingran | gfx950 上，大批量 eager MoE 把 dispatch / combine 切片，和专家计算重叠 | #72394 的前两个提交就是它（内容相同） | 和 #72394 一起算，见第 12 行 | 开着，非 Draft；没有 review；CI 9 项通过；和 main 无冲突；最后更新 11-30 | 等维护者 review。#72394 的"通信用普通流"提交改的是它的函数，需要和作者对齐（或等它合入后由 #72394 来改） |
| 7 | [vllm#73258](https://github.com/vllm-project/vllm/pull/73258) | Yiranwu | 调度策略改成 `Ordering` 类（删掉了旧版 #72396 用的挂接点） | 现在的 recipe 没用；新版 #72396 / #72397 叠在它上面 | 接口本身不改性能 | Draft；和 main 冲突（`dp_prefill_hold.py`、`scheduler.py`），带 needs-rebase 标签；最后更新 12-15 | 作者 rebase、转正、维护者 review |
| 8 | [aiter#7997](https://github.com/ROCm/aiter/pull/7997) | Fangzhou-Ai | sparse MLA kernel 可选融合 Q RoPE + fp8 转换，省掉单独处理 Q 的一遍 | 覆盖文件：我们 fork 上 rebase 并按 review 改过的版本 | 见第 18 行 | 开着；aiter 维护者 vgokhale 12-13 要求修改（4 条），作者之后没有回应；和 aiter main 冲突。aiter 12-13 发了 v0.1.32，不包含它 | 作者按 4 条意见修改（我们 fork 分支 `llying/sparse-mla-fused-q-rope` 已经改好；回复草稿按你 12-17 的决定先不发）→ 合入 → aiter 发版 → vLLM 升级 aiter |
| | **我们的 PR** | | | | | | |
| 9 | [vllm#71277](https://github.com/vllm-project/vllm/pull/71277) | 我们 | naive DP all-gather 之前先量化成 MXFP4，AITER MoE 直接用量化好的数据；按模型打开（目前只有 GLM-5.x） | 镜像里（随 #72388 一起） | 单独对 DeepSeek-V4.1 不生效（模型没打开开关，a4w4 也不在它的范围内），收益要看第 10 行 | 开着，非 Draft；shen-shanshan 12-09 approve；有 ready + verified 标签；CI 310 项通过。但 12-14 起和 main 冲突（`naive_dp_ep.py`） | 合入 main 解决冲突、重跑 CI、请有合入权限的人合入。你计划把 #72388 并进来，那样改动范围变大，要重新 review |
| 10 | [vllm#72388](https://github.com/vllm-project/vllm/pull/72388) | 我们 | 叠在 #71277 上：DeepSeek-V4.1 的 a4w4 MoE 也走 MXFP4 dispatch，按专家的 token 窗口判断用不用 | `VLLM_ROCM_USE_AITER_MOE_FP4_DISPATCH=1`（P、D） | **最大的一项。** 两卡 A/B/A：prefill +16.9%（TTFT p50 1,493 → 1,107 ms），decode512 +4.5%，decode −0.5%（每步只有约 192 token，低于门槛，不走这条路径，作为对照）；GSM8K 0.961 / 0.964 / 0.964。整轮 P/D 没做开关对比（recipe 每轮都开着；开着时 GSM8K 200 题 0.975、needle 16k/64k/128k 全对） | Draft；能和 main 无冲突合并；CI 没跑（没有标签）。12-17 15:10 正文只更新了结果部分（两卡端到端 + GSM8K + "P/D 开关对比没做"），其余还是 12-15 推代码之前的写法；完整的新正文草稿按你的决定先不发 | 你 review 后和 #71277 合成一个 PR |
| 11 | [vllm#72385](https://github.com/vllm-project/vllm/pull/72385) | 我们 | MoE combine 用 FP8 交换代替 BF16 reduce-scatter（all-gather / reduce-scatter 后端），有损 | `VLLM_MOE_AG_RS_FP8_COMBINE=1`（recipe 用的是 PR 版本 + 跟进修复覆盖文件；跟进修复已经进了 PR） | 两卡 A/B/A：prefill +5.3%，decode +0.3%，decode512 +1.2%；GSM8K 不变 | Draft；正文 12-15 已更新（含重测的耗时表）；和 main 无冲突；CI 没跑 | 转正、请维护者加标签跑 CI、review。#71125（第 20 行）合入后，D 的 decode 会改走 AITER reduce-scatter，这一项在 D 上的效果要重测 |
| 12 | [vllm#72394](https://github.com/vllm-project/vllm/pull/72394) | 我们（前两个提交是 #70331） | 把 #70331 的切分重叠推广到任意 DP 大小、可配的切片数、token 门槛，共享专家也放进重叠窗口；切分的通信用普通流 | `VLLM_ROCM_MOE_SPLIT_AG_RS=1` 等 4 个变量（只在 P 上）；recipe 里的"普通流"修复来自 fork 分支，已经并进 PR | 整轮 PD：去掉它（连同 #70331）822,207 对 847,824，**−3.0%**，TTFT 约翻倍（不同机器）。两卡、P 用静态 HIP 队列时：单独 +23.7%，生产配置 +9.6%。默认动态队列下，同一个服务先跑过 decode 再跑 prefill，收益会消失 | Draft；正文 12-17 已更新；和 main 无冲突；CI 没跑 | #70331 先合入（或两者合并）；普通流的改动和 fanxingran 对齐；转正、CI、review |
| 13 | [vllm#72384](https://github.com/vllm-project/vllm/pull/72384) | 我们 | 可选：UVA 缓冲用 HIP VMM 主机内存。KFD 的 userptr 页在内存规整时会被挪动，进而驱逐 GPU 队列；换成 VMM 后不会 | `VLLM_ROCM_UVA_HIP_VMM=1` | 吞吐不变（prefill −0.2%，decode +0.4%）；价值在稳定性，但没有 PR 层面的驱逐数据 | Draft；12-15 推了两处修改（NUMA 节点只查一次、池槽保持 pinned），正文没跟着改；和 main 无冲突；CI 没跑 | 正文补上这两处修改；最好补一份稳定性证据；转正、CI、review |
| 14 | [vllm#72389](https://github.com/vllm-project/vllm/pull/72389) | 我们 | a4w4 只用于主模型，DSpark 草稿模型的 MoE 保持发布时的精度 | 配合 `VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4=1`（P、D） | 吞吐没有可测的影响；GSM8K 和接受长度不变。这是精度规则要求的修正 | Draft；测试修复 12-15 已推（`31cb515a80`），但正文还写着旧代码的 2 个测试失败；和 main 无冲突 | 正文换成新的单测结果；转正、CI、review |
| 15 | [vllm#72396](https://github.com/vllm-project/vllm/pull/72396) | 我们（现在的 4 个提交作者是 Yiran Wu） | 最短 prefill 优先：先服务剩余 prefill 少的请求，有等待上限；现在实现成 #73258 上的一个 `Ordering` | P：`--scheduling-policy shortest_prefill_first`。recipe 里还是旧实现（PR 12-10 的提交） | 和 #72397 一起，整轮 PD：826,862 → 856,943（**+3.6%**，不同机器），TTFT p50 / p90 7.11 / 17.83 → 3.12 / 7.79 s；GSM8K 都是 0.975 | Draft；12-17 推了合并提交、发布了新正文；继承了 #73258 的冲突；正文没有 @ Yiran | 等 #73258 更新或合入后再合一次；Yiran 是否同意由我们承载他的提交，还没问；转正、CI、review |
| 16 | [vllm#72397](https://github.com/vllm-project/vllm/pull/72397) | 我们 | 调度器在接纳请求之前先问 KV 连接器命中多少（新的连接器接口，含 MultiConnector、Mooncake；UMBP 提前查询），让最短 prefill 优先在有外部 KV 层时也能排序 | UMBP `lookup_prefetch_limit 8`（P）。recipe 里是旧实现 | 同上（两者一起测） | Draft；12-17 推了合并提交、发布了新正文，改了标题；继承 #73258 的冲突 | 等 #72396 / #73258；新的连接器接口要 KV 连接器维护者认可；转正、CI、review |
| 17 | [vllm#74895](https://github.com/vllm-project/vllm/pull/74895) | 我们 | 可选：decode 时把 FP8 combine 和 GEMM2 按列块重叠（DeepSeek-V4.1 a4w4 AITER MoE） | `VLLM_ROCM_AITER_MOE_COMBINE_OVERLAP_PARTS=2`（只在 D 上；recipe 用的是覆盖文件，是这个 PR 第一个提交的代码） | 两卡：生产 decode 批大小 +2.3%；每卡 32 并发 −3.8%，decode512 −4.3%。整轮 PD（AUS 机器）：上一版 recipe（不开这项）→ 这一版 828,498 → 854,302（+3.1%，同一作业、相隔约 9 小时，不是交替跑的） | Draft；正文 12-17 已更新；和 main 无冲突；CI 没跑 | #72385 先合入（它叠在 #72385 上）；小批量会亏，所以保持可选；用到了 AITER 的私有接口，review 可能会提意见；转正、CI、review |
| 18 | 融合 Q RoPE（vLLM 侧，**还没开 PR**） | 我们（移植自 Fangzhou Ai 的 #67800，保留署名） | prefill 时调用 aiter 的融合 kernel，代替单独处理 Q 的那一遍 | 覆盖文件；`VLLM_ROCM_AITER_SPARSE_MLA_FUSED_Q_ROPE_MIN_TOKENS=2048` | 两卡：prefill +2.5%（两次不带 PR 之间漂移 +0.9%）。整轮 PD 看不出差别（AUS 上的两轮对比） | fork 分支 `llying/exp-rope-on-44d15cc`（`8f663b8dbd`），没有开 PR。vLLM main 固定的 aiter 里没有这个功能，现在开 PR 测试也只会被跳过 | 先走完第 8 行（aiter 合入、发版、vLLM 升级 aiter），再开 PR |
| 19 | [vllm#72381](https://github.com/vllm-project/vllm/pull/72381) | 我们 | 辅助流（共享专家并行计算用的那条流）以高优先级创建 | `VLLM_AUX_STREAM_HIGH_PRIORITY=1`（还在 recipe 里） | 没有收益：prefill +1.0%，decode −0.5%，decode512 −2.1%，都在漂移内。HIP 默认忽略流优先级 | **12-17 已关闭**，附了说明 | 不合入。下次重建镜像时从 recipe 去掉 |
| | **相关、但不在 recipe 里** | | | | | | |
| 20 | [vllm#71125](https://github.com/vllm-project/vllm/pull/71125) | 我们（GLM-5.2 recipe 在用） | Model Runner V2 下恢复 AITER DP all-gather / reduce-scatter 的"uniform batch"判断（重构后这条快速路径一直没生效） | 不在 recipe 里。D（DP2、`FULL_DECODE_ONLY` 图、没关 custom all-reduce）会走到这条路径 | DeepSeek-V4.1 上没测。其他模型实测：GLM-5.2 DP4 decode 步长 −2.4% / −3.3%；DeepSeek-V3 DP8 1k/1k c128 吞吐 +9.2% | 开着，非 Draft；有 ready + verified 标签；12-17 08:41 推了新 head `65bdcbac76`。Fangzhou-Ai 12-11 说它改了通用 CUDA graph 路径，需要 njhill review | 等 njhill 等维护者 review。合入后 D 的 decode combine 会改变（见第 11、17 行），要在 D 上重测（见第 4 节） |
| 21 | [vllm#71278](https://github.com/vllm-project/vllm/pull/71278) | 我们（GLM-5.2 recipe 在用） | MXFP4 dispatch 时把 4 个张量（FP4 数据、scale、专家 id、权重）打包成一次 all-gather | 不在 recipe 里 | DeepSeek-V4.1 上没测。GLM-5.2（叠在 #71125 上）：AITER v0.1.29.post1 上 decode 步长 −1.2% / −1.1%；AITER v0.1.31.post1 上 −0.2%（噪声内）；不带 #71125 时 +0.4% | 开着；ready + verified；需要 rebase | 只有走 AITER all-gather 时才有用，所以先等 #71125；新 AITER 上已经没有收益，建议关掉或转 Draft；和 #72388 改的是同一段代码，#71277 和 #72388 合并后要重新适配 |

## 1. 合入顺序（谁挡着谁）

- #71277 → #72388：你计划合成一个 PR，这样就没有先后问题了。
- #70331 → #72394：#70331 是别人的 PR，11-30 之后就没有动静。
- #73258 → #72396 → #72397：#73258 现在是 Draft，而且和 main 冲突。
- #72385 → #74895。
- aiter#7997 → aiter 发版 → vLLM 升级 aiter → 融合 Q RoPE 的 vLLM PR。
- 没有前置依赖、可以直接推进的：#72384、#72389、#72385（都还是 Draft）。#63998、#69230 是别人的，只能等。

## 2. 所有 Draft 共同的阻塞：上游 CI 没有跑过

vLLM 的 `pre-run-check` 要求满足以下任一条件，否则后面的 CI 一律不跑：
- PR 带 `verified`、`ready` 或 `ready-run-all-tests` 标签；
- 作者已有至少 4 个合入的 PR（llying-001 现在只有 1 个）。

所以我们所有 Draft PR 的 CI 都停在这一步（第 10–17 行），#63998、#69230 也是同样情况。#71277、#71125 有标签，CI 是全的。检查的失败信息里写明"AI agent 不要去请求加标签"，所以这件事需要你（或同事）找维护者。

## 3. 更正

之前的文档（REVIEW-1214-PRs §12.15 状态表）把 #71277 写成"别人的 PR"。实查作者是 llying-001，是我们自己的 PR。

## 4. 和 GLM-5.2 recipe 的关系（12-17）

对比对象是 GLM-5.2 P4D4 recipe（`vllm_glm52_agentx/llying/vllm-p4d4-aus-20261127/patches/REVIEW.zh-CN.md`，补丁清单在 `deploy/docker/patches/vllm_glm52/series.txt`）。我们没有 GLM-5.1 的 recipe。

### 4.1 两边都用的 PR

只有 **#71277**。GLM 通过模型自己声明允许（`glm_moe_dsa`）打开；DeepSeek-V4.1 通过叠在上面的 #72388 打开。

其他看起来相关、但实际不共用的：

| PR | GLM-5.2 | DeepSeek-V4.1 | 说明 |
|---|---|---|---|
| #71125 | 用 | 不用 | D 会走到它的路径，效果没测（第 4.3 节） |
| #71278 | 用 | 不用 | 只在走 AITER all-gather 时有用；新 AITER 上 GLM 也测不出收益 |
| #69616（DP + EP 下融合共享专家只算一次） | 在补丁清单里，但 GLM 部署没开 EP，实际不起作用（GLM 文档 12-03 已更正） | 走不到 | 只在 DP + EP 下起作用。DeepSeek-V4.1 部署也没开 EP（D 日志："no --enable-expert-parallel"）；而且 DeepSeek-V4.1 的 AMD 实现不支持融合共享专家，遇到会直接报错 |
| #58710（去掉 sparse MLA metadata 的一次 GPU→CPU 同步） | 用 | 走不到 | 改的是通用 `ROCMAiterMLASparseMetadataBuilder`；DeepSeek-V4.1 用自己的 `DeepseekV41ROCMAiterMLASparseMetadataBuilder`，它和父类里都没有这次同步（代码查过） |
| #61985、#72480（indexer cache 用 FP8 / MTP 草稿保持 FP8） | 用 | 不用 | DeepSeek-V4.1 自带 MXFP4 indexer，代码不同 |
| #72385、#74895、#72394、#70331（DP MoE 通信） | 不用 | 用 | GLM 的 P 是 PP4、不走 DP；D 有 #71125 后 decode 走 AITER reduce-scatter，基本用不上 |
| #72396、#72397（最短 prefill 优先 + 外部 KV 提前查询） | 不用 | 用 | GLM 用 CPU KV 层，那个连接器没实现提前查询接口 |
| #72384（UVA 缓冲改用 HIP VMM） | 不用 | 用 | 问题（KFD 回收 userptr 时清掉 GPU 队列）在 MI355X 上是通用的，GLM 同样用 Model Runner V2 的 UVA 缓冲，可能也受影响（推断，没测） |
| #63998、#69230 | 不在清单 | 用 | 分别是 Mooncake PD 和 Model Runner V2 投机解码的通用修复，GLM 是否受影响没查 |

### 4.2 可以合成一个的

| 组合 | 建议 | 理由 |
|---|---|---|
| #71277 + #72388 | 合（你已计划） | #72388 的窗口逻辑替换 #71277 的常量，DeepSeek-V4.1 开关只有几行；合并后一个 PR 同时有 GLM-5.2 和 DeepSeek-V4.1 两个模型的数据，正好回答"只在 GLM 上测过"的质疑。代价：#71277 已 approve，合并后要重新 review；#71277 现在也需要 rebase |
| #71278 | 不合，建议关掉或转 Draft | 新 AITER 上没收益；如果硬合进 #71277，会让已 approve 的 PR 多出一块没有数据支持的代码 |
| #70331 + #72394 | 可以，需要作者同意 | #72394 已经包含 #70331 的两个提交；#70331 11-30 后没动静，合并能去掉这个依赖。要保留原作者署名 |
| #72385 + #74895 | 不合 | #72385 是干净的正收益；#74895 小批量会亏，还用了 AITER 私有接口，合在一起会拖累 #72385 |
| #72396 + #72397 | 现在不合 | 收益只在两者一起时测过，但 #72396 是 Yiran Wu 的代码、依赖 #73258；#72397 改 KV 连接器接口，review 的人不同 |
| #72389 与 #72480 | 不能合 | 原则一样（草稿模型保持发布时的精度），代码完全不同。可以考虑以后抽一个共用的"当前是否在加载草稿模型"标志 |

### 4.3 为什么 #71125、#71278 没进 DeepSeek-V4.1 recipe，会不会有用

**没进的原因（都不是测出来的决定）：**
- 这两个 PR 来自 GLM 那条线，当时的规则是"#71277 / #71278 不动"，由 GLM 那边处理。
- 12-09 的 GLM 文档写过"DeepSeek-V4.1 部署用不到 #71125 的路径"。这个判断是错的：12-14 读代码发现 Model Runner V2 下 FULL 图捕获时 `batch_descriptor` 是空的，AITER all-gather / reduce-scatter 从来没开过；D 是 DP2 + `FULL_DECODE_ONLY`，加上 #71125 就会开。但那时 recipe 已经作为对齐目标固定，没有加进来测。
- #71278 只在走 AITER all-gather 时有用，没有 #71125 它对 DeepSeek-V4.1 没有作用。

**会不会有用（推断，没测）：**
- #71125 只影响 D 的 decode。加上后，D 的 uniform decode 图里 dispatch 改走 AITER all-gather，combine 改走 AITER reduce-scatter（BF16）。按 #72385 的设计，AITER reduce-scatter 优先于 FP8 combine，所以这些步骤里 FP8 combine（#72385，两卡 decode512 +1.2%）和 combine 重叠（#74895，生产 decode 批大小 +2.3%）都不再生效。净效果 = AITER 通信的收益 − 这两项的收益，正负不确定。GLM 是 DP4、DeepSeek-V3 是 DP8；DP2 只有一个对端，AITER 相对 RCCL 的优势可能更小。
- #71278 在 DeepSeek-V4.1 上预计没有或很小的收益：要先有 #71125，而且新 AITER 上 GLM 都测不出来。
- 要下结论，需要在 D 的配置上做同一节点交替对比：recipe 对比 recipe + #71125，测生产 decode 批大小、decode512、每卡 32 并发；有正收益再跑整轮 PD。按规则，每个作业先跑一轮不计分的预热。
- 12-17 决定：现在先不测，等 #71125 合入上游后再测。
