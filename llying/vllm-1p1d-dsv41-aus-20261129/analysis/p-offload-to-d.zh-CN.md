# 把 P 的工作挪到 D？（DSV4.1-Flash 1P1D AgentX，2026-12-05，只读分析）

数据与源码：
- 运行：H/040 k43 @ c1152 正式（`w/logs/cr-H-040-k43-c1152-formal-1205T1218`），计分窗口 13:13:25 起 3600 s。用到 router.log、steplog-p/-d、analysis/window-metrics.txt。
- Router 源码：镜像 tag 054985cc1e03 就是 Infera 的提交 `054985cc1e03`。用 `git archive` 导出到 `src/infera-src/git-054985cc/`。从镜像层解出的 python 包放在 `src/infera-src/d557b0e1977e/`，与 git 版逐文件比对一致。Rust router 在镜像里只有二进制，源码取自 git。
- vLLM 源码：`src/img/vllm`。
- trace：`semianalysisai/cc-traces-weka-062126`，98,827 个请求。
- 脚本：`scripts/pdoff_{newtok,picks2,ppair2,dsteps}.py`（都用 `python3 -I` 运行，只读）。

## 0. 结论

**不值得把 P 的工作挪到 D。** 原因有三条：
1. 两堵墙离得很近。k43 之后，c1152 已经受 P 限制，D 的 KV 墙只比 P 墙高约 3–5%。
2. D 做 prefill 的单位代价比 P 高，约 1.4 倍。D 一出现 prefill，这一步就不能走 FULL 图，每步多 57 ms。
3. 所以无论往哪个方向挪，理论上限都只有 **≤ +1%**，实际很可能是 0 或负数。

另外，router 本身也做不到，要改 Rust 代码，还要同时改 D 的 rank 选择方式（详见第 1 节）。

| 选项 | 本镜像可行性 | P 工作可减少 | c1152 端到端 | D 侧代价 | 建议 |
|---|---|---|---|---|---|
| (a) D 本地前缀 + 本地 prefill | vLLM 侧可行；router 不支持（要写补丁） | 候选约占 P 的 20%，按命中概率约 8–14% | f=10% 时为负（D 时间 +14%，D 在跑 365 → 约 420，超过约 395 的墙）；最优 f≈1–2%，≤ +1% | 每个本地 prefill 请求约 30 ms D 时间（P 上只要 21 ms），同步拉长 ITL；D 前缀缓存本身不占 KV | 不做 |
| (a′) 只开 D 前缀缓存（P→D 只拉缺的块） | 可行（改配置） | 0（P 仍要算） | 约 0 | 失去 engine 侧 DP 均衡 | 不做 |
| (b) P 两 rank 更好地均衡 | 配置项已有（`KV_PREFILL_W` / `SESSION_AFFINITY`）；按步长代价均衡要改 router | 最多 1.2% P 产能 | ≤ +0.3…+0.6% | 无 | 先测量，不单独排一轮 |
| (c) P/D 换角色、在 D 上做 prefill 的开关 | 不存在 | — | — | — | — |

**更大、而且还在 P 上的一项**：P 两 rank 都不满步的时间占 3.7%，损失 2.5% 的 P 产能。这时就绪队列已经空了，等待队列里平均还有约 77 个请求，大多是在等 KV 装载。这一项比 (b) 大一倍。第一步是给 P 调度器加一个计数，在下一个已排队的正式轮里顺带采集（见第 4 节）。

## 1. (a) D 本地前缀 + 本地 prefill

### 1.1 可行性

**Router 不支持（Rust，提交 054985cc）。**
- 只要 P、D 两个池都存在，每个请求都走 `disagg::dispatch`。mixed 池只在没有 P/D 时才用（`rust/router/src/proxy.rs:860-876`）。
- `dispatch` 每次都会同时选 P 和 D（`disagg.rs:83-102`）。vLLM Mooncake 的处理方式是：P 算完 prefill 并多出 1 个 token，D 再去拉 KV（`disagg.rs:158-162`）。
- 没有"只发 D"的分支，也没有"D 命中则跳过 P"的策略。按关键词 `skip.?prefill|decode.?only|local.?prefill|role.?switch|prefill_on_decode` 搜 `rust/router/src` 和 `infera/router`、`infera/engine`，都没有结果。
- Python router 里的 `_stream_decode_only`（`infera/router/disagg.py:1139`）只是 serial pull 方式下 P 已经结束后转发 D 的流，不是绕过 P。

**Router 看不到 D 的前缀，也选不了 D 的 rank。**
- D 的启动参数是 `--no-enable-prefix-caching --no-enable-kv-events --kv-events off`，并设了 `INFERA_VLLM_DP_ENGINE_LB=1`（kit `engine/leg.sh:141-147`）。
- 设了这个变量后，D 引擎以单个 worker 注册，不带 DP 身份，由 vLLM 自己选 rank（`infera/engine/vllm/args.py:226-240`）。router 日志里 Decode 的 pick 也确实没有 `#dp`。
- kv_event 明确不跟踪 decode 池（`kv_event.rs:245-266`）。
- 所以要实现"下一轮回到持有前缀的那个 D rank"，需要三处一起改：
  1. 去掉 engine LB；
  2. 打开 D 的 kv events；
  3. router 新增分支：同时满足"D rank 有命中、新 token ≤ N、本会话上一轮就在这个 rank"时只发 D，并带上 rank 头。
- 第 1 项与 glm52 G11 的结论冲突：engine LB 优于 router 选 rank，因为 router 选 rank 会让各 rank 填得不均。

**vLLM 侧已经支持。**
- D 收到不带 `kv_transfer_params` 的请求时，Mooncake 返回 `(0, False)`，按普通本地 prefill 处理，可以用本地前缀缓存（`distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1203-1204`）。
- 开了前缀缓存后，P→D 只拉没有命中的块；前缀全部命中时，只通知 P 释放（同文件 `:1206-1213`、`:1229-1238`）。
- 所以 vLLM 一侧不用改代码。

### 1.2 trace 里有多少 P 工作可以吸收

脚本 `pdoff_newtok.py`：
- "新 token 相对上一轮"按同一轨迹的上一个请求算公共前缀，对应 D 留着上一轮的情况。
- "相对任何先前请求"对应 P 缓存的理想情况。
- 间隔取 `think_time`，上限 300 s。

| 量 | 均值 | p50 | p75 | p90 | p99 |
|---|---|---|---|---|---|
| 新 token（相对上一轮） | 9,367 | 1,792 | 3,200 | 13,248 | 142,528 |
| 新 token（相对任何先前请求 ≈ P 实算） | 3,702 | 1,600 | 2,944 | 5,888 | 41,344 |
| 轮间间隔 s（续轮） | 19.8 | 2.36 | 6.32 | 38.7 | 300 |

- 续轮占 97.9%。间隔 ≤ 1 / 2 / 5 / 10 s 的比例分别是 32% / 46% / 69% / 83%。
- 小请求很多，但它们的 token 量很小：

  | 续轮条件 | 占请求 | 占 P token |
  |---|---|---|
  | 新 token ≤ 1k | 34.7% | 4.3% |
  | 新 token ≤ 4k | 79.5% | 30.8% |
  | 新 token ≤ 4k 且间隔 ≤ 5 s | 52.7% | **20.1%** |
  | 新 token ≤ 8k 且间隔 ≤ 10 s | 71.9% | 35.5% |

- 很多轮"相对上一轮"的新 token 明显大于"相对任何先前请求"的值（均值 9.4k 对 3.7k），说明前缀经常来自更早的请求（子 agent 或分支），D 上留着上一轮并不够用。

**D 上能留多久。**
- 前缀缓存下，已释放但仍可复用的块留在空闲队列里，按 LRU 淘汰。D KV 的"占用率"本来就把它们算作空闲（`v1/core/block_pool.py:681-715`、`:912-923`）。
- 每个 rank 每秒释放约 13.2 个请求 × 约 141k token（router 的 request_blocks 均值约 1,100 × 128），合计约 1.9 M token/s。
- 按每 rank 约 70.8 M token 的容量，在 D KV 占用 0.79（均值）/ 0.85（p50）/ 0.94（p90）时，一个前缀能保留约 8 / 5.6 / **2.1 s**。
- 释放时尾块先进淘汰队列（`v1/core/kv_cache_manager.py:650-653`），所以部分淘汰的结果是缺尾巴，D 仍要补算。
- 综合估计：候选里约 40–70% 能在 D 上完整命中，**可吸收的 P 工作约 8–14%**（上限按 20% 算）。

### 1.3 D 侧代价

D 每步时间（`pdoff_dsteps.py`，k43，两个 rank，在跑 ≥ 200）：
- FULL 图的纯解码步拟合为 30.0 + 0.106 R ms。
- 不走图（NONE）的步有 585 个，平均比拟合**多 57 ms**；带 2.5–3k prefill token 的步多 60–62 ms。
- D 用的是 `FULL_DECODE_ONLY` 图：只要一步里混进 prefill，这一步就整步 eager。D 的预算 `max-num-batched-tokens 4096` 减去约 1.1k 解码 token，一步大约能放 2 个本地 prefill（均值约 1.45k token）。
  - 摊下来每个请求约 30 ms 的 D rank 时间；
  - 同样的工作在 P 上约 1.45k × 14.4 µs = 21 ms（P 满步 472 ms / 32k token）；
  - 而且这 60 ms 会叠加到同 rank 约 365 个在跑请求的 ITL 上。
- D 本地命中没有 KV 装载，DSV4.1 的 SWA 有界回放要重算命中尾部的一个窗口（`v1/core/sched/scheduler.py:1179-1190`、`:3667-3680`）。所以就算新 token 很少，这一步也不是均匀 decode，照样走 eager。

**闭环估算（k39 模型口径，c1152：QPS 26.45，每请求 P 实算约 5.0k token）。**
- 吸收 f = 10%：
  - 约 13.2k token/s，即约 4.6 个请求/s/rank → 约 2.3 个混合步/s/rank → D 时间 +14%，D 步长有效值约 +16%。
  - 于是解码时间 +16%，D 在跑 365 → 约 420，超过约 395 的 D KV 墙（KV p90 已经是 0.943）。
  - P 侧 ρ 从 0.955 降到 0.86，TTFT 下降。但新增的解码时间大于 TTFT 的下降，c1152 净值为负，并伴随抢占。
- 平衡点：设 P 墙 × (1+f) = D 墙 × (1 − 1.4f)，D 墙比 P 墙高 3–5% → f ≈ 1.2–2% → **峰值最多 +1…+2%**。
  - 这还要假设命中能准确预测、ITL 的下降可以接受。
  - 而 c1152 时两边效果互相抵消：f = 3% 时 TTFT 约 −1.1 s，解码约 +1.2 s。
- 实现成本：router 新分支、D 的 rank 选择交给 router、打开 D kv events、开 D 前缀缓存，再加门禁，约 1–2 周。

**(a′) 只开 D 前缀缓存（P→D 仍然照常）。**
- 只减少 RDMA 拉取的字节数，P 一个 token 都不少算。现在 P 侧 Mooncake 传输均值 62 ms，不是瓶颈。
- 前提还是去掉 engine LB。
- 收益约 0，不做。

## 2. (b) Router 层面：P 两 rank 均衡

**现在的策略。**
- cost = −w·hits(rank) + active_blocks(rank) + recent(rank)，其中 w_prefill = 20（`policy.rs:331-332`、`:722-741`；kit `common.sh:147`）。
- active_blocks 是这个 rank 所有在途请求的**去重块数**，包括已命中的块。它衡量的是上下文体量，不是要现算的量（`policy.rs:873-882`）。
- recent 记录的是"GPU 未命中块"，也就是把主机层命中也算成了要现算（`policy.rs:842`）。

**实际情况（`pdoff_picks2.py`，计分窗口内 96k 次 P pick）。**
- active_blocks p50 约 73k、p90 约 153k，而 20 × 命中只有约 1.4–2 万。可见负载项起主要作用。
- **27.5% 的 pick 落在没有 GPU 前缀的 rank 上**，由共享的 UMBP 主机层补上。GPU 命中份额 65.6%，引擎实测总命中 0.981。
- 所以 router 已经主要是在做负载均衡。

**锁步损失（`pdoff_ppair2.py`，按 wall 时间配对两 rank 的步）。**
- 两 rank 都满步 91.4%，一个满一个不满 4.9%，都不满 3.7%（F/060 k39 时是 8.1% / 4.6%）。
- 折算成 P 产能损失：一满一不满 1.2%，都不满 2.5%。
- 一满一不满时，不满的那个 rank 每步只有 p50 14.2k token、6 个请求，而 n_new p50 = 5。也就是说它把能跑的请求全收了，但两 rank 的等待都在约 77。
- 由此推断：**不满主要是因为等待队列里的请求还不能跑**（在等 UMBP 或远端 KV），不是 router 分得不均。router 最多能挽回 1.2% 的 P 产能，折合 c1152 端到端 ≤ +0.3…+0.6%。

**手段。**
- 只改配置：kit 已经开放 `KV_PREFILL_W`（`common.sh:147`）和 `SESSION_AFFINITY`。
  - f03（UMBP，c960）测过亲和开 / 关，吞吐没有差别。
  - 改 w 只是在"主机层装载次数"和"均衡程度"之间换来换去，方向不确定。
- 改代码：glm52 ⑥ 的"按步长代价均衡"，P 的负载项改成"在途请求的全局未命中块 = request_blocks − max_rank_hits"。
  - 需要用 `scripts/build_router.sbatch` 重建 router。
  - 上限就是上面那 1.2%。
- **单独排一轮不值得。**

## 3. (c) Infera 里的其它结构性开关

- 没有 P/D 换角色，也没有"在 D 上做 prefill"的开关。
- `infera/planner` 只是离线容量规划，不会调整部署（`infera/planner/__init__.py:1-7`）。
- mixed 池不能和 P/D 混用（`proxy.rs:865`）。
- session affinity（Off / Prefill / Both）和 decode_input_demand 都只改变选择，不改变工作量在 P、D 之间的分配。

## 4. 建议的第一步（不占 GPU，也不单独排一轮）

1. **(a) 不排实验。** 结论只依赖第 1.3 节的 D 混合步实测和闭环模型，不需要 GPU 去验证。如果以后 D 墙明显高于 P 墙（例如 D 再省 10%），再回来看平衡点 f ≈ (D 墙 / P 墙 − 1) / 2.4。
2. **给 P 调度器加一个计数，在下一个已排队的正式轮里顺带采集。** 这是一个很小的 instr，例如 `instr/p_sched_q.py`：
   - 在 `Scheduler.schedule()` 末尾，每步每个 rank 记录 `len(self.waiting)`、`len(self.async_kv_waiting)`、本步因 `max_async_kv_loads` / `_admits_inflight_kv_load()` 被挡住的请求数（`v1/core/sched/scheduler.py:1316-1325`），以及就绪但没被调度的请求的 token 数。写进 steplog-p 的 `#Q` 行。
   - 把 3.7% 都不满 + 4.9% 一满一不满的时间拆成"就绪队列空 / 在等 KV 装载 / 被 SPF 前瞻扣住"三类：
     - 如果主要是**在等 KV 装载**：下一项做 P 侧 UMBP 装载流水（到达即预取，或提高在途装载上限），上限约 2.5% P 产能；
     - 如果一满一不满时不满的 rank 就绪队列确实空、而另一个 rank 积压超过 32k：再做 router 按步长代价均衡（≤ 1.2%）。
3. 吞吐的主线不变（k39 分析第 1 节）：成对推进 P 项和 D 项，例如 I/030 k44 = k43 + P 48k。在"两边各降 5% 合计约 +5%"面前，P↔D 挪工作的上限 +1% 不是主要杠杆。
