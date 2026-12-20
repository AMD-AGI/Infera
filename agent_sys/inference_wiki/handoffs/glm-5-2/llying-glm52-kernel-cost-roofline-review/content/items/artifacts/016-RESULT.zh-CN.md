102: - **verify graph 前的空闲 0.59 → 0.03 ms/步**：`select()` 的 `.item()` 没了（预测成立）；每步空闲最多 1.9 ms（预测 1.5–2 ms）。
103: - **00:20 更正**：DP0（第二次也有 DP1）多出来的那段约 34–47 ms 空闲在 trace 开头（profile 启动后的第一步：首个 `hipGraphLaunch` 6.9 ms，随后
104:   `process_batch_result_decode` 的 `hipEventSynchronize` 等它），是采集本身的启动开销，不是每 40 步一次的停顿；该段时间里 GPU 其余时候一直有 kernel 在跑。
105:   去掉 trace 开头 60 ms 后，**8 份 trace 每步空闲 0.52–0.83 ms**（DP0 0.83 / 0.59，DP1 0.74 / 0.59，DP2 0.74 / 0.58，DP3 0.71 / 0.52），约为步长的 1.3–2%。
106:   （10-30 trace 里那次 39 ms 停顿是否也是同一种启动开销，trace 不在本集群，无法复核。）
107: - 剩下的空闲主要是 DP attention 每轮的 CPU 同步：`dp_attn.exchange_sync_rows`（gloo gather）期间 GPU 断档，40 步里 0–5 次、每次约 3 ms（约 0.25–0.4 ms/步）。
108:   调度线程在这个 gather 里一次要待 39–50 ms（整整一步：各 rank 在此锁步等最慢的一个），多数时候与上一步的 GPU 工作重叠，只有 GPU 先做完时才露出空闲。
109: - **判断**：graph 间空闲这一方向的收益已由修法拿到；剩余全去掉也只省约 0.5 ms/步（端到端约 +0.4%），不再投入。
