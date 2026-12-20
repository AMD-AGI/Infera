385: ## 1j. s9（s7b + Python 路由 round-robin，不 tokenize）= 36,923 tok/s/GPU，目前最好
386: 
387: | | s7b | s8（4 API server） | **s9（round-robin）** | sglang |
388: |---|---|---|---|---|
389: | tok/s/GPU | 30,091 | 31,384 | **36,923** | 53,351 |
390: | req/s | 2.511 | 2.609 | 3.001 | 3.469 |
391: | 完成 / 丢弃 | 4,593 / 5 | 4,770 / 6 | 5,489 / 3 | 12,582 / 1（3600 s） |
392: | 交互 p50 / p90 | 59.4 / 42.3 | 57.7 / 43.4 | 52.2 / 42.0 | 69.9 / 60.8 |
393: | TTFT p50 / p90 / 均值（s） | 28.5 / 41.8 / 26.3 | 23.9 / 42.7 / 24.3 | **6.79 / 31.8 / 12.4** | 4.20 / 9.23 / 5.65 |
394: 
395: - 路由 `/metrics` 响应约 15 ms（s8 > 60 s）。路由测的 prefill 段 p50 3.37 s（s8 14.6 s）、均值 13.5 s；路由 TTFT p50 7.8 s、均值 19.7 s（`results/s9/ttft_breakdown.txt`）。
396: - 新的排队点：**decode 引擎排队均值 6.3 s**（s8 0.5 s）——round-robin 不看负载，decode 各 rank 的长上下文请求分布不均；prefill 引擎排队 3.9 s。
397: - 命中率不变（测量期现算约 5%）。为 sglang 的 69%。
398: - **s10（Rust 路由 + 串行 vLLM Mooncake，kv-aware 同 sglang 参数）= 36,265 tok/s/GPU**，与 s9 差 2%（波动内）；TTFT p50 / p90 / 均值
399:   6.02 / 23.2 / 11.3 s（长尾比 s9 好）、交互 49.9 / 35.8、5,401 / 6；路由 CPU 约 24%、`/metrics` 约 10 ms。路由不再是瓶颈。
400: - **更正**：s10 按负载选 decode rank，decode 引擎排队均值仍有 5.08 s（s9 6.3 s），所以 decode 排队不是 round-robin 不均造成的。
401:   候选：vLLM 把等 Mooncake 拉 KV（约 10 万 token、约 5 GB / 请求）计入排队；decode EngineCore 主线程约 99% CPU；decode 单个 API server
402:   最忙线程 91%。s11 先测前端扩展（4 API server + renderer 8 线程）。
403: 
404: ## 1i. 更正：TTFT 的大头在 Infera Python 路由，不在 vLLM 的 API server
405: 
406: - s8（s7b + P / D 各 4 个 API server）测量期间：P 的 4 个 API server 在 py-spy 采样中全部空闲；路由的 `/metrics` 60 s 都不响应，而 P 的
407:   `/metrics`、`/health` 毫秒级返回；路由进程单核 100%。
408: - 路由 profile（旁挂容器 `--pid=container:vpd-router --cap-add SYS_PTRACE` 跑 py-spy，20 s，`results/s8-router-profile/`）：**87% 在
409:   `tokenizer.encode`**，调用链 `KvEventAwarePolicy.pick_targets` → `BlockHasher.hash_for` → `token_ids_for`：kv-aware 策略为算前缀块哈希，
410:   在事件循环里同步 tokenize 每个约 11 万 token 的 prompt，整个路由被堵住。s7b 里路由测得的 22.8 s "prefill 段"主要是路由自己的排队。
411: - 1h 里"单 API server 是队列"的判断不成立。s8（4 个 API server）= **31,384 tok/s/GPU**（s7b 30,091，+4.3%），TTFT p50 23.9 s（s7b 28.5）、
412:   交互 57.7 / 43.4、4,770 / 6；API server 不是瓶颈，这 4% 可看作同配置跑间波动的量级（加少量收益）。
413: - sglang recipe 用 Rust 路由（多线程），没有这个问题。P4D4 只有一个 prefill，kv-aware 只用来选 decode 的 DP rank。
414: - s9 = s7b + 路由策略 `round-robin`（不 tokenize；decode rank 轮转，不看负载）。`pd1_up.sh` 新增 `ROUTER_POLICY_ARGS`，路由容器加 `SYS_PTRACE`。
415:   s9 第一次起路由失败（`--router-tokenizer-path` 是路由的必填参数，被我一起去掉了），05:26 手动按同样参数加上 tokenizer 路径重起路由，
416:   引擎未重启，冒烟通过后计分（`engine-config.env` 里记录的路由参数因此不全，以本条为准）。`pd1_up.sh` 已改为总是传 tokenizer 路径，
417:   并在路由容器退出时立即失败。
418: - s10 = s7b + **Rust 路由**（sglang recipe 用的路由，tokenize 在 Rust 里做）+ 串行 vLLM Mooncake：Rust 路由原来只对 ATOM 有串行，
419:   这次加了 `INFERA_VLLM_MOONCAKE_SERIAL=1` 的 vLLM 串行路径（`rust/router/src/disagg.rs::vllm_serial_pull`，与 ATOM 共用 `serial_decode`），
420:   新二进制挂载覆盖 `/usr/local/bin/infera-router`（`pd1_up.sh` 新增 `ROUTER_MOUNT_EXTRA`）。
421: - 路由描述符（1g）：s8 中在 1,150–1,470 之间上下波动，不是泄漏，是连接数峰值（AIPerf 长连接 + 每请求的 P / D 连接）；需要的上限就是连接峰值。
