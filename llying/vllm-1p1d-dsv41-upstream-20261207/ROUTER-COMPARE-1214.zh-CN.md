# Infera router 与 vllm-router 代码对比（vLLM PD · DSV4.1-Flash · AgentX c1152）

只读代码对比，未编译、未运行、未测量。凡标“（推断）”的都是从代码推出的结论，不是实测。

路径缩写（均位于 `/perf_apps/liyingli/bench_agentx/`下）：

| 缩写 | 路径 |
|---|---|
| `K:` | `dsv41-upstream-20261207/w/tmp/vr/src/infera-kit-3e836a9/rust/router/src/`（当前镜像） |
| `KP:` | `dsv41-upstream-20261207/w/tmp/vr/src/infera-kit-3e836a9/infera/` |
| `M:` / `MP:` | `.../infera-main-1a88119/rust/router/src/` 与 `.../infera-main-1a88119/infera/` |
| `V:` / `VR:` | `.../router-v0117/src/` 与 `.../router-v0117/`（仓库根，含 `py_src/`） |
| `L:` | `upstream/vllm-imgsim4/vllm/`（镜像内 vLLM） |

PyPI 包 `vllm-router` 的入口是 Python 的 `vllm_router.launch_router:main`（`VR:pyproject.toml:35-36`），它通过 PyO3 调 Rust 核心；因此默认值以 `VR:py_src/vllm_router/router_args.py` 和 `V:lib.rs` 为准，不是 `V:main.rs`。

## 附：我们实际部署的"新 Infera"（I1）与纯 main 的区别（12-14 12:10 核实）

第 6 节说的是**纯 main**。I1 用的是合并版 `llying/dsv41-router-main-merge`（7fff98fda），不是纯 main。下面逐项核对过合并版的代码和模型目录：
- DSV4.1 编码器保留：`encoding_dsv41.rs` 在，`render_text` 的 dsv41 分支在。
- listen backlog 4096 保留：启动日志已确认 backlog 4096。
- 4 s 空闲连接回收保留：`proxy.rs:758-772`，`INFERA_UPSTREAM_POOL_IDLE_S` 默认 4。
- 串行开关也读 `INFERA_VLLM_MOONCAKE_SERIAL`：`config.rs:100`，合并时给 `--vllm-mooncake-serial` 加了 env。
- **#262 token 前缀缓存对 DSV4.1 不生效（实查）**：`TokenPrefixCache::new` 要求有 chat_template（`token_cache.rs:182`），而 DSV4.1 的 `tokenizer_config.json` 没有 `chat_template` 字段，模型目录只有 `encoding/`。
- 所以 I1 相对 I0 实际多出来的只有：
  - #264 的 kv-event flush 修复；
  - main 串行路径的细化：guard 释放写法；SSE 结束标记追踪；
  - #256 带进来的其他路由改动。
  - 预期与 I0 差别很小（推断）。要让 #262 对 DSV4.1 生效，需要第 8 节第 2 条那样的改动。

## 0. 结论速览

- 两者对 vLLM Mooncake 都是串行两腿：P 只生成 1 个 token，P 返回后才发 D，P 的准入或负载也在 P 返回时释放。协议层没有硬性不兼容，见 1.3。
- 最大的行为差异在选 rank：
  - P 侧：Infera 用 KV 事件命中加负载；vllm-router 的 consistent_hash 按 `X-Correlation-ID` 把会话粘在固定 rank，不看负载。
  - D 侧：Infera 按在途输入 token 加请求数权重；vllm-router 仍按会话哈希。
- Infera 每个请求都要在 runtime 线程上分词，长 prompt 约 0.2 s（推断）；vllm-router 的 consistent_hash 不分词。
- vllm-router 有两处运维风险：
  - `/health` 判死后整个 P 池会一起下线，直接 503。
  - `engine_id` 只在启动时查一次。
- 我们的两项检查（`cache_hits` 日志和 `/v1/workers`）都是 Infera 专有的。
- Infera main 不能直接替换 kit：
  - 串行开关从环境变量改成了命令行参数。
  - 缺 DSV4.1 编码器。
  - backlog 和空闲连接回收这两项都倒退了。

## 1. 请求处理流程

### 1.1 Infera kit（`INFERA_VLLM_MOONCAKE_SERIAL=1`）

- 入口 `/v1/chat/completions`（`K:handlers.rs:57`），然后进入 `dispatch_session`。这里把 body 完整解析一次，`clone` 出一份路由用的副本，再序列化回 bytes（`K:proxy.rs:804-827`），最后进 `disagg::dispatch`。
- P 池和 D 池分别经 breaker 过滤（`K:disagg.rs:72-81`）。两个池共用一个 `RequestTokens`，先后各调一次 `sessions.pick`，P 先 D 后（`K:disagg.rs:82-100`）。整个请求挂一个 `ActiveGuard`，同时记 P 和 D 的负载（`K:disagg.rs:114-122`）。
- 原始 bytes 会再解析一次（`K:disagg.rs:133-143`）。随机生成 room，并把低位对齐到 P 的 rank（`K:disagg.rs:151`，`K:dp.rs:56-65`）。
- P 腿：
  - 设 `max_tokens=1`、`stream=false`，删掉 `stream_options`（`K:protocol.rs:140-157`）。
  - 注入 `kv_transfer_params={do_remote_decode:true, do_remote_prefill:false, transfer_id:"xfer-<room>"}`（`K:protocol.rs:111-113,161-171`）。
- D 腿：
  - `max_tokens` 改为 n-1（`K:protocol.rs:183-187`）。
  - `remote_engine_id` 取 etcd 注册信息 `disagg_meta` 里的 `engine_id`，加上后缀 `_dp{room%dp}`；`remote_bootstrap_addr` 也来自 `disagg_meta`（`K:protocol.rs:188-198`）。
  - body 额外写入 `disagg_prefill_dp_rank`（`K:disagg.rs:174-176`）。
- 串行开关是只读一次的环境变量（`K:disagg.rs:419-427`），开启后走 `vllm_serial_pull`（`K:disagg.rs:178-180,433-504`）：
  - P 腿带 `X-Data-Parallel-Rank` 头 POST 出去（`K:disagg.rs:451`，`K:dp.rs:15,27-29`），等完整 body 读完，再给 breaker 计分；P 失败则不发 D（`K:disagg.rs:452-499`）。
  - P 回复后立即 `drop(guard.take_first())`，释放 P 的负载计数（`K:disagg.rs:501-502`）。这一点与 `--pd-prefill-guard-release` 的取值无关。
  - `serial_decode` 把 D 的 SSE 套进 `GuardedStream` 原样回流；流结束时 guard 才释放，D 的负载和 decode-demand 预订随之归还（`K:disagg.rs:508-549`）。
- 不开串行时走 `stream_dual`：P 在后台 drain，D 同时发出，D 打开失败最多重试 3 次（`K:disagg.rs:39,221-294`）。`completion` 模式下，P 的 guard 在 P 完成时释放（`K:disagg.rs:240,730-734`）。
- vLLM 读 rank 头的方式是 `headers.get("X-data-parallel-rank")`，大小写不敏感（`L:entrypoints/generate/base/serving.py:206-216`）。
- 一个副作用：P 生成的那 1 个 token 被丢弃，D 又只生成 n-1 个，所以客户端最多收到 n-1 个 token（`K:protocol.rs:183-187`）。vllm-router 的 D 腿保留原 `max_tokens`（`V:routers/http/vllm_pd_router.rs:1865`）。

### 1.2 vllm-router v0.1.17（InferenceX 参数）

- `route_chat` 先把已反序列化的 `ChatCompletionRequest` 再 `to_value`（`V:routers/http/vllm_pd_router.rs:2796-2830`），然后进 `route_transparent`，用 `is_available` 过滤 worker（`.../vllm_pd_router.rs:2975-3089`）。
- `consistent_hash` 声明需要 request text，于是整个 body 被 `serde_json::to_string` 一次（`.../vllm_pd_router.rs:982-986`，`V:policies/consistent_hash.rs:459-465`）。
- 接着 `select_and_admit`，再到 `select_pd_pair`（`V:routers/http/pd_router.rs:35-110,563-627`），候选条件是 `is_available()`（`pd_router.rs:62`）。
- Mooncake 永远不走并发路径（`.../vllm_pd_router.rs:2221-2230`），固定串行，进入 `process_vllm_two_stage_request`（`.../vllm_pd_router.rs:1613-1978`）：
  - P body 设 `max_tokens=1`、`min_tokens=1`、`stream=false`，删 `stream_options`（`.../vllm_pd_router.rs:834-863`）。注入 `{do_remote_decode:true, do_remote_prefill:false, transfer_id:"xfer-<uuid>"}`（`.../vllm_pd_router.rs:428-440,446-458`）。
  - P 和 D 两腿共用一个 request id，格式为 `___prefill_addr_…___decode_addr_…_<uuid>`（`.../vllm_pd_router.rs:1696-1698`）。
  - P 请求带 `X-Request-Id` 和 `X-data-parallel-rank` 头（`.../vllm_pd_router.rs:1757-1785`，`V:routers/http/dp_utils.rs:213-219`）。读完 P 的 body 后执行 `finish_prefill`，再 `drop(prefill_permit)`，也就是 P 的准入槽在 P 返回时释放（`.../vllm_pd_router.rs:1427-1446,1786-1796`）。这一点等同 Infera kit 的串行模式。
  - D body 是原请求的 clone，加上 `{do_remote_decode:false, do_remote_prefill:true, transfer_id, remote_bootstrap_addr, remote_engine_id}`（`.../vllm_pd_router.rs:1865-1889,523-548,605-618`）。
  - `engine_id` 来自启动时对 P bootstrap `/query` 的一次性查询，按 (P base URL, rank) 缓存；查不到对应 rank 时用第一个条目兜底（`.../vllm_pd_router.rs:344-419,621-637,2558-2598`）。bootstrap 端口取 `--prefill URL 28390` 的第二个参数，缺省是 8998（`.../vllm_pd_router.rs:2565`）。
  - D 的 SSE 基本透传，只改写 usage 帧，把 P 的 `cached_tokens` 合并进去（`.../vllm_pd_router.rs:241-270`，`V:routers/http/pd_cached_tokens.rs:94-100,168`）。

### 1.3 协议兼容性结论：没有发现会让 vllm-router 无法工作的硬性不兼容

- 字段名一致：vLLM D 侧要求 `remote_engine_id`、`remote_bootstrap_addr`、`transfer_id` 三项（`L:distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py:1330-1356`）；P 侧只要求 `transfer_id`（同文件 `:1360-1366`）。vllm-router 正好提供这些（`V:.../vllm_pd_router.rs:454-458,611-617`）。
- Mooncake 不需要 `remote_host`/`remote_port`，那两个是 NIXL 分支的字段（`V:.../vllm_pd_router.rs:510-517`）。
- `/query` 返回 `{dp_rank: {engine_id, worker_addr}}`（`L:.../mooncake/mooncake_utils.py:127-177`）。vllm-router 按这个格式解析（`V:.../vllm_pd_router.rs:376-390`），vLLM D 侧也一样（`L:.../mooncake_connector.py:3089-3126`）。
- 每个 rank 的 `engine_id` 等于基础 id 加 `_dp{rank}`（`L:v1/engine/core.py:1731-1736`）。vllm-router 直接用 `/query` 里的真实值，Infera 则是在基础 id 上自己拼后缀（`K:protocol.rs:188-192`），两种做法都能对上。
- 风险（推断）：
  1. `engine_id` 只在启动时查一次。P 重启后如果 `engine_id` 变了，或者查询时 rank 还没注册齐，第一个条目兜底会把 D 指向错误的 rank（`V:.../vllm_pd_router.rs:621-637`）。
  2. bootstrap 查询 30 次都失败时 router 直接起不来（`.../vllm_pd_router.rs:349,2592-2595`）。

## 2. P 的 DP rank 选择

### 2.1 Infera kit：kv-aware（P 的 overlap 权重 w=20）

- 分词：`RequestTokens` 在 P 和 D 两次 pick 之间共享（`K:policy.rs:55-72`）。`get_or_tokenize` 内部调 `hasher.token_ids_for`（`K:policy.rs:665-669`，`K:block_hasher.rs:493`）。DSV4.1 原样渲染，`add_special_tokens=false`（`K:block_hasher.rs:608-617`）。然后按 block size 计算块哈希（`K:policy.rs:670-685`）。
- 位置：在 `dispatch` 里同步执行，跑在 tokio worker 线程上，没有 `spawn_blocking`，也没有跨请求缓存（`K:disagg.rs:82-100`）。
- 代价：main 的注释给出约 1.5 µs/token，500k token 约 0.7 s（`M:config.rs:220-223`）。按线性折算，128k token 的 prompt 约 0.2 s 单核 CPU，直接加在 TTFT 上（推断）。
- 命中数从 KV-event 索引中按 (worker, dp_rank) 查询（`K:policy.rs:717-721`，`K:kv_event.rs:370`）。事件经 ZMQ 进来（`K:config.rs:125-130`）。
- 成本公式为 `-w·hits + load`，其中 `load = 在途去重块数 + 衰减后的近期 miss`，衰减系数 0.97/pick；成本相同时比 load（`K:policy.rs:310,551-560,569-592,722-755`；权重见 `K:config.rs:229-241`）。
- 每次 pick 打一条 INFO 日志，含 `role`、`picked`、`cache_hits`（`K:policy.rs:846-858`）。`--session-affinity off`（`K:config.rs:64-71`）。
- UMBP host 层：
  - UMBP 发出的 `BlockStored`/`BlockRemoved` 带 `medium="CPU"`（`L:distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py:2030-2043,2048-2075`）。
  - Infera 解析事件时完全忽略 `medium`（`K:kv_event.rs:1015-1027,1070-1091`）。所以 CPU 层的存入和驱逐会改写同一份 rank 视图：GPU 块被驱逐但仍在 UMBP 里，会被当作未命中；CPU 层驱逐会抹掉仍在 GPU 上的块。
  - UMBP 是两个 P rank 共享的，但事件只记到发出它的那个 rank（推断）。

### 2.2 vllm-router：consistent_hash（InferenceX 默认）

- key 的优先级：请求头 `x-session-id` > `x-user-id` > `x-tenant-id` > `x-correlation-id` > `x-request-id` > `x-trace-id`（`V:policies/hash_key.rs:13-20,122-135`）。
  - aiperf 的 `X-Correlation-ID` 会被用上，key 形如 `header:x-correlation-id:<id>`。
  - 没有这些头时依次看 body 里的 `session_params.session_id`、`user`、`session_id`、`user_id`，最后才对整个 body 做 hash（`hash_key.rs:31-53`）。
- 哈希环每个 worker 160 个虚拟节点（`V:policies/consistent_hash.rs:21,246-284`）。环上的成员是 DP 展开后的 `url@rank`（`V:routers/http/pd_router.rs:417-454`）。
- 结果是同一 session 固定落在同一个 P rank，完全不看负载。目标不可用时退到“第一个健康 worker”（`consistent_hash.rs:403-451`）。
- CPU 开销很小，不分词。但 P、D 各 pick 一次，每次打 2 条 INFO 日志（`consistent_hash.rs:356,361-364,410-413`）；每个请求还有一次整 body 的 `to_string`（见 1.2）。
- `--policy` 同时作用于 P 和 D，除非另给 `--prefill-policy`/`--decode-policy`（`VR:py_src/vllm_router/router_args.py:26-28`）。

### 2.3 vllm-router：kv_aware / cache_aware（可选）

- kv_aware 的输入：
  - 每个请求先调 P API server 的 `/v1/chat/completions/render`，失败退回 `/tokenize`（`V:backend/preprocess.rs:102-151,179-283`）。PD 路径给这一步的预算是 1 s（`V:routers/http/pd_router.rs:545-556`）。所以渲染和分词的 CPU 落在 vLLM API server 上，不在 router 上。
  - KV 事件从 vLLM 的 `/kv_event_sources` 自动发现 ZMQ 地址（`V:kv_index/discovery.rs:927-944`，`L:entrypoints/serve/instrumentator/basic.py:56`），刷新不在请求路径上（`V:routers/http/pd_kv_state.rs:174-196`）。
- kv_aware 的 P 成本 = `active_prefill_tokens + new_prefill_tokens`（`pd_router.rs:160-173`）。
  - 命中按存储层折算：device 1.0、host 0.8、external 0.6、disk 0.3（`V:policies/kv_aware.rs:400-420`，`router_args.py:30-32`）。`medium=CPU` 映射为 HostPinned（`V:kv_index/types.rs:100-106`）。
  - 取最小成本，相同时比 occupancy（`kv_aware.rs:1795-1811`）。
  - 任何候选的工作量未知时，整组退回按 occupancy 选（`pd_router.rs:140-145,234-245`）。
  - 与 Infera 一样，不建模“UMBP 被两个 rank 共享”（推断）。
- cache_aware：基于 render 得到的 token，在 router 侧维护 radix tree（`pd_router.rs:246-264,476-501`）。

## 3. D 的 DP rank 选择

- Infera（`--decode-input-demand on --decode-request-weight 125000`）：
  - 成本 = 已预订 token + 本请求输入 token + 125000 × 已预订请求数；成本相同时比 load（`K:policy.rs:756-813`，`K:config.rs:73-88`）。
  - 本请求的 token 数复用 P pick 时的分词结果（`K:policy.rs:766-777`）。
  - D 关了 prefix cache，hits≈0，所以 legacy 选择本来也只看 load（`K:policy.rs:743-755`）。
  - 预订量在 guard 释放时归还。
  - D 的 pick 仍会为 D 候选计算块哈希（`K:policy.rs:670-685`）。分词虽然复用，但两次 pick 各做一遍哈希，长 prompt 下这部分 CPU 也翻倍（推断）。
  - 预订只在选中的 D rank 上记账（`K:policy.rs:805-811`），之后同一 rank 的后续请求成本随之抬高，相当于按“在途输入 token”做最小负载。
- vllm-router consistent_hash：D rank 也由 session hash 决定，不看负载（`V:routers/http/pd_router.rs:265-268`）。D 关了 prefix cache，粘住 session 拿不到局部性收益，只剩不均衡风险（推断）。
- vllm-router 可用的其他 decode 策略（`V:policies/factory.rs:81-90`）：
  - `round_robin`、`random`。
  - `power_of_two`：负载信号优先用 `/get_load` 的缓存，否则用本地计数（`V:policies/power_of_two.rs:28-38`）。PD 下会被包成 occupancy = pending + active 请求数（`pd_router.rs:127-138`，`V:routers/http/pd_types.rs:113-118`）。
  - `kv_aware` decode：occupancy 最小者胜，平局轮转（`kv_aware.rs:1813-1823,1829-1846`）；可选 session 粘性，带 fair-share 上限（`kv_aware.rs:1860-1876`）。
  - `cache_aware`、`sticky_least_loaded`、`rendezvous_hash`。
- 以上全部按请求数计负载，没有按 token 计的 decode 负载（推断：AgentX 上下文长短差异大，请求数不能代表 DP-attention 的步长成本）。

## 4. 连接与 HTTP 层

| 项 | Infera kit | vllm-router v0.1.17（PyPI 入口） |
|---|---|---|
| 上游连接池 | 连接超时 60 s，每 host 最多 1024 个空闲连接，空闲 4 s 回收（`INFERA_UPSTREAM_POOL_IDLE_S`）；读超时默认关（`K:proxy.rs:745-780`，`K:config.rs:181-187`） | 每 host 最多 500 个空闲连接；总超时 = `--request-timeout-secs`（默认 1800，InferenceX 设 14400）；连接超时 10 s；nodelay；keepalive 30 s；空闲 2 s 回收（`V:server.rs:805,1036-1047`，`V:lib.rs:616`） |
| 监听 backlog | 4096（`K:config.rs:90-92`，`K:main.rs:211,220-242`） | 直接 `TcpListener::bind`，用运行时默认值（`V:server.rs:1284-1293`）。kit 注释说默认是 128，本地没有 mio 源码，未核实 |
| 入站 TCP_NODELAY | 源码里搜不到 `nodelay`。axum 0.7.9 默认不设，属于推断，未核实 | 每个入站连接都设（`V:server.rs:1280-1293`） |
| 客户端 keep-alive | `--timeout-keep-alive 600` 只对 uvicorn 生效（`KP:server/args.py:34-38`），`launch_rust.py` 不转发给 Rust 进程（`KP:server/launch_rust.py:97-186`） | 未配置，用 axum 默认 |
| 重试 | 首字节前失败最多重试 1 次（`K:config.rs:34-36`）；D 打开失败重试 3 次（`K:disagg.rs:39`） | 默认 5 次（`router_args.py:88-93`）；InferenceX 传了 `--disable-retries` |
| 熔断 | 连续 3 次失败熔断，冷却 5 s，每次翻倍，上限 60 s（`K:config.rs:38-49`）。只把 worker 故障计为失败（`K:breaker.rs:34-36`）。全部熔断时放行，不会把池清空（`K:breaker.rs:167-185`） | 阈值 10/3/60 s/120 s（`router_args.py:101-105`），但 PD 路径从不调 `record_outcome`；只有 `routers/http/router.rs:1703,3262,3380,5551` 调用。所以 PD 下熔断器实际不生效 |
| 健康检查 | 依赖 etcd 注册和 breaker，没有周期性 `/health` 轮询 | 每 60 s 一次，超时 5 s，连续 3 次失败判不健康，连续 2 次成功才恢复（`router_args.py:95-99`，`V:core/worker.rs:407-461`，`V:server.rs:1138-1140`） |
| 并发与排队 | HTTP 传输没有上限；只有 NATS 有 pending 上限（`K:config.rs:151-156`） | max 32768，排队 100 个 / 60 s（`router_args.py:78-82`，`V:server.rs:1147-1160`）。令牌在 `next.run` 返回后就归还（`V:middleware.rs:509-529`），流式请求在响应头发出时就还了，限流基本不起作用（推断） |

对 2 小时 c1152 的风险（推断）：

- 一个 P URL 会展开成 2 个 DP worker，它们探测的是同一个 `/health`（`pd_router.rs:417-454`）。P API server 若连续 3 次 5 s 内没回 `/health`，两个 rank 会一起失效。之后静态池路径先按 `is_available` 过滤，过滤后为空就直接返回 503 "No available workers"，没有放行兜底，至少持续约 2 分钟（`V:.../vllm_pd_router.rs:3005-3027`，`pd_router.rs:62,87-89`）。
- `--request-timeout-secs` 是总时长超时，如果沿用默认 1800 s，超长的流会被切断；InferenceX 的 14400 已足够（`V:server.rs:1038`）。
- 启动时 vllm-router 从各 worker 的 `/metrics` 数 `engine="…"` 标签来确定 DP 大小，拿不到时才用 `--intra-node-data-parallel-size`（`V:routers/http/dp_utils.rs:13-73`）。P 若开了 `--disable-log-stats`，就只能靠这个参数。
- 只读一次的状态对照：Infera 的 worker 列表随 etcd 实时更新；vllm-router 静态池的 worker 列表和 `engine_id` 都在启动时定死（`V:.../vllm_pd_router.rs:2558-2598`）。

## 5. 指标与可观测性

- Infera `/metrics` 和服务同端口（`K:handlers.rs:65`），主要指标（`K:metrics.rs:74-164`）：
  - `infera_router_picks_total{role,worker_id}`：按 worker 计，不分 rank。
  - `infera_router_pick_cache_hits{role}`、`infera_prefix_cache_blocks_hit_total/…_total{role}`。
  - `infera_router_decode_demand_tokens/requests{target}`：按 rank 计。
  - TTFT 按 `prefill_worker` 打标签，ITL 按 `decode_worker` 打标签。
  - 按 P rank 的计数目前只能从日志的 `picked=<worker@rank>` 拿到（`K:policy.rs:850`）。
  - 注意：Infera 的 TTFT 是 router 从派发到收到首个回复字节的时间，串行模式下包含 P 全程加 D 首包（`K:metrics.rs:74-80`），可以直接和 vllm-router 的 `vllm_router_pd_request_duration_seconds` 一起看。
- 以下检查是 Infera 专有的：
  1. kv-aware 检查 grep 的 `role=Prefill ... cache_hits=N` 来自 `K:policy.rs:846-858`。vllm-router 没有同类日志；consistent_hash 只打 `Consistent hash routing: key='…' -> worker='http://P:31300@r'`（`V:policies/consistent_hash.rs:410-413`，INFO 级）。
  2. smoke test 调 `GET /v1/workers` 并读 `disagg_mode`（`K:handlers.rs:63,387-391`）。vllm-router 上没有这个路由，要改成：
     - `GET /workers`：返回 `worker_type: prefill|decode` 和 `stats.prefill_count/decode_count`（`V:server.rs:685-729,940-944`）。
     - `GET /list_workers`：返回 `{"urls":[…]}`（`V:server.rs:557-564,933`）。
- vllm-router 主端口上还有 `/get_loads`、`/health`、`/readiness`、`/liveness`（`V:server.rs:591-597,921-928`）。主端口默认绑 `127.0.0.1:30000`（`router_args.py:13-14`），远程访问要显式传 `--host`。
- vllm-router 的 Prometheus 在独立端口，默认 `127.0.0.1:29000`（`V:lib.rs:588-595`）。可用指标：
  - `vllm_router_pd_prefill_occupancy`、`vllm_router_pd_active_prefill_tokens`、`vllm_router_pd_pending_decode_requests`、`vllm_router_pd_active_decode_requests`，都带 `{worker,rank}` 标签，按 rank 的 P/D 在途量可以直接看（`V:routers/http/pd_types.rs:77-110`）。
  - `vllm_router_pd_decode_pending_seconds`（`pd_types.rs:343`）。
  - `vllm_router_processed_requests_total{worker=url@rank}`（`consistent_hash.rs:417`）。
- 替代 `cache_hits` 的办法：vllm-router 把 P 的 `cached_tokens` 写进 D 流的 usage（`V:routers/http/pd_cached_tokens.rs:94-100,168`），aiperf 可以按请求看到 P 侧命中（推断）。

## 6. Infera main（1a88119）与 kit（3e836a9）

- 串行 Mooncake：
  - main 改成命令行开关 `--vllm-mooncake-serial`，只允许 HTTP 传输（`M:config.rs:90-97,354`，`M:disagg.rs:215`）。Python 包装会转发这个开关（`MP:server/args.py:162`，`MP:server/launch_rust.py:150-151`）。
  - main 不再读 `INFERA_VLLM_MOONCAKE_SERIAL`，main 树里搜不到这个变量名。只设环境变量时，main 的 D 腿会和 P 腿同时发出：流式走 `stream_dual`，非流式走 `tokio::join!`（`M:disagg.rs:258,335,382`）。
  - main 串行模式下，P guard 只在 `completion` 模式才于 P 返回时释放，否则一直持有到 decode 结束（`M:disagg.rs:528-530`）。我们用的是 `completion`，所以行为与 kit 相同。
- DSV4.1 渲染：main 没有 dsv41 编码器。`detect_dsv4` 匹配 `DeepseekV4`，所以 V4.1 会走 V4 的 `render_dsv4`，并带特殊 token（`M:block_hasher.rs:722-735,1413-1415`）。kit 则专门为 V4.1 做原样渲染（`K:block_hasher.rs:608-617,1183-1193`）。后果：块哈希对不上引擎实际的 token，P 的命中接近 0，kv-aware 退化成只看负载（推断）。
- #262 token 前缀缓存：默认开、2048 MB（`M:config.rs:205-242`）。但没有 chat_template 或找不到特殊 token 标记时会自动禁用（`M:token_cache.rs:182,203-208`），文档也写明 DeepSeek-V4 编码器不使用它（`M:config.rs:229-230`）。对 DSV4.1 没有收益。
- #265 `--router-tokenize`：默认关（`M:config.rs:284-298`）。打开后在两次 pick 之前预分词（`M:disagg.rs:82-95`）；body 超过 16 KiB 时用 `block_in_place`，信号量上限 = CPU 数（`M:token_service/mod.rs:119-174`，`M:config.rs:300-308`）。只有 SGLang 会收到转发的 token id（`M:token_service/forward.rs:54,111`）。对 vLLM 唯一的收益是分词不再阻塞 runtime 线程（推断）。
- #264 自愈 flush：flush 被拒后会一直挂账，直到该 rank 清空才算完；`MAX_UNCONFIRMED_FLUSHES=3`，tick 1 s，冷却 300 s（`M:kv_selfheal.rs:59,107,137`）。kit 冷却 300 s，对 vLLM 调的是 `/reset_prefix_cache`（`K:kv_selfheal.rs:49,88`）。一旦触发会清空 P 的 prefix cache，影响吞吐（推断）。
- 相对 kit 的倒退：
  - listen backlog 选项被删，main 用普通的 `TcpListener::bind`（`M:main.rs:260`）。
  - 上游连接池的 4 s 空闲回收被删（`M:proxy.rs:753-759`）。kit 的注释说明了后果：复用一条引擎正在关闭的连接会报 "error sending request"（`K:proxy.rs:754-757`）。
- 结论：main 能跑这套部署，前提是改用 `--vllm-mooncake-serial`。但 DSV4.1 的 kv-aware 局部性、backlog、空闲连接回收三项都会倒退（推断）。

## 7. 差异表（“可能的性能影响”一列全部是推断，不是测量）

| 维度 | Infera kit（当前参数） | vllm-router（InferenceX 参数） | 可能的性能影响（推断） |
|---|---|---|---|
| P/D 时序 | 串行，靠环境变量（`K:disagg.rs:419-427`） | Mooncake 强制串行（`V:.../vllm_pd_router.rs:2221-2230`） | 基本相同 |
| P 准入释放 | P 返回时（`K:disagg.rs:501`） | P 返回时（`.../vllm_pd_router.rs:1796`） | 相同 |
| P rank 选择 | `-20·hits + load`（`K:policy.rs:722-741`） | session 一致性哈希（`hash_key.rs:13-20`） | vr 的 session 局部性稳定，但不看负载。长会话集中时 P rank 可能不均，TTFT 尾部变差；Infera 在负载高时可能让会话换 rank，丢掉 GPU 局部性 |
| router 分词 | 每请求在 runtime 线程上分词，128k token 约 0.2 s（`K:disagg.rs:82-100`） | 无 | Infera 多出 router CPU 和 TTFT；c1152 下可能占满 tokio 线程 |
| D rank 选择 | token + 125000 × 请求数（`K:policy.rs:786-794`） | session 哈希 | vr 可能让 D rank 不均；DP attention 一步要等最慢的 rank，ITL 变差 |
| UMBP host 层 | 忽略 `medium`（`K:kv_event.rs:1015-1027`） | consistent_hash 不用；kv_aware 按 0.8 折算 | Infera 的 hits 时高时低，可能有不必要的粘性或误判 |
| 入站 backlog / nodelay | 4096 / 未设 | 默认值 / 已设（`V:server.rs:1280-1293`） | vr 在 c1152 建连突发时可能丢 SYN；Infera 小 SSE 块可能受 Nagle 影响 |
| 健康与熔断 | breaker 全熔断时放行 | `/health` 3×60 s 失败后整个 P 下线（`V:core/worker.rs:445-455`） | vr 一旦误判就会出现成片 503 |
| JSON 处理 | 2 次解析、1 次序列化、1 次 clone | 1 次反序列化、`to_value`、`to_string`、2 次 clone、2 次序列化 | 都是对 body 的若干次 O(n) 操作，每次毫秒级，相对 prefill 可以忽略 |
| 日志 | 每请求 2 条 INFO | 每请求约 4 条 INFO | 影响小 |
| engine_id 来源 | 跟随 etcd 注册（`K:protocol.rs:188`） | 只在启动时 `/query` 一次 | vr 遇到 P 重启后传输会失败 |

## 8. Infera router 的候选优化（推断，附需要改动的位置）

1. 分词移出 runtime 线程：在 `K:disagg.rs:82-100` 前后用 `spawn_blocking`，或者移植 main 的 `pretokenize`（`M:disagg.rs:82-95`，`M:token_service/mod.rs:119-174`）。`K:policy.rs:665-669` 的 `get_or_tokenize` 改为读取预分好的结果。
2. 给 DSV4.1 做 token 前缀缓存：在 `K:block_hasher.rs:608-617` 的 DSV4.1 渲染上，以 DSV4.1 的特殊 token 作切点，移植 `M:token_cache.rs`，避开 `M:token_cache.rs:203-208` 的禁用条件。多轮会话每轮就只需编码新增文本。
3. 每请求只解析一次 JSON：`K:proxy.rs:804-827` 已经解析过 body，`K:disagg.rs:133-153` 又解析一次再 clone。可以把已解析的 `Value` 直接传给 `dispatch`。
4. 识别 UMBP host 层：在 `K:kv_event.rs:1015-1027,1070-1091` 保留 `medium`，按层分别建索引；在 `K:policy.rs:722-741` 对共享 CPU 层的命中给所有 P rank 加较低权重（参考 vllm-router 的 0.8，`V:policies/kv_aware.rs:400-410`）。
5. 入站连接设 TCP_NODELAY：参照 `V:server.rs:1280-1293`，在 `K:main.rs:220-242` 设置。可能降低 SSE 首包和 ITL 的抖动。
6. 按 rank 出指标：`K:metrics.rs:114-118` 的 `picks_total` 标签改成 route_key（带 rank），并新增 P 在途 gauge（参照 `V:routers/http/pd_types.rs:77-110`）。这样 kv-aware 检查不必再 grep 日志。
7. 把 P 的 `cached_tokens` 合并进 D 流的 usage：参照 `V:routers/http/pd_cached_tokens.rs`，改 `K:disagg.rs:526-541` 的 `GuardedStream` 包装，让客户端能直接看到 P 侧命中。
8. 降低每次 pick 的日志成本：`K:policy.rs:846-858` 那条 INFO 是我们检查依赖的，可以保留字段但只在 P 角色打印，D 角色降到 debug。
