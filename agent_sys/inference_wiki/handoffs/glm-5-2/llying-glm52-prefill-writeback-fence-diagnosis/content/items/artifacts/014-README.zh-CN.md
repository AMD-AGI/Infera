1198: ### 新 trace（llr37 + v3，C104，18:43，每级 30 步）：prefill 的 GPU 只忙 54%，瓶颈是调度线程——write_back 驱逐时同步等"正在跑的前向"结束
1199: 
1200: **结论**：四级的 GPU 每步实际工作都很稳（PP0 每步 GPU 跨度中位 252 ms、PP1 243、PP2 246、PP3 EXTEND 约 210 + DRAFT 约 21），**步内没有停顿**；
1201: 但两步之间 GPU 空着，**空闲中位 155–212 ms、均值 210–230 ms，GPU 忙碌率 PP0 54%、PP1 52%**。252 + 210 ≈ 460 ms，正好是计分窗口里的节拍均值 499 ms。
1202: 空闲时调度线程（CPU）在做下一批的准备，**其中 35% 的时间阻塞在 `hipEventSynchronize`**（PP0 30 步 4.65 s / 13.3 s；PP1 5.0 s / 13.7 s），
1203: 几乎全在 HiCache write_back 驱逐的 `writing_check` 里；这些同步里 **79% 的时间是在等当前正在 GPU 上跑的前向结束**（PP0 3.1 / 3.9 s），
1204: 前向结束后的 D2H 备份本身每次只要约 4 ms。→ 调度线程无法领先 GPU，下一批只能在本批前向结束后再做完驱逐、回载、准备和 PP 通信才发出。
1205: **这比任何单个 kernel 的收益都大**：若空闲减半，prefill 吞吐约 +25%。
1206: 
1207: **机制（代码，镜像 v0522）**：
1208: - `scheduler.py:614-618` 开 HiCache 时把 `cache_controller.write_fence_stream` 设为 `forward_stream`；
1209: - 驱逐（`unified_radix_cache.py` `_evict_components`）对每个要降级的节点调 `_execute_and_commit_kv_backup(write_back=True)` →
1210:   `writing_check(write_back=True)`：`start_writing(wait_for_forward=True)` 让 D2H stream 先等 forward stream 上已提交的全部工作
1211:   （`cache_controller.py:843-847`，注释"An evicted SWA page can belong to an unfinished checkpoint"），然后 CPU 对每个 ack `finish_event.synchronize()`；
1212: - 驱逐只腾"刚好够用"的量（`allocator/base.py` `evict_to_free_tokens` 的 shortfall、回载路径 `_load_back_transfers` 的 `needed`），
1213:   所以设备池满了以后几乎每步都要驱逐（PP0 30 步 41 次 `evict_for_alloc`），每次都付一次"等前向结束"。
