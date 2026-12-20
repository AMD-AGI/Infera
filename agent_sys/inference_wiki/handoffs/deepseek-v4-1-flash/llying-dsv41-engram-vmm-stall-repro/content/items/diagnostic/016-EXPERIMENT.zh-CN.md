194: ### 4.4 死锁复现 hangB0（11-24 13:51，node-004）：停顿每个 cycle 都有，且每次都伴随页迁移
195: 
196: 作业 309197，`pipeline_hang.sh`，最佳 arm（`r4-a4w4p`）+ `STEPLOG=1 PROFILE_AT=1`；循环为空闲 150 s → 1 个 7,500 词的请求 →
197: 48 个 1k–64k 词的突发请求。起栈 1,517 s（平时约 460 s），跑了 4 个 cycle 后于 14:43 被取消（`Reason=UserCancel`）：用户的
198: GPU 利用率 watchdog 会取消连续 45 分钟利用率低于 25% 的作业，而这个循环约 85% 的时间在空闲，加上 25 分钟起栈，正好触发。
199: 数据：`raw/hang-r4-a4w4p-1124T1351/`（`host-telemetry.txt`、`slow-steps.txt`、`hang-dumps-decode/`）。
200: 
201: **1. 计算节点的内核参数**（遥测首行）：`kernel.numa_balancing=0`、`vm.compaction_proactiveness=0`、`vm.zone_reclaim_mode=0`、
202: THP `enabled=madvise defrag=madvise`。即主动规整与 NUMA 平衡本来就关着，4.3 节"请管理员关主动规整"不成立。
203: 但**直接规整**（分配高阶页时当场规整，`compact_stall`）很多：突发开始后 10 s 内 240 次、迁移 17.5 万页；空闲时 khugepaged
204: 还在合并大页（`thp_collapse_alloc`）。
205: 
206: **2. 停顿不是偶发，每个有负载的 cycle 都有。** 逐步记录里，上一步还在跑真实请求、下一次 `execute_model` 却隔了 5 s 以上的
207: （`scripts/slow_steps.py`；有请求在跑或排队时引擎是连续出步的，这种间隔就是上一步的 GPU 工作没完成）：
208: 
209: | leg | 停顿窗口（UTC） | 时长 | 窗口内页迁移 | 说明 |
210: |---|---|---|---|---|
211: | P（两 rank 同时） | 14:23:16–14:24:04、14:24:04–14:24:52、14:25:11–14:25:59 | 48.3、47.7、48.4 s | 9.4 万、5.0 万、4.6 万页 | 16,384 token 的满步，正常约 0.35 s；同时段 8 张卡忙碌度都是 0 |
212: | P | 14:30:10–14:30:35、14:34:17–14:34:44 | 24.1、26.1 s | 2.4 万、1.8 万页 | 空闲 150 s 后的第一步 |
213: | D rank0 | 14:24:04–14:24:33、14:24:57–14:25:47、14:26:04–14:27:39、14:35:19–14:35:44 | 28.6、50.0、95.0、24.8 s | 5.0 万、6.5 万、1.8 万、1.1 万页 | 1 个请求的 FULL graph 步，正常约 4 ms |
214: | D 两 rank | 14:30:34–14:31:46 | 71.7 s | 17.9 万页 | |
215: 
216: 合计 D rank0 停了 270 s、P 每个 rank 约 195 s，而 4 个 cycle 一共约 20 分钟。**唯一没有停顿的 cycle 4（14:38:15–14:38:52，
217: GPU 一直忙）期间页迁移和直接规整都是 0。** 这些停顿只有超过 60 s 的那一次（D，14:26–14:27）触发了 watcher：
218: rank0 的输出拷贝线程在 `hipEventSynchronize` 里忙等，rank1 在 `execute_dummy_batch` 的 gloo all-reduce 里等 rank0，
219: 8 张卡都是 0%，约 95 s 后自己恢复。现场与 R8 的"死锁"完全相同，只是没超过 vLLM 的 300 s。
220: P 日志里 14:23:03–14:23:12 有几次 JIT 编译，但之后的停顿期间没有，排除 JIT。
221: 
222: **3. 判断**：DP2"死锁"、R7b 的整机停顿、这里每个 cycle 的几十秒停顿是同一件事，只是长短不同；超过 300 s 时 vLLM 判死。
223: 停顿与页迁移（直接规整、khugepaged 合并）一一对应。工作假设：迁移碰到注册给 GPU 的、没有钉住的主机内存（userptr，
224: Engram 表每条 leg 约 189 GiB）时，MMU 通知让 KFD 撤下该进程的全部 GPU 队列，并在重新校验整段 userptr 后才恢复，规模这么大要
225: 几十秒。这也会拖累正式跑分（R7b 那 3 分钟就让 c704 作废）。
226: 
227: **4. 下一步（已提交，`pipeline_hang2.sh` + `hang_repro2.py`）**：
228: - 复现循环改为空闲 150 s → 唤醒请求 → 突发 480 个带共享前缀的大请求（同时用来复现 4.2 节的连接重置）→ 300 s 持续负载
229:   （48 个并发、1k–64k 词）。GPU 大部分时间在忙，不会再被 watchdog 取消；起栈后先做 JIT 预热。
230: - 遥测改为每 2 s 一次（`scripts/host_telemetry.sh`），并加入 KFD 每个进程的队列撤下时间
231:   `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms`（不需要 root）：停顿时它若涨几十秒，就直接证明是 KFD 撤队列。
232: - A/B：hangC0（基准，同 hangB0 的诊断设置）与 hangC1（`THP_OFF=1`：容器内所有 Python 进程
233:   `prctl(PR_SET_THP_DISABLE)`，`instr/thp_off.pth`，不需要 root；这些进程不再有 THP 缺页分配，khugepaged 也不再合并它们的内存）。
234:   比较停顿次数与总时长、`compact_stall`、`evicted_ms`。
235: - **根因线索（vLLM 源码）**：我们的配置是 `EngramConfig(cpu_offload=True, dp_shared_memory=True)`，每条 leg 两张 Engram 表
236:   各 94.42 GiB 放在 `/dev/shm` 文件里，DP 两个 rank 各自 `cudaHostRegister`（`common/engram.py` `share_shm_table`）。
237:   这些是普通的可迁移页，KFD 按 userptr 跟踪，所以直接规整一旦迁移其中的页，就会触发 MMU 通知并撤队列。vLLM 有现成的
238:   opt-in `VLLM_ROCM_ENGRAM_HIP_VMM=1`：表改放在驱动分配的 HIP VMM 主机内存里（`amd/ops/engram_host_table.py`，dmabuf FD
239:   在 DP rank 间共享，GPU 用 2 MiB 页映射），不会被迁移、也不是 userptr。新 arm `arms/r4-hipvmm.sh`（两条 leg 都打开，
240:   数值不变）做 hangC2，替换排队中的 hangC1（`THP_OFF` 留作后备）。
241: 
242: ### 4.5 hangC0（11-24 16:58，node-005）：停顿就是 KFD 撤队列，由页迁移触发
243: 
244: 作业 309439，`pipeline_hang2.sh`（带负载的复现），最佳 arm，诊断设置同 hangB0；同机还有别人的一个 4 卡作业。起栈 2,168 s，
245: 跑了 6 个 cycle（约 55 分钟）后，为了把作业槽让给 hangC2，我提前取消了它。数据：`raw/hang2-r4-a4w4p-1124T1658/`
246: （`slow-steps.txt`、`host-telemetry.txt.gz`、`repro-1.txt`、`hang-dumps-prefill/`）。
247: 
248: **1. 每次停顿都对应一次等长的 KFD 撤队列。** `/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms` 在队列恢复时把这次
249: 撤下的时长一次性加上去（这一轮的遥测把 8 张卡的值加在一起，下表已除以 8；之后的版本取各卡最大值）：
250: 
251: | 停顿（逐步记录） | 时长 | 同一窗口里结束的撤队列 | 触发前的页迁移 |
252: |---|---|---|---|
253: | D 两个 rank，17:31:02–17:31:39（起栈时的 dummy run） | 37.2 s | 36.4 s，2 个进程 | 3,758 页 |
254: | P 两个 rank，17:38:04–17:39:36（cycle 1 突发） | 91.8 s | 5 个进程，分别 45、48、52、86、91.5 s | 17:38:05–07 的 4 s 内 14.7 万页 |
255: | P，18:12:28–18:15:23（cycle 5 空闲 150 s 后的唤醒请求，用了 176 s） | 175.2 s | 5 个进程，分别 85、90、167、176、198 s | 18:12:28 起 4.8 万页 |
256: 
257: 停顿恰好在最后一个进程恢复的那一秒结束（17:39:37、18:15:24）；停顿期间 8 张卡都是 0%。同机别人的作业的 GPU 进程
258: 也一样，在这期间反复被撤 2–15 s，累计约 225 s，所以这是节点上普遍存在的现象，不只发生在我们的部署上。
259: 
260: **2. 结论**：内存规整迁移了注册给 GPU 的主机内存（userptr）里的页，MMU 通知让 KFD 撤下每个注册了这段内存的进程的
261: 全部 GPU 队列；恢复前要重新校验整段 userptr（Engram 表每条 leg 189 GiB，shmem 不用 THP，即约 4,950 万个 4 KiB 页；
262: UMBP 主机池 418 GiB，服务端启动时注册它就用了 59.9 s），所以要 45–200 s；迁移若持续，恢复还要重来。超过 300 s，
263: vLLM 就判为"DP2 死锁"。4.1 节的两种现场都能解释：GPU 0%（队列被撤）；R5 那次 GPU 100%，可以理解为一个 rank 被撤，
264: 另一个 rank 在集合通信里自旋等它。
265: 
266: **3. 连接重置没有复现**：6 个 cycle 每次同时发 480 个带 1.6 万词共享前缀的请求，全部成功；没有 listen 队列溢出
267: （ListenOverflows / ListenDrops 不变），TCPAbortOnData 每个 cycle 0–6 次。router 端口的 listen backlog 是 128
268: （`ss` 的 Send-Q），低于 somaxconn 4096，但这一轮没有溢出。所以单纯"几百个并发大请求"不足以触发，AgentX 那几次另有条件
269: （约 1,000 个请求、aiohttp 客户端、请求体更大），待查。
270: 
271: **4. 下一步**：hangC2（`VLLM_ROCM_ENGRAM_HIP_VMM=1`）。D 不用 UMBP，所以 D 的停顿只能来自 Engram 表：如果 hangC2 里
272: D 不再停、P 还会停，剩下的就是 UMBP 主机池。UMBP 可以用 hugetlb 承载（UMBP 有 `hugepages` 选项，但需要管理员预留
273: 大页），或者由管理员设 `vm.compact_unevictable_allowed=0`，再由我们 mlock 这两块内存（容器里 memlock 已不限）。
274: 
275: ### 4.6 hangC2（11-24 18:40，node-006）：Engram 表改放 HIP VMM 主机内存后，GPU 停顿消失
276: 
277: 作业 309447，`arms/r4-hipvmm.sh`（R4 加两条 leg 都设 `VLLM_ROCM_ENGRAM_HIP_VMM=1`），复现与诊断设置同 hangC0；同机同样有
278: `chaojhou` 的作业。四个 worker 的日志都确认 "94.42 GiB shared across DP replicas via HIP VMM"。跑了起栈加 4 个 cycle
279: （约 45 分钟）后，我取消它，把槽给正式跑分。数据：`raw/hang2-r4-hipvmm-1124T1840/`。
280: 
281: | | hangB0（`/dev/shm`） | hangC0（`/dev/shm`） | **hangC2（HIP VMM）** |
282: |---|---|---|---|
283: | 起栈耗时 | 1,517 s | 2,168 s | **617 s** |
284: | 超过 5 s 的停顿 | 4 个 cycle 里 11 次，24–95 s | 起栈加 6 个 cycle 共 3 次，37 / 92 / 175 s | **起栈加 4 个 cycle 共 0 次** |
285: | 同期页迁移 | — | 约 3,450 万页（累计计数） | 20 分钟 1,620 万页、直接规整 6.4 万次（不比 C0 少） |
286: | 我们 worker 的撤队列 | — | 45–198 s | **0.01–1.7 s**；只剩几次 2–5 s 的间隔，都对应 1.5–4 s 的短暂撤队列 |
287: 
288: - 迁移照常发生，撤队列也照样发生，但 worker 的撤队列只要毫秒到 1–2 s 就能恢复：Engram 表不再是 userptr，恢复时只需
289:   重新校验很小的范围。这直接确认了 4.4–4.5 节的机制，也说明修复在我们这边就能做，不需要改内核参数。
290: - 起栈从 25–36 分钟降到 10 分钟，Engram 表放置从约 100 s 降到 47 s。之前"加载权重时卡住十几分钟、NVMe 空闲"
291:   （第 4 节 R1b），很可能也是同一个撤队列问题。
