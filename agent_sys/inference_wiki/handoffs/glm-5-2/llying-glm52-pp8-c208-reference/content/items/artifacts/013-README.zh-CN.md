51: prefill 与 AUS 的对照（`scripts/pp_stage_time.py`，口径同 `BOTTLENECK-PP8-20261109` 4b 节；`results/pp8-prefill-stages.txt`）：
52: 
53: | C208 测量整小时 | 本集群 | AUS 11-09（node-003 → node-004，prefill 同配置） |
54: |---|---|---|
55: | 每批新 token / 请求 / 已缓存 token | 7,752 / 2.90 / 25.6 万 | 7,749 / 2.85 / 25.0 万 |
56: | PP0 批次间隔中位（p10 / p90） | 332（160 / 647）ms | 326（165 / 651）ms |
57: | 单段耗时（相邻段中位） | 268–374 ms | 261–369 ms |
58: | prefill 现算 | 19,196 tok/s | 19,276 tok/s |
59: 
60: 结论：差距来自 prefill 现算的节点间波动（REVIEW-20261112 记录同配置不同节点对 prefill 每块 323 对 362 ms），不是本集群特有的慢；
61: 单节点 P4D4 的 prefill 满块（320 / 329 ms）也与 AUS（331 ms）一致。修复后 KV 流量分到 8 条 rail，各 15–22 TB，没有传输失败；
62: 重传与 ECN 仍偏多（crsuse2 接收端反压丢帧，`../cross-rank-rca-20260921/`），等传输比 AUS 长约 10%。
