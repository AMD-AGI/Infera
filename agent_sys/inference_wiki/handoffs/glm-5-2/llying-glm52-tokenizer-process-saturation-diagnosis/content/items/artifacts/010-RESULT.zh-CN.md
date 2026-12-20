216: 8. **decode `--tokenizer-worker-num 4`（只重启 decode；之后为消除传输通道失效又重启了 prefill）**：
217:    - C144：**25,269 tok/s/GPU（+13.6%）**，TTFT p50/p90 2.1/5.4 s（11.4/20.4），P50 / P90 interactivity 47.4 / 39.6；decode 有效并发 66 → 86，
218:      每 rank 在跑 8.0 → 10.3。这一轮是重启后首轮，decode 每步比预热状态慢 3–8%，数字偏保守。
219:    - C160：**28,479 tok/s/GPU（+12.7%）**，输出 +7.0%，完成请求 +7.4%（平均输入 +5%），P50 / P90 interactivity 49.4 / 44.7，KV 0.68。
220:    - C176：**30,562 tok/s/GPU（+7.3%）**，输出 +4.0%，完成请求 +4.6%（平均输入 +2.6%），P50 / P90 interactivity 48.9 / 44.7，TTFT p50/p90 3.1/11.1 s；
221:      decode 有效并发 92.1、每 rank 在跑 11.0、KV 0.76、KV>90% 37.7%、等预分配 0.52（decode 分配 KV 等待 0.97 s），prefill 到达→完成 5.6 s。
222:      吞吐仍在上升，但 decode KV 开始成为约束；09:32–09:33 有一次分片失败引起的成串传输失败（约 10 条）。
223:    - TTFT 分段（sampler）：修复前 C176 prefill 到达→完成 5.9 s、decode TTFT 34.4 s，decode 主进程 CPU 101%；修复后 C144 分别为 3.1 / 2.9 s，
224:      4 个 tokenizer worker 合计 CPU 106%（最忙 29%）。
