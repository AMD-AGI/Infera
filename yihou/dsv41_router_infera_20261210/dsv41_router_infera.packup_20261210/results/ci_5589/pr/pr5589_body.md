## Summary

Add `dsv41flash-fp4-mi355x-sglang-agentic-dspark-disagg-infera034`: the single-node DeepSeek-V4.1-Flash FP4 AgentX prefill/decode recipe of #5345 (stock SGLang behind a router) on the Infera router 0.3.4, the way #5485 does for GLM-5.2.

- **Same engines as #5345.** The stock `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` image pinned by digest (`sha256:190c60d4…`), run unmodified. Two TP2 / EP2 DP-attention prefills with HiCache and one TP4 / EP4 DP-attention decode on one 8-GPU node, DSpark block 5 on both roles, Mooncake KV on one RDMA rail, with #5345's engine flags and environment.
- **Same installer as #5485.** `infera-sglang.sh` (byte-identical to #5485's) installs `amd-infera==0.3.4` from [PyPI](https://pypi.org/project/amd-infera/0.3.4/) with `--no-deps`, checks the bundled router, and raises the worker's memlock soft limit. `infx/srt_slurm/workload.py` binds it to the master config's router version, with the same installer test. Whichever of #5485 and this PR merges first, the other conflicts only on these identical lines and the changelog tail.
- **Router.** kv-aware with prefill session affinity on `X-Session-ID`, prefill guard release on completion, and decode input demand with request weight 1,000,000 (balances requests held per decode rank), plus `router-tokenize: on`.
- **Differences from #5345 beyond the router:** HiCache host-to-device ratio 1.5 (#5345 uses 1.25; 1.5 is what the local runs below and this PR's CI sweep used), `KV_OFFLOAD_DRAM_SIZE: '525GB'` (about 131 GB per prefill rank, four ranks), `INFERA_ENGINE_READY_TIMEOUT=3600`, `served-model-name: deepseek-ai/DeepSeek-V4.1-Flash` (infera-router matches the client's model id exactly; srtctl's default name is the checkpoint directory name), and concurrency 768, 896 and 1024.

### Results

Local runs on one 8x MI355X node (`mi355x-openai`), same node and image for both rows, AgentX 1200 s window (`AIPERF_EXPERIMENTAL_FAST`), synthetic acceptance 3.51, one run each. Total = input + output tokens per second per GPU over 8 GPUs. The local engines also carried an Engram host-table overlay and an AMD GEM KV allocator that this recipe does not use, so the CI numbers can differ.

| Router | Conc | tok/s/GPU | TTFT p50 / p90 s | ITL p50 / p90 ms | P90 interactivity |
|---|---:|---:|---|---|---:|
| SGLang model gateway (#5345 settings) | 768 | 337,707 | 1.61 / 2.45 | 18.15 / 19.73 | 50.7 |
| Infera router 0.3.4 (this PR) | 768 | 325,579 | 1.64 / 3.32 | 17.95 / 19.46 | 51.4 |

CI sweep of this PR (run [49083567384](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/49083567384), attempt 3, cluster mi355x-amds; [unofficial run](https://inferencex.semianalysis.com/inference?unofficialRun=49083567384)):

| Conc | tok/s/GPU | TTFT p50 / p90 s | TPOT p50 ms | Interactivity p50 / p90 | Engine cache hit (GPU / overall) | Errors |
|---:|---:|---|---:|---|---|---:|
| 768 | 297,895 | 12.6 / 34.9 | 14.9 | 67 / 47 | 0.478 / 0.532 | 24 |
| 896 | 278,676 | 19.0 / 48.4 | 14.1 | 71 / 49 | 0.461 / 0.523 | 35 |
| 1024 | 272,613 | 22.8 / 63.5 | 14.0 | 71 / 48 | 0.453 / 0.525 | 37 |

InferenceX's `overall_cache_hit_rate` (cached / prompt tokens summed over the three engines' server metrics in the benchmark window) is about 0.53 in this CI sweep, against the trace's theoretical 96.7% (CI warning). Locally it was 0.636 with the Infera router and 0.956 with the SGLang model gateway. The engines' own cumulative counters at the end of those two local runs were about 0.91 for both routers (cached / prompt per prefill: Infera 1593M / 1751M and 1602M / 1760M, gateway 1675M / 1833M and 1635M / 1794M; decode 3195M / 3522M and 3310M / 3630M). The local gap comes from the metric's prompt-token denominator in the server-metrics window (about 9.65B with Infera vs 6.65B with the gateway, for similar cached-token numerators); its cause is not established.

### Notes on the router for DeepSeek-V4.1

- `router-tokenize: on` forwards nothing for this model on 0.3.4: every request falls back with reason `native_encoder`. The token prefix cache added in 0.3.4 is likewise not used by the DeepSeek-V4 encoder. Both are kept for parity with #5485 and are inert here.
- In the CI run the router's render probe verified the workers and kv events were subscribed (one 'subscribed mid-stream' warning per worker). In the local run the probe reported parity 0 (the engines render a `Reasoning Effort` system block the 0.3.4 DeepSeek-V4 encoder does not reproduce); why the two differ is not established. In CI, 64,532 of 75,213 prefill picks were session-affinity hits.

### Evals

The multinode AgentX eval job for c1024 passed in the same run: [49083567384](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/49083567384).

<details>
<summary>PR checklist and change type</summary>

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [x] Configuration change
- [ ] Documentation update
- [ ] Other (please describe)

## Checklist

- [x] I have completed the AI model disclosure and kept it current
- [x] I have tested my changes locally
- [x] I have updated documentation if necessary
- [x] **If `python -m infx.matrix.changed --base origin/main` lists affected config keys, I have appended one new entry covering them to the physical end of `inferencex-e2e/perf-changelog.yaml`; if it lists none, I have added none. I have not edited historical entries**
- [x] **If this PR appends an `inferencex-e2e/perf-changelog.yaml` entry, it carries exactly one primary sweep label** (a maintainer applies it on fork PRs): `full-sweep-fail-fast` (recommended), `full-sweep-enabled`, or `non-canary-full-sweep-enabled`. Optional modifiers `all-evals`, `evals-only`, `agentx-fast`, and `evals-last` require a primary label; `evals-only` and `agentx-fast` block reuse while applied.
- [ ] **Before merging via reuse, a maintainer with write access to the repository has commented `/use <run_id>` (or the legacy `/reuse-sweep-run`) on this PR**. Do this **only once there is a final full sweep that is all green with evals passing**, since after this comment the primary sweep label will no longer automatically kick off new sweeps. Remove and re-add the primary sweep label to force a new sweep.

</details>

<details>
<summary>AI model disclosure</summary>

- Claude Opus 5.5 (runtime identifier `Claude-Opus-5.5`), running in Claude Code: ran the local measurements, prepared the recipe, master config entry, installer binding, changelog entry and this description under the author's direction; the author reviewed the result.

</details>

<details>
<summary>中文</summary>

新增 `dsv41flash-fp4-mi355x-sglang-agentic-dspark-disagg-infera034`：把 #5345 的 DeepSeek-V4.1-Flash FP4 单机 AgentX 预填充/解码分离方案（原版 SGLang 11-11 release 镜像，按 digest 固定）换到 Infera router 0.3.4，做法同 #5485。两个 TP2/EP2 DP-attention prefill（HiCache）加一个 TP4/EP4 DP-attention decode，两端 DSpark block 5，Mooncake 单 RDMA rail 传 KV。`infera-sglang.sh` 与 #5485 逐字节一致。路由：kv-aware、prefill 按 `X-Session-ID` 会话亲和、prefill guard 在完成时释放、decode 按输入需求均衡（请求权重 1,000,000），并开启 `router-tokenize`。与 #5345 的其它差异：HiCache 比例 1.5（#5345 为 1.25；本地实测用 1.5，CI 尚未跑过）、`KV_OFFLOAD_DRAM_SIZE: '525GB'`、并发 768/896/1024。

本地同一台 8 卡 MI355X、同一镜像、c768、1200 秒窗口：SGLang model gateway 337,707 tok/s/GPU，Infera router 0.3.4 为 325,579 tok/s/GPU。本地引擎额外带有本配方未使用的 Engram host-table overlay 和 AMD GEM KV 分配器，CI 结果可能不同。CI sweep（run 49083567384）：c768 297,895、c896 278,676、c1024 272,613 tok/s/GPU；InferenceX 的 `overall_cache_hit_rate`（测试窗口内三个引擎 server metrics 的 cached / prompt token 之和）在本 CI 中约 0.53（理论 96.7%）；本地 Infera router 为 0.636、SGLang model gateway 为 0.956。但这两次本地运行结束时引擎自身的累计计数两种路由都约为 0.91，本地差距来自该指标在 server-metrics 窗口内的 prompt token 分母（Infera 约 9.65B，gateway 约 6.65B，cached 分子相近），原因尚未查明。eval 通过。

说明：对 DeepSeek-V4.1，0.3.4 的 `router-tokenize` 全部回退（`native_encoder`），0.3.4 的 token 前缀缓存也不作用于 DeepSeek-V4 编码器，两者在此无效。本地运行中路由的渲染探测为 0（引擎先渲染 `Reasoning Effort` 系统块，0.3.4 的 DeepSeek-V4 编码器不复现）；CI 运行中渲染探测通过、kv 事件已订阅，两者为何不同尚未查明。CI 中 75,213 次 prefill 选择有 64,532 次命中会话亲和。

</details>




