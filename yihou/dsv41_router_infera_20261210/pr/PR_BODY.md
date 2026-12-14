## Summary

Add `dsv41flash-fp4-mi355x-sglang-agentic-dspark-disagg-infera034`: the single-node DeepSeek-V4.1-Flash FP4 AgentX prefill/decode recipe of #5345 (stock SGLang behind a router) on the Infera router 0.3.4, the way #5485 does for GLM-5.2.

- **Same engines as #5345.** The stock `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111` image pinned by digest (`sha256:190c60d4…`), run unmodified. Two TP2 / EP2 DP-attention prefills with HiCache and one TP4 / EP4 DP-attention decode on one 8-GPU node, DSpark block 5 on both roles, Mooncake KV on one RDMA rail, with #5345's engine flags and environment.
- **Same installer as #5485.** `infera-sglang.sh` (byte-identical to #5485's) installs `amd-infera==0.3.4` from [PyPI](https://pypi.org/project/amd-infera/0.3.4/) with `--no-deps`, checks the bundled router, and raises the worker's memlock soft limit. `infx/srt_slurm/workload.py` binds it to the master config's router version, with the same installer test. Whichever of #5485 and this PR merges first, the other conflicts only on these identical lines and the changelog tail.
- **Router.** kv-aware with prefill session affinity on `X-Session-ID`, prefill guard release on completion, and decode input demand with request weight 1,000,000 (balances requests held per decode rank), plus `router-tokenize: on`.
- **Differences from #5345 beyond the router:** HiCache host-to-device ratio 1.5 (#5345 uses 1.25; 1.5 is what the local runs below used and has not run in CI yet), `KV_OFFLOAD_DRAM_SIZE: '525GB'` (about 131 GB per prefill rank, four ranks), `INFERA_ENGINE_READY_TIMEOUT=3600`, and concurrency 768, 896 and 1024.

### Results

Local runs on one 8x MI355X node (`mi355x-openai`), same node and image for both rows, AgentX 1200 s window (`AIPERF_EXPERIMENTAL_FAST`), synthetic acceptance 3.51, one run each. Total = input + output tokens per second per GPU over 8 GPUs. The local engines also carried an Engram host-table overlay and an AMD GEM KV allocator that this recipe does not use, so the CI numbers can differ.

| Router | Conc | tok/s/GPU | TTFT p50 / p90 s | ITL p50 / p90 ms | P90 interactivity |
|---|---:|---:|---|---|---:|
| SGLang model gateway (#5345 settings) | 768 | 337,707 | 1.61 / 2.45 | 18.15 / 19.73 | 50.7 |
| Infera router 0.3.4 (this PR) | 768 | 325,579 | 1.64 / 3.32 | 17.95 / 19.46 | 51.4 |

c896 and c1024 are TODO after this PR's sweep.

### Notes on the router for DeepSeek-V4.1

- `router-tokenize: on` forwards nothing for this model on 0.3.4: every request falls back with reason `native_encoder`. The token prefix cache added in 0.3.4 is likewise not used by the DeepSeek-V4 encoder. Both are kept for parity with #5485 and are inert here.
- The router's render probe reports parity 0 on every worker: the engines render a `Reasoning Effort` system block first (`SGLANG_DSV41_REASONING_EFFORT=high`), which the router's DeepSeek-V4 encoder does not reproduce. kv-aware prefix scoring therefore falls back to load, and prefill locality comes from session affinity (all non-first requests of a session hit their bound rank in the local run).

### Evals

The plan schedules the default multinode AgentX eval points for the new key. TODO: outcome and run link.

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

本地同一台 8 卡 MI355X、同一镜像、c768、1200 秒窗口：SGLang model gateway 337,707 tok/s/GPU，Infera router 0.3.4 为 325,579 tok/s/GPU。本地引擎额外带有本配方未使用的 Engram host-table overlay 和 AMD GEM KV 分配器，CI 结果可能不同。c896、c1024 待 sweep。

说明：对 DeepSeek-V4.1，0.3.4 的 `router-tokenize` 全部回退（`native_encoder`），0.3.4 的 token 前缀缓存也不作用于 DeepSeek-V4 编码器，两者在此无效。路由的渲染探测在所有 worker 上为 0（引擎先渲染 `Reasoning Effort` 系统块，路由的 DeepSeek-V4 编码器不复现），因此 kv-aware 前缀评分退化为按负载，prefill 局部性来自会话亲和。

</details>
