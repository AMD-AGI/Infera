# vllm#71125 测试交接（在另一个集群上跑）

## 要测的是什么

PR：[vllm-project/vllm#71125](https://github.com/vllm-project/vllm/pull/71125)，分支 `llying-001/vllm:llying/aiter-agrs-uniform-gate-main`，
head **`65bdcbac`**（12-17 push）。与 main 的合并基线 `98228786`（main 12-10）。

这次 push 改的只是测试和 CI 配置，代码没变：

| 文件 | 改动 |
|---|---|
| `tests/distributed/test_rocm_aiter_custom_ar.py` | **新增 2 卡 GPU 测试** `test_rocm_aiter_ag_rs_only_in_uniform_full_graphs`（见下） |
| `tests/distributed/test_aiter_ag_rs_gate.py` | 删除（原来的 CPU 测试，用 `SimpleNamespace` 代替通信器，不符合 `tests/AGENTS.md`） |
| `tests/v1/cudagraph/test_cudagraph_manager.py` | `test_full_capture_marks_uniform_batches` 的描述符形状改成和真实情况一致（`num_tokens = num_reqs × uniform_token_count`），期望值改成显式的 `marked` 列 |
| `.buildkite/test_areas/distributed.yaml`、`.buildkite/test-amd.yaml` | 去掉旧 CPU 测试的命令；跑 `test_rocm_aiter_custom_ar.py` 的 MI300 / MI355 "Distributed Features" step 的依赖加上 `vllm/forward_context.py` |

### 新 GPU 测试做什么

2 张卡组成真实的 DP 组（DP2 × TP1），通过 `get_dp_group().all_gatherv([hidden, ids], sizes)` 和 `reduce_scatterv(...)` 发起通信，
forward context 和 CUDA graph 捕获也都是真的。5 种情况：

| 情况 | 期望 |
|---|---|
| uniform batch 的 FULL graph（`full_cudagraph_capture(uniform=True)`，各卡 8 行） | **AITER**：回放时没有 RCCL kernel |
| 混合 batch 的 FULL graph（`uniform=False`） | RCCL |
| 各卡行数不同（8 行 / 9 行） | RCCL |
| PIECEWISE | RCCL |
| eager（不捕获，模式 NONE） | RCCL |

每种情况都检查：
- **走了哪条路**：在 `torch.profiler` 下执行回放，看 GPU kernel 名里有没有 `nccl`；同时断言 profiler 确实记录到了 kernel，避免"什么都没记到"被误判为"走了 AITER"；
- **结果**：捕获后把输入改成新值再回放，gather 的 hidden / ids 必须等于各卡新值的拼接，reduce-scatter 必须等于对应行之和。

## 需要的环境

- 一台节点，≥ 2 张 MI300X 或 MI355X（gfx942 / gfx950），docker 可用，能访问 Docker Hub 和 GitHub。
- 镜像：`vllm/vllm-openai-rocm:nightly-a7969e711d0c399ab6e652d833873969d54ad5e4`（main 12-10 05:58）。
  它和合并基线 `98228786` 之间，PR 改的 7 个文件一个都没变，所以"镜像 + PR 的 vllm/ diff"就等于"main + 本 PR"。脚本会自动再核对一次。
- 不需要模型权重。

## 怎么跑

脚本：`run_71125_tests.sh`（与本文同目录；Infera 分支 `dev/pd_opt/vllm_glm52_agentx` 的 `llying/vllm-p4d4-aus-20261127/upstream-validate/fork13/`）。

```bash
# 在 GPU 节点上（Slurm 就用 sbatch / srun 包一层；需要整卡的 2 张 GPU）
GPUS=0,1 bash run_71125_tests.sh ./out-71125
```

脚本做的事：
1. clone vLLM，取 PR 分支和 main，checkout `0e5e6ad0`；核对镜像提交和合并基线在 PR 文件上没有差异。
2. 生成两份 diff：`pr.diff`（PR 对 `vllm/` 的全部改动）和 `before.diff`（同上，但 `cuda_communicator.py` 保持 main 的旧判断）。
3. 拉镜像，并**按 vLLM CI 的方式装上测试依赖**，生成一个本地测试镜像 `vllm-71125-test:<nightly 前 12 位>`（只建一次，之后复用）：
   nightly 是部署镜像（`Dockerfile.rocm` 的 `vllm-openai` 阶段），和 CI 测试镜像建在同一个 `runtime` 阶段上，但不带测试依赖。
   脚本照 CI `test-deps` 阶段的做法：在镜像自带的 `/etc/rocm-constraints.txt` 约束下，`uv pip install -r requirements/test/rocm.txt tests/vllm_test_utils`
   （版本全部锁定，Ray 是 2.56.1），装完检查没有改动镜像原有的任何包（改了就失败，和 CI 一致），并设置 `HSA_ENABLE_IPC_MODE_LEGACY=1`。
   没装的是 CI 测试镜像里的 DeepEP 和 mamba wheel，这几个测试用不到。
4. 在测试镜像里把 diff 打到已安装的 vllm 上，把仓库的 `tests/` 拷到 `/tmp` 下跑 pytest。依次跑三轮：

| 轮次 | 内容 | 期望 |
|---|---|---|
| `pr` | 整个 `tests/distributed/test_rocm_aiter_custom_ar.py`（新测试 + 文件里原有的 AITER all-reduce / AG-RS 测试） | **全部通过** |
| `before` | 只跑新测试，但通信层用 main 的旧判断 | **新测试失败，停在第一种情况**："uniform FULL graph 走了 RCCL"——这就是 #71125 修的回归（main 的判断要求 `batch_descriptor.uniform`，V2 在 FULL 捕获时不设它） |
| `cpu` | 整个 `tests/v1/cudagraph/test_cudagraph_manager.py`（CPU，含 `test_full_capture_marks_uniform_batches`） | **全部通过** |

输出：`out-71125/{pr,before,cpu}.log`，汇总在 `out-71125/summary.txt`。

可调的环境变量：`GPUS`（默认 `0,1`）、`HEAD_SHA`（默认 `65bdcbac76`）、`BASE`、`NIGHTLY`（换镜像时三者要一起改，并保证 PR 文件在 NIGHTLY 和 BASE 之间没有变化）、
`RUN_MAIN=1`（多跑一轮 `main`：不打补丁的镜像 + main（BASE）自己的测试文件，用来区分失败是 PR 引起的还是 main 上本来就有的）。

## 结果怎么看

- `pr` 里新测试失败时看断言信息：
  - `the profiler recorded no GPU kernels`：ROCm 上 profiler 没记录到 graph 回放的 kernel，是测试方法的问题，不是代码问题，请把日志发回。
  - `AssertionError: (<CUDAGraphMode.FULL: 2>, True, [8, 8])`：uniform 的 FULL graph 没走 AITER（或者其他情况走了 AITER），是真正的失败。断言信息里是（模式，是否 uniform，各卡行数）。
  - 数值断言失败：结果不对，请把日志发回。
- `before` 如果**通过**了，说明旧判断在这个镜像里也能走 AITER，"修复前失败"的证据就不成立，也请发回。
- 文件里原有的用例（`test_rocm_aiter_custom_allreduce`、`test_rocm_aiter_custom_ag_rs` 等）如果失败，用 `RUN_MAIN=1` 重跑，看 `main` 轮里同样的用例是否也失败。
  （不能只把补丁换成空 diff：PR 版的测试文件要 import PR 新加的 `full_cudagraph_capture`，在 main 上整个文件都无法收集，所以 `main` 轮用的是 main 自己的测试文件。）
- `summary.txt` 里会记下测试镜像中的 Ray 和 pytest 版本（应为 ray 2.56.1）。测试依赖装不上时脚本会停下，报错在 `test-deps-build.log`，请发回。

## 修改记录

- 12-16 第一次在 crsuse2 集群（MI355X）上跑：`pr`、`before` 两轮在收集阶段报 `No module named 'ray'`（nightly 镜像不带测试依赖），一个用例都没执行；
  `cpu` 62 个全过，pre-commit 全过。另外空 diff 会让 `git apply` 报 `unrecognized input`。脚本已改：空 diff 跳过 `git apply`，新增 `RUN_MAIN=1`；测试依赖改为按 CI 的 `test-deps` 阶段整套安装（锁定版本），不再临时装 pytest / Ray。

- 12-17 crusoe：发现 ROCm 上 profiler 会丢 kernel 记录（不等待时 30 个窗口里 10 个全空，都是 graph 回放），是 rocprofiler-sdk 的已知竞争
  （ROCm/rocm-systems#14378）。c742d0b1 在停止 profiler 前等待 0.1 s（56/56 窗口完整）。65bdcbac 改成正反两面断言：期望 AITER 时必须看到
  `allgather_vec` 和 `reduce_scatter_split_first_dim` 且没有 nccl；期望 RCCL 时必须看到 nccl 且没有 AITER kernel（名字按子串匹配，因为 bf16 实例是未 demangle 的符号）。

## 跑完之后

把 `out-71125/` 整个目录（三个 log 和 summary）发回来。我会：
1. 把 `pr` 和 `before` 两轮的命令和输出贴进 #71125 的描述（`tests/AGENTS.md` 要求附"修复前失败、修复后通过"的证据）；
2. 如果需要，按日志修测试。

pre-commit（只需要 CPU）：在 PR 分支的仓库里 `pre-commit run --files <上表里的文件>`，结果一起发回即可。
