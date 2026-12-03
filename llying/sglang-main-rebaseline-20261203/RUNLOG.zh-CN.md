# 执行记录（新的在上）与待 review 的自主决定

方案见同目录 `README.zh-CN.md`（v2 + 第 7 节决定）。工作目录与脚本：
- `/home/liyingli/bench_agentx/sglang-main-20261203/`：kit、配置、脚本、队列、结果；脚本快照同步到本目录的 `kit/`、`scripts/`、`config/`。
- Mooncake #5584：`/shared_nfs/liyingli/upstream-prs/mooncake-5584`（fork 分支）、`mooncake-main`（上游 main 的 worktree）、`mooncake-5584-test/`（测试脚本与结果）。

## 待 review 的自主决定

| # | 时间（UTC） | 决定 | 理由 | 备选 |
|---|---|---|---|---|
| D1 | 12-03 15:00 | GPU 作业里不再编译：Mooncake 编译和 B0 镜像构建放在只申请 CPU 的 burst 作业里（`-c 64 --mem 128G`，不带 `--gres`），GPU 作业只跑测试 | 集群有"连续 50 分钟 GPU 利用率 < 25% 就取消"的 watchdog；编译 + 拉镜像会让 GPU 闲置很久 | 在 GPU 作业里编译（会被 watchdog 取消） |
| D2 | 12-03 15:20 | **R 和 B0 都用 PR #235 的 kit**（`examples/sglang_pd_glm5.2_agentx`）来跑，只用开关区分：`RECIPE=pr235/main`，再加站点相关的开关 | 两边的计分口径和 AgentX 客户端（InferenceX `918524ff`）完全一致，比较才干净 | 用 crusoe 复现时的旧运行链（`pd-repro-20261116`，跑过 53,351）。PR #235 kit 在 crusoe 上的 R 臂起不来时退回它 |
| D3 | 12-03 15:20 | kit 的改动都用开关控制，默认行为不变（见下面"kit 改动"） | 不影响已发布的 recipe | — |
| D4 | 12-03 15:25 | R 的 GEM 方案沿用 crusoe 复现：LD_PRELOAD 带设备号修正的垫片 + 挂载改过的 `mooncake/utils.py`；**R 不设内存上限**（历史口径） | R 用来对齐历史值，不改它的运行条件 | — |
| D5 | 12-03 15:25 | B0 的 GEM 走上游形态：Mooncake #5584（VMM 导入）+ sglang #50938，`SGLANG_MOONCAKE_CUSTOM_MEM_POOL=AMD_GEM`；B0 不用 LD_PRELOAD | 最终要提交 InferenceX 的就是这个形态 | B0-path-B（LD_PRELOAD 垫片），只在 A 路径不通时用 |
| D6 | 12-03 15:25 | B0 的内存上限 `docker --memory 1539698m`（每个角色） | InferenceX `runners.yaml` 里 mi355x-amds 每台 3,079,397 MiB × 4/8 | — |
| D7 | 12-03 15:25 | B0 镜像里的 Mooncake 不再打 Infera 的两个 RDMA diff，直接用 #5584 分支（已合入上游 main，含 #4540 / #4541 / #5680） | 两个 diff 已在上游 | — |
| D8 | 12-03 15:30 | 先在 burst 上做冒烟（R、B0）和 B0 的 GSM8K 门禁，通过后再开 hyperloom 的计分节点 | 用户规则：burst 做调通和正确性，长计分放在独占的单节点上 | — |

## kit 改动（`kit/`，相对 PR #235 的 `examples/sglang_pd_glm5.2_agentx`）

- `env.sh`：
  - `RECIPE`（默认 `pr235`）、`HICACHE_SIZE_GB`（默认 250）、`KIT_NO_HOST_LIBIONIC`；
  - `PREFILL_MEM_CAP` / `DECODE_MEM_CAP`；
  - `ENGINE|PREFILL|DECODE_ENV_EXTRA` 和 `ENGINE|PREFILL|DECODE_MOUNT_EXTRA`。
- `engine/common.sh`：
  - `DECODE_SSH=local` 时在本机执行；
  - `RECIPE=main` 时跳过 `BASE_MD5SUMS` 检查；
  - `KIT_VARS` 补上新变量。
- `engine/worker.sh`，`RECIPE=main` 时：
  - 不挂 `patches/`、KF overlay 和 GEMM 表，草稿不开 FP8；
  - prefill 不设 `SGLANG_EVICT_HEADROOM_TOKENS` / `SGLANG_HICACHE_BACKUP_BLOCK_QUOTA`；
  - decode 不设 `SGLANG_OPT_USE_TOPK_V2=false` / `SGLANG_USE_ROCM700A=0`；
  - 不传 `index_share_for_mtp_iteration` override（用 checkpoint 的原值）。
- `engine/worker.sh`，两种 RECIPE 都有：HiCache 大小可调，按角色注入额外的环境变量和挂载，按角色设内存上限，可不挂宿主机的 libionic。

## 执行记录

### 12-03

- 15:00 Mooncake #5584：本地提交 `86079da0`（合入上游 main `aa604689`；VMM 导入；andyluo7 的两条 review；新测试；文档）。
  测试改成"CPU 编译作业 + 短 GPU 测试作业"（D1）。
- 15:05 第一次编译（380747）失败：`git archive` 不带 submodule，`extern/pybind11` 是空的。
  改为在登录节点初始化 submodule 并拷贝完整的工作区；上游 main 用单独的 worktree `mooncake-main`（`d392d197`）。
  重新提交编译 380760 和测试 380761（`afterok`）。编译作业接着构建 B0 镜像（`image/build_image_main.sh`）。
- 15:05 rocm10 nightly 镜像：`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203`，digest `sha256:2648b731edd8c2228d4eb636b251fb0dd1fb0124ef817e37f5a9377966cbec58`。
- 15:30 burst 队列作业 380769 提交，第一项是 R 的冒烟测试（R 的镜像 tar 已有，不等 B0）。
