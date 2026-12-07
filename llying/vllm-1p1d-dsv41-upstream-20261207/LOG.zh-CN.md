# DSV4.1-Flash 1P1D k45 上游化：过程记录（AUS，2026-12-07 起）

任务定义：`dsv41-opt-20261129/HANDOFF-upstream-k45.zh-CN.md`（本分支 aus-20261129 目录的交接同源）。改动清单在 vLLM / aiter main 上的核实结果与 InferenceX 规则核对：`STATUS.zh-CN.md`。

## 12-07 用户确认的方案
- 镜像：`vllm/vllm-openai-rocm:nightly-c0e35334`（12-06，ROCm 10.1、Python 3.14、aiter v0.1.30.post2、MORI 1.2.4、amd-kernels 20261201、Mooncake 在）→ 换成 vLLM main（`/opt/vllm` git checkout，editable，gfx950 扩展，amd-kernels 按 main 的 Dockerfile.rocm 钉 `v20261203.00+f439e0c`）→ 按 `vllm-prs.txt` cherry-pick 上游 PR commit → Infera 层。Infera 工作分支 `llying/dsv41-upstream-wip`（完成后合到 `llying/example/vllm_1p1d_dsv41_flash`）。
- 基线 v0 = vLLM main `89994346` + 三个 Mooncake 修复 PR（#63998 / #72215 / #71195，替代 kit 原来的锚点补丁；PD 跑通的前提，不算优化项）。
- PR 分组：#1+#11 MXFP4 直通 → 叠在 #71277 上的新 draft PR（草稿 MoE 不走 a4w4）；#3+#4 FP8 combine → 新 draft PR，但 recipe 主线用 bf16 combine（InferenceX Kimi 精度表要求 combine / AG / RS 为 BF16），FP8 作对照臂待 InferenceX 书面确认；#6 → cherry-pick #70331 + 我们叠的 PR；#7 SPF → 新 draft PR；#14 → cherry-pick #69230 验证；#17 uva_vmm → vLLM draft PR（HIP VMM 各项之前已验证，不重测必要性）；#8、#13 最后做、A/B 有收益才上；decode LB 改用 router #213（`--decode-request-weight`）。
- 已在 vllm#66705、aiter#7997 留言询问关闭 / 停滞原因（12-07）。
- 节点：37673（n10-29）09:10 UTC 到期；已排 37733（1 天，预计 09:48 开始；空闲节点被 MAINT 预约占用）。

## 12-07 nightly 探测（n10-29，amdgpu 6.16.13）
torch 2.14.0+rocm10.1.0、gfx950、bf16 GEMM 正常；vllm 0.35.0rc1.dev342、aiter v0.1.30.post2、mori 1.2.4、amd_kernels 20261201、flydsl 0.5.3、mooncake.engine 可 import。启动时出现 `[queue-intercept] ... priority and CU-mask ... are not preserved` → `ROCPROFILER_REGISTER_ENABLED=0` 仍需要。日志：`dsv41-upstream-20261207/logs/probe-nightly-c0e3-n10-29.log`。
