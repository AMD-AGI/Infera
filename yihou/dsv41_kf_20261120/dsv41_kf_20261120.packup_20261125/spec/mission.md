# Mission (kernel teammate): DSv4.1-Flash Infera+vLLM PD profile (P and D) -> hot ops -> mHC (P+D) workset -> KernelForge

(User task, 2026-11-20 ~09:20Z, relayed by the PD leader session. Re-read this whole file every 10 minutes.
Work in English; report to the user in Chinese.)

## Task (REVISED by the user 2026-11-20 ~09:45Z — supersedes the colocated-R2 version)
1. Scenario MUST be PD disaggregation, preferably an Infera + vLLM PD deployment (Infera router + vLLM prefill/decode workers,
   Mooncake KV transfer) of DeepSeek-V4.1-Flash on MI355X under the AgentX workload. Profile BOTH roles.
2. Flow (use agent_sys skills + knowledge base wherever possible): profile -> analyse hot-op distribution per role (prefill and
   decode, % GPU time, shapes) -> select operators -> extract operator workset from the live run -> KernelForge (Hyperloom).
3. mHC (hyper-connections: hc pre/post, Sinkhorn, fused boundary + RMSNorm) must be optimised on BOTH the prefill side and the
   decode side (different token-count regimes). Still show with the profile where mHC ranks; report other hot ops too.
4. Machines: prefer openai nodes (KernelForge GPU share is small; crusoe watches utilisation and cuts idle nodes).
   (The colocated R2 ~400k deployment is now only an optional reference, not the profiling target.)

## Rules

**MUST：在工作的任何时候严格遵循以下规则**

### General

1. 每隔10分钟注入一次任务书"mission.md"，确保mission不在上下文
2. 使用agent team进行工作
    1. leader应建立20min轮询机制，确保teammate再正确路径上、并不缺少信息。
    2. 轮询首次发现问题仅仅记录，等下次轮询teammate没有解决再介入讨论分析。
    3. 运行Bench和服务时，设一个值守的teammate，每隔10分钟check一下服务和bench进展，确保一切都顺利进行，同时方便有问题及时发现和修正。
3. 严格遵循用户级别CLAUDE.md的工作规范，如有调整，请交互式询问用户。
4. 先research、gather information、analysis. 再plan， 再创建子workspace(保证所有的临时实验活动都在其中进行)，再创建CLAUDE.md(备份原先的)，再开始工作。
5. 一般使用docker container执行，不直接操作host。
6. 借助LSP和serena工作。
7. 不允许删除不包含yihou子串的任何文件。
8. Use English when work, Chinese only for report to user.

### Task related

1. cuda graph一般耗时比较长，可以等30min左右，同时如需观测可以检测build目录的变化。
2. 调用现有的debug skill等
3. 每轮测试完成后注意清理磁盘上的垃圾，磁盘在使用时，文件创建尽量在yihou的子目录下，比如shared_nfs/yihou. 不要使用HOME, 这样删除时可以检查包含yihou子串，避免酿成大祸。

### Lesson (user, from /shared_nfs/yihou_glm52/llrepro_20261023/OPT_LEDGER.md)
A workspace outside the session working directory (e.g. /tmp/yihou/kb_20261028) made subagents stall on permission prompts.
Keep every workspace INSIDE this repo (here: yihou/dsv41_kf_20261120/, git-excluded where needed).

## Our names
Workspace yihou/dsv41_kf_20261120 (this dir) in worktree /home/yihou/dev/git.16-19/infera.dsv41 (branch dev/yihou/dsv41).
Containers yihou-dsv41kf-*. NFS /perf_apps/yihou/dsv41_kf_20261120, node-local /data/yihou/dsv41_kf_20261120 (openai).
The PD leader's workspace yihou/dsv41_vllm_pd_20261119 is READ-ONLY for you (use its kit by copying/staging, do not edit it).
Other people's dirs (/perf_apps/chaox, /perf_apps/liyingli, ...) and sibling projects (muse, glm52) are READ-ONLY.
