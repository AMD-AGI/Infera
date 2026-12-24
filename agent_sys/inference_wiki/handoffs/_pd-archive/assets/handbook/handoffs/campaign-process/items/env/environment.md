# Environment (placeholder form)

This is a process node: the environment is where the runs it organised took place plus the agent tooling that ran
the campaign. Nothing below is required to apply the method to a new model.

## Hardware
- Two nodes, 8x AMD MI355X each: `<prefill-node>` and `<decode-node>` (cross-node PD); some September/October rounds
  were same-node (prefill GPU0-3, decode GPU4-7 on one `<tuning-node>`, KV over HIP IPC / XGMI).
- KV transfer over Mooncake RDMA, one NIC rail per GPU.
- Shared NFS for kits, harness and logs (`${WORK}`), node-local disk for run outputs (`${RUN_DIR}`). Check free disk on
  both nodes before every launch (a node was once lost to a full disk).
- A separate pool node (`<pool-node>`) was used for offline work (aiter GEMM tuning, acceptance probes, upstream PR
  hardware tests).

## Software (versions as written in the sources)
- `${IMAGE}`: SGLang-based ROCm image + local patches. September: sglang 0.5.19.dev20260917+ga9fb1c3238; October:
  v0.5.21 base, then a v0.5.22-based overlay for the 4+4 / DCP stacks.
- Upstream PR bases (2026-10-27): sglang 8a455f1b9005a05091ad1825f0f3493bfd74d27d (new ports),
  449617bc94a5d4ae23ad62d0da2f842e711ca983 (older PRs); Mooncake 81b3694b1bcde8af454457f835734f1306420fb3;
  aiter source comparison e270b8427f089e57cdfc67f2404b366724ed4abb.
- Benchmark: AgentX (InferenceX agentic-coding trace replay, AIPerf client), closed loop, 3600 s, 10 warm-up requests
  per lane; score = total tok/s per GPU over all prefill + decode GPUs. MTP acceptance simulated with
  `SGLANG_SIMULATE_ACC_LEN` (3.61 at K5, 2.99 at K3).
- Router: Infera PD router (R2 `--decode-input-demand`, Infera #188).

## Agent tooling
- Claude Code: an agent team (leader + workers + watchdog) and Workflow scripts (parallel readers, verifiers, critics).
  The Bash tool truncates `sleep` at 10 minutes; agents waiting in long blocking loops do not read messages.
- `gh` CLI for upstream PR/issue state; `git commit -s` (DCO).
- agent_sys skills of Infera PR #208 (head 50440c46, OPEN, not merged at 2026-10-28) with the `astk` CLI
  (`astk inspect | template | audit | check | seal | remote backup`).
- Skills: iterative-debug-loop, experiment-result-packup, open-source-pr.

## Secrets
- None stored. Upstream filing needs a GitHub token (by name, from the user's `gh auth`); never write values into
  pack-ups or handoffs.
