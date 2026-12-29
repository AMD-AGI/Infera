# Pointer: code of the three decode tool families
This overview carries no code of its own. Each tool's code (desensitized copy or repo@commit pointer plus key files)
is inside its own handoff; this table says where.

| tool | handoff | code in that handoff | origin (desensitized) | pinned engine on GLM-5.2 | run by us |
|---|---|---|---|---|---|
| 1. fake-input decode server | handoff:tool-fake-input-decode | `items/codes/{launch_fake_decode.sh, bench_fake_decode.sh, preflight_fake.py, gate_round.py, agentx_replay_forwarding.excerpt.sh}`, `items/codes/patches/` (3 fake-only patches, DPA+MTP draft-graph veto fix, client per-request room fix), `items/codes/POINTER.md` | `rocm-llm-bench` repo (a teammate's fork), experiments branch commit `311fcb2`; DPA and AgentX workspaces (not in git) | SGLang `402df1e1`, AITER `2c71811b` | yes |
| 2. per-operator micro-bench | handoff:tool-perop-microbench | `items/codes/{sglang_bench.key.py, model_bench_glm52.key.py, kernel_breakdown.key.py, new_model_bench_skeleton.py}`, `items/codes/POINTER.md`, `items/command` | team repo AMD-AGI/AKLR at `9a296161`, path `aklr/benchmarks/models/` (same tree as `33689332`, main of an internal predecessor repository) | teammate stacks (sglang 0.5.18.dev for the 2026-09-03 reports; CI on the upstream SGLang ROCm v0.5.22 image) | no (second-hand, code-read) |
| 3. in-process whole-step bench | handoff:tool-inprocess-step-bench | `items/codes/sglang_decode_internal_bench/{bench,scripts,tests}/`, `items/codes/patches/port_sglang_a9fb1c3238.patch`, `items/codes/POINTER.md` | internal SGLang bench-script repository, tool commit `bce29162`; port forked 2026-10-08 | SGLang `402df1e1`, AITER `2c71811b`; port to `a9fb1c3238` | yes |

Upstream pieces the tools rely on (unmodified): SGLang `--disaggregation-transfer-backend fake`,
`sglang.benchmark.serving --fake-prefill` (tool 1); `sglang.benchmark.one_batch.load_model` (tool 2);
`TpModelWorker`, `EAGLEWorkerV2`, `DeviceTimer`, `SGLANG_SIMULATE_ACC_LEN` (tools 1-3).

Cross-tool comparison code: tool 3's `bench/compare_server.py` (fixed-wave mode with optional fake-server-style zero
KV and one-hot draft state, for comparing with tool 1) lives in handoff:tool-inprocess-step-bench.
