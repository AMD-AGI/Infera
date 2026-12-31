# GLM-5.2 vLLM sparse metadata sync skip and decode idle gaps

**Tags** `agent_sys_type:handoff` `attention:dsa` `attention:mla` `bottleneck:cpu` `bottleneck:kernel` `engine:vllm` `evidence:historical` `goal:max-tput` `hardware:mi355x` `kind:handoff` `layout:pd-disaggregated` `main-kernel:sparse-mla` `main_propose:e2e` `model:glm-5-2` `moe:routed` `scope:di` `stage:d` `workload:agentic`

**Primary evidence** [Historical execution record](content/result.json)

**Producing task** [Canonical task](../../../tasks/serving-experiment/README.md).

## Purpose

Historical record of the a0 to a1 comparison: whether sparse metadata updates leave a regular decode idle gap, and how much of it the measured sync-skip overlay removed. The overlay can be rebuilt from this Handoff and a vLLM v0.34.0 image and checked on CPU; the serving runs cannot be rebuilt from the Wiki alone.

## Run and environment

GLM-5.2 vLLM v0.34.0 ROCm P4D4 MI355X C104, Nov 23 AgentX 3600 s; a0 instrumentation served diagnosis, simulated acceptance timing with independent gate. The AgentX timing used simulated acceptance 2.99. The base m10/a-series stack ran a 1.9 TB (1.73 TiB) prefill CPU KV tier, above the later-identified InferenceX per-role cap of about 1.47 TiB for the 4-GPU prefill; absolute scores and prefill-side deltas are not validated under that cap.

Original run identities: `a0-instr`, `a1-syncskip`.

## Results

a0→a1 same-node 45,337→49,476 total tok/s/GPU (+9.1% single historical run including another host sync removal later on main). Decode GPU regular idle reduced 4–8 ms/step to about 0.15 ms/step, busy 99.7%.

Comparison: Same node, same workload/runtime; a0 diagnostic run had instrumentation and occasional trace perturbation. Scope the primary result to observed host-transfer synchronization elimination and combined historical overlay, not a precise isolated current-main gain.

Validation: a1 gate and syncskip build/runtime counter output committed; historical report says gate passed. Preserve actual gate result from retained `probe-stats.out` and `gate.txt`.

### Retained output and validation examples

- [001-once.sh](content/items/artifacts/001-once.sh)
- [002-summary.txt](content/items/artifacts/002-summary.txt)
- [004-trace-gaps.txt](content/items/artifacts/004-trace-gaps.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [glm-vllm-decode-prefix-cache-preemption/002-score.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/002-score.txt)
- [glm-vllm-decode-prefix-cache-preemption/006-gate.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/006-gate.txt)
- [glm-vllm-decode-prefix-cache-preemption/007-probe-stats.out](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/007-probe-stats.out)
- [012-syncskip-build-test.txt](content/items/artifacts/012-syncskip-build-test.txt)
- [013-syncskip-counter.txt](content/items/artifacts/013-syncskip-counter.txt)
- [glm-vllm-decode-prefix-cache-preemption/009-gate-syncskip-counter.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/009-gate-syncskip-counter.txt)
- [015-trace-gaps.txt](content/items/artifacts/015-trace-gaps.txt)
- [glm-vllm-decode-prefix-cache-preemption/004-steplog_summary.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/004-steplog_summary.txt)
- [glm-vllm-decode-prefix-cache-preemption/010-window_tput.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/010-window_tput.txt)
- [glm-vllm-decode-prefix-cache-preemption/026-vpd_steplog.py](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/026-vpd_steplog.py)

## Reproduction

This is a historical record. The a0 and a1 serving runs cannot be rebuilt exactly from the Wiki alone: the launchers call the run directory's deployment kit and shared overlays, which the Limitations list with their functional copies (the [P4D4 deployment kit](content/items/code/p4d4-kit/README.md), the [step-log summary](content/items/code/steplog_summary.py) and the [CPU-tier overlay diff](content/items/code/cpu-tier-exact-pin-gpu_worker.py.diff)), and the deployment also mounted an Infera source tree and a router binary that are not retained. Compare a0 and a1 at C104 from the retained results, align host waits with graph boundaries and compare the repeated idle gap against the independent gate.

Rebuild the measured decode overlay from the retained files. Restore [044-make_syncskip_overlay.py](content/items/artifacts/044-make_syncskip_overlay.py) and [045-test_syncskip.py](content/items/artifacts/045-test_syncskip.py) under their original names in one directory. In a vLLM v0.34.0 image whose `vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py` has md5 `5225c3223fb0f288f8958ea8816ce507`, the input that [012-syncskip-build-test.txt](content/items/artifacts/012-syncskip-build-test.txt) records, run `make_syncskip_overlay.py ORIGINAL OUT` and then `test_syncskip.py OUT`. The output is byte-identical to the measured overlay [047-rocm_aiter_mla_sparse.py](content/items/artifacts/047-rocm_aiter_mla_sparse.py), and [046-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/046-rocm_aiter_mla_sparse.py.diff) records the same change. The CPU check compares the fast path with the synced lengths on 20,000 random batches; a1 recorded 14,203 fast-path batches, all equal. `VLLM_ROCM_SPARSE_MLA_SYNC_SKIP=0` restores the stock read and `VLLM_ROCM_SPARSE_MLA_META_SYNC=1` restores the synchronize after a metadata relaunch.

For later vLLM nightlies the C152 kit carries a port of the sequence-length change: [contributor-001-11-58710-rebased-de7cf7f8.diff](../vllm-p4d4-c152-reproduction/content/items/code/patches/vllm/contributor-001-11-58710-rebased-de7cf7f8.diff) is upstream #58710 rebased onto nightly de7cf7f8. It removes only the sequence-length read. The a1 overlay also dropped the synchronize after a metadata relaunch, which #66400 removed on main.

The numbered files are evidence excerpts. Use the manifest to restore original relative names in a separate workspace. Resolve path aliases, bind the matching engine and deployment kit, and inspect mounts and cleanup commands before executing any launcher.

### Retained execution inputs

- [001-once.sh](content/items/artifacts/001-once.sh)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [glm-vllm-decode-prefix-cache-preemption/026-vpd_steplog.py](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/026-vpd_steplog.py)
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [044-make_syncskip_overlay.py](content/items/artifacts/044-make_syncskip_overlay.py)
- [045-test_syncskip.py](content/items/artifacts/045-test_syncskip.py)
- [046-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/046-rocm_aiter_mla_sparse.py.diff)
- [047-rocm_aiter_mla_sparse.py](content/items/artifacts/047-rocm_aiter_mla_sparse.py)
- [048-trace_gaps.py](content/items/artifacts/048-trace_gaps.py)

### Portable path inputs

Aliases are local to this Handoff. Each row points to one use in a text asset. Bind the selected model, dataset, checkout, container mount or run directory to the path expected there. Export variables for shell and Python environment lookups. Substitute literal placeholders in copied commands, configuration and container scripts before use. Keep writable paths in the mission workspace. Paths only present in compressed logs or traces are historical labels.

| Alias | Recorded use | Source asset |
| --- | --- | --- |
| `WIKI_PATH_001` | `R=${R:-${WIKI_PATH_001}} # run_once.sbatch does not export R` | [001-once.sh](content/items/artifacts/001-once.sh) (line 10) |
| `WIKI_PATH_002` | `B=${WIKI_PATH_002}` | [001-once.sh](content/items/artifacts/001-once.sh) (line 12) |
| `WIKI_PATH_003` | `rt http --kv-event-transport zmq --advertise-host 192.0.2.1 --model ${WIKI_PATH_003} --served-model-name glm5.2-mxfp4 --trust-remote-code --host 0.0.0.0` | [022-engine-config.env](content/items/artifacts/022-engine-config.env) (line 8) |
| `WIKI_PATH_004` | `d4-a0-instr-m10cfg-3600 IMAGE=infera-vllm:v0340-0c5e5e89 INFERA_SRC=${WIKI_PATH_004} IP=192.0.2.1 P_GEM=1 D_GEM=1 SIM_ACCEPT_LEN=2.99` | [022-engine-config.env](content/items/artifacts/022-engine-config.env) (line 1); engine image and INFERA_SRC: [rebuild notes](../glm-vllm-gem-vmm-device-copy/content/items/code/README.md) |

## Limitations

The historical arm included a second sync removal. The entire gain cannot be attributed to one later upstream patch. The serving runs are a historical record that cannot be rebuilt from the Wiki alone.

Full raw GPU trace and isolated nightly A/B for #58710 alone missing; historical original run and gate snapshots retained.

Deployment kit: the launchers run the run directory's `p4d4_run.sh`, `scripts/snap.sh`, `scripts/gate_p4d4.sh`, `scripts/memguard.sh`, `scripts/finish_round.sh` and `scripts/trace_decode.sh`. Its functional part is shipped in content/items/code/p4d4-kit/, derived from the source's mirror of that directory's scripts, which is not tied to these runs. The kit's README says how to assemble a run directory, with `scripts/pd1_up.sh` from handoffs/glm-5-2/glm-vllm-router-nofile-limit and `scripts/metrics_snap.py` and `scripts/metrics_sampler.py` from handoffs/glm-5-2/glm-vllm-rank-queue-little-law. Not shipped: `scripts/snap.sh` (it ran a temporary copy of the named script), `scripts/memguard.sh` (host-memory guard), `scripts/finish_round.sh` (post-run analyses), the router binary, the engines' Infera source tree and the gate's GSM8K samples.

Analysis scripts: `scripts/steplog_summary.py`, shipped as content/items/code/steplog_summary.py, produced the retained step-log summaries. The run directory's `scripts/trace_cat.py` (published in handoffs/glm-5-2/glm-vllm-gluon-indexer-flattened-rows as content/items/code/track-a-scripts/trace_cat.py) and `scripts/collapse_top.py` (content/items/code/p4d4-kit/scripts/collapse_top.py) produced a0 outputs that are not retained.

Overlays shared by both arms: `D_MODE=v3comm` mounts the run directory's `overlay-v3comm` copies of `ops/rocm_aiter_mla_sparse.py`, `ops/rocm_gluon_paged_mqa_logits.py` and `cuda_communicator.py` (track A Gluon logits v3 and AG/RS fix). The corresponding source files are vLLM v0.34.0 with 014-rocm_aiter_mla_sparse.py.diff and the kernel module 019-rocm_gluon_paged_mqa_logits.py, both in handoffs/glm-5-2/glm-vllm-gluon-indexer-flattened-rows, and vLLM v0.34.0 with 016-cuda_communicator.py.diff in handoffs/glm-5-2/glm-vllm-agrs-full-capture. The prefill CPU-tier overlay is vLLM v0.34.0's `vllm/v1/kv_offload/cpu/gpu_worker.py` with content/items/code/cpu-tier-exact-pin-gpu_worker.py.diff (exact-size hipHostAlloc pinning of the CPU-tier tensors), and the step-log activation file `vpd_steplog.pth` is the single line `import vpd_steplog`.

## Evidence

- [Original source and public artifact digests](SOURCE.json)
- [Recorded result and validation scope](content/result.json)
- [001-once.sh](content/items/artifacts/001-once.sh)
- [002-summary.txt](content/items/artifacts/002-summary.txt)
- [004-trace-gaps.txt](content/items/artifacts/004-trace-gaps.txt)
- [005-steplog_summary.txt](content/items/artifacts/005-steplog_summary.txt)
- [006-window_tput.txt](content/items/artifacts/006-window_tput.txt)
- [007-once.sh](content/items/artifacts/007-once.sh)
- [glm-vllm-decode-prefix-cache-preemption/002-score.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/002-score.txt)
- [glm-vllm-decode-prefix-cache-preemption/006-gate.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/006-gate.txt)
- [glm-vllm-decode-prefix-cache-preemption/007-probe-stats.out](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/007-probe-stats.out)
- [012-syncskip-build-test.txt](content/items/artifacts/012-syncskip-build-test.txt)
- [013-syncskip-counter.txt](content/items/artifacts/013-syncskip-counter.txt)
- [glm-vllm-decode-prefix-cache-preemption/009-gate-syncskip-counter.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/009-gate-syncskip-counter.txt)
- [015-trace-gaps.txt](content/items/artifacts/015-trace-gaps.txt)
- [glm-vllm-decode-prefix-cache-preemption/004-steplog_summary.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/004-steplog_summary.txt)
- [glm-vllm-decode-prefix-cache-preemption/010-window_tput.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/010-window_tput.txt)
- [glm-vllm-decode-prefix-cache-preemption/026-vpd_steplog.py](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/026-vpd_steplog.py)
- [020-agentx_conc104.json](content/items/artifacts/020-agentx_conc104.json)
- [022-engine-config.env](content/items/artifacts/022-engine-config.env)
- [023-prefill_usage.txt](content/items/artifacts/023-prefill_usage.txt)
- [024-hit_timeline.txt](content/items/artifacts/024-hit_timeline.txt)
- [027-samples_summary.txt](content/items/artifacts/027-samples_summary.txt)
- [028-ttft_breakdown.txt](content/items/artifacts/028-ttft_breakdown.txt)
- [030-decode_pressure.txt](content/items/artifacts/030-decode_pressure.txt)
- [031-dp_balance.txt](content/items/artifacts/031-dp_balance.txt)
- [032-agentx_conc104.json](content/items/artifacts/032-agentx_conc104.json)
- [034-engine-config.env](content/items/artifacts/034-engine-config.env)
- [035-prefill_usage.txt](content/items/artifacts/035-prefill_usage.txt)
- [036-hit_timeline.txt](content/items/artifacts/036-hit_timeline.txt)
- [glm-vllm-decode-prefix-cache-preemption/033-ideal_hit.txt](../glm-vllm-decode-prefix-cache-preemption/content/items/artifacts/033-ideal_hit.txt)
- [039-samples_summary.txt](content/items/artifacts/039-samples_summary.txt)
- [040-ttft_breakdown.txt](content/items/artifacts/040-ttft_breakdown.txt)
- [042-decode_pressure.txt](content/items/artifacts/042-decode_pressure.txt)
- [043-dp_balance.txt](content/items/artifacts/043-dp_balance.txt)
- [044-make_syncskip_overlay.py](content/items/artifacts/044-make_syncskip_overlay.py)
- [045-test_syncskip.py](content/items/artifacts/045-test_syncskip.py)
- [046-rocm_aiter_mla_sparse.py.diff](content/items/artifacts/046-rocm_aiter_mla_sparse.py.diff)
- [047-rocm_aiter_mla_sparse.py](content/items/artifacts/047-rocm_aiter_mla_sparse.py)
- [048-trace_gaps.py](content/items/artifacts/048-trace_gaps.py)
