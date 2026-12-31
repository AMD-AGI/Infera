# GLM-5.2 vLLM P4D4 deployment kit (functional copy)

The GLM-5.2 vLLM P4D4 a-series launchers (a0 and a1 in this Handoff; a3, a5 and a18 in the DP-rank selection,
KV-weighted DP balance and sorted exact top-k Handoffs) ran `scripts/p4d4_run.sh` of their run directory. It deploys
one P4D4 node through `scripts/pd1_up.sh` and runs `scripts/score_p4d4.sh` (AgentX score) or, with
`P4D4_STEP=gate_p4d4.sh`, the correctness gate. The source kept a mirror of that directory's scripts, not tied to
individual runs; the files below derive from that mirror and keep its names. Nothing here was executed for this copy.

| File | Copy |
| --- | --- |
| [scripts/p4d4_run.sh](scripts/p4d4_run.sh) | Excerpt: deployment env, `D_MODE` overlays, decode trace, CPU tier and router binary; `# [excerpt]` lines mark the run watchers left out |
| [scripts/score_p4d4.sh](scripts/score_p4d4.sh) | Whole, without the NIC counter snapshots |
| [scripts/gate_p4d4.sh](scripts/gate_p4d4.sh), [scripts/gate.sh](scripts/gate.sh) | Whole |
| [scripts/agentx.sh](scripts/agentx.sh) | Whole: AgentX client at InferenceX 918524ff |
| [scripts/vllm_up.sh](scripts/vllm_up.sh) | Whole: one engine container |
| [scripts/trace_decode.sh](scripts/trace_decode.sh), [scripts/collapse_top.py](scripts/collapse_top.py) | Whole; collapse_top.py summarized a0's py-spy profiles, which are not retained |
| [scripts/summarize_points.py](scripts/summarize_points.py) | Whole: the score row, with ASCII parentheses as in the retained score files |
| [scripts/probes/probe_stats.py](scripts/probes/probe_stats.py) | Whole |
| [scripts/probes/probes-aggregate-and-reasoning.diff](scripts/probes/probes-aggregate-and-reasoning.diff) | The kit's changes to three probes shipped elsewhere |

Site paths are parameters: export `R` (the run directory with `scripts/`, `bin/`, `data/`, `kit/`, `logs/` and
`runs/`), `MODEL` and `WORK`; `INFERA_SRC` is optional.

## Assemble a run directory

- `$R/scripts/pd1_up.sh`: [004-pd1_up.sh](../../../../../glm-vllm-router-nofile-limit/content/items/artifacts/004-pd1_up.sh);
  `metrics_snap.py` and `metrics_sampler.py`:
  [006-metrics_snap.py](../../../../../glm-vllm-rank-queue-little-law/content/items/artifacts/006-metrics_snap.py) and
  [005-metrics_sampler.py](../../../../../glm-vllm-rank-queue-little-law/content/items/artifacts/005-metrics_sampler.py).
- `$R/scripts/probes/`: `smoke.py` is `examples/vllm_p4d4_glm5.2/engine/smoke.py` of Infera main
  62b540553e1590f81da5bea01d5e9548c1be81a6 (the same file as `examples/sglang_2p1d_glm5.2/engine/smoke.py` of release
  v0.3.1); `gsm8k_probe.py` and `longctx_probe.py` are
  [010-gsm8k_probe.py](../../../../../glm52-topk-v2-stock-path/content/items/artifacts/010-gsm8k_probe.py) and
  [011-longctx_probe.py](../../../../../glm52-topk-v2-stock-path/content/items/artifacts/011-longctx_probe.py). Then run
  `patch -p1 -d "$R/scripts/probes" < scripts/probes/probes-aggregate-and-reasoning.diff`: the smoke skips the router
  registration check at `PREFILL_NUM_WORKERS=0`, and the GSM8K and long-context probes also read vLLM v0.34's
  `reasoning` field. The result is the source's probes byte for byte.
- `$R/kit/constraints.txt`: `examples/sglang_2p1d_glm5.2/engine/agentx/constraints.txt` of Infera main 62b540553,
  byte-identical to the source's copy.
- Overlays that the launchers mount, each built on the vLLM v0.34.0 file of the same path: `$R/overlay-v3comm/vllm/`
  holds `v1/attention/ops/rocm_aiter_mla_sparse.py` with
  [014-rocm_aiter_mla_sparse.py.diff](../../../../../glm-vllm-gluon-indexer-flattened-rows/content/items/artifacts/014-rocm_aiter_mla_sparse.py.diff),
  `v1/attention/ops/rocm_gluon_paged_mqa_logits.py` =
  [019-rocm_gluon_paged_mqa_logits.py](../../../../../glm-vllm-gluon-indexer-flattened-rows/content/items/artifacts/019-rocm_gluon_paged_mqa_logits.py)
  and `distributed/device_communicators/cuda_communicator.py` with
  [016-cuda_communicator.py.diff](../../../../../glm-vllm-agrs-full-capture/content/items/artifacts/016-cuda_communicator.py.diff);
  `$R/overlay-cpupin/vllm/v1/kv_offload/cpu/gpu_worker.py` with
  [cpu-tier-exact-pin-gpu_worker.py.diff](../cpu-tier-exact-pin-gpu_worker.py.diff).
- `$R/bin/libhip_gem_alloc-vmm.so` (`P_GEM=1`): the GEM allocator
  [003-hip_gem_alloc.c](../../../../../glm52-gem-pointer-rail-identity/content/items/artifacts/003-hip_gem_alloc.c) with
  its VMM-import change
  [005-hip_gem_alloc-vmm-import.diff](../../../../../glm-vllm-gem-vmm-device-copy/content/items/artifacts/005-hip_gem_alloc-vmm-import.diff),
  built as a shared library.

Run `bash scripts/p4d4_run.sh TAG` from `$R` with the variables a retained launcher sets; the launchers' `scripts/snap.sh`
ran a temporary copy of the named script, so that later edits did not change queued runs.

## Not shipped

- `snap.sh`; `memguard.sh`, which stopped the engines when MemAvailable fell below 120 GB; `finish_round.sh` and
  `post_run.sh`, the post-run analyses into the results directory; `hang_watch2.sh` (hang dumps); `nic_snap.sh` and
  `nic_diff.py` (NIC counters).
- `data/gsm8k_probe_prompts.jsonl.gz`, the lm-eval GSM8K samples file that `gate.sh` replays: the pinned source revision
  does not hold it.
- `bin/infera-router-vllmserial` and `bin/infera-router-vllmserial-usage` (`USAGE_LOG=1`), which `p4d4_run.sh` mounts over
  the image's router: Rust router builds from Infera dev code with serial vLLM Mooncake legs (Infera main has them as
  the `--vllm-mooncake-serial` router flag, which `pd1_up.sh` passes through `ROUTER_EXTRA`) and, in the `-usage` build,
  a prompt and cached-token log line per prefill (`INFERA_LOG_PREFILL_USAGE`, whose lines fed the retained
  `prefill_usage.txt`; not on Infera main).
- `INFERA_SRC`: the runs mounted an Infera dev checkout's `infera/` package over the image's; it is not retained. Its
  `INFERA_VLLM_DP_ENGINE_LB` switch, which the a3, a5 and a18 arms set, is shipped as
  [a diff for Infera main](../../../../../glm-vllm-engine-dp-rank-selection/content/items/code/infera-250-dp-engine-lb.args.py.diff).

This copy is enough to read the deployment and, with the substitutions above, to re-run the scored and gated rounds
functionally on an equivalent engine image; it is not an exact rebuild of the recorded runs.
