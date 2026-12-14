# Environment (placeholder form)

## Teammate 2P1D runs (source of the +15.4 %, second-hand)
- 16x MI355X on another <cluster>: <node-A>, <node-B> (prefill instances, TP4 each with DP-attention, 8 DP ranks in total)
  + one decode instance TP8 on a third node.
- ${IMAGE} (SGLang v0.5.21-based ROCm image + local patches); KV transfer over Mooncake RDMA
  (`MOONCAKE_DISABLE_HIP_DMABUF=1` was required on that cluster).
- Prefill: HiCache write_back, 8192-token chunks per rank (as observed in the analysis; the global flag value was not re-read),
  QuickReduce disabled on the prefill (`ROCM_QUICK_REDUCE_QUANTIZATION=NONE`, a hang workaround), decode allocation
  policy `early` except the prefill_complete round.
- Workload: AgentX closed loop, C176 / C192, 3600 s window, simulated MTP acceptance.

## Our cross-node stack (SPF inside a bundle)
- <prefill-node> -> <decode-node>, 4 + 4 MI355X (288 GB HBM each), Mooncake RDMA rail-to-rail.
- ${IMAGE} (SGLang v0.5.22-based ROCm image + local overlay; sglang commit 93034eba91 overlay for the DCP rounds).
- Prefill: PP4 x TP1 (`SGLANG_PP_LAYER_PARTITION=20,20,20,18`), `--chunked-prefill-size 8192 --max-prefill-tokens 8192`,
  `--disable-overlap-schedule`, `--mem-fraction-static 0.88`, `--schedule-policy shortest-prefill-first`,
  HiCache (`--enable-hierarchical-cache --hicache-size 250 --hicache-ratio 1.5`), KV events on for the kv-aware router.
- Decode (llr37): TP4 / DP-attention 4, EAGLE 3/1/4. See the best-stack case node.

## Code read
- SGLang v0.5.22-based overlay tree: `python/sglang/srt/managers/schedule_policy.py`, `scheduler.py`,
  `scheduler_pp_mixin.py`, `disaggregation/prefill.py`. The policy prints "Experimental shortest-prefill-first" every
  128 sort calls. Upstream sglang (GitHub code search, default branch, 2026-10-29)
  contains `shortest-prefill-first` in `schedule_policy.py` and `arg_groups/fields/schedule.py`; parity with this tree
  not compared.
