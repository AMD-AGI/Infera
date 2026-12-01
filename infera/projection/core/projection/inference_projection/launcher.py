###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""CLI launcher for ``inferasim projection inference``."""

from __future__ import annotations

import contextlib
import os
from collections import Counter
from pathlib import Path

from infera.projection.core.launcher.parser import load_config
from infera.projection.core.projection.power.cli import power_requested
from infera.projection.core.projection.power.serving import ServingFootprintRecorder
from infera.projection.core.projection.training_config import (
    convert_config_to_inference_config,
)

from .memory import project_inference_memory
from .performance import InferencePerformanceProjector

# Map CLI arg attribute names → InferenceRequestConfig field names.
_ARG_TO_FIELD = {
    "input_len": "input_seq_len",
    "output_len": "output_seq_len",
    "inference_batch_size": "batch_size",
    "max_concurrency": "max_concurrency",
    "max_context_len": "max_context_len",
    "weight_dtype": "weight_dtype",
    "kv_cache_dtype": "kv_cache_dtype",
    "chunked_prefill_size": "chunked_prefill_size",
    "prefix_cache_hit_rate": "prefix_cache_hit_rate",
    "speculative_num_tokens": "speculative_num_tokens",
    "speculative_acceptance_rate": "speculative_acceptance_rate",
    "speculative_method": "speculative_method",
    "speculative_entropy": "speculative_entropy",
    "speculative_max_num_tokens": "speculative_max_num_tokens",
    "speculative_draft_layers": "speculative_draft_layers",
    "speculative_draft_vocab": "speculative_draft_vocab",
    "speculative_draft_window": "speculative_draft_window",
    "speculative_acceptance_length": "speculative_acceptance_length",
    "speculative_acceptance_curve": "speculative_acceptance_curve",
    "speculative_thinking": "speculative_thinking",
    "serving_model": "serving_model",
    "decode_step_overhead_us": "decode_step_overhead_us",
    "detokenize_overhead_us": "detokenize_overhead_us",
    "tokenize_overhead_us": "tokenize_overhead_us",
    "request_overhead_ms": "request_overhead_ms",
    "uncached_prompt_latency_us": "uncached_prompt_latency_us",
    "uncached_prompt_latency_max_tokens": "uncached_prompt_latency_max_tokens",
    "prefill_rate_us_per_token": "prefill_rate_us_per_token",
    "prefill_rate_lo_tokens": "prefill_rate_lo_tokens",
    "prefill_rate_hi_tokens": "prefill_rate_hi_tokens",
    "stream_interval": "stream_interval",
    "decode_admission_steps": "decode_admission_steps",
    "mixed_batch_penalty": "mixed_batch_penalty",
    "cudagraph_mode": "cudagraph_mode",
    "kv_cache_memory_fraction": "kv_cache_memory_fraction",
    "kv_block_size": "kv_block_size",
    "kv_offload_gb_per_gpu": "kv_offload_gb_per_gpu",
    "kv_offload_bw_gbps": "kv_offload_bw_gbps",
    "workload_resident_tokens": "workload_resident_tokens",
    "kv_pool_tokens": "kv_pool_tokens",
    "max_num_batched_tokens": "max_num_batched_tokens",
    "max_num_seqs": "max_num_seqs",
    "ep_load_balance": "ep_load_balance",
    "redundant_experts": "redundant_experts",
    "request_rate": "request_rate",
    "arrival_model": "arrival_model",
    "attention_backend": "attention_backend",
    "serving_engine": "serving_engine",
    "sparse_attention_topk": "sparse_attention_topk",
    "sparse_indexer_cost_scale": "sparse_indexer_cost_scale",
    "sliding_window": "sliding_window",
    "sliding_window_layer_fraction": "sliding_window_layer_fraction",
    "moe_expert_dtype": "moe_expert_dtype",
    "linear_weight_dtype": "linear_weight_dtype",
    "speculative_draft_cost_factor": "speculative_draft_cost_factor",
    "speculative_draft_cost_model": "speculative_draft_cost_model",
    "sampling_top_k": "sampling_top_k",
    "sampling_top_p": "sampling_top_p",
    "sampling_temperature": "sampling_temperature",
    "act_quant_dtype": "act_quant_dtype",
    "kernel_launch_latency_us": "kernel_launch_latency_us",
    "kernels_per_layer": "kernels_per_layer",
    "decode_kernel_occupancy_us": "decode_kernel_occupancy_us",
}

# Feature B (custom collective ops): CLI arg → ``collective_<field>`` key.
_COLL_ARG_TO_FIELD = {
    "tp_allreduce_algo": "collective_tp_allreduce_algo",
    "ep_a2a_algo": "collective_ep_a2a_algo",
    "prefill_comm_overlap": "collective_prefill_overlap",
    "decode_comm_overlap": "collective_decode_overlap",
    "tp_allreduce_efficiency": "collective_tp_allreduce_efficiency",
    "ep_a2a_efficiency": "collective_ep_a2a_efficiency",
}

# Feature A (prefill/decode disaggregation): CLI arg → ``disagg_<field>`` key.
_DISAGG_ARG_TO_FIELD = {
    "prefill_tp": "disagg_prefill_tp",
    "prefill_pp": "disagg_prefill_pp",
    "prefill_ep": "disagg_prefill_ep",
    "decode_tp": "disagg_decode_tp",
    "decode_pp": "disagg_decode_pp",
    "decode_ep": "disagg_decode_ep",
    "prefill_attention_dp": "disagg_prefill_attention_dp",
    "decode_attention_dp": "disagg_decode_attention_dp",
    "prefill_replicas": "disagg_prefill_replicas",
    "decode_replicas": "disagg_decode_replicas",
    "prefill_max_running": "disagg_prefill_max_running",
    "decode_max_running": "disagg_decode_max_running",
    "kv_transfer_bw_gbps": "disagg_kv_transfer_bw_gbps",
    "kv_transfer_latency_us": "disagg_kv_transfer_latency_us",
    "transfer_backend": "disagg_transfer_backend",
}

_GB = 1024.0**3


def _collect_inference_overrides(args) -> dict[str, object]:
    overrides: dict[str, object] = {}
    for mapping in (_ARG_TO_FIELD, _COLL_ARG_TO_FIELD, _DISAGG_ARG_TO_FIELD):
        for arg_name, field_name in mapping.items():
            if hasattr(args, arg_name):
                val = getattr(args, arg_name)
                if val is not None:
                    overrides[field_name] = val

    # Attention DP is a parallel axis, but a serving-only one, so it arrives on
    # an inference flag rather than in the trainer's parallelism block.
    attn_dp = getattr(args, "attention_dp_size", None)
    if attn_dp is not None:
        overrides["attention_data_parallel_size"] = int(attn_dp)
    # Decode context parallelism is the same kind of serving-only axis.
    dcp = getattr(args, "decode_context_parallel_size", None)
    if dcp is not None:
        overrides["decode_context_parallel_size"] = int(dcp)
    # --comm-model {explicit,builtin} → collective_enabled.
    comm_model = getattr(args, "comm_model", None)
    if comm_model is not None:
        overrides["collective_enabled"] = comm_model != "builtin"
    # --disaggregate flag → disagg_enabled.
    if getattr(args, "disaggregate", False):
        overrides["disagg_enabled"] = True
    # store_true serving flags: only override when actually set, so they never
    # clobber a value carried by a YAML ``inference:`` block.
    if getattr(args, "fused_kernels", False):
        overrides["fused_kernels"] = True
    if getattr(args, "fusions", None):
        from .fusion import validate

        overrides["fusions"] = tuple(validate(str(args.fusions).split(",")))
        if overrides.get("fused_kernels"):
            raise ValueError("--fusions names its fusions; drop --fused-kernels")
    if getattr(args, "projection_bound", None):
        overrides["projection_bound"] = args.projection_bound
    if getattr(args, "ceiling_levers", None):
        from .ceiling import parse_levers

        overrides["ceiling_levers"] = parse_levers(args.ceiling_levers)
    if getattr(args, "no_sampling", False):
        overrides["sampling_enabled"] = False
    if getattr(args, "quick_reduce", False):
        overrides["collective_quick_reduce"] = True
    if getattr(args, "fuse_rmsnorm_allreduce", False):
        overrides["collective_fuse_rmsnorm_allreduce"] = True
    if getattr(args, "checkpoint_dtypes", None):
        from .checkpoint_dtypes import CheckpointDtypes, check_flags

        ckpt = CheckpointDtypes.load(args.checkpoint_dtypes)
        check_flags(ckpt, {f: overrides.get(f) for f in ckpt.fields()})
        overrides.update(ckpt.fields())
        overrides["checkpoint_dtypes"] = dict(ckpt.roles)
    return overrides


def _print_performance(inference_config, perf, gpu_cost_per_hour=None) -> None:
    req = inference_config.request_config
    mc = inference_config.model_config
    print("\n" + "=" * 100)
    print("[inferasim:Inference] Performance Projection")
    print("=" * 100)
    print(
        f"  Workload: input={req.input_seq_len} tok, output={req.output_seq_len} tok, "
        f"batch={req.batch_size}"
    )
    feats = []
    if req.chunked_prefill_size:
        feats.append(f"chunked_prefill={req.chunked_prefill_size}")
    if req.resolved_prefix_cache_hit_rate() > 0.0:
        feats.append(f"prefix_cache_hit={req.resolved_prefix_cache_hit_rate():.2f}")
    if req.speculative_num_tokens:
        feats.append(
            f"speculative(k={req.speculative_num_tokens}, "
            f"method={req.speculative_method or 'model default'})"
        )
    if req.kv_cache_dtype != "bf16":
        feats.append(f"kv_dtype={req.kv_cache_dtype}")
    _win = req.resolved_sliding_window(getattr(mc, "sink_sliding_window", 0))
    if _win > 0:
        _frac = req.resolved_sliding_window_fraction(
            getattr(mc, "sink_window_even_layers_only", False),
            getattr(mc, "sink_window_layer_fraction", 0.0),
        )
        feats.append(f"sliding_window={_win}" + (f"(frac={_frac:g})" if _frac < 1.0 else ""))
    if not getattr(req, "sampling_enabled", True):
        feats.append("sampling=off")
    elif getattr(req, "sampling_top_k", 0) or 0.0 < getattr(req, "sampling_top_p", 1.0) < 1.0:
        feats.append(
            "sampling("
            + (
                f"top_k={req.sampling_top_k}"
                if req.sampling_top_k
                else f"top_p={req.sampling_top_p}"
            )
            + ")"
        )
    _adq = req.resolved_act_quant_dtype(getattr(mc, "fp8", None))
    if _adq:
        feats.append(f"act_quant={_adq}")
    if getattr(req, "kernel_launch_latency_us", 0.0):
        feats.append(f"launch_floor={req.kernel_launch_latency_us:g}us/kernel")
    if getattr(mc, "use_turbo_deepep", False):
        sync_free = getattr(mc, "turbo_sync_free_moe_stage", 0) or 0
        feats.append("deepep" + (f"(sync_free={sync_free})" if sync_free else ""))
    if req.cudagraph_mode:
        feats.append(f"cudagraph={req.cudagraph_mode}")
    if req.kv_cache_memory_fraction:
        feats.append(f"kv_mem_frac={req.kv_cache_memory_fraction:.2f}")
    if req.kv_block_size:
        feats.append(f"kv_block={req.kv_block_size}")
    if req.kv_offload_gb_per_gpu:
        feats.append(f"kv_offload={req.kv_offload_gb_per_gpu:g}GB@{req.kv_offload_bw_gbps:g}GB/s")
    if req.max_num_batched_tokens:
        feats.append(f"max_batched_tokens={req.max_num_batched_tokens}")
    if req.ep_load_balance and req.ep_load_balance != 1.0:
        feats.append(f"ep_load_balance={req.ep_load_balance:.2f}")
    if req.redundant_experts:
        feats.append(f"redundant_experts={req.redundant_experts}")
    if getattr(req, "attention_backend", None):
        feats.append(f"attn_backend={req.attention_backend}")
    if getattr(req, "serving_engine", None):
        feats.append(f"engine={req.serving_engine}")
    if getattr(req, "sparse_attention_topk", 0):
        feats.append(f"sparse_attn_topk={req.sparse_attention_topk}")
        idx_heads = int(getattr(mc, "sparse_index_n_heads", 0) or 0)
        if idx_heads:
            cost = float(getattr(req, "sparse_indexer_cost_scale", 1.0) or 1.0)
            feats.append(
                f"indexer={idx_heads}x{mc.sparse_index_head_dim}"
                f"@{mc.sparse_index_layers or mc.num_layers}L"
                + (f"(cost={cost:g}x)" if cost != 1.0 else "")
            )
    n_lin = mc.linear_attention_layer_count()
    if n_lin:
        feats.append(
            f"linear_attn={n_lin}/{mc.num_layers}(state={mc.linear_attention_state_len()})"
        )
    if getattr(req, "moe_expert_dtype", None):
        feats.append(f"moe_expert_dtype={req.moe_expert_dtype}")
    if getattr(req, "fused_kernels", False):
        feats.append("fused_kernels")
    if getattr(req, "fusions", ()):
        feats.append("fusions=" + "+".join(req.fusions))
    if getattr(req, "projection_bound", "expected") == "ceiling":
        feats.append("bound=ceiling(" + "+".join(req.ceiling_levers) + ")")
    if getattr(req, "speculative_draft_cost_factor", 0.0):
        feats.append(f"draft_cost={req.speculative_draft_cost_factor:.2f}")
    if getattr(req, "request_rate", 0.0) and (req.arrival_model or "closed") != "closed":
        feats.append(f"request_rate={req.request_rate:g}/s({req.arrival_model})")
    cc = inference_config.collective_config
    if getattr(cc, "quick_reduce", False):
        feats.append("quick_reduce")
    if getattr(cc, "fuse_rmsnorm_allreduce", False):
        feats.append("fused_rmsnorm_ar")
    if feats:
        print(f"  Features: {', '.join(feats)}")
    if perf.is_disaggregated:
        print("  Mode: prefill/decode DISAGGREGATED")
    if perf.extras.get("serving_continuous_batching"):
        print(
            f"  Serving model: CONTINUOUS BATCHING "
            f"(concurrency={int(perf.extras.get('concurrency', req.batch_size))})"
        )
    elif not perf.is_disaggregated:
        print("  Serving model: STATIC (pure-decode batch)")
    src = "BENCHMARK (GPU-calibrated)" if perf.extras.get("benchmark_calibrated") else "SIMULATION"
    print(f"  Profiling source: {src}")
    if "sustainable_concurrency" in perf.extras:
        sc = int(perf.extras.get("sustainable_concurrency", 0) or 0)
        used = int(perf.extras.get("concurrency_used", 0) or 0)
        hbm = float(perf.extras.get("hbm_capacity_gb", 0.0) or 0.0)
        hbm_src = perf.extras.get("hbm_capacity_source", "")
        capped = bool(perf.extras.get("concurrency_capped", 0.0))
        sc_s = str(sc) if sc > 0 else "n/a (HBM/KV sizing unavailable)"
        print(f"  Max sustainable concurrency: {sc_s}  (HBM={hbm:.0f} GB via {hbm_src})")
        cap_note = "  [capped to sustainable max]" if capped else ""
        print(f"  Concurrency used: {used}{cap_note}")
    print("-" * 100)
    print(f"  TTFT (time to first token):      {perf.ttft_ms:.2f} ms")
    if perf.is_disaggregated:
        print(
            f"    prefill compute:               {perf.extras.get('prefill_compute_ttft_ms', 0.0):.2f} ms"
        )
        print(f"    KV-cache transfer:             {perf.kv_transfer_ms:.2f} ms")
    print(f"  ITL / TPOT (per token):          {perf.itl_ms:.2f} ms")
    print(f"  Interactivity (per user):        {perf.per_request_decode_tps:.1f} tok/s/user")
    if perf.extras.get("serving_continuous_batching"):
        print(
            f"  Decode step latency (pure):      {perf.decode_step_latency_ms:.2f} ms"
            f"  | mixed: {perf.extras.get('mixed_step_latency_ms', 0.0):.2f} ms"
        )
        print(
            f"    Mixed-step fraction:           {perf.extras.get('mixed_step_fraction', 0.0) * 100:.2f}%"
            f"  → TPOT pollution: {perf.extras.get('tpot_pollution_pct', 0.0):.1f}%"
        )
    else:
        print(f"  Decode step latency (batch):     {perf.decode_step_latency_ms:.2f} ms")
    print(f"  End-to-end request latency:      {perf.request_latency_ms:.2f} ms")
    if "offered_request_rate" in perf.extras:
        sat = " [SATURATED]" if perf.extras.get("saturated") else ""
        print(
            f"  Offered load:                    {perf.extras['offered_request_rate']:g} req/s "
            f"(max sustainable {perf.extras.get('max_sustainable_request_rate', 0.0):.2f} req/s, "
            f"utilization {perf.extras.get('utilization', 0.0) * 100:.0f}%){sat}"
        )
        print(
            f"  Queue wait (excl. from TTFT):    {perf.extras.get('queue_wait_ms', 0.0):.2f} ms"
            f"   (TTFT+queue {perf.extras.get('ttft_with_queue_ms', 0.0):.2f} ms)"
        )
    print("-" * 100)
    print(f"  Per-request decode throughput:   {perf.per_request_decode_tps:.1f} tok/s")
    print(f"  Aggregate decode throughput:     {perf.decode_throughput_tps:.1f} tok/s")
    print(f"  Decode throughput / GPU:         {perf.decode_throughput_tps_per_gpu:.1f} tok/s/gpu")
    if perf.is_disaggregated:
        fleet_gpus = perf.prefill_replica_gpus * int(
            perf.extras.get("prefill_replicas", 1)
        ) + perf.decode_replica_gpus * int(perf.extras.get("decode_replicas", 1))
    else:
        fleet_gpus = perf.replica_gpus
    # Billed tokens, not computed ones: a prompt served from the prefix cache is
    # still charged, so this is what a $/token figure divides into. Prefill and
    # decode GPUs are both in the denominator, which is what makes it comparable
    # across P:D ratios that a decode-only figure would rank identically.
    total_tps = (
        perf.decode_throughput_tps
        * (req.input_seq_len + req.output_seq_len)
        / max(1, req.output_seq_len)
    )
    print(
        f"  Total throughput / GPU:          {total_tps / max(1, fleet_gpus):.1f} tok/s/gpu"
        f"   (in+out over {fleet_gpus} GPU)"
    )
    print(f"  Prefill throughput:              {perf.prefill_throughput_tps:.1f} tok/s")
    if perf.is_disaggregated:
        print(
            f"  Prefill pool:                    {int(perf.extras.get('prefill_replicas', 1))} "
            f"replica(s) x {perf.prefill_replica_gpus} GPU"
        )
        print(
            f"  Decode pool:                     {int(perf.extras.get('decode_replicas', 1))} "
            f"replica(s) x {perf.decode_replica_gpus} GPU"
        )
        # What a replica of the *service* costs, which for a split is both pools
        # together. The two pool lines above describe the layout but name no
        # single figure, so a reader parsing this report got nothing for the
        # GPUs-per-replica objective and a search comparing topologies could not
        # score the split on it at all. ``decode_replica_gpus`` alone would be
        # the wrong answer in the other direction: it bills the topology for one
        # pool and hides the prefill GPUs it also holds.
        print(f"  Replica GPUs (both pools):       {fleet_gpus}")
    else:
        print(f"  Replica GPUs (TP×PP):            {perf.replica_gpus}")
    if perf.extras.get("speculative_tokens_per_step", 1.0) > 1.0:
        print(
            f"  Speculative tokens / step:       {perf.extras['speculative_tokens_per_step']:.2f}"
            f" ({perf.extras.get('speculative_method', '?')}, "
            f"depth {int(perf.extras.get('speculative_num_tokens_used', 0))})"
        )
        if perf.extras.get("speculative_acceptance_source"):
            print(
                f"    acceptance from:               {perf.extras['speculative_acceptance_source']}"
            )
        if perf.extras.get("speculative_draft_cost"):
            draft_ms = perf.extras.get("speculative_draft_ms")
            ms = f", {draft_ms:.2f} ms/step" if draft_ms is not None else ""
            print(f"    draft cost:                    {perf.extras['speculative_draft_cost']}{ms}")
    # Throughput priced in the unit a serving budget is quoted in. Prefill and
    # decode share the GPUs under continuous batching, so a token's cost is the
    # whole replica's cost divided by what the replica emits -- which is why a
    # recipe is charged for GPUs it needs but does not keep busy.
    if gpu_cost_per_hour:
        gpus = fleet_gpus
        out_tps = perf.decode_throughput_tps
        # The same requests carry their prompts, so the blended rate follows
        # from the workload's own input/output mix.
        all_tps = total_tps
        print("-" * 100)
        print(f"  {'Cost basis:':<33}${gpu_cost_per_hour:g}/GPU-h x {gpus} GPU")
        for label, tps in (("output", out_tps), ("in+out", all_tps)):
            cost = (gpu_cost_per_hour * gpus * 1e6 / (tps * 3600.0)) if tps > 0 else float("inf")
            # Three decimals: a competitive recipe lands in cents per million,
            # where two would print every one of them as the same number.
            print(f"  {f'Cost / 1M {label} tokens:':<33}${cost:,.3f}")

    # Feature B: explicit communication breakdown (exposed, post-overlap).
    if "comm_prefill_total_ms" in perf.extras:
        print("-" * 100)
        print("  Communication breakdown (exposed ms/forward):")
        print(
            f"    prefill:  TP-AR {perf.extras['comm_prefill_tp_allreduce_ms']:.2f} | "
            f"EP-A2A {perf.extras['comm_prefill_ep_a2a_ms']:.2f} | "
            f"PP-P2P {perf.extras['comm_prefill_pp_p2p_ms']:.2f} | "
            f"total {perf.extras['comm_prefill_total_ms']:.2f}"
        )
        print(
            f"    decode:   TP-AR {perf.extras['comm_decode_tp_allreduce_ms']:.2f} | "
            f"EP-A2A {perf.extras['comm_decode_ep_a2a_ms']:.2f} | "
            f"PP-P2P {perf.extras['comm_decode_pp_p2p_ms']:.2f} | "
            f"total {perf.extras['comm_decode_total_ms']:.2f}"
        )
    print("=" * 100)


def _project_power(args, inference_config, perf, recorder):
    """Serving power under the cap, printed after the performance block."""
    from infera.projection.core.projection.power.projector import PowerConfig
    from infera.projection.core.projection.power.serving import project_serving_power

    clock = getattr(args, "gpu_clock_mhz", None) or os.getenv("INFERASIM_GPU_CLOCK_MHZ")
    report = project_serving_power(
        perf,
        inference_config,
        gpu_arch=getattr(args, "gpu_arch", None),
        config=PowerConfig.from_yaml(getattr(args, "power_config", None)),
        footprints=recorder.footprints() if recorder is not None else None,
        cap_w=getattr(args, "power_cap_w", None),
        cap_mode=getattr(args, "power_cap_mode", None),
        cap_sweep_w=getattr(args, "power_cap_sweep_w", None),
        base_clock_mhz=float(clock) if clock else None,
        hardware_calibration=getattr(args, "hw_calibration_payload", None),
    )
    if report is not None:
        report.print()
    return report


def _project_power_des(args, inference_config, projector, perf, recorder, des):
    """Serving power re-solved with the DES duty cycle and its mean decode batch."""
    from infera.projection.core.projection.power.serving import ServingFootprintRecorder

    point = des.get("point") if isinstance(des, dict) else None
    if point is None or not getattr(point, "makespan_ms", 0):
        return None
    req = inference_config.request_config
    batch = max(1, round(float((point.packing or {}).get("avg_decode_reqs", 0.0) or 1.0)))
    ctx = int(req.input_seq_len) + int(req.output_seq_len) // 2
    decode_rec = ServingFootprintRecorder.for_projector(
        projector, getattr(args, "gpu_arch", None), getattr(args, "gpu_clock_mhz", None)
    )
    with decode_rec:
        projector.decode_step_latency_ms(batch, ctx)
    footprints = dict(recorder.footprints()) if recorder is not None else {}
    if decode_rec.recorders["decode"].num_ops:
        footprints["decode"] = decode_rec.footprints()["decode"]
    perf.extras["des_utilization"] = float(point.utilization)
    print(
        f"[inferasim:Power] DES duty cycle: busy {point.utilization * 100:.0f}%, "
        f"mean decode batch {batch}; re-solving serving power"
    )
    from infera.projection.core.projection.power.projector import PowerConfig
    from infera.projection.core.projection.power.serving import project_serving_power

    clock = getattr(args, "gpu_clock_mhz", None) or os.getenv("INFERASIM_GPU_CLOCK_MHZ")
    report = project_serving_power(
        perf,
        inference_config,
        gpu_arch=getattr(args, "gpu_arch", None),
        config=PowerConfig.from_yaml(getattr(args, "power_config", None)),
        footprints=footprints or None,
        cap_w=getattr(args, "power_cap_w", None),
        cap_mode=getattr(args, "power_cap_mode", None),
        cap_sweep_w=getattr(args, "power_cap_sweep_w", None),
        base_clock_mhz=float(clock) if clock else None,
        hardware_calibration=getattr(args, "hw_calibration_payload", None),
    )
    if report is not None:
        report.print()
    return report


def _scaling_bench_paths(args) -> list:
    """Extra benchmark artifacts for the TP-scaling fit (repeatable or comma-sep)."""
    raw = getattr(args, "load_benchmark_scaling", None) or []
    if isinstance(raw, str):
        raw = [raw]
    out = []
    for item in raw:
        out.extend(p for p in str(item).split(",") if p)
    return out


def _emit_restore_confidence(anchor_paths, target_gpus: int) -> None:
    """Advisory: how far past its anchor is this target being extrapolated?

    Anchors are measured at ``min(tp, 4)`` and everything above is projected, so
    the only question left is reach: a flat anchor carries one doubling, and a
    target beyond that is extrapolated rather than restored. Climbing to another
    rung is not the fix -- scored against the measured ladder, a second anchor
    tied or lost against a single four-GPU anchor on every target.
    Best-effort — never raises into the projection.
    """
    try:
        import json as _json

        gpus = []
        for p in anchor_paths:
            if not p:
                continue
            try:
                meta = (_json.load(open(p)) or {}).get("meta", {})
            except Exception:
                continue
            gpus.append(int(meta.get("tp", 1) or 1) * int(meta.get("pp", 1) or 1))
        if not gpus or target_gpus <= 1:
            return
        best = max(gpus)
        rungs = ",".join(str(g) for g in sorted(set(gpus)))
        if best * 2 >= target_gpus:
            print(
                f"[inferasim:Inference] restore confidence: HIGH — target {target_gpus} GPUs "
                f"is within one doubling of the {best}-GPU anchor (anchors: {rungs})."
            )
        else:
            print(
                f"[inferasim:Inference] restore confidence: LOW — target {target_gpus} GPUs is "
                f"more than one doubling above the {best}-GPU anchor (anchors: {rungs}). "
                f"Treat the number as extrapolated, not measured."
            )
    except Exception:
        pass


def _print_des(des: dict[str, object]) -> None:
    point = des["point"]
    print("\n" + "=" * 100)
    print("[inferasim:Inference] Discrete-Event Simulation (arrival-driven)")
    print("=" * 100)
    sat = " [SATURATED]" if point.saturated else ""
    clients = int((point.packing or {}).get("closed_loop_clients", 0))
    if clients:
        print(
            f"  Arrivals: closed loop, {clients} client(s) resubmitting on completion  "
            f"(achieved {point.achieved_rate:.2f} req/s, "
            f"utilization {point.utilization * 100:.0f}%)"
        )
    else:
        print(
            f"  Arrivals: {point.arrival_model} @ {point.offered_rate:g} req/s offered  "
            f"(achieved {point.achieved_rate:.2f} req/s, "
            f"utilization {point.utilization * 100:.0f}%){sat}"
        )
    print(
        f"  Simulated: {point.num_requests} requests over {point.makespan_ms / 1000.0:.2f} s  "
        f"→ system throughput {point.system_throughput_tps:.0f} tok/s"
    )
    stalled = float((point.packing or {}).get("stalled_reqs") or 0.0)
    if stalled:
        print(
            f"  WARNING: the run stopped early with {stalled:.0f} request(s) that could never "
            "be scheduled (prompt past --max-context-len, or a reservation past the KV pool); "
            "the figures cover only what finished before it."
        )
    print("-" * 100)
    print(f"  {'metric':<22}{'mean':>12}{'p50':>12}{'p90':>12}{'p99':>12}")

    def _row(label: str, d: dict[str, float], unit: str = "ms") -> None:
        print(
            f"  {label:<22}"
            f"{d.get('mean', 0.0):>10.2f} {unit:<1}"
            f"{d.get('p50', 0.0):>10.2f} {unit:<1}"
            f"{d.get('p90', 0.0):>10.2f} {unit:<1}"
            f"{d.get('p99', 0.0):>10.2f} {unit:<1}"
        )

    _row("TTFT (from admit)", point.ttft)
    if getattr(point, "queue_wait", None):
        _row("  queue wait", point.queue_wait)
        _row("  TTFT (from arrival)", point.ttft_arrival)
    _row("TPOT (per token)", point.tpot)
    _row("ITL (inter-token)", point.itl)
    _row("End-to-end latency", point.e2e)

    pfx = getattr(point, "prefix", None) or {}
    if pfx and pfx.get("num_instances", 0):
        _routes = ("round_robin", "random", "prefix_aware", "kv")
        ri = int(pfx.get("routing", -1))
        rname = _routes[ri] if 0 <= ri < len(_routes) else "?"
        trace_driven = bool(pfx.get("trace_driven", 0.0))
        source = (
            "mooncake trace"
            if trace_driven
            else f"prefix pool: {int(pfx.get('num_prefixes', 0))} prefixes"
        )
        print("-" * 100)
        print(f"  Fleet: {int(pfx['num_instances'])} instance(s), routing={rname} | {source}")
        bs = int(pfx.get("block_size", 0))
        cap = int(pfx.get("cache_blocks", 0))
        cap_str = f"{cap} blocks" if cap > 0 else "unbounded"
        print(
            f"  KV block cache: block_size={bs} tok, capacity/instance={cap_str}, "
            f"evictions={int(pfx.get('evictions', 0))}, "
            f"block-reuse={pfx.get('block_hit_rate', 0.0) * 100:.1f}%"
        )
        tiers = pfx.get("tiers")
        if isinstance(tiers, dict):
            pk_ = getattr(point, "packing", None) or {}
            parts = [
                f"{nm} {t.get('hit_blocks_frac', 0.0) * 100:.1f}%"
                f" ({int(t.get('capacity_blocks', 0))} blocks)"
                for nm, t in tiers.items()
            ]
            print(f"  KV tiers (share of prompt blocks hit, capacity): {', '.join(parts)}")
            if pk_.get("tier_load_reqs"):
                print(
                    f"  Tier loads: {pk_.get('tier_load_reqs', 0.0):.0f} request(s) per "
                    f"instance waited a mean {pk_.get('tier_load_ms_mean', 0.0):.1f} ms "
                    f"for blocks below HBM"
                )
        print(
            f"  Prefix-cache hit rate: {pfx.get('hit_rate', 0.0) * 100:.1f}% of requests "
            f"(avg {pfx.get('avg_cached_tokens', 0.0):.0f} cached tok/req; "
            f"per-instance {pfx.get('min_inst_hit_rate', 0.0) * 100:.0f}–"
            f"{pfx.get('max_inst_hit_rate', 0.0) * 100:.0f}%)"
        )

    pk = getattr(point, "packing", None) or {}
    if pk:
        print("-" * 100)
        print(
            f"  Batch packing: avg batch {pk.get('avg_batch_size', 0.0):.1f} "
            f"(max {int(pk.get('max_batch_size', 0))}) | "
            f"avg prefill/decode reqs {pk.get('avg_prefill_reqs', 0.0):.1f}/"
            f"{pk.get('avg_decode_reqs', 0.0):.1f} | "
            f"avg query tokens/step {pk.get('avg_query_tokens', 0.0):.0f} | "
            f"mixed-step frac {pk.get('prefill_step_fraction', 0.0) * 100:.0f}%"
        )
        if pk.get("kv_peak_tokens", 0):
            util = pk.get("kv_utilization", 0.0)
            util_s = f" ({util * 100:.0f}% of pool)" if util else ""
            print(f"  KV peak: {int(pk['kv_peak_tokens'])} tokens{util_s}")

    curve = des.get("curve")
    if curve:
        mu = des.get("max_sustainable_rate", 0.0)
        print("-" * 100)
        print(f"  Throughput–latency curve (max sustainable ≈ {mu:.2f} req/s):")
        print(
            f"  {'load(req/s)':>12}{'util%':>8}{'tok/s':>10}"
            f"{'TTFT p50':>11}{'TTFT p99':>11}{'TPOT p50':>11}{'TPOT p99':>11}"
        )
        for r in curve:
            flag = "*" if r.saturated else " "
            print(
                f"  {r.offered_rate:>11.2f}{flag}{r.utilization * 100:>7.0f}"
                f"{r.system_throughput_tps:>10.0f}"
                f"{r.ttft.get('p50', 0.0):>11.1f}{r.ttft.get('p99', 0.0):>11.1f}"
                f"{r.tpot.get('p50', 0.0):>11.2f}{r.tpot.get('p99', 0.0):>11.2f}"
            )
    print("=" * 100)


def _target_model_id(args=None):
    """Which checkpoint this projection is for, for anchor identity.

    ``INFERASIM_MODEL`` answers a different question: it selects the
    architecture YAML, so it carries a preset spelling ("deepseek_v3") that is a
    checkpoint id only when it happens to look like one. DeepSeek-R1 runs on the
    V3 preset, so identifying the target by preset alone refused R1's own anchor
    for R1's own projection -- the two names disagree because one names an
    architecture and the other names weights.

    Widening the *comparison* to let the architecture stand in for the
    checkpoint would be wrong: an anchor measures expert routing, which is
    weights, not geometry, so a V3 anchor may not price R1. The fix is to let
    the target name its weights. ``--bench-model``/``INFERASIM_BENCH_MODEL``
    already does that for the benchmark path, so it is honoured here too, and
    the preset remains the fallback when nothing names the checkpoint.
    """
    explicit = getattr(args, "bench_model", None) or os.environ.get("INFERASIM_BENCH_MODEL")
    return explicit or os.environ.get("INFERASIM_MODEL")


def _anchor_model_filter(store, args=None):
    """Which model's anchors this projection may use, or None for any.

    A structural config carries no HF model name, so a store holding one model's
    anchors needs no filter. A store holding several does: without one, the
    nearest-anchor search would happily calibrate gpt-oss against DeepSeek's
    warmup, which is the kind of mistake that produces a confident wrong number.
    Resolved against the target checkpoint, whose preset spelling
    ("gpt_oss_120B") is matched loosely against the artifact's id
    ("openai/gpt-oss-120b").
    """
    from .search.regime import models_match

    models = {e.get("model") for e in store.entries() if e.get("model")}
    if len(models) <= 1:
        return None
    preset = _target_model_id(args)
    if preset:
        hits = [m for m in models if models_match(preset, m)]
        if len(hits) == 1:
            return hits[0]
    raise ValueError(
        f"store holds anchors for {len(models)} models {sorted(models)} and the "
        "target model could not be identified; set INFERASIM_MODEL (or "
        "--bench-model when the preset does not name the checkpoint) or use a "
        "per-model store"
    )


def _assert_anchor_is_this_model(path, artifact, args=None):
    """Refuse an anchor harvested from a different checkpoint.

    Store lookup already filters by model, but an explicit ``--load-benchmark``
    skips the store entirely. A foreign anchor does not fail loudly when it is
    applied -- it prices one architecture's kernels onto another and returns a
    confident number for a machine nobody ran -- so the explicit path needs the
    same check the store path gets. ``INFERASIM_ALLOW_FOREIGN_ANCHOR`` exists
    for the deliberate cross-model experiment.
    """
    from .search.regime import models_match

    measured = (artifact.get("meta") or {}).get("model")
    preset = _target_model_id(args)
    if not measured or not preset:
        return
    if models_match(preset, measured) or os.environ.get("INFERASIM_ALLOW_FOREIGN_ANCHOR"):
        return
    raise ValueError(
        f"[inferasim:Inference] anchor {path} was measured on {measured!r}, but "
        f"this projection is {preset!r}. Applying it would price one model's "
        "kernels onto another. Pass an anchor for this model, name the target's "
        "checkpoint with --bench-model when the preset does not (an "
        "architecture preset such as 'deepseek_v3' does not name DeepSeek-R1's "
        "weights), or set INFERASIM_ALLOW_FOREIGN_ANCHOR=1 if the mismatch is "
        "intended."
    )


def _load_pool_benchmarks(args, *, disaggregation_enabled: bool) -> dict[str, dict]:
    """Per-pool anchors for a disaggregated projection, keyed by pool name.

    A disaggregated deployment runs its two pools at different parallelism,
    attention layout and batch composition, so the single colocated artifact
    ``--load-benchmark`` supplies is a compromise between a prefill that is
    compute-bound on long prompts and a decode that is memory-bound on single
    tokens -- it describes neither pool exactly. Each pool that names its own
    measurement is calibrated against it; whatever is not named here keeps
    falling back to the shared anchor, so a run without these flags is
    unchanged.
    """
    import json as _json

    out: dict[str, dict] = {}
    for pool in ("prefill", "decode"):
        path = getattr(args, f"{pool}_benchmark", None)
        if not path:
            continue
        with open(path) as fh:
            blob = _json.load(fh)
        # Same guard the shared anchor gets: this path skips the store, and a
        # foreign anchor routed to a pool is no safer than one routed to both.
        _assert_anchor_is_this_model(path, blob, args)
        out[pool] = blob
        print(f"[inferasim:Inference] loaded {pool}-pool benchmark from {path}")
    if out and not disaggregation_enabled:
        # Ignoring them would report a colocated projection while the flags
        # claim two pools were calibrated -- and both read as equally confident.
        raise ValueError(
            "--prefill-benchmark/--decode-benchmark describe the pools of a "
            "disaggregated deployment, but disaggregation is not enabled. Pass "
            "--disaggregate, or use --load-benchmark for a colocated projection."
        )
    return out


def _anchor_from_store(args, inference_config):
    """Find a warmup measurement this projection can be calibrated against.

    The point of a warmup store is that a deployment is measured once and then
    reused, rather than re-measured for every config a search wants to score.
    What makes that safe is the regime: anchors are only interchangeable with
    targets that run the same kernels, so an anchor at a different dtype,
    attention backend, cudagraph mode or speculation setting is reported and
    refused rather than silently applied.

    Returns the anchor path to load, or None to project analytically.
    """
    root = getattr(args, "anchor_store", None) or os.environ.get("INFERASIM_ANCHOR_STORE")
    if not root:
        return None
    if not os.path.isdir(root):
        print(
            f"[inferasim:Inference] anchor store '{root}' does not exist — projecting analytically."
        )
        return None

    try:
        from .search.anchor_store import AnchorStore
        from .search.regime import recipe_from_inference_config

        store = AnchorStore(root)
        recipe = recipe_from_inference_config(inference_config, getattr(args, "gpu_arch", None))
        model = _anchor_model_filter(store, args)
        entry, distance = store.nearest(recipe, model=model)
    except Exception as exc:  # noqa: BLE001 - a broken store must not fail a projection
        print(f"[inferasim:Inference] anchor store unusable ({exc}) — projecting analytically.")
        return None

    if entry is None:
        print(
            f"[inferasim:Inference] no anchor in {root} for this model — projecting analytically."
        )
        return None
    if distance:
        print(
            f"[inferasim:Inference] nearest anchor differs on {distance} regime "
            f"axis(es) ({entry.get('path')}); it describes different kernels, so "
            "projecting analytically instead. Warm up in this regime to calibrate."
        )
        return None

    path = entry.get("path")
    tr = entry.get("transport") or {}
    print(
        f"[inferasim:Inference] calibrating from warmup anchor {path} "
        f"(same regime, measured at TP={tr.get('tp')} EP={tr.get('ep')} "
        f"PP={tr.get('pp')})"
    )
    return path


def launch_projection_from_cli(args, overrides):
    """Entry point for ``inferasim projection inference``."""
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"[inferasim:Inference] Config file '{cfg_path}' not found.")

    if getattr(args, "op_bringup", "off") != "off":
        from infera.projection.agents.projection_agent.cli import agent_from_args

        agent = agent_from_args(args, gpu_arch=getattr(args, "gpu_arch", None))
        agent.ensure_ops(cfg_path)

    config, _unknown = load_config(args, overrides or [])
    # Measured compute clock and HBM bandwidth of the target GPUs, before any backend is built.
    from infera.projection.core.projection.hardware_calibration import apply_hardware_calibration

    _calibration = apply_hardware_calibration(args)
    args.hw_calibration_payload = _calibration.payload if _calibration is not None else None
    if getattr(args, "ep_dispatch", None):
        os.environ["INFERASIM_EP_DISPATCH"] = args.ep_dispatch

    inf_overrides = _collect_inference_overrides(args)
    inference_config = convert_config_to_inference_config(config, inference_overrides=inf_overrides)

    # Serving weight precision drives the *compute* GEMM dtype, not just the
    # memory report. The layer profilers pick the GEMM dtype from
    # ``model_config.fp8``, so an explicit ``--weight-dtype`` must be reflected
    # there; otherwise projecting an FP8-trained model in BF16 (or forcing FP8
    # on a BF16 model) silently kept the training precision for compute. Only
    # applied when the flag is explicitly set (default ``None``) so omitting it
    # preserves the model's native precision.
    # How unevenly the router spreads tokens over experts. It belongs to the
    # model's trained router, but stays overridable so a measured imbalance can
    # be supplied per run.
    _skew = getattr(args, "moe_routing_skew", None)
    if _skew is not None:
        inference_config.model_config.moe_routing_skew = float(_skew)

    _cov = getattr(args, "moe_router_coverage", None)
    if _cov:
        import json as _json

        with open(_cov) as _f:
            _blob = _json.load(_f)
        _curve = _blob.get("coverage_vs_uniform", _blob)
        inference_config.model_config.moe_router_coverage = {
            int(k): float(v) for k, v in _curve.items()
        }
        print(
            f"[inferasim:Inference] measured router coverage from {_cov} "
            f"({len(_curve)} batch points, "
            f"min {min(float(v) for v in _curve.values()):.2f}x independent)"
        )

    _rl = getattr(args, "moe_rank_load", None)
    if _rl:
        import json as _json

        with open(_rl) as _f:
            _blob = _json.load(_f)
        _tab = _blob.get("rank_load", _blob)
        if any(k in ("decode", "prefill") for k in _tab):
            _tab = {ph: {int(e): v for e, v in t.items()} for ph, t in _tab.items()}
        else:
            _tab = {int(e): v for e, v in _tab.items()}
        inference_config.model_config.moe_rank_load = _tab
        print(f"[inferasim:Inference] measured busiest-rank load from {_rl}")

    explicit_wdt = getattr(args, "weight_dtype", None)
    if explicit_wdt is not None:
        wdt = str(explicit_wdt).lower()
        if wdt.startswith("fp8") or wdt in ("e4m3", "e5m2"):
            inference_config.model_config.fp8 = "hybrid"
        elif wdt in ("bf16", "bfloat16", "fp16", "float16", "fp32", "float32"):
            inference_config.model_config.fp8 = None

    # Origami (simulate) calibration defaults. The analytical GEMM/attention
    # model over-predicts small-batch MoE decode by several x when it is left at
    # its bf16 + Triton defaults, because real serving runs low-precision expert
    # kernels (mxfp4/fp8) on the AITER backend. Reflect the serving stack so the
    # simulate ratio lands closer to measured, WITHOUT overriding an explicit
    # user choice (both remain no-ops when already set).
    _rc = inference_config.request_config
    if getattr(_rc, "moe_expert_dtype", None) is None:
        # The expert grouped-GEMM runs at the weight precision. mxfp4-weighted
        # models (e.g. gpt-oss) are served as mxfp4; fp8 weights → fp8 experts.
        _wdt = str(explicit_wdt or "").lower()
        if _wdt in ("mxfp4", "fp4"):
            _rc.moe_expert_dtype = "mxfp4"
        elif _wdt.startswith("fp8") or _wdt in ("e4m3", "e5m2"):
            _rc.moe_expert_dtype = "fp8"
    if getattr(_rc, "attention_backend", None) is None:
        _arch = str(getattr(args, "gpu_arch", "") or "").lower()
        if _arch.startswith("mi") or _arch.startswith("gfx") or "rocm" in _arch:
            _rc.attention_backend = "aiter"

    # MoE simulate kernel: vLLM serving uses a fused-MoE decode kernel (single
    # batched, weight-bandwidth-bound op), NOT the Megatron per-expert grouped
    # GEMM. Default the inference simulate path to ``vllm_fused`` so the origami
    # MoE cost model matches the serving stack (no-op if explicitly set).
    if getattr(inference_config.model_config, "moe_sim_kernel", None) is None:
        inference_config.model_config.moe_sim_kernel = "vllm_fused"

    # DeepEP / SyncFree (shared perf flags) — enable async EP All-to-All overlap
    # for the serving projection, mirroring the training projection override.
    if getattr(args, "enable_deepep", False):
        inference_config.model_config.use_turbo_deepep = True
    sync_free_stage = getattr(args, "sync_free_stage", 0) or 0
    if sync_free_stage > 0:
        inference_config.model_config.turbo_sync_free_moe_stage = sync_free_stage
        inference_config.model_config.use_turbo_deepep = True

    mode = getattr(args, "inference_mode", "both") or "both"
    hbm_gb = getattr(args, "hbm_capacity_gb", None)
    # Deliberately "simulate" rather than the CLI's "benchmark" default: this
    # branch is only reached by a caller whose args object never mentioned a
    # profiling mode, and an args object that never asked for GPUs should not
    # spawn a serving engine. The CLI always sets the attribute explicitly.
    profiling_mode = getattr(args, "profiling_mode", "simulate") or "simulate"

    # Benchmark mode: measure this recipe on real GPUs, then calibrate the
    # analytical projection to what was measured.
    benchmark_layer_times = None
    scaling_benchmarks: list = []
    load_bench = getattr(args, "load_benchmark", None)
    if not load_bench and mode in ("performance", "both"):
        load_bench = _anchor_from_store(args, inference_config)
    if load_bench and mode in ("performance", "both"):
        # Reuse a previously-saved GPU layer benchmark (skips the spawn). Lets a
        # concurrency sweep calibrate against one bench run.
        import json as _json

        with open(load_bench) as _f:
            benchmark_layer_times = _json.load(_f)
        _assert_anchor_is_this_model(load_bench, benchmark_layer_times, args)
        print(f"[inferasim:Inference] loaded GPU benchmark from {load_bench}")
        for _p in _scaling_bench_paths(args):
            with open(_p) as _f:
                scaling_benchmarks.append(_json.load(_f))
            print(f"[inferasim:Inference] loaded TP-scaling benchmark from {_p}")

    # Decode latency floor: a sharded probe's measured decode curve caps the
    # restored decode step from below (decode = max(restored, floor)). Above the
    # roofline knee the step is fixed by per-step launch/dispatch overhead and is
    # ~parallelism-invariant, so one probe supplies the floor for all more-
    # sharded targets. Parsed into {batch: decode_ms}.
    decode_floor = None
    floor_bench = getattr(args, "decode_floor_benchmark", None)
    if floor_bench and mode in ("performance", "both"):
        import json as _json

        with open(floor_bench) as _f:
            _blob = _json.load(_f)
        decode_floor = {
            int(e["batch"]): float(e["decode_ms"])
            for e in _blob.get("sweep", [])
            if e.get("decode_ms")
        }
        if decode_floor:
            print(
                f"[inferasim:Inference] loaded decode latency floor from {floor_bench} "
                f"({len(decode_floor)} batch points, "
                f"min {min(decode_floor.values()):.2f} ms)"
            )
        else:
            decode_floor = None

    pool_benchmarks: dict[str, dict] = {}
    if mode in ("performance", "both"):
        pool_benchmarks = _load_pool_benchmarks(
            args,
            disaggregation_enabled=bool(
                getattr(inference_config.disaggregation_config, "enabled", False)
            ),
        )
    if (
        benchmark_layer_times is None
        and profiling_mode == "benchmark"
        and mode in ("performance", "both")
    ):
        # Measure this recipe on GPUs now. Asking for a benchmark and quietly
        # receiving a simulation would be the worst of both, so failures here
        # are raised rather than absorbed; --profiling-mode simulate is how you
        # ask for the projection that needs no GPU.
        #
        # The guard is "no measurements yet", not "no decode floor". Both
        # --load-benchmark and --anchor-store have already populated
        # benchmark_layer_times by this point, while a floor artifact is an
        # independent lower bound that does not stand in for an anchor. Written
        # as an elif on floor_bench, this spawned a fresh GPU run whenever an
        # anchor was loaded without a floor -- contradicting --load-benchmark's
        # contract that the bench is skipped -- and conversely skipped the
        # measurement entirely when a floor was passed without an anchor.
        from .benchmark import assert_measurable, spawn_inference_benchmark

        assert_measurable()
        benchmark_layer_times = spawn_inference_benchmark(args, inference_config)

    # Default multi-anchor policy ("TP=1 + TP=2 scaling"): when several
    # whole-model benchmarks are loaded, use the one measured AT the target TP
    # as the primary (its step latency is then reproduced exactly) and keep the
    # others only to fit the TP-scaling law for *unmeasured* target TPs. Without
    # this, projecting to a TP we actually measured would needlessly restore it
    # from a different TP through the analytical comm model and lose accuracy.
    if benchmark_layer_times and scaling_benchmarks and mode in ("performance", "both"):
        tgt_tp = int(inference_config.model_parallel_config.tensor_model_parallel_size)

        def _btp(blob):
            m = blob.get("meta", {}) if isinstance(blob, dict) else {}
            return int(m.get("benchmark_tp") or m.get("tp") or 1)

        if _btp(benchmark_layer_times) != tgt_tp:
            for _i, _sb in enumerate(scaling_benchmarks):
                if _btp(_sb) == tgt_tp:
                    scaling_benchmarks[_i] = benchmark_layer_times
                    benchmark_layer_times = _sb
                    print(
                        f"[inferasim:Inference] using the TP={tgt_tp} benchmark as the "
                        f"primary anchor (exact); other anchors fit the TP-scaling law."
                    )
                    break

    # Advisory: flag when the target is being restored from an out-of-regime
    # anchor (per-GPU decode throughput not yet flat within one doubling of the
    # target) and recommend the GPU count to benchmark next.
    if mode in ("performance", "both"):
        _tgt_pp = int(
            getattr(inference_config.model_parallel_config, "pipeline_model_parallel_size", 1) or 1
        )
        _tgt_tp = int(inference_config.model_parallel_config.tensor_model_parallel_size)
        _anchor_paths = ([load_bench] if load_bench else []) + _scaling_bench_paths(args)
        if getattr(args, "decode_floor_benchmark", None):
            _anchor_paths.append(args.decode_floor_benchmark)
        _emit_restore_confidence(_anchor_paths, _tgt_tp * _tgt_pp)

    # The fully-merged config, so programmatic callers can see what the model
    # preset, module defaults and CLI overrides actually resolved to rather
    # than re-deriving it.
    results = {"config": inference_config}
    if mode in ("memory", "both"):
        results["memory"] = project_inference_memory(
            inference_config, hbm_capacity_gb=hbm_gb, verbose=True
        )
    if mode in ("performance", "both"):
        projector = InferencePerformanceProjector(
            inference_config,
            args=args,
            benchmark_layer_times=benchmark_layer_times,
            scaling_benchmarks=scaling_benchmarks,
            decode_floor=decode_floor,
            pool_benchmarks=pool_benchmarks or None,
        )
        power_on = power_requested(args)
        recorder = (
            ServingFootprintRecorder.for_projector(
                projector, getattr(args, "gpu_arch", None), getattr(args, "gpu_clock_mhz", None)
            )
            if power_on
            else None
        )
        with recorder or contextlib.nullcontext():
            perf = projector.project()
        _print_performance(inference_config, perf, getattr(args, "gpu_cost_per_hour", None))
        if power_on:
            results["power"] = _project_power(args, inference_config, perf, recorder)
        if getattr(args, "fusion_report", False):
            import json as _json

            req = inference_config.request_config
            rep = projector.fusion_report(
                req.resolved_max_concurrency(),
                int(req.input_seq_len) + int(req.output_seq_len) // 2,
            )
            print("[inferasim:Inference] Fusion opportunities: " + _json.dumps(rep))
        if getattr(args, "headroom", False) or getattr(args, "headroom_measured", None):
            import json as _json

            from .ceiling import headroom

            results["headroom"] = headroom(projector, getattr(args, "headroom_measured", None))
            print("[inferasim:Inference] Headroom: " + _json.dumps(results["headroom"]))
        results["performance"] = perf
        results["calibrated"] = projector.is_benchmark_calibrated
        results["anchor"] = load_bench if projector.is_benchmark_calibrated else None

        # Phase 3: opt-in discrete-event simulation for arrival-driven
        # percentiles. Reuses ``projector`` as the (possibly benchmark-
        # calibrated) cost kernel for each step's duration.
        req = inference_config.request_config
        arrival_model = (getattr(req, "arrival_model", "closed") or "closed").lower()
        workload_file = getattr(args, "des_workload_file", None)
        dump_steps = getattr(args, "des_dump_steps", None)
        mooncake_trace = getattr(args, "des_mooncake_trace", None)
        # Closed-loop is the benchmark-harness shape (fixed concurrency, no
        # arrival stream), so it has no request rate to switch on and needs its
        # own opt-in.
        closed_loop = bool(getattr(args, "des_closed_loop", False))
        run_des_enabled = (
            (arrival_model in ("poisson", "deterministic") and (req.request_rate or 0) > 0)
            or bool(workload_file)
            or bool(mooncake_trace)
            or closed_loop
        )
        from_mix = getattr(args, "from_step_mix", None)
        speedups = None
        if getattr(args, "kernel_speedups", None):
            from .kernel_speedups import Speedups

            speedups = Speedups.load(args.kernel_speedups)
            print(
                f"[inferasim:Inference] applying {len(speedups.entries)} kernel speedups "
                f"from {args.kernel_speedups}"
            )
        calibration = None
        if getattr(args, "kernel_calibration", None):
            from .kernel_calibration import Calibration

            calibration = Calibration.load(args.kernel_calibration)
            print(
                f"[inferasim:Inference] calibrating the kernel report with "
                f"{len(calibration.factors)} factors and {len(calibration.extras)} engine "
                f"kernels from {args.kernel_calibration}"
            )
            if speedups is not None:
                speedups.calibration = calibration
        if from_mix:
            results.update(
                _from_step_mix(args, inference_config, projector, hbm_gb, speedups, calibration)
            )
            return results
        for flag in (
            "des_gemm_shapes",
            "des_kernel_shapes",
            "des_step_mix",
            "kernel_tasks",
            "kernel_speedups",
            "kernel_calibration",
        ):
            if getattr(args, flag, None) and not run_des_enabled:
                print(
                    f"[inferasim:Inference] --{flag.replace('_', '-')} needs a DES replay "
                    "(--des-mooncake-trace, --des-closed-loop or a request rate) or "
                    "--from-step-mix; nothing done."
                )
        if run_des_enabled:
            from . import gemm_shapes, kernel_shapes
            from .des import _DEFAULT_BLOCK_SIZE, run_des
            from .kv_tiers import (
                describe,
                hbm_kv_pool_tokens,
                kv_bytes_per_token,
                resolve_tiers,
                tiers_for_pool,
            )

            kv_tiers = resolve_tiers(
                getattr(args, "kv_tier", None),
                req.kv_offload_gb_per_gpu,
                req.kv_offload_bw_gbps,
            )
            des_kv_tokens = int(getattr(args, "des_kv_cache_tokens", 0) or 0)
            des_kv_blocks = int(getattr(args, "des_kv_blocks", 0) or 0)
            des_shares_pool = bool(getattr(args, "des_cache_shares_pool", False))
            des_bs = int(getattr(args, "des_block_size", 0) or 0)
            if not des_bs and mooncake_trace:
                from .des import trace_block_tokens

                des_bs = trace_block_tokens(mooncake_trace)
            des_bs = des_bs or _DEFAULT_BLOCK_SIZE
            from .kv_cache import decode_context_parallel_size

            # Under decode context parallelism a rank stores 1/dcp of every token,
            # so the replica's pools (and a tier's per-rank block loads) are per
            # that slice.
            dcp = decode_context_parallel_size(inference_config)
            bpt = kv_bytes_per_token(inference_config) / dcp if kv_tiers else 0.0
            if (kv_tiers or getattr(args, "des_kv_pool_from_memory", False)) and not des_kv_tokens:
                des_kv_tokens = hbm_kv_pool_tokens(inference_config, hbm_gb) * dcp
                if des_kv_tokens:
                    print(
                        f"[inferasim:Inference] DES KV pool from the memory projection: "
                        f"{des_kv_tokens} tokens per replica"
                    )
                    if not des_kv_blocks:
                        # The cache lives in the same pool as the running set.
                        des_kv_blocks = max(1, des_kv_tokens // des_bs)
                        des_shares_pool = True
                else:
                    print(
                        "[inferasim:Inference] no HBM capacity to size the DES KV pool "
                        "from (--hbm-capacity-gb); HBM block cache left unbounded."
                    )
            # A split sizes each pool from its own shape. The parent's pool is a
            # colocated layout's: under attention-DP a decode pool's ranks each
            # hold their own requests' whole latent, so the replica holds dp
            # times what one TP rank of the parent would.
            pool_kv = None
            split = getattr(inference_config, "disaggregation_config", None)
            if (
                getattr(split, "enabled", False)
                and getattr(args, "des_kv_pool_from_memory", False)
                and not int(getattr(args, "des_kv_cache_tokens", 0) or 0)
            ):
                from .kv_cache import attention_dp_size

                pool_kv = tuple(
                    hbm_kv_pool_tokens(pp.cfg, hbm_gb)
                    * attention_dp_size(pp.cfg)
                    * decode_context_parallel_size(pp.cfg)
                    for pp in projector.pool_projectors()
                )
                print(
                    f"[inferasim:Inference] DES KV pools from the memory projection: "
                    f"prefill {pool_kv[0]}, decode {pool_kv[1]} tokens per replica"
                )
                if pool_kv[0]:
                    des_kv_blocks = max(1, pool_kv[0] // des_bs)
                    des_shares_pool = True
            if getattr(split, "enabled", False) and kv_tiers:
                # The tier sits under the prefill pool's cache, so a token's
                # per-GPU footprint (what sizes the tier and its loads) is that
                # pool's, and so is the layout a node tier is keyed by.
                p_cfg = projector.pool_projectors()[0].cfg
                bpt = kv_bytes_per_token(p_cfg) / decode_context_parallel_size(p_cfg)
                kv_tiers = tiers_for_pool(kv_tiers, p_cfg)
            elif kv_tiers:
                kv_tiers = tiers_for_pool(kv_tiers, inference_config)
            if kv_tiers:
                seq = max(1, req.input_seq_len + req.output_seq_len)
                if des_kv_tokens:
                    print(
                        f"[inferasim:Inference] KV tier hbm: {des_kv_tokens / 1e6:.2f}M tokens, "
                        f"{des_kv_tokens // seq} seqs of {seq}"
                    )
                for line in describe(kv_tiers, bpt, des_bs, seq):
                    print(f"[inferasim:Inference] KV tier {line}")

            from . import kernel_speedups

            gemm_path = getattr(args, "des_gemm_shapes", None)
            kernel_path = getattr(args, "des_kernel_shapes", None)
            mix_path = getattr(args, "des_step_mix", None)
            tasks_path = getattr(args, "kernel_tasks", None)
            per_kernel = kernel_path or mix_path or tasks_path
            gemm_trace = kernel_shapes.KernelTrace() if per_kernel else gemm_shapes.GemmTrace()
            if per_kernel:
                gemm_trace.speedups = speedups
                gemm_trace.calibration = calibration
            recording = gemm_path or per_kernel
            with (
                gemm_shapes.recording(gemm_trace) if recording else contextlib.nullcontext(),
                kernel_speedups.applying(speedups),
            ):
                des = run_des(
                    inference_config,
                    projector,
                    arrival_model=arrival_model
                    if arrival_model in ("poisson", "deterministic")
                    else "poisson",
                    rate_per_s=float(req.request_rate or 0.0),
                    num_requests=int(getattr(args, "des_num_requests", 400) or 400),
                    seed=int(getattr(args, "des_seed", 0) or 0),
                    warmup_frac=float(getattr(args, "des_warmup_frac", 0.1) or 0.0),
                    warmup_requests=int(getattr(args, "des_warmup_requests", 0) or 0),
                    admit_backlog_only=bool(getattr(args, "des_admit_backlog_only", False)),
                    sweep=bool(getattr(args, "des_sweep", False)),
                    burstiness=float(getattr(args, "des_burstiness", 1.0) or 1.0),
                    range_ratio=float(getattr(args, "des_range_ratio", 1.0) or 1.0),
                    kv_cache_tokens=des_kv_tokens,
                    workload_file=workload_file,
                    record_steps=bool(dump_steps),
                    num_instances=int(getattr(args, "des_instances", 1) or 1),
                    routing=(getattr(args, "des_routing", "round_robin") or "round_robin"),
                    overlap_weight=float(getattr(args, "des_overlap_weight", None) or 1.0),
                    num_prefixes=int(getattr(args, "des_num_prefixes", 0) or 0),
                    prefix_len=int(getattr(args, "des_prefix_len", 0) or 0),
                    prefix_zipf=float(getattr(args, "des_prefix_zipf", 0.0) or 0.0),
                    cache_slots=int(getattr(args, "des_cache_slots", 0) or 0),
                    block_size=des_bs,
                    cache_blocks=des_kv_blocks,
                    mooncake_trace=mooncake_trace,
                    duration_ms=float(getattr(args, "des_duration_s", 0.0) or 0.0) * 1000.0,
                    closed_loop=closed_loop,
                    closed_loop_think_ms=float(getattr(args, "des_client_think_ms", 0.0) or 0.0),
                    closed_loop_idle_cap_ms=float(
                        getattr(args, "des_client_idle_cap_ms", 0.0) or 0.0
                    ),
                    cache_shares_pool=des_shares_pool,
                    whole_context_residency=bool(
                        getattr(args, "des_whole_context_residency", False)
                    ),
                    prefill_exclusive=bool(getattr(args, "des_exclusive_prefill", False)),
                    new_seqs_per_step=int(getattr(args, "des_new_seqs_per_step", 0) or 0),
                    kv_tiers=kv_tiers,
                    kv_bytes_per_token=bpt,
                    pool_kv_tokens=pool_kv,
                )
            _print_des(des)
            results["des"] = des
            if power_on and not getattr(perf, "is_disaggregated", False):
                results["power"] = _project_power_des(
                    args, inference_config, projector, perf, recorder, des
                )
            if mix_path:
                from . import step_mix

                mix = step_mix.from_trace(
                    gemm_trace,
                    _pool_projectors(projector, inference_config),
                    step_mix.schedule_of(inference_config, args, projector),
                    step_mix.deployment_of(inference_config, args),
                    step_mix.des_summary(des["point"]),
                )
                step_mix.dump(mix, mix_path)
                print(
                    f"[inferasim:Inference] wrote the step mix of {mix.num_steps} DES steps "
                    f"({sum(len(p.priced) for p in mix.pools.values())} distinct) to {mix_path}"
                )
            results.update(
                _write_shape_reports(
                    args, inference_config, gemm_trace, {"source": "des"}, None, "DES"
                )
            )

            if dump_steps and des["point"].steps is not None:
                import json as _json

                payload = {
                    "config": {
                        "input_len": req.input_seq_len,
                        "output_len": req.output_seq_len,
                        "max_concurrency": req.resolved_max_concurrency(),
                        "max_num_batched_tokens": req.max_num_batched_tokens,
                        "chunked_prefill_size": req.chunked_prefill_size,
                        "request_rate": req.request_rate,
                        "arrival_model": "closed_loop" if closed_loop else arrival_model,
                        "burstiness": float(getattr(args, "des_burstiness", 1.0) or 1.0),
                        "range_ratio": float(getattr(args, "des_range_ratio", 1.0) or 1.0),
                        "kv_cache_tokens": int(getattr(args, "des_kv_cache_tokens", 0) or 0),
                    },
                    "packing": des["point"].packing,
                    "steps": des["point"].steps,
                }
                with open(dump_steps, "w") as _f:
                    _json.dump(payload, _f)
                print(
                    f"[inferasim:Inference] wrote {len(des['point'].steps)} DES step records to {dump_steps}"
                )

    return results


def _pool_projectors(projector, inference_config) -> dict:
    """The projector each DES pool prices its steps with, by pool name."""
    split = getattr(inference_config, "disaggregation_config", None)
    if getattr(split, "enabled", False) and hasattr(projector, "pool_projectors"):
        prefill, decode = projector.pool_projectors()
        return {"prefill": prefill, "decode": decode}
    return {"engine": projector}


def _write_shape_reports(args, cfg, trace, provenance, e2e, origin) -> dict:
    """The GEMM, kernel and kernel-task reports a trace asks for."""
    out = {}
    gemm_path = getattr(args, "des_gemm_shapes", None)
    kernel_path = getattr(args, "des_kernel_shapes", None)
    tasks_path = getattr(args, "kernel_tasks", None)
    steps = trace.num_steps
    if gemm_path:
        rows = trace.write(gemm_path)
        out["gemm_shapes"] = rows
        print(
            f"[inferasim:Inference] wrote {len(rows)} GEMM shapes from "
            f"{steps} {origin} steps to {gemm_path}"
        )
        for r in rows[:10]:
            est = "" if r["est_total_ms"] is None else f"  ~{r['est_total_ms']:.1f} ms"
            print(
                f"[inferasim:Inference]   {r['pool']:<7} {r['op']:<14} "
                f"M={r['m']:<6} N={r['n']:<6} K={r['k']:<6} {r['dtype']:<6} "
                f"x{r['groups']:<4} calls={r['calls']}{est}"
            )
    rows = None
    if kernel_path:
        rows = trace.write_kernels(kernel_path)
        out["kernel_shapes"] = rows
        kinds = Counter(r["kind"] for r in rows)
        print(
            f"[inferasim:Inference] wrote {len(rows)} kernel shapes from "
            f"{steps} {origin} steps to {kernel_path}: "
            + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        )
    if tasks_path:
        from . import kernel_tasks

        rows = rows if rows is not None else trace.kernels()
        timer = next(iter(trace._timers.values()), None)
        doc = kernel_tasks.build(rows, cfg, timer=timer, args=args, provenance=provenance, e2e=e2e)
        kernel_tasks.write(doc, tasks_path)
        out["kernel_tasks"] = doc
        print(
            f"[inferasim:Inference] wrote {len(doc['tasks'])} kernel tasks to {tasks_path} "
            f"(and its .md)"
        )
        for t in doc["tasks"][:8]:
            print(
                f"[inferasim:Inference]   {t['task_id']} {t['pool']:<12} {t['op']:<20} "
                f"{t['dtype']:<6} {t['share_pct'] or 0:6.2f}%"
                + (f"  headroom x{t['headroom_x']:.2f}" if t["headroom_x"] else "")
            )
    return out


def _kv_capacity(mix, cfg, projectors: dict, hbm_gb) -> dict:
    """Per pool, the KV tokens the deployment's pool holds, when the replay bounded it."""
    if mix.schedule.get("kv_pool") != "memory" or not hbm_gb:
        return {}
    from .kv_cache import attention_dp_size, decode_context_parallel_size
    from .kv_tiers import hbm_kv_pool_tokens

    out = {}
    for name, proj in projectors.items():
        c = proj.cfg
        dp = attention_dp_size(c) if name != "engine" else 1
        out[name] = hbm_kv_pool_tokens(c, hbm_gb) * dp * decode_context_parallel_size(c)
    return out


def _from_step_mix(args, cfg, projector, hbm_gb, speedups, calibration=None) -> dict:
    """Re-derive a saved step mix's kernels, and re-price its steps, under this deployment."""
    from . import step_mix

    mix = step_mix.load(args.from_step_mix)
    projectors = _pool_projectors(projector, cfg)
    missing = sorted(set(mix.pools) - set(projectors))
    if missing:
        raise SystemExit(
            f"[inferasim:Inference] the step mix has pools {sorted(mix.pools)}; this "
            f"deployment has {sorted(projectors)}. A colocated mix cannot be re-derived "
            "for a split, or the other way round."
        )
    schedule = step_mix.schedule_of(cfg, args, projector, replay=mix.schedule)
    check = step_mix.check(mix, schedule, _kv_capacity(mix, cfg, projectors, hbm_gb))
    verdict = "exact" if check.exact else ("approximate" if check.allowed else "not reusable")
    print(
        f"[inferasim:Inference] step mix {args.from_step_mix}: {mix.num_steps} steps, "
        f"reuse {verdict}"
    )
    for r in check.reasons:
        print(f"[inferasim:Inference]   {r}")
    if not check.allowed and not getattr(args, "step_mix_force", False):
        raise SystemExit(
            "[inferasim:Inference] the schedule changed, so the recorded steps are not "
            "this deployment's; replay the trace again, or pass --step-mix-force to "
            "re-derive them anyway."
        )
    trace = step_mix.to_trace(mix, projectors)
    trace.speedups = speedups
    trace.calibration = calibration
    est = step_mix.reprice(mix, trace, projectors, speedups)
    for name, p in est.pools.items():
        sped = (
            ""
            if p["busy_ms_with_speedups"] is None
            else f", {p['busy_ms_with_speedups']:.1f} ms with the kernel speedups"
        )
        print(
            f"[inferasim:Inference]   {name}: busy {p['recorded_busy_ms']:.1f} ms recorded, "
            f"{p['busy_ms']:.1f} ms re-priced{sped} (x{p['ratio'] or 1:.3f})"
        )
    d = est.des
    if d.get("system_throughput_tps"):
        print(
            f"[inferasim:Inference]   re-priced: {d['system_throughput_tps']:.1f} output tok/s "
            f"(makespan x{d['makespan_ratio']:.3f} of the recorded replay)"
        )
    provenance = {
        "source": "step_mix",
        "mix": os.path.abspath(args.from_step_mix),
        "recorded_deployment": mix.deployment,
        **check.as_dict(),
    }
    out = {"step_mix": {"check": check.as_dict(), "estimate": est.as_dict()}}
    out.update(_write_shape_reports(args, cfg, trace, provenance, est.as_dict(), "step-mix"))
    return out
