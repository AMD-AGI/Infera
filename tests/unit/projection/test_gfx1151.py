###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""gfx1151 (Strix Halo): a client APU the datacenter profiles do not describe.

One GPU sharing LPDDR5X with the CPU, no peer link, and a WMMA unit with no
FP8 or FP4 rate. These pin what follows from that, on the roofline so they run
without Origami.
"""

from __future__ import annotations

import pytest

from infera.projection.core.projection.inference_projection.dllm import (
    DLLMHardware,
    DLLMModelSpec,
    DLLMStepModel,
    Parallel,
    SeqShape,
    build_stage_graph,
    load_model,
)
from infera.projection.core.projection.inference_projection.dllm.ops import GEMM, MOE_MLP
from infera.projection.core.projection.inference_projection.dllm.runtime import RuntimeConfig
from infera.projection.core.projection.simulation_backends.origami_backend import (
    arch_peak_multiple,
    dtype_clock_mhz,
    dtype_peak_tflops,
    profile_peaks,
)

HW = DLLMHardware.from_arch("gfx1151", backend="roofline")


def _moe() -> DLLMModelSpec:
    return DLLMModelSpec(
        name="tiny_moe",
        num_layers=4,
        hidden_size=256,
        ffn_hidden_size=1024,
        num_attention_heads=8,
        num_query_groups=2,
        vocab_size=1000,
        num_experts=16,
        moe_router_topk=2,
        moe_ffn_hidden_size=128,
    )


@pytest.mark.parametrize("arch", ["gfx1151", "strix_halo"])
def test_profile_is_the_datasheet_part(arch):
    tflops, gbps = profile_peaks(arch)
    # 40 CUs x 512 BF16 FLOPs/clock x 2.9 GHz, over a 256-bit LPDDR5X-8000 bus.
    assert tflops == pytest.approx(40 * 512 * 2.9e9 / 1e12, rel=1e-3)
    assert gbps == 256.0
    assert dtype_clock_mhz(arch) == pytest.approx(2900, rel=1e-3)
    hw = DLLMHardware.from_arch(arch, backend="roofline")
    assert (hw.compute_units, hw.gpus_per_node, hw.single_device) == (40, 1, True)


def test_no_fp8_or_fp4_rate_above_bf16():
    for dtype in ("fp8", "int8", "mxfp4", "fp4"):
        assert arch_peak_multiple("gfx1151", dtype) == 1.0
        assert dtype_peak_tflops("gfx1151", dtype) == dtype_peak_tflops("gfx1151", "bf16")
        assert HW.peak_flops(dtype) == HW.peak_flops("bf16")
    # The datacenter parts keep theirs.
    assert arch_peak_multiple("mi355x", "fp8") == 2.0
    assert arch_peak_multiple("mi355x", "mxfp4") == 4.0
    assert arch_peak_multiple("mi300x", "mxfp4") == 1.0


def test_fp8_weights_still_stream_half_the_bytes():
    spec = load_model("sdar_8B")
    seqs = [SeqShape(1, 1, 1)]
    bf16 = DLLMStepModel(spec, Parallel(), HW).step(seqs).total_ms
    fp8 = DLLMStepModel(
        DLLMModelSpec(**{**spec.__dict__, "weight_dtype": "fp8"}), Parallel(), HW
    ).step(seqs)
    # A batch-1 step streams the weights: half the bytes, nearly half the time.
    assert fp8.total_ms < 0.6 * bf16


def test_single_device_refuses_a_multi_gpu_layout():
    spec = load_model("sdar_8B")
    for par in (Parallel(tp=2), Parallel(pp=2), Parallel(tp=2, ep=2)):
        with pytest.raises(ValueError, match="single GPU"):
            DLLMStepModel(spec, par, HW)
    DLLMStepModel(spec, Parallel(replicas=4), HW)


def test_capacity_is_the_shared_memory_and_overridable():
    assert HW.hbm_gb == 32.0
    assert DLLMHardware.from_arch("gfx1151", backend="roofline", hbm_gb=96.0).hbm_gb == 96.0


def test_dense_all_runs_every_expert_as_one_wide_gemm():
    spec, seqs = _moe(), [SeqShape(32, 32, 32)]
    grouped = build_stage_graph(spec, seqs, Parallel(), first=True, last=True)
    dense = build_stage_graph(
        spec,
        seqs,
        Parallel(),
        first=True,
        last=True,
        runtime=RuntimeConfig(moe_dispatch="dense_all"),
    )
    by = {o.name: o for o in dense.ops}
    up, down = by["expert_up_gate"], by["expert_down"]
    e, f, h = spec.num_experts, spec.moe_ffn_hidden_size, spec.hidden_size
    assert up.gemm == (32, 2 * f * e, h, 1) and down.gemm == (32, h, f * e, 1)
    assert "moe_permute" not in by
    moe = [o for o in dense.ops if o.kind == GEMM and o.group == MOE_MLP and "expert" in o.name]
    g_moe = [o for o in grouped.ops if o.kind == GEMM and o.group == MOE_MLP and "expert" in o.name]
    ratio = sum(o.flops for o in moe) / sum(o.flops for o in g_moe)
    assert ratio == pytest.approx(e / spec.moe_router_topk)
    # Every expert's weights stream, and the activation is read once per projection.
    assert up.bytes_read == pytest.approx((e * 2 * f * h + 32 * h) * 2.0)


def test_first_k_dense_layers_stay_dense():
    spec = load_model("llada2_mini", {"first_k_dense": 1})
    assert spec.num_moe_layers() == spec.num_layers - 1
    assert load_model("llada2_mini").num_moe_layers() == spec.num_layers
    assert DLLMModelSpec.from_dict({"num_layers": 4, "first_k_dense_replace": 1}).first_k_dense == 1


def test_host_sampler_leaves_the_logits_to_the_cpu():
    spec, seqs = load_model("sdar_8B"), [SeqShape(64, 64, 64)]
    on_gpu = build_stage_graph(spec, seqs, Parallel(), first=True, last=True)
    host = build_stage_graph(
        spec, seqs, Parallel(), first=True, last=True, runtime=RuntimeConfig(sampler="host")
    )
    assert "unmask_select" in {o.name for o in on_gpu.ops}
    assert "unmask_select" not in {o.name for o in host.ops}
    assert "lm_head" in {o.name for o in host.ops}


def _chain_kernels(spec, rt):
    g = build_stage_graph(
        spec, [SeqShape(64, 64, 64)], Parallel(), first=True, last=True, runtime=rt
    )
    floor = rt.kernel_floor_us
    norms = {"attn_norm", "mlp_norm", "qk_norm"}
    per = [(o.overhead_us / floor) * o.count for o in g.ops if o.name in norms]
    rest = [
        (o.overhead_us / floor) * o.count
        for o in g.ops
        if o.overhead_us is not None and o.name not in norms | {"final_norm", "router_topk"}
    ]
    return sum(per) / spec.num_layers, sum(rest) / spec.num_layers


def test_hip_ep_counts_kernels_per_norm():
    from infera.projection.core.projection.inference_projection.dllm.runtime import RUNTIMES

    rt = RUNTIMES["hip_ep"]
    qwen2 = load_model("qwen2.5_0.5B")
    qwen3 = load_model("sdar_8B", {"qk_norm": True})
    n2, rest2 = _chain_kernels(qwen2, rt)
    n3, rest3 = _chain_kernels(qwen3, rt)
    # Two RMSNorms a layer, or four with q/k norms; the rest of the chain is the same.
    assert n2 == pytest.approx(2 * rt.norm_kernels) and n3 == pytest.approx(4 * rt.norm_kernels)
    assert rest2 == pytest.approx(rt.elementwise_kernels_per_layer)
    assert rest3 == pytest.approx(rest2)
    names = {
        o.name
        for o in build_stage_graph(
            qwen3, [SeqShape(8, 8, 8)], Parallel(), first=True, last=True, runtime=rt
        ).ops
    }
    assert {"q_proj", "k_proj", "v_proj", "qk_norm"} <= names and "unmask_select" not in names


def test_router_topk_is_priced_per_call_when_the_runtime_says_so():
    from infera.projection.core.projection.inference_projection.dllm.runtime import RUNTIMES

    rt = RUNTIMES["hip_ep"]
    spec = load_model("llada2_mini", {"first_k_dense": 1, "router_topk_calls": 2})
    g = build_stage_graph(
        spec, [SeqShape(64, 64, 64)], Parallel(), first=True, last=True, runtime=rt
    )
    topk = next(o for o in g.ops if o.name == "router_topk")
    assert topk.count == spec.num_moe_layers() and topk.overhead_us == 2 * rt.router_topk_us
    plain = build_stage_graph(spec, [SeqShape(64, 64, 64)], Parallel(), first=True, last=True)
    assert "router_topk" not in {o.name for o in plain.ops}


def test_hip_ep_gemms_never_beat_their_measured_ceiling():
    from infera.projection.core.projection.inference_projection.dllm.runtime import RUNTIMES

    rt = RUNTIMES["hip_ep"]
    spec = load_model("sdar_8B")
    for q in (1, 64, 4096):
        g = build_stage_graph(
            spec, [SeqShape(q, q, q)], Parallel(), first=True, last=True, runtime=rt
        )
        for op in (o for o in g.ops if o.kind == GEMM):
            t = op.time_ms(HW, launch=False)
            assert t >= op.bytes_moved / (256e9 * rt.gemm_mem_eff) * 1e3 * (1 - 1e-9)
            assert t >= op.flops / (59.4e12 * rt.gemm_compute_eff) * 1e3 * (1 - 1e-6)


def test_dense_prefix_lands_on_the_first_pipeline_stage():
    spec = load_model("llada2_mini", {"first_k_dense": 1})
    seqs = [SeqShape(32, 32, 32)]
    stages = [
        build_stage_graph(spec, seqs, Parallel(pp=2), first=s == 0, last=s == 1, stage=s)
        for s in range(2)
    ]
    assert [(g.n_dense, g.n_moe) for g in stages] == [(1, 9), (0, 10)]
    whole = build_stage_graph(spec, seqs, Parallel(), first=True, last=True)
    assert (whole.n_dense, whole.n_moe) == (1, spec.num_layers - 1)


def test_dense_all_traffic_and_casts_follow_the_wide_shapes():
    seqs = [SeqShape(32, 32, 32)]
    rt = RuntimeConfig(moe_dispatch="dense_all")
    spec = DLLMModelSpec(**{**_moe().__dict__, "weight_dtype": "fp8"})
    g = build_stage_graph(spec, seqs, Parallel(), first=True, last=True, runtime=rt)
    by = {o.name: o for o in g.ops}
    e, f, h = spec.num_experts, spec.moe_ffn_hidden_size, spec.hidden_size
    up, down = by["expert_up_gate"], by["expert_down"]
    # FP8 weights, FP8 activations after the cast: every expert's weights plus one activation.
    assert up.bytes_read == pytest.approx(e * 2 * f * h + 32 * h)
    assert down.bytes_read == pytest.approx(e * h * f + 32 * e * f)
    # One output of the hidden width, not one per expert.
    assert down.bytes_written == pytest.approx(32 * h * 2.0)
    assert by["expert_up_gate_act_quant"].bytes_read == pytest.approx(32 * h * 2.0)
    assert by["expert_down_act_quant"].bytes_read == pytest.approx(32 * e * f * 2.0)
    assert all(o.bytes_read >= 0 for o in g.ops)


def test_tied_embeddings_are_one_allocation_on_one_stage():
    from infera.projection.core.projection.inference_projection.dllm.memory import (
        weights_bytes_per_rank,
    )

    tied = load_model("qwen2.5_0.5B")
    untied = DLLMModelSpec(**{**tied.__dict__, "tied_embeddings": False})
    emb = tied.hidden_size * tied.vocab_size * 2.0
    assert tied.tied_embeddings
    assert weights_bytes_per_rank(untied, Parallel()) - weights_bytes_per_rank(
        tied, Parallel()
    ) == pytest.approx(emb)
    # Across stages each end still holds its own copy.
    assert weights_bytes_per_rank(tied, Parallel(pp=2)) == pytest.approx(
        weights_bytes_per_rank(untied, Parallel(pp=2))
    )


def test_memory_follows_the_runtime():
    from infera.projection.core.projection.inference_projection.dllm import DLLMWorkload
    from infera.projection.core.projection.inference_projection.dllm.memory import (
        activation_bytes,
        max_batch,
    )
    from infera.projection.core.projection.inference_projection.dllm.runtime import RUNTIMES

    wl = DLLMWorkload(prompt_len=0, gen_len=128, steps=1)
    dense = load_model("sdar_8B")
    # The host sampler leaves only the BF16 logits on the GPU.
    assert activation_bytes(dense, Parallel(), wl, 1, RuntimeConfig(sampler="host")) == (
        pytest.approx(activation_bytes(dense, Parallel(), wl, 1) / 5)
    )
    moe = load_model("llada2_mini")
    top_k = activation_bytes(moe, Parallel(), wl, 64, RuntimeConfig(sampler="host"))
    every = activation_bytes(moe, Parallel(), wl, 64, RUNTIMES["hip_ep"])
    # Every expert's gated intermediate beside the residual stream, for 64 x 128 positions.
    e, f, h = moe.num_experts, moe.moe_ffn_hidden_size, moe.hidden_size
    assert every == pytest.approx(64 * 128 * (2 * e * f + 3 * h) * 2.0)
    assert every > top_k
    # LLaDA2-mini's 32.5 GB of weights exceed the 32 GB carve-out under either runtime.
    assert max_batch(moe, Parallel(), HW, wl, runtime=RUNTIMES["hip_ep"]) == 0
    # A dense model's logits dominate; sampling on the host holds a fifth of them.
    wl = DLLMWorkload(prompt_len=0, gen_len=1024, steps=1)
    gpu_sampler = max_batch(dense, Parallel(), HW, wl)
    host = max_batch(dense, Parallel(), HW, wl, runtime=RuntimeConfig(sampler="host"))
    assert 0 < gpu_sampler < host


@pytest.mark.parametrize("ce, me", [(0.1, 0.0), (0.0, 0.1)])
def test_gemm_bounds_apply_independently(ce, me):
    spec, seqs = load_model("sdar_8B"), [SeqShape(512, 512, 512)]
    base = build_stage_graph(
        spec, seqs, Parallel(), first=True, last=True, runtime=RuntimeConfig(sampler="host")
    )
    capped = build_stage_graph(
        spec,
        seqs,
        Parallel(),
        first=True,
        last=True,
        runtime=RuntimeConfig(sampler="host", gemm_compute_eff=ce, gemm_mem_eff=me),
    )
    t0 = sum(o.time_ms(HW) * o.count for o in base.ops if o.kind == GEMM)
    t1 = sum(o.time_ms(HW) * o.count for o in capped.ops if o.kind == GEMM)
    assert t1 > t0


def test_int4_has_no_matrix_rate_on_gfx1151():
    assert arch_peak_multiple("gfx1151", "int4") == 1.0
    assert arch_peak_multiple("mi355x", "int4") == 4.0
