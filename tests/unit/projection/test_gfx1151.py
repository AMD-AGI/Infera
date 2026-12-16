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
