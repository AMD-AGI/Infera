###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Ergo: its shape, its mixed precision, its two KV pools and its DSpark drafter."""

from __future__ import annotations

import pytest

from infera.projection.core.config.preset_loader import PresetLoader
from infera.projection.core.projection.inference_projection import golden_al
from infera.projection.core.projection.inference_projection import kernel_shapes as ks
from infera.projection.core.projection.inference_projection.pareto import PRECISIONS
from infera.projection.core.projection.inference_projection.speculative import (
    DSPARK_LAYERS,
    DSPARK_WINDOW,
    drafter_for,
)

from .conftest import project_spec
from .test_des_gemm_shapes import _moe
from .test_des_kernel_shapes import _cfg, _SpecProjector

# ``Amazon-FMR/Ergo/config.json`` as published, the fields a projection reads.
_CHECKPOINT = dict(
    vocab_size=262144,
    hidden_size=8192,
    num_hidden_layers=64,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=128,
    num_experts=256,
    num_experts_per_tok=8,
    moe_intermediate_size=4096,
    shared_intermediate_size=8192,
    first_dense_intermediate_size=32768,
    num_dense_blocks=1,
    local_attention_window=512,
    global_attention_every_n_layers=4,
    max_position_embeddings=1048576,
)

# The MXFP4 release as InferenceX serves it: MXFP4 routed experts, BF16
# everything else, fp8 KV on the global layers.
_ERGO = dict(
    model="ergo",
    tp=8,
    ep=8,
    concurrency=1,
    input_len=8192,
    output_len=256,
    weight_dtype="bf16",
    moe_expert_dtype="mxfp4",
    linear_weight_dtype="bf16",
    kv_cache_dtype="fp8",
)

_ACCEPTANCE = """\
source_run: https://github.com/SemiAnalysisAI/InferenceX/actions/runs/1
ergo-mxfp8:
  thinking_on:
    1: 1.85
    2: 2.52
    3: 3.06
    4: 3.44
    5: 3.73
    6: 3.96
    7: 4.07
    8: 4.28
  thinking_off:
    1: 1.85
    2: 2.54
    3: 3.13
    4: 3.49
    5: 3.76
    6: 4.10
    7: 4.20
    8: 4.28
collection:
  dataset: speed-bench
"""


def test_model_file_states_the_published_shape():
    hf = _CHECKPOINT
    m = PresetLoader.load("ergo", framework="megatron")
    got = {
        "vocab_size": m["vocab_size"],
        "hidden_size": m["hidden_size"],
        "num_hidden_layers": m["num_layers"],
        "num_attention_heads": m["num_attention_heads"],
        "num_key_value_heads": m["num_query_groups"],
        "head_dim": m["kv_channels"],
        "num_experts": m["num_experts"],
        "num_experts_per_tok": m["moe_router_topk"],
        "moe_intermediate_size": m["moe_ffn_hidden_size"],
        "shared_intermediate_size": m["moe_shared_expert_intermediate_size"],
        "first_dense_intermediate_size": m["ffn_hidden_size"],
        "local_attention_window": m["sink_sliding_window"],
        "max_position_embeddings": m["max_position_embeddings"],
    }
    assert got == {k: hf[k] for k in got}
    # One dense block, then routed experts in every layer after it.
    dense = hf["num_dense_blocks"]
    assert m["moe_layer_freq"] == f"([0]*{dense}+[1]*{hf['num_hidden_layers'] - dense})"
    # Every fourth layer attends globally; the rest read the local window.
    every = hf["global_attention_every_n_layers"]
    assert m["sink_window_layer_fraction"] == pytest.approx(1.0 - 1.0 / every)
    # Squared-ReLU MLPs have an up and a down projection and no gate; QK norm.
    assert m["swiglu"] is False and m["qk_layernorm"] is True


def test_ergo_is_1_1_trillion_parameters_and_ships_in_626_gb():
    r = project_spec(**_ERGO)
    report = r["report"]
    line = next(x for x in report.splitlines() if "Params (this rank)" in x)
    per_rank = float(line.split(":")[1].split()[0])
    assert 8 * per_rank == pytest.approx(1105.0, rel=0.01)
    weights = (r["memory_gb"] - r["kv_cache_gb"]) * 8 * 1024**3 / 1e9
    # 626 GB published; the FP32 embeddings and residual-path tensors that the
    # release keeps are counted at BF16 here, and activations ride on top.
    assert 600.0 < weights < 660.0


def test_precision_name_for_the_release():
    p = PRECISIONS["mxfp4moekvfp8"]
    assert (p["weight"], p["linear"], p["moe"], p["kv"]) == ("bf16", "bf16", "mxfp4", "fp8")
    # A measured row labelled fp4 or mxfp4 is this checkpoint.
    assert p["match"] == "mxfp4"


def test_windowed_layers_keep_bf16_kv():
    """vLLM skips KV quantization on Ergo's sliding-window layers."""
    long = dict(_ERGO, input_len=65536, output_len=64, concurrency=4)
    off = ["sink_window_kv_unquantized=false"]
    kept = project_spec(**long)["kv_cache_gb"]
    quantized = project_spec(**long, model_overrides=off)["kv_cache_gb"]
    # 48 layers hold 512 tokens at twice the width, 16 hold the context.
    ctx = 65536 + 64
    want = (0.75 * 512 * 2 + 0.25 * ctx) / (0.75 * 512 + 0.25 * ctx)
    assert kept / quantized == pytest.approx(want, rel=5e-3)
    # A BF16 cache has nothing left to widen.
    bf16 = dict(long, kv_cache_dtype="bf16")
    a = project_spec(**bf16)["kv_cache_gb"]
    assert a == pytest.approx(project_spec(**bf16, model_overrides=off)["kv_cache_gb"])


def test_windowed_layers_keep_bf16_kv_inside_the_window():
    short = dict(_ERGO, input_len=192, output_len=64, concurrency=4)
    kept = project_spec(**short)["kv_cache_gb"]
    quantized = project_spec(**short, model_overrides=["sink_window_kv_unquantized=false"])
    # Every layer holds the whole context; three in four at twice the width.
    assert kept / quantized["kv_cache_gb"] == pytest.approx(1.75, rel=5e-3)


def test_ergo_decode_reads_only_the_window():
    long = dict(_ERGO, input_len=131072, output_len=64, concurrency=8)
    capped = project_spec(**long)
    full = project_spec(**long, model_overrides=["sink_window_decode_capped=false"])
    assert capped["decode_step_ms"] < full["decode_step_ms"]


def test_dspark_takes_a_stated_shape():
    shape = {"ffn": 16384, "heads": 64, "kv_heads": 8, "head_dim": 128, "fused_layers": 5}
    d = drafter_for("dspark", target_vocab=262144, layers=5, window=32768, shape=shape)
    assert (d.layers, d.parallel, d.moe, d.window) == (5, True, False, 32768)
    own = (d.ffn_hidden_size, d.heads, d.kv_heads, d.head_dim, d.fused_layers)
    assert own == (16384, 64, 8, 128, 5)
    # Without one it stays the MoE-layer drafter Kimi-K3 runs.
    k = drafter_for("dspark", target_vocab=163840)
    assert (k.layers, k.moe, k.window, k.ffn_hidden_size) == (
        DSPARK_LAYERS,
        True,
        DSPARK_WINDOW,
        0,
    )
    assert (k.heads, k.kv_heads, k.head_dim, k.fused_layers) == (0, 0, 0, 0)


def test_the_drafter_s_layers_are_swiglu_whatever_the_target_runs():
    """Ergo's own MLPs are squared-ReLU; its drafter's are gated."""
    target = _moe(swiglu=False, hidden_size=8192, num_attention_heads=64, kv_channels=128)
    shape = {"ffn": 16384, "heads": 64, "kv_heads": 8, "head_dim": 128, "fused_layers": 5}
    d = drafter_for("dspark", target_vocab=128000, layers=5, window=32768, shape=shape)
    draft = ks.resolve_draft(_SpecProjector(_cfg(target, tp=8, ep=8), d, k=6))
    mc = draft.cfg.model_config
    assert (mc.swiglu, mc.ffn_hidden_size, mc.num_layers) == (True, 16384, 5)
    assert list(mc.moe_pattern) == [0] * 5 and draft.fused_layers == 5
    # A drafter built from the target's layers keeps the target's MLP.
    borrowed = drafter_for("dspark", target_vocab=128000)
    draft = ks.resolve_draft(_SpecProjector(_cfg(target, tp=8, ep=8), borrowed, k=6))
    assert draft.cfg.model_config.swiglu is False


def test_acceptance_file_with_run_metadata_parses():
    name = "ergo-mxfp8__dspark__ergo-dspark__probabilistic-block.yaml"
    assert golden_al.method_of_file(name) == "dspark"
    curve = golden_al._parse_text(_ACCEPTANCE, name)
    assert curve.model == "ergo-mxfp8"
    on, _ = curve.points("on")
    off, _ = curve.points("off")
    assert on[6] == pytest.approx(3.96) and off[6] == pytest.approx(4.10)
    assert sorted(on) == list(range(1, 9))
    # Two models in one file is still an error, metadata or not.
    with pytest.raises(ValueError):
        golden_al._parse_text(_ACCEPTANCE + "other-model:\n  thinking_on:\n    1: 1.5\n", name)


def test_ergo_drafts_from_its_own_layers():
    plain = project_spec(**_ERGO)
    spec = project_spec(**_ERGO, speculative_num_tokens=6)
    assert "charging the flat draft cost" not in spec["report"]
    assert "5 dense layer(s)" in spec["report"]
    # About four tokens a verify at six drafted, against a draft and a wider
    # verify; the bound holds for the fallback curve too.
    assert 1.5 < plain["tpot_ms"] / spec["tpot_ms"] < 4.5


# -- how vLLM serves it ------------------------------------------------------
#
# The preset states what vLLM's Ergo implementation runs on ROCm (vllm at
# 2573ec59, the InferenceX MI355X image) where the generic layer the projector
# prices differs: which kernels are fused, how routed tokens reach their
# experts, how the LM head is sharded and what its global decode attention
# measures.

_SERVED = ["add_rmsnorm", "moe_routing", "moe_expert", "shared_expert_stream"]


def test_preset_states_the_served_path():
    m = PresetLoader.load("ergo", framework="megatron")
    assert list(m["served_fusions"]) == _SERVED
    assert m["ep_dispatch"] == "allreduce" and m["lm_head_vocab_parallel"] is True
    assert list(m["full_attention_decode_read_factors"]["aiter"]) == [2.33, 2.0]
    assert m["speculative"]["dspark"]["kernels_per_layer"] == 11


def test_served_fusions_leave_ten_of_eighteen_kernels():
    from infera.projection.core.projection.training_config import (
        _SERVED_FUSION_KERNELS,
        decode_kernels_per_layer,
        served_fusion_kernels,
    )

    generic = _moe(moe_shared_expert_intermediate_size=8192)
    assert decode_kernels_per_layer(generic) == 4 + 4 + 7 + 3
    served = _moe(moe_shared_expert_intermediate_size=8192, served_fusions=_SERVED)
    assert served_fusion_kernels(served) == 2 + 2 + 1 + 3
    assert decode_kernels_per_layer(served) == 10
    # One at a time, as a comma-separated override spells it.
    for name, (kernels, _) in _SERVED_FUSION_KERNELS.items():
        one = _moe(moe_shared_expert_intermediate_size=8192, served_fusions=name)
        assert decode_kernels_per_layer(one) == 18 - kernels, name
    assert served_fusion_kernels(_moe(served_fusions="add_rmsnorm, rope_kvstore")) == 3
    # A second stream has nothing to carry without a shared expert, and a dense
    # layer has no routing or experts to fuse.
    assert served_fusion_kernels(_moe(served_fusions=["shared_expert_stream"])) == 0
    dense = _moe(num_experts=0, moe_shared_expert_intermediate_size=8192, served_fusions=_SERVED)
    assert served_fusion_kernels(dense) == 2
    with pytest.raises(ValueError, match="unknown served_fusions"):
        decode_kernels_per_layer(_moe(served_fusions=["residual_norm"]))


def test_a_served_fusion_removes_the_kernels_the_named_fusion_does():
    from infera.projection.core.projection.inference_projection import fusion
    from infera.projection.core.projection.training_config import (
        _SERVED_FUSION_KERNELS,
        ModelParallelConfig,
    )

    mc, mp = _moe(swiglu=False), ModelParallelConfig(tensor_model_parallel_size=8)
    for name in ("add_rmsnorm", "rope_kvstore", "moe_routing", "moe_expert"):
        (row,) = fusion.savings(
            mc,
            mp,
            fusions=[name],
            batch=1,
            q_len=1,
            n_dense=0,
            n_moe=4,
            quant_dtype=None,
            hbm_bandwidth_gbps=None,
            occupancy_us=1.0,
        )
        assert row.kernels == 4 * _SERVED_FUSION_KERNELS[name][0], name
    # Every pattern a request can name has a served count.
    assert set(fusion.PATTERNS) <= set(_SERVED_FUSION_KERNELS)


def test_ergo_step_does_not_pay_for_the_fused_kernels():
    from infera.projection.core.projection.training_config import DECODE_OCCUPANCY_PROFILES

    served = project_spec(**_ERGO)
    unfused = project_spec(**_ERGO, model_overrides=["served_fusions=null"])
    saved = unfused["decode_step_ms"] - served["decode_step_ms"]
    # Eight kernels on each of 64 layers, at the per-kernel occupancy.
    assert saved == pytest.approx(64 * 8 * DECODE_OCCUPANCY_PROFILES["mi355x"] / 1e3, rel=1e-3)
    # A fusion the engine already runs cannot be saved again; one it does not can.
    again = project_spec(**_ERGO, extra_args=["--fusions", "add_rmsnorm"])
    assert again["decode_step_ms"] == pytest.approx(served["decode_step_ms"], rel=1e-9)
    more = project_spec(**_ERGO, extra_args=["--fusions", "rope_kvstore"])
    assert more["decode_step_ms"] < served["decode_step_ms"] - 0.2


def test_ep_dispatch_resolves_env_then_preset(monkeypatch):
    from infera.projection.core.projection.training_config import resolved_ep_dispatch

    monkeypatch.delenv("INFERASIM_EP_DISPATCH", raising=False)
    assert resolved_ep_dispatch(None) == "a2a"
    assert resolved_ep_dispatch(_moe()) == "a2a"
    preset = _moe(ep_dispatch="allreduce")
    assert resolved_ep_dispatch(preset) == "allreduce"
    # Data-parallel attention ranks do not hold every token: the engine dispatches.
    assert resolved_ep_dispatch(preset, attention_dp=8) == "a2a"
    monkeypatch.setenv("INFERASIM_EP_DISPATCH", "a2a")
    assert resolved_ep_dispatch(preset) == "a2a"
    monkeypatch.setenv("INFERASIM_EP_DISPATCH", "allreduce")
    assert resolved_ep_dispatch(_moe()) == "allreduce"
    assert resolved_ep_dispatch(_moe(), attention_dp=8) == "allreduce"


def test_ergo_runs_no_all_to_all_under_tp_and_ep(monkeypatch):
    monkeypatch.delenv("INFERASIM_EP_DISPATCH", raising=False)
    batch = dict(_ERGO, concurrency=16)
    served = project_spec(**batch)
    a2a = project_spec(**batch, model_overrides=["ep_dispatch=a2a"])
    assert served["comm_decode_ep_a2a_ms"] == 0.0 and a2a["comm_decode_ep_a2a_ms"] > 0.0
    # The experts' partial outputs ride the layer's second all-reduce instead.
    # 63 MoE layers go from one all-reduce to two; the dense layer has both.
    assert served["comm_decode_tp_allreduce_ms"] == pytest.approx(
        a2a["comm_decode_tp_allreduce_ms"] * 128 / 65, rel=1e-6
    )
    assert served["decode_step_ms"] < a2a["decode_step_ms"]
    # The prompt's dispatch was most of what its prefill paid in collectives.
    assert served["ttft_ms"] < 0.75 * a2a["ttft_ms"]
    # An explicit dispatch wins over the preset, and attention DP brings it back.
    monkeypatch.setenv("INFERASIM_EP_DISPATCH", "a2a")
    forced = project_spec(**batch)
    assert forced["comm_decode_ep_a2a_ms"] == pytest.approx(a2a["comm_decode_ep_a2a_ms"])
    monkeypatch.delenv("INFERASIM_EP_DISPATCH")
    assert project_spec(**batch, attn_dp=8)["comm_decode_ep_a2a_ms"] > 0.0


class _GemmSpy:
    def __init__(self):
        self.calls = []

    def simulate_gemm(self, m, n, k, dtype):
        from types import SimpleNamespace

        self.calls.append((m, n, k, dtype))
        return SimpleNamespace(forward_time_ms=1.0)


def test_lm_head_shards_the_vocabulary_not_the_rows():
    from infera.projection.core.projection.module_profilers.output_layer import (
        OutputLayerProfiler,
    )

    def head(**kw):
        mc = _moe(hidden_size=8192, padded_vocab_size=262144, **kw)
        p = OutputLayerProfiler(_cfg(mc, tp=8, ep=8))
        spy = _GemmSpy()
        p.set_gemm_backend(spy)
        p.measured_forward_time(4, 7)
        return spy.calls

    assert head() == [(28 // 8, 262144, 8192, "bf16")]
    assert head(lm_head_vocab_parallel=True) == [(28, 262144 // 8, 8192, "bf16")]


def test_ergo_reads_an_eighth_of_the_head_and_all_of_the_markov_head():
    served = project_spec(**_ERGO)
    whole = project_spec(**_ERGO, model_overrides=["lm_head_vocab_parallel=false"])
    head_saved = whole["decode_step_ms"] - served["decode_step_ms"]
    # 262144 x 8192 BF16 is 4.3 GB: most of a millisecond to stream, per step.
    assert 0.5 < head_saved < 0.9
    spec = dict(_ERGO, speculative_num_tokens=6)
    served, whole = (
        project_spec(**spec),
        project_spec(**spec, model_overrides=["lm_head_vocab_parallel=false"]),
    )
    draft_saved = whole["extras"]["speculative_draft_ms"] - served["extras"]["speculative_draft_ms"]
    # The draft's block head is the target's shape and shards with it: six of
    # the block's seven rows are drafts. Its rank-256 Markov head is replicated
    # on every rank, so the six serial steps cost what they did.
    verify_saved = (whole["decode_step_ms"] - served["decode_step_ms"]) - draft_saved
    assert draft_saved == pytest.approx(verify_saved * 6 / 7, rel=0.05)


def test_global_decode_attention_is_priced_at_what_aiter_measures():
    long = dict(_ERGO, input_len=131072, output_len=64)
    off = ["full_attention_decode_read_factors=null"]

    def extra(concurrency, **kw):
        at = dict(long, concurrency=concurrency, **kw)
        return (
            project_spec(**at)["decode_step_ms"]
            - project_spec(**at, model_overrides=off)["decode_step_ms"]
        )

    one, four = extra(1), extra(4)
    assert one > 0.2
    # (2.33 - 0.85) x the batch's read + 2.0 x one request's, on 16 of 64 layers:
    # the backend's 0.85 of the read is charged already.
    assert four / one == pytest.approx((1.48 * 4 + 2.0) / (1.48 + 2.0), rel=0.03)
    # It is AITER's kernel that was measured, and decode that it was measured at.
    assert extra(1, extra_args=["--attention-backend", "triton"]) == pytest.approx(0.0, abs=1e-9)
    assert project_spec(**long)["ttft_ms"] == pytest.approx(
        project_spec(**long, model_overrides=off)["ttft_ms"], rel=1e-9
    )


def test_a_draft_layer_pays_for_its_own_kernels():
    from infera.projection.core.projection.training_config import DECODE_OCCUPANCY_PROFILES

    shape = {"ffn": 16384, "heads": 64, "kv_heads": 8, "head_dim": 128, "kernels_per_layer": 11}
    d = drafter_for("dspark", target_vocab=262144, layers=5, window=32768, shape=shape)
    assert d.kernels_per_layer == 11
    # A drafter built from the target's layers launches the target's kernels.
    assert (
        drafter_for("dspark", target_vocab=262144, shape=shape | {"ffn": 0}).kernels_per_layer == 0
    )

    spec = dict(_ERGO, speculative_num_tokens=6)
    own = project_spec(**spec)["extras"]["speculative_draft_ms"]
    target = ["speculative.dspark.kernels_per_layer=0"]
    borrowed = project_spec(**spec, model_overrides=target)["extras"]["speculative_draft_ms"]
    # Five dense layers of 11 kernels against the 10 a served target layer launches.
    occ = DECODE_OCCUPANCY_PROFILES["mi355x"] / 1e3
    assert own - borrowed == pytest.approx(5 * (11 - 10) * occ, rel=0.02)
    # Against the unfused target layer's 18 it is the dense layer that is cheaper.
    unfused = ["served_fusions=null"]
    own = project_spec(**spec, model_overrides=unfused)["extras"]["speculative_draft_ms"]
    borrowed = project_spec(**spec, model_overrides=unfused + target)["extras"][
        "speculative_draft_ms"
    ]
    assert borrowed - own == pytest.approx(5 * (18 - 11) * occ, rel=0.02)


def test_decode_step_is_within_a_tenth_of_inferencex_at_one_client():
    """InferenceX, MI355X, vLLM 2573ec59, TP8 + EP8, one AgentX client
    (2026-12-12): median TPOT 2.43 ms at the golden acceptance length 3.96, a
    9.62 ms verify step, at a 290K-token context of which 98% was cached."""
    r = project_spec(
        **dict(_ERGO, input_len=290457, output_len=1962),
        speculative_num_tokens=6,
        prefix_cache_hit_rate=0.98,
        max_num_batched_tokens=16384,
        extra_args=["--serving-engine", "vllm"],
    )
    assert r["decode_step_ms"] == pytest.approx(2.43 * 3.96, rel=0.10)
    # Before the served path was stated the same step projected at 12.9 ms.
    assert r["decode_step_ms"] < 10.5
