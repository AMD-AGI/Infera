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
