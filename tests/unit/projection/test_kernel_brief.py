###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""The projection's ceiling and power brief for a kernel campaign, and how the campaign script carries them."""

from __future__ import annotations

import json
import os

import pytest

from infera.projection.core.projection.inference_projection import aklr_bridge as ab
from infera.projection.core.projection.power import kernel_brief as kb
from infera.projection.core.projection.power.specs import resolve_power_profile


def _target(m_values, n=5120, k=2880):
    return ab.Target(
        name=f"gemm_n{n}_k{k}",
        contract="gemm@1.0",
        op_dir="gemm",
        kind="gemm",
        dtype="bf16",
        var_axis="m",
        var_dim="m",
        const={"n": n, "k": k},
        const_dims={"n": n, "k": k},
        workloads=[ab.Workload(m, calls=100, est_us=10.0) for m in m_values],
    )


def _chars(m_values, cap_w=None):
    profile = resolve_power_profile("mi355x")
    return kb.characterize(
        ab.kernel_cases(_target(m_values)), profile, lambda dtype: 2500.0, 8000.0, cap_w
    )


def test_a_decode_gemm_is_memory_bound_under_the_cap():
    (c,) = _chars([64])
    assert c.bound == "memory" and c.regime == "memory"
    assert c.clock_fraction == pytest.approx(1.0)
    assert c.sustained_ms == pytest.approx(c.roofline_ms)
    assert kb.choose_objective([c]) == "edp"


def test_a_prefill_gemm_is_power_capped_and_slower_sustained():
    (c,) = _chars([16384])
    assert c.bound == "compute" and c.regime == kb.POWER_CAPPED
    assert c.power_ratio > 1.0 and c.clock_fraction < 1.0
    assert c.sustained_ms > c.roofline_ms
    assert kb.choose_objective([c]) == "sustained"


def test_a_fixed_cost_adds_to_the_ceiling_and_dilutes_the_activity():
    profile = resolve_power_profile("mi355x")
    cases = ab.kernel_cases(_target([64]))
    (bare,) = kb.characterize(cases, profile, lambda dtype: 2500.0, 8000.0)
    (fixed,) = kb.characterize(cases, profile, lambda dtype: 2500.0, 8000.0, fixed_us=1.5)
    assert fixed.roofline_ms == pytest.approx(bare.roofline_ms + 0.0015)
    assert fixed.bound == bare.bound == "memory"
    assert fixed.power_ratio < bare.power_ratio


def test_a_lower_cap_lowers_the_clock_and_raises_the_ceiling():
    (tbp,) = _chars([16384])
    (low,) = _chars([16384], cap_w=1000.0)
    assert low.clock_fraction < tbp.clock_fraction
    assert low.sustained_ms > tbp.sustained_ms


def test_documents_carry_the_objective_and_its_units():
    chars = _chars([64, 16384])
    ceiling = kb.ceiling_document(chars, "energy", "test")
    assert ceiling["objective"] == "energy" and ceiling["units"] == "mJ"
    assert set(ceiling["cases"]) == {"m=64", "m=16384"}
    assert all(v > 0 for v in ceiling["cases"].values())
    brief = kb.power_brief_document(chars, "sustained", cap_w=1400.0, gpu="mi355x", source="test")
    assert brief["cases"]["m=16384"]["regime"] == kb.POWER_CAPPED
    assert brief["cases"]["m=64"]["regime"] == "memory"


def test_the_campaign_passes_the_model_guidance_instead_of_the_analyst(tmp_path):
    script = ab.campaign_script(
        _target([64]),
        aklr_root="/aklr",
        schema_path="/aklr/s.json",
        run_dir=str(tmp_path),
        hours=1.0,
        model="m",
        ceiling_report="/g/performance_ceiling.json",
        power_brief="/g/power_brief.json",
    )
    assert "--ceiling-report /g/performance_ceiling.json" in script
    assert "--roofline-ceiling" not in script
    assert "--power-brief /g/power_brief.json --baseline-json ''" in script


def test_write_guidance_writes_what_kernelforge_reads(tmp_path):
    docs = ab.guidance(
        _target([64, 16384]), {"gpu_arch": "mi355x", "peak_hbm_gbps": 8000}, gpu="mi355x"
    )
    run_dir = tmp_path / "run"
    paths = ab.write_guidance(str(run_dir), docs, power=True)
    ceiling = json.loads(open(paths["ceiling_report"]).read())
    brief = json.loads(open(paths["power_brief"]).read())
    assert ceiling["objective"] == brief["objective"] == docs["objective"]
    assert os.path.isfile(
        os.path.join(ab.guidance_dir(str(run_dir)), "performance_ceiling_analysis.md")
    )
    assert not run_dir.exists()
