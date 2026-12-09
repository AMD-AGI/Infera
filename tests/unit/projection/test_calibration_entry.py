"""The calibration's model entry and its record of a Hyperloom session."""

import importlib
import sys
from pathlib import Path

import pytest

import infera.projection.calibration as calibration

# The calibration's modules import each other by name, as its command line runs them.
_HERE = str(Path(calibration.__file__).parent)
sys.path.insert(0, _HERE)
try:
    entry = importlib.import_module("entry")
    hyperloom_record = importlib.import_module("hyperloom_record")
finally:
    sys.path.remove(_HERE)

SGLANG = "--model-path /m/Qwen3-8B --chunked-prefill-size 16384"


def test_a_model_the_registry_does_not_name_gets_a_generated_entry():
    e = entry.entry_for(None, {"host": {"server_flags": SGLANG}}, {}, "qwen3_8B", "sglang")
    assert e["status"] == "generated"
    assert (e["preset"], e["engine"], e["patterns"]) == ("qwen3_8B", "sglang", "sglang-rocm")
    assert (e["step"], e["q_per_seq"]) == ("DECODE", 1)
    assert "act_and_mul" in e["pattern_overrides"]["elementwise"]
    assert e["sim_args"] == ["--des-exclusive-prefill"]


def test_mixed_chunks_keep_decodes_running_beside_a_prefill():
    flags = SGLANG + " --enable-mixed-chunk"
    e = entry.entry_for(None, {"host": {"server_flags": flags}}, {}, "qwen3_8B", "sglang")
    assert "--des-exclusive-prefill" not in e["sim_args"]


def test_a_speculating_launch_verifies_its_drafts():
    flags = SGLANG + " --speculative-algorithm EAGLE3 --speculative-num-steps 3"
    e = entry.entry_for(None, {"host": {"server_flags": flags}}, {}, "qwen3_8B", "sglang")
    assert (e["spec"], e["step"], e["q_per_seq"]) == ("eagle:3", "VERIFY", 4)


def test_the_registry_wins_where_it_names_the_model():
    registry = {"m": {"status": "verified", "preset": "p@ckpt", "engine": "vllm", "q_per_seq": 8}}
    e = entry.entry_for("m", {"host": {"server_flags": ""}}, registry, "ignored", "sglang")
    assert (e["status"], e["preset"], e["engine"], e["q_per_seq"]) == (
        "verified",
        "p@ckpt",
        "vllm",
        8,
    )


def test_an_unnamed_model_without_a_preset_is_refused():
    with pytest.raises(SystemExit, match="--preset and --engine"):
        entry.entry_for("unknown", {"host": {}}, {})


def test_the_record_keeps_the_served_flags_and_measures_per_gpu():
    launch = {
        "base": {
            "runner_owned": {"args": ["--port"]},
            "query": {"tp": 2, "isl": 1024, "osl": 1024, "board": "mi355x", "memory_mib": 294896},
            "model": {"id": "Qwen3-8B", "path": "/m/Qwen3-8B"},
        },
        "args": [
            {"flag": "--port", "values": [30000]},
            {"flag": "--mem-fraction-static", "values": [0.8]},
            {"flag": "--mem-fraction-static", "values": [0.9]},
            {"flag": "--enable-profile-cuda-graph", "values": []},
        ],
    }
    report = {
        "concurrency": 64,
        "fixed": {
            "total_token_throughput": 32000.0,
            "output_throughput": 16000.0,
            "ttft_p50_ms": 500,
        },
    }
    rec = hyperloom_record.record(report, launch, "bf16")
    assert rec["host"]["server_flags"] == "--mem-fraction-static 0.9"
    assert (rec["host"]["tp"], rec["host"]["hbm_gb"], rec["host"]["precision"]) == (2, 288, "bf16")
    assert rec["metrics"]["tput_per_gpu"] == 16000.0
    assert rec["metrics"]["output_tput_per_gpu"] == 8000.0
    assert rec["target"]["key"] == "c64_tput"


def test_a_round_without_a_fixed_length_throughput_is_refused():
    with pytest.raises(SystemExit, match="total_token_throughput"):
        hyperloom_record.record({"fixed": {}}, {"base": {}})
