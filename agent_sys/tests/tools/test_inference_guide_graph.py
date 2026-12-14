"""Check public Inference Wiki lookups from the repository checkout."""

import subprocess
import sys
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[2] / "inference_wiki"


def lookup(tool: str, *arguments: str) -> str:
    result = subprocess.run(
        [sys.executable, "-B", str(GUIDE / "utils" / tool), *arguments],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def test_deepseek_evidence_uses_its_measured_engine_and_bench_boundary():
    model = "model:deepseek-v4-1-flash"
    sources = lookup("route.py", "sources", model, "engine:sglang")
    wrong_engine = lookup("route.py", "sources", model, "engine:vllm")
    for source in (
        "dsv41-calibprof-c320-decode",
        "dsv41-gemm-retune-nightly",
        "pdx-router-prefill-affinity",
    ):
        assert f"{source}\t" in sources
        assert f"{source}\t" not in wrong_engine

    decisions = lookup("route.py", "decide", model, "engine:sglang")
    assert "dsv41-gemm-dispatch-after-tuning\t" in decisions
    assert "dsv41-preserve-real-routing-in-worksets\t" in decisions
    readout = lookup("route.py", "show", "dsv41-gemm-dispatch-after-tuning")
    assert "W32X32 JSON" in readout
    assert "The archived CSV was inert" in readout
    assert "was rejected before a serving A/B" in readout


def test_evidence_lookup_names_held_and_inherited_sources():
    held = lookup("route.py", "show", "muse-tp8-kv-topology")
    assert "Reference: held" in held
    assert "muse-evidence-index.md#sglang" in held
    assert "GLM PD scores" not in held

    inherited = lookup("route.py", "show", "shape-tp-width")
    assert "Reference: inherited from deployment-shape" in inherited
    assert "inference_wiki/handoffs/deployment-shape/README.md" in inherited

    miscellaneous = lookup("route.py", "show", "tools")
    assert "inference_wiki/handoffs/misc/README.md" in miscellaneous

    skill = lookup("route.py", "show", "experiment-result-packup")
    assert "Reference: bundled skill" in skill
    assert "tools/skill/experiment-result-packup/SKILL.md" in skill
    assert "GLM PD scores" not in skill

    links = lookup("route.py", "neighbors", "muse-calibprof-tp4-c40-v180p1")
    assert "\textends\tkernel-profiling-graphs\t" in links
    assert "\tmeasures\tcase-muse-agentx-colocated\t" in links


def test_recorded_paths_use_aggregated_scope_and_source_id_lookup():
    by_scope = lookup("paths.py", "list", "--tag", "scope:aggregated")
    by_layout = lookup("paths.py", "list", "--tag", "layout:aggregated")
    assert "Aggregated (non-PD) TP4+DPA4" in by_scope
    assert by_scope == by_layout

    dcp_pack = lookup("paths.py", "list", "dcp-pack-fix", "--topic", "kv-transfer")
    assert "DCP pack fix" in dcp_pack
    assert "Fan-out rails for a DCP decode" not in dcp_pack


def test_graph_keeps_direct_evidence_tags_and_separates_layouts():
    glm = "model:glm-5-2"
    sglang = lookup("route.py", "sources", glm, "engine:sglang")
    assert "tool-inprocess-step-bench\t" in sglang
    assert "workset-glm52-decode\t" in sglang
    assert "glm52-public-vllm-p4d4\t" not in sglang

    aggregate = lookup("route.py", "sources", glm, "scope:aggregated")
    disaggregated = lookup("route.py", "sources", glm, "scope:di")
    assert "shape-pd-vs-aggregated\t" in aggregate and "shape-pd-vs-aggregated\t" in disaggregated
    assert "prefill-delayer-agg\t" in aggregate and "prefill-delayer-agg\t" not in disaggregated

    muse = lookup("route.py", "sources", "scope:aggregated", "engine:vllm", "workload:agentic")
    assert "muse-vllm-exact-prefill\t" in muse
    assert "case-muse-agentx-vllm\t" in muse


def test_paths_search_the_measured_engine_and_compound_architecture():
    atom = lookup("paths.py", "list", "ATOM recipe analysis", "--tag", "engine:atom")
    sglang = lookup("paths.py", "list", "ATOM recipe analysis", "--tag", "engine:sglang")
    assert "DCP decode patches" in atom and "DCP decode patches" not in sglang
    assert "MLA absorbed-bmm per-M Triton configs" in sglang
    assert "MLA absorbed-bmm per-M Triton configs" not in atom

    combined = lookup("paths.py", "list", "--tag", "arch:dsa", "--tag", "arch:mtp")
    assert "index_share_for_mtp_iteration=true" in combined
    assert "Decode HiCache, FP4 KV, page size" in combined


def test_wiki_tagging_finds_canonical_handoffs_and_task_pages():
    handoffs = lookup("find.py", "agent_sys_type:handoff", "main_propose:inprocess")
    assert "handoffs/tool-inprocess-step-bench/README.md" in handoffs

    workflows = lookup("find.py", "agent_sys_type:task", "main_propose:kernel-forge")
    assert "workflows/dsv41-c320-decode-kernels/README.md" in workflows

    decisions = lookup("route.py", "decide", "main_propose:analysis")
    assert "decode-kv-or-step-rate\t" in decisions
    paths = lookup("paths.py", "list", "--tag", "main_propose:analysis", "dcp-pack-fix")
    assert "DCP pack fix" in paths
