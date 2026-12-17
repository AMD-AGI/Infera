###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""A list of techniques is a file the user names, and each gets an estimate on a point.

A technique names the kernels it acts on (or a setting) and the one mechanism it
is modelled by. The directions tool projects the point once per technique's
kernels and mechanism and reads the list off those projections; here the replays
are stubbed, so what is checked is what is asked for and how the answers are read.
"""

from __future__ import annotations

import difflib
import json
import os
from pathlib import Path

import pytest
import yaml

from infera.projection.core.projection.inference_projection import directions as D
from infera.projection.core.projection.inference_projection import pareto as P
from infera.projection.core.projection.inference_projection import techniques as T

from .test_directions import CAL, E2E, REPORT, _fake_run, _row

M = "e2e_per_token_p90_band_ms"


EXAMPLE = str(Path(T.__file__).resolve().parents[3] / "examples" / "techniques.example.yaml")


def test_no_list_is_built_in_and_the_user_names_one(tmp_path, monkeypatch):
    # Nothing is shipped beside the tool: without a file there is nothing to price, and it says so.
    here = os.path.dirname(os.path.abspath(T.__file__))
    assert not [f for f in os.listdir(here) if f.endswith((".yaml", ".yml"))]
    assert not hasattr(T, "BUILTIN")
    monkeypatch.delenv(T.ENV, raising=False)
    with pytest.raises(ValueError, match="no list of techniques: name a YAML file"):
        T.load()
    with pytest.raises(ValueError, match="no list of techniques"):
        T.record({"id": "a"})
    with pytest.raises(SystemExit, match="no list of techniques"):
        T.main(["check"])
    with pytest.raises(OSError):
        T.load([str(tmp_path / "missing.yaml")])
    # A file of any name, at any path; several are one list, and the environment can name them.
    one, two = tmp_path / "mine.yml", tmp_path / "sub" / "more techniques.txt"
    two.parent.mkdir()
    one.write_text(
        yaml.safe_dump({"families": LIST["families"], "techniques": LIST["techniques"][:3]})
    )
    two.write_text(yaml.safe_dump({"techniques": LIST["techniques"][3:5]}))
    reg = T.load([str(one), str(two)])
    assert reg["files"] == [str(one), str(two)]
    assert [t["id"] for t in reg["techniques"]] == [
        "tiles",
        "tuned",
        "one_kernel",
        "folded",
        "hidden",
    ]
    monkeypatch.setenv(T.ENV, os.pathsep.join([str(one), str(two)]))
    assert T.load() == reg and T.main(["check"]) == 0
    with pytest.raises(ValueError, match="name the one list file"):
        T.record({"id": "tiles"}, how="another way")
    # A file that lists nothing, or is not a list, says so.
    empty = tmp_path / "empty.yaml"
    empty.write_text("")
    with pytest.raises(ValueError, match="expected a mapping with techniques"):
        T.load([str(empty)])
    empty.write_text("families: {}\n")
    with pytest.raises(ValueError, match="no technique is listed"):
        T.load([str(empty)])
    empty.write_text("techniques: {a: 1}\n")
    with pytest.raises(ValueError, match="techniques is a list"):
        T.load([str(empty)])
    empty.write_text("techniques: [\n")
    with pytest.raises(ValueError, match="not YAML"):
        T.load([str(empty)])


def test_the_example_list_holds_together_and_shows_every_mechanism():
    reg = T.load([EXAMPLE])
    assert not T.validate(reg)
    # Every technique is modelled by exactly one mechanism, on kernels the list names.
    for t in reg["techniques"]:
        assert len(t["effect"]) == 1 and set(t["effect"]) <= set(T.EFFECTS), t["id"]
        assert set(t["acts_on"]) <= set(reg["families"])
        assert t["acts_on"] or "setting" in t["effect"]
    assert {next(iter(t["effect"])) for t in reg["techniques"]} == set(T.EFFECTS)
    assert {T.kind_of(t) for t in reg["techniques"]} == set(T.KINDS)
    # The techniques are the file's last key: that is where new ones are added.
    text = open(EXAMPLE).read()
    assert [ln.split(":")[0] for ln in text.splitlines() if ln[:1].isalpha()][-1] == "techniques"
    # On a point: the kernels it names are found, and one named outright needs no family.
    variants, priced, left = T.plan(
        reg, REPORT, calibrated=True, settings={"running_cap.x2": "running_cap.16"}
    )
    assert {v.id for v in variants} == {
        "tech.expert_gemm.x0.9",
        "tech.dense_gemm.body",
        "tech.norm.fuse",
        "tech.collective.overlap",
        "tech.allreduce_half_bytes_kernels.bytes0.5",
    }
    assert {t["id"] for t in left} == {"prefix_cache_keeps_all"}


def test_a_list_can_be_written_plainly(tmp_path):
    # Just the techniques: an effect beside the id, kernels named outright, a name for an id.
    path = tmp_path / "plain.yaml"
    path.write_text(
        "- name: head\n"
        "  kernels: lm_head\n"
        "  scale: 0.5\n"
        '- {id: projections, kernels: ["engine:attn_*", {kinds: gemm, op: "idx_*"}], to: body}\n'
        "- title: Norms folded away\n"
        "  kernels: [rmsnorm]\n"
        "  fuse: true\n"
        "  owner: someone  # a key the tool does not know is left alone\n"
        "- {id: cap, setting: running_cap.x2, tier: config}\n"
        "- {id: nothing_here, kernels: ['engine:no_such_*'], overlap: true}\n"
    )
    reg = T.load([str(path)])
    by = {t["id"]: t for t in reg["techniques"]}
    assert list(by) == ["head", "projections", "norms_folded_away", "cap", "nothing_here"]
    assert by["head"]["effect"] == {"scale": 0.5} and by["head"]["acts_on"] == ["head_kernels"]
    assert by["norms_folded_away"]["title"] == "Norms folded away"
    assert reg["families"]["projections_kernels"] == {
        "title": "engine:attn_*",
        "match": [{"ops": ["attn_*"], "pools": ["engine"]}, {"kinds": ["gemm"], "ops": ["idx_*"]}],
    }
    variants, priced, left = T.plan(
        reg, REPORT, calibrated=True, settings={"running_cap.x2": "running_cap.16"}
    )
    ops = {v.id: v.extra[v.extra.index("--ceiling-levers") + 3] for v in variants}
    assert ops == {
        "tech.head_kernels.x0.5": "engine/draft:lm_head",
        "tech.projections_kernels.body": "engine:attn_o,engine:idx_q",
        "tech.norms_folded_away_kernels.fuse": "engine:rmsnorm",
    }
    assert {t["id"] for t in priced} == {"head", "projections", "norms_folded_away", "cap"}
    assert [(t["id"], t["why"]) for t in left] == [
        ("nothing_here", "the point runs none of the kernels it acts on (engine:no_such_*)")
    ]
    # A family is read however its matchers are written: one of them, flat, a pattern alone.
    path.write_text(
        "families:\n"
        "  a: {title: A, match: {kinds: gemm, ops: 'moe_*'}}\n"
        "  b: {kind: norm}\n"
        "  c: [{ops: [rope]}, {ops: tp_allreduce}]\n"
        "techniques:\n"
        "  - {id: x, acts_on: [a, b, c], scale: 0.9}\n"
    )
    fams = T.load([str(path)])["families"]
    assert fams["a"] == {"title": "A", "match": [{"kinds": ["gemm"], "ops": ["moe_*"]}]}
    assert fams["b"] == {"match": [{"kinds": ["norm"]}]}
    assert [T.on_report(fams[n], REPORT)["ops"] for n in "abc"] == [
        ("engine:moe_gate_up",),
        ("engine:rmsnorm",),
        ("engine:rope", "engine:tp_allreduce"),
    ]
    # A field of a kernel's calls, named outright.
    assert T._named("engine:attn_decode@window=0") == {
        "ops": ["attn_decode"],
        "pools": ["engine"],
        "where": {"window": "0"},
    }


def test_a_list_that_does_not_hold_together_says_why(tmp_path):
    bad = {
        "families": {"gemm": {"match": [{"kinds": ["gemm"]}]}, "odd": {"match": []}},
        "techniques": [
            {"id": "a", "acts_on": ["gemm"], "effect": {"scale": 2}},
            {"id": "a", "acts_on": ["nope"], "effect": {"fuse": True}},
            {"id": "b", "tier": "magic", "effect": {"to": "peak"}, "needs": ["luck"]},
            {"id": "c", "acts_on": ["gemm"], "effect": {"scale": 0.5, "to": "body"}},
            {"id": "d", "acts_on": ["gemm"]},
            {"id": "e", "acts_on": ["gemm"], "effect": {"bytes": 0.5}, "bound": True},
            {"id": "f", "acts_on": ["gemm"], "effect": {"overlap": True}, "used": [{"cell": "x"}]},
        ],
    }
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))
    with pytest.raises(ValueError) as exc:
        T.load([str(path)])
    said = str(exc.value)
    for part in (
        "family odd: needs a list of matchers",
        "a: scale 2 is not a fraction",
        "a: listed twice",
        "a: acts on nope",
        "b: tier 'magic'",
        "b: needs luck",
        "b: to 'peak'",
        "b: acts on no kernel family and changes no setting",
        "c: effect is one of scale, to, fuse, overlap, bytes, setting",
        "d: is not modelled",
        "e: bound is for a setting at its limit",
        "f: a bench (used) needs the cell and the gain measured there",
    ):
        assert part in said, part


LIST = {
    "families": {
        "moe_gemm": {"title": "expert GEMMs", "match": [{"kinds": ["gemm"], "ops": ["moe_*"]}]},
        "dense_gemm": {
            "title": "dense GEMMs",
            "match": [{"kinds": ["gemm"], "not_ops": ["moe_*", "idx_*"]}],
        },
        "norm": {"title": "norms", "match": [{"kinds": ["norm"]}]},
        "collective": {"title": "collectives", "match": [{"kinds": ["collective"]}]},
        "elementwise": {"title": "element-wise ops", "match": [{"kinds": ["elementwise"]}]},
        "linear_attention": {"title": "linear attention", "match": [{"kinds": ["linear_attention"]}]},
    },
    "techniques": [
        {"id": "tiles", "acts_on": ["moe_gemm"], "effect": {"scale": 0.76},
         "evidence": "expert call -24%", "check": "rows per expert",
         "how": ["sort the tokens by expert", "leave an empty block early"]},
        {"id": "tuned", "acts_on": ["dense_gemm"], "effect": {"to": "body"}},
        {"id": "one_kernel", "acts_on": ["dense_gemm", "moe_gemm"], "effect": {"to": "estimate"}},
        {"id": "folded", "acts_on": ["norm"], "effect": {"fuse": True}},
        {"id": "hidden", "acts_on": ["collective"], "effect": {"overlap": True}},
        {"id": "narrow", "acts_on": ["collective"], "effect": {"bytes": 0.5}},
        {"id": "narrow_too", "acts_on": ["collective"], "effect": {"bytes": 0.5}},
        {"id": "cap", "tier": "config", "effect": {"setting": "running_cap.x2"},
         "used": [
             {"cell": "a", "simulated_pct": 20.0, "measured_pct": 10.0},
             {"cell": "b", "simulated_pct": 20.0, "measured_pct": -4.0, "kept": False},
             {"cell": "c", "simulated_pct": 10.0, "measured_pct": 9.0},
         ]},
        {"id": "caps", "tier": "config", "effect": {"setting": "running_cap.*"}},
        {"id": "keep", "tier": "framework", "bound": True,
         "effect": {"setting": "prefix_cache.keep_all"}},
        {"id": "gap", "tier": "framework", "bound": True, "effect": {"setting": "step_gap.launch"}},
        {"id": "dcp", "tier": "config", "needs": ["context_parallel"],
         "effect": {"setting": "layout.dcp_off"}},
        {"id": "rope", "acts_on": ["elementwise"], "effect": {"to": "body"}},
        {"id": "kda", "acts_on": ["linear_attention"], "effect": {"scale": 0.5}},
    ],
}  # fmt: skip


def _list_file(tmp_path, doc=LIST):
    """A list file written the way `record` adds to one: the techniques last, an entry a block."""
    path = tmp_path / "list.yaml"
    blocks = [T._emit(t, "  ") for t in doc["techniques"]]
    path.write_text(
        yaml.safe_dump({"families": doc["families"]}) + "techniques:\n" + "\n".join(blocks) + "\n"
    )
    assert yaml.safe_load(path.read_text())["techniques"] == doc["techniques"]
    return path


FAMILIES = """
families:
  moe_gemm: {match: [{kinds: [gemm], ops: [moe_gate_up, moe_down, "moe_latent_*"]}]}
  dense_gemm: {match: [{kinds: [gemm], not_ops: [moe_gate_up, moe_down, "moe_latent_*", "idx_*"]}]}
  projection_gemm: {match: [{kinds: [gemm], ops: ["attn_*", "kda_*"]}]}
  indexer: {match: [{kinds: [indexer]}, {kinds: [gemm], ops: ["idx_*"]}]}
  attention: {match: [{kinds: [attention]}]}
  attention_full: {match: [{kinds: [attention], ops: ["attn_decode*"], where: {window: "0"}}]}
  attention_window: {match: [{kinds: [attention], where: {window: "!0"}}]}
  allreduce: {match: [{kinds: [collective], ops: ["*allreduce*"]}]}
  context_exchange: {match: [{kinds: [collective], ops: ["dcp_*"]}]}
  norm: {match: [{kinds: [norm]}]}
  moe_routing: {match: [{kinds: [moe], not_ops: ["*silu_and_mul"]}]}
  rotation: {match: [{ops: [rope]}]}
techniques:
  - {id: any, acts_on: [norm], effect: {fuse: true}}
"""


def test_a_family_is_the_kernels_of_a_report_it_names(tmp_path):
    path = tmp_path / "families.yaml"
    path.write_text(FAMILIES)
    reg = T.load([str(path)])
    report = {
        "steps": 10,
        "kernels": [
            *REPORT["kernels"],
            {**_row("engine", "attention", "attn_decode", 100, 50.0, 30.0, 20.0), "window": 0},
            {**_row("engine", "attention", "attn_decode", 100, 30.0, 20.0, 10.0), "window": 2048},
        ],
    }
    on = {name: T.on_report(f, report) for name, f in reg["families"].items()}
    assert on["moe_gemm"]["ops"] == ("engine:moe_gate_up",)
    # The dense GEMMs are the GEMMs that are not the experts' or the indexer's, the drafter's too.
    assert on["dense_gemm"]["ops"] == ("engine/draft:lm_head", "engine:attn_o")
    assert on["projection_gemm"]["ops"] == ("engine:attn_o",)
    assert on["indexer"]["ops"] == ("engine:idx_q", "engine:indexer_topk")
    assert on["attention"]["ops"] == ("engine:attn_decode",)
    assert on["attention_full"]["ops"] == ("engine:attn_decode@window=0",)
    assert on["attention_window"]["ops"] == ("engine:attn_decode@window=!0",)
    assert on["attention_full"]["today_ms"] == pytest.approx(0.5)
    assert on["attention_window"]["today_ms"] == pytest.approx(0.3)
    assert on["allreduce"]["ops"] == ("engine:tp_allreduce",) and not on["context_exchange"]["ops"]
    assert on["rotation"]["ops"] == ("engine:rope",) and on["moe_routing"]["ops"]
    # The engine's own kernels are no family's, and count in the step all the same.
    total = sum(r["est_us"] * r["calls"] for r in report["kernels"]) / 1000.0
    assert on["norm"]["share_pct"] == pytest.approx(100.0 * 9.6 / total)
    assert not any("engine_fill" in op for f in on.values() for op in f["ops"])


def test_each_technique_is_one_projection_of_its_kernels_and_mechanism(tmp_path):
    reg = T.load([str(_list_file(tmp_path))])
    settings = {
        "running_cap.x2": "running_cap.16",
        "running_cap.x4": "running_cap.32",
        "prefix_cache.keep_all": "prefix_cache.keep_all",
        "step_gap.launch": "step_gap.launch",
    }
    variants, priced, left = T.plan(reg, REPORT, calibrated=True, settings=settings)
    by = {v.id: v for v in variants}
    # Two techniques that do the same to the same kernels share a projection.
    assert set(by) == {
        "tech.moe_gemm.x0.76",
        "tech.dense_gemm.body",
        "tech.dense_gemm+moe_gemm.estimate",
        "tech.norm.fuse",
        "tech.collective.overlap",
        "tech.collective.bytes0.5",
    }
    head = ("--bound", "ceiling", "--ceiling-levers")
    assert by["tech.moe_gemm.x0.76"].extra == (
        *head, "kernel", "--ceiling-kernel-ops", "engine:moe_gate_up",
        "--ceiling-kernel-target", "scale", "--ceiling-kernel-scale", "0.76",
    )  # fmt: skip
    assert by["tech.dense_gemm.body"].extra == (
        *head, "kernel", "--ceiling-kernel-ops", "engine/draft:lm_head,engine:attn_o",
        "--ceiling-kernel-target", "body",
    )  # fmt: skip
    # A technique on several families is one projection of all their kernels.
    assert by["tech.dense_gemm+moe_gemm.estimate"].extra == (
        *head, "kernel", "--ceiling-kernel-ops",
        "engine/draft:lm_head,engine:attn_o,engine:moe_gate_up",
        "--ceiling-kernel-target", "estimate",
    )  # fmt: skip
    assert by["tech.norm.fuse"].extra == (*head, "fusion", "--ceiling-fused-ops", "engine:rmsnorm")
    assert by["tech.collective.overlap"].extra == (
        *head, "overlap", "--ceiling-overlap-ops", "engine:tp_allreduce",
    )  # fmt: skip
    assert by["tech.collective.bytes0.5"].extra == (
        *head, "kernel", "--ceiling-kernel-ops", "engine:tp_allreduce",
        "--ceiling-kernel-target", "bytes", "--ceiling-kernel-scale", "0.5",
    )  # fmt: skip
    assert all(v.group == "technique" for v in variants)
    got = {t["id"]: t for t in priced}
    assert set(got) == {
        "tiles", "tuned", "one_kernel", "folded", "hidden", "narrow", "narrow_too",
        "cap", "caps", "keep", "gap",
    }  # fmt: skip
    kinds = {i: t["kind"] for i, t in got.items()}
    assert kinds == {
        "tiles": "measured_effect", "tuned": "estimate", "one_kernel": "estimate",
        "folded": "restructure", "hidden": "restructure", "narrow": "bytes",
        "narrow_too": "bytes", "cap": "setting", "caps": "setting", "keep": "bound", "gap": "bound",
    }  # fmt: skip
    assert got["tiles"]["how"] == ["sort the tokens by expert", "leave an empty block early"]
    assert got["tiles"]["on"][0]["variant"] == "tech.moe_gemm.x0.76"
    assert got["one_kernel"]["on"][0]["title"] == "dense GEMMs, expert GEMMs"
    assert got["cap"]["on"] == [{"setting": "running_cap.x2", "variant": "running_cap.16"}]
    # A pattern names every change of the setting the point has.
    assert [c["variant"] for c in got["caps"]["on"]] == ["running_cap.16", "running_cap.32"]
    why = {t["id"]: t["why"] for t in left}
    assert set(why) == {"dcp", "rope", "kda"}
    assert why["dcp"] == "the point has no context parallel"
    assert why["rope"].startswith("too little of the step to move it: element-wise ops")
    assert why["kda"] == "the point runs none of the kernels it acts on (linear attention)"

    # With the peak bounds a technique that makes kernels faster also says what they give
    # at a fraction of datasheet peak: what is left where the stack runs them at their
    # estimate already, and a check on an effect measured elsewhere.
    variants, priced, _ = T.plan(reg, REPORT, calibrated=True, peak=True, settings=settings)
    more = {v.id: v for v in variants if v.id not in by}
    assert set(more) == {
        "tech.dense_gemm.reach",
        "tech.dense_gemm+moe_gemm.reach",
        "tech.moe_gemm.reach",
    }
    assert more["tech.dense_gemm.reach"].extra == (
        *head, "kernel", "--ceiling-kernel-ops", "engine/draft:lm_head,engine:attn_o",
        "--ceiling-kernel-efficiency", "0.85",
    )  # fmt: skip
    got = {t["id"]: t for t in priced}
    assert got["tuned"]["on"][0]["peak_variant"] == "tech.dense_gemm.reach"
    assert got["tiles"]["on"][0]["peak_variant"] == "tech.moe_gemm.reach"
    assert "peak_variant" not in got["folded"]["on"][0]

    # Without a calibration the kernels are at their estimate already: a technique that
    # takes them there has nothing to estimate. A setting the run did not change says so.
    variants, priced, left = T.plan(reg, REPORT, calibrated=False, settings={})
    assert {v.id for v in variants} == {
        "tech.moe_gemm.x0.76",
        "tech.norm.fuse",
        "tech.collective.overlap",
        "tech.collective.bytes0.5",
    }
    why = {t["id"]: t["why"] for t in left}
    assert (
        "no --kernel-calibration" in why["tuned"] and "no --kernel-calibration" in why["one_kernel"]
    )
    assert why["cap"].startswith("the point has no such setting to change")


TECH_E2E = {
    **E2E,
    "tech.moe_gemm.x0.76": 93.0,
    "tech.dense_gemm.body": 96.0,
    "tech.dense_gemm+moe_gemm.estimate": 95.0,
    "tech.norm.fuse": 97.0,
    "tech.collective.overlap": 98.0,
    "tech.collective.bytes0.5": 99.6,
    "tech.dense_gemm.reach": 94.0,
    "tech.dense_gemm+moe_gemm.reach": 95.5,
    "tech.moe_gemm.reach": 97.0,
}


def test_the_tool_estimates_every_technique_on_its_point(tmp_path, monkeypatch):
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps(CAL))
    monkeypatch.setattr(P, "run", _fake_run(TECH_E2E))
    monkeypatch.setenv("INFERASIM_PARETO_POINT_LOGS", str(tmp_path / "logs"))
    out = tmp_path / "out"
    head = [
        "--model", "glm5@GLM", "--engine", "sglang", "--parallelism", "tp8ep8", "--concurrency", "8",
        "--scenario", "8k/1k", "--spec", "eagle3:3", "--step-budget", "16384", "--jobs", "1",
        "--out-dir", str(out), "--techniques", str(_list_file(tmp_path)),
    ]  # fmt: skip
    tail = [
        "--", "--max-num-seqs", "8", "--speculative-acceptance-length", "2.5",
        "--kernel-calibration", str(cal),
    ]  # fmt: skip
    assert D.main([*head, *tail]) == 0
    doc = json.loads((out / "directions.json").read_text())
    assert doc["technique_list"] == {
        "files": [str(tmp_path / "list.yaml")],
        "count": 14,
        "outcomes": False,
    }
    ranked = doc["techniques"]
    # Ranked by the gain of each: the order to try them in.
    assert [(e["rank"], e["id"]) for e in ranked] == [
        (1, "gap"),
        (2, "caps"),
        (3, "cap"),
        (4, "tiles"),
        (5, "one_kernel"),
        (6, "tuned"),
        (7, "folded"),
        (8, "hidden"),
    ]
    by = {e["id"]: e for e in ranked}
    assert by["gap"]["gain_pct"][M] == pytest.approx(66.67) and by["gap"]["kind"] == "bound"
    assert by["cap"]["gain_pct"][M] == 25.0 and by["cap"]["where"] == "running_cap.x2"
    assert "outcomes" not in by["cap"]
    # A pattern is read at the best of the changes it names, and keeps the others.
    assert by["caps"]["where"] == "running_cap.x4"
    assert by["caps"]["gain_pct"][M] == pytest.approx(26.58)
    assert [c["setting"] for c in by["caps"]["on"]][:2] == ["running_cap.x4", "running_cap.x2"]
    assert (
        by["tiles"]["gain_pct"][M] == pytest.approx(7.53) and by["tiles"]["where"] == "expert GEMMs"
    )
    assert by["tiles"]["basis"] == T.KINDS["measured_effect"] and by["tiles"]["evidence"]
    assert by["one_kernel"]["gain_pct"][M] == pytest.approx(5.26)
    assert by["tuned"]["gain_pct"][M] == pytest.approx(4.17) and "at_peak_pct" not in by["tuned"]
    assert by["folded"]["gain_pct"][M] == pytest.approx(3.09)
    assert by["hidden"]["gain_pct"][M] == pytest.approx(2.04)
    # Estimated all the same, under what is worth ranking; and what the point lacks is said.
    flat = {e["id"]: e["gain_pct"][M] for e in doc["techniques_no_gain"]}
    assert flat == {
        "narrow": pytest.approx(0.4),
        "narrow_too": pytest.approx(0.4),
        "keep": 0.0,
    }
    assert {e["id"] for e in doc["techniques_not_priced"]} == {"dcp", "rope", "kda"}
    # Every technique of the list is in exactly one of the three.
    seen = [
        e["id"]
        for part in ("techniques", "techniques_no_gain", "techniques_not_priced")
        for e in doc[part]
    ]
    assert sorted(seen) == sorted(t["id"] for t in LIST["techniques"])
    # The technique projections are the list's: the directions are what they were without it.
    assert not any(d["group"] == "technique" for d in doc["directions"] + doc["no_gain"])
    page = (out / "directions.md").read_text()
    assert "## Techniques, each estimated on this point" in page
    assert "| 4 | tiles (`tiles`) | kernel | expert GEMMs | +7.5% |" in page
    assert "- `tiles` (check: rows per expert)\n  - sort the tokens by expert" in page
    assert "the best of running_cap.x4 +26.6%, running_cap.x2 +25.0%" in page
    assert "Nothing to estimate on this point:" in page
    assert "The techniques of the list given (14)" in page

    # What campaigns measured is read only when asked for, and then says what to expect.
    # With --peak-bounds a faster kernel also carries what it gives at a fraction of
    # datasheet peak; the order is the estimates'.
    assert D.main([*head, "--technique-outcomes", "--peak-bounds", *tail]) == 0
    doc = json.loads((out / "directions.json").read_text())
    by = {e["id"]: e for e in doc["techniques"]}
    assert by["tuned"]["at_peak_pct"][M] == pytest.approx(6.38)
    assert by["tuned"]["at_peak"] == "at 85% of datasheet peak, plus a launch"
    assert by["one_kernel"]["at_peak_pct"][M] == pytest.approx(4.71)
    assert "above_peak" not in by["tuned"] and "above_peak" not in by["one_kernel"]
    # An effect measured elsewhere that asks for more than that here is flagged.
    assert by["tiles"]["at_peak_pct"][M] == pytest.approx(3.09) and by["tiles"]["above_peak"]
    assert "at_peak_pct" not in by["folded"] and "at_peak_pct" not in by["cap"]
    assert [e["id"] for e in doc["techniques"]][3:6] == ["tiles", "one_kernel", "tuned"]
    page = (out / "directions.md").read_text()
    assert "| at 85% of datasheet peak, plus a launch: +6.4% |" in page
    assert (
        "more than its kernels give at 85% of datasheet peak, plus a launch (+3.1%): "
        "check the effect on this stack first" in page
    )
    cap = by["cap"]
    assert cap["outcomes"] == {"benches": 3, "kept": 2, "reach": 0.5, "expected_pct": 12.5}
    assert cap["gain_pct"][M] == 25.0  # the simulated gain is not touched
    assert doc["technique_list"]["outcomes"] is True
    assert "built 3 time(s), kept 2" in (out / "directions.md").read_text()


def test_a_technique_that_was_used_is_recorded_in_its_list_file(tmp_path):
    path = _list_file(tmp_path)
    before = path.read_text()
    # A technique the list does not have has to say what it is, and has to be modelled.
    with pytest.raises(ValueError, match="say what is changed"):
        T.record({"id": "numa_bind"}, str(path))
    with pytest.raises(ValueError, match="numa_bind: is not modelled"):
        T.record({"id": "numa_bind", "title": "Bind the workers"}, str(path))
    with pytest.raises(ValueError, match="an id is"):
        T.record({"id": "NUMA bind", "title": "Bind the workers"}, str(path))
    with pytest.raises(ValueError, match="an outcome needs the cell"):
        T.record({"id": "cap"}, str(path), {"measured_pct": 3.0})
    assert path.read_text() == before and not (tmp_path / "list.yaml.add").exists()

    said = T.record(
        {
            "id": "numa_bind",
            "title": "Host: bind each worker to its GPU's node",
            "tier": "config",
            "effect": {"setting": "host_time.none"},
            "bound": True,
            "check": "the workers' CPU affinity",
        },
        str(path),
        {"cell": "kimi/c1", "simulated_pct": 5.0, "measured_pct": 2.5, "by": "run 7, iteration 13"},
        how="numactl each worker onto its GPU's NUMA node",
    )
    assert said["added"] and said["outcome"]["measured_pct"] == 2.5
    text = path.read_text()
    assert text.startswith(before)  # nothing that was there is rewritten
    reg = T.load([str(path)])
    new = reg["techniques"][-1]
    assert new["id"] == "numa_bind" and new["bound"] and new["tier"] == "config"
    assert new["effect"] == {"setting": "host_time.none"}
    assert new["how"] == ["numactl each worker onto its GPU's NUMA node"]
    assert new["used"] == [
        {"cell": "kimi/c1", "simulated_pct": 5.0, "measured_pct": 2.5, "by": "run 7, iteration 13"}
    ]

    # A listed technique keeps every line it has: a new way and the bench are added to it.
    was = {t["id"]: t for t in reg["techniques"]}
    said = T.record(
        {"id": "tiles", "title": "ignored: the list has it"},
        str(path),
        {"cell": "glm/c8", "measured_pct": -1.5, "kept": False},
        how="pad each expert's rows to the tile's M",
    )
    assert not said["added"] and said["outcome"] == {
        "cell": "glm/c8",
        "measured_pct": -1.5,
        "kept": False,
    }
    reg = T.load([str(path)])
    now = {t["id"]: t for t in reg["techniques"]}
    assert now["tiles"]["how"] == [*was["tiles"]["how"], "pad each expert's rows to the tile's M"]
    assert now["tiles"]["used"] == [{"cell": "glm/c8", "measured_pct": -1.5, "kept": False}]
    assert {i: t for i, t in now.items() if i != "tiles"} == {
        i: t for i, t in was.items() if i != "tiles"
    }
    old, new_lines = text.splitlines(), path.read_text().splitlines()
    diff = [ln for ln in difflib.ndiff(old, new_lines) if ln[:1] in "+-"]
    assert diff == [
        "+       - \"pad each expert's rows to the tile's M\"",
        "+     used:",
        "+       - {cell: glm/c8, measured_pct: -1.5, kept: false}",
    ]

    # A way the technique has already is not written twice; a bench is added to its benches.
    T.record({"id": "tiles"}, str(path), how="sort the tokens by expert")
    assert path.read_text().splitlines() == new_lines
    T.record({"id": "cap"}, str(path), {"cell": "d", "simulated_pct": 8.0, "measured_pct": 4.0})
    runs = T.outcomes(T.load([str(path)]))
    assert [r["cell"] for r in runs["cap"]] == ["a", "b", "c", "d"]
    assert set(runs) == {"cap", "tiles", "numa_bind"}

    # The command line does the same.
    assert (
        T.main(
            [
                "record",
                "lm_head_tuned",
                "--title",
                "LM head tuned",
                "--acts-on",
                "dense_gemm",
                "--to",
                "body",
                "--how",
                "a tile for the vocabulary's width",
                "--file",
                str(path),
            ]  # fmt: skip
        )
        == 0
    )
    last = T.load([str(path)])["techniques"][-1]
    assert last["id"] == "lm_head_tuned" and last["effect"] == {"to": "body"}
    assert T.main(["check", "--files", str(path)]) == 0
    assert T.main(["list", "--how", "--files", str(path)]) == 0


def test_the_reach_of_a_technique_is_the_median_of_measured_over_simulated():
    runs = [
        {"simulated_pct": 10.0, "measured_pct": 5.0},
        {"simulated_pct": 10.0, "measured_pct": -2.0},  # a loss counts as nothing reached
        {"simulated_pct": 10.0, "measured_pct": 9.0},
        {"measured_pct": 4.0},  # nothing simulated for it then: says nothing of the reach
    ]
    assert T.reach(runs) == 0.5
    assert T.reach(runs[:2]) == 0.25 and T.reach(runs[3:]) is None and T.reach([]) is None
