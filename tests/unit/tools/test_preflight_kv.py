###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""KV-transfer probe diagnostics (Mooncake / Mori).

A cross-node KV transfer can "succeed" (return a bandwidth) yet fail byte
verification. On the ionic stack the usual cause is a SILENT registration
failure: ``register_memory`` returns 0 even though libibverbs could not pin the
host-DRAM buffer (``Cannot allocate memory [12]`` / ENOMEM), so the buffer's
tail never transfers. These tests lock in that the errno is scraped from the two
libibverbs log formats and folded into the "data mismatch" finding, so the
report names the real cause instead of a bare mismatch.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from infera.tools.preflight.network import mooncakeperf, moriperf
from infera.tools.preflight.network.netperf import _parse_rdma_errno

_MOONCAKE_ENOMEM = (
    "E0717 rdma_context.cpp:243] Failed to register memory 0x72439ffff010: "
    "Cannot allocate memory [12]"
)
_MORI_EFAULT = "RegisterRdmaMemoryRegion failed! errno:14"


def test_parse_errno_keyword_form():
    r = _parse_rdma_errno(_MORI_EFAULT)
    assert r is not None
    assert "errno 14" in r and "EFAULT" in r


def test_parse_errno_bracket_form():
    # mooncake's format: bracketed errno, no "errno" keyword.
    r = _parse_rdma_errno(_MOONCAKE_ENOMEM)
    assert r is not None
    assert "errno 12" in r and "ENOMEM" in r


def test_parse_errno_ignores_unrelated_bracket():
    # A bracketed number with no registration keyword must not be misattributed.
    assert _parse_rdma_errno("Topology discovery complete. Found 1 HCAs [12]") is None


def test_parse_errno_none_when_absent():
    assert _parse_rdma_errno("") is None
    assert _parse_rdma_errno("nothing to see here") is None


def _mismatch_rec(label: str, reg_error):
    return {
        "label": label,
        "target": "nodeB",
        "operation": "read",
        "gb_s": 40.0,
        "gib": 3.0,
        "loc": "cpu",
        "gpu": -1,
        "verified": False,
        "reg_error": reg_error,
    }


def test_mooncake_finding_surfaces_hidden_register_enomem():
    reg = _parse_rdma_errno(_MOONCAKE_ENOMEM)
    f = mooncakeperf._finding(_mismatch_rec("rdma", reg), "nodeA")
    assert f.level == "fail"
    assert "data mismatch" in f.details["reason"]
    assert "ENOMEM" in f.details["reason"]
    assert "could not pin the buffer" in f.details["reason"]


def test_mori_finding_surfaces_hidden_register_enomem():
    reg = _parse_rdma_errno(_MOONCAKE_ENOMEM)
    f = moriperf._finding(_mismatch_rec("cpu", reg), "nodeA")
    assert f.level == "fail"
    assert "ENOMEM" in f.details["reason"]


def test_finding_plain_mismatch_when_no_register_error():
    # No scraped errno -> the reason stays the plain mismatch (no fabricated cause).
    rec = _mismatch_rec("rdma", None)
    f = mooncakeperf._finding(rec, "nodeA")
    assert f.details["reason"] == "data mismatch after transfer"


def test_mooncake_write_finding_reports_source_to_target():
    rec = _mismatch_rec("rdma", None)
    rec.update(operation="write", verified=True)
    finding = mooncakeperf._finding(rec, "nodeA")

    assert finding.message == "nodeA -> nodeB rdma"
    assert finding.details["operation"] == "write"


def test_mooncake_batch_transfer_selects_requested_opcode():
    class Engine:
        def __init__(self):
            self.calls = []

        def batch_transfer_sync_read(self, *args):
            self.calls.append(("read", args))
            return 0

        def batch_transfer_sync_write(self, *args):
            self.calls.append(("write", args))
            return 0

    engine = Engine()
    assert mooncakeperf._batch_transfer(engine, "write", "peer", 100, 200, 4, 2)
    assert engine.calls == [("write", ("peer", [100, 104], [200, 204], [4, 4]))]


def test_mooncake_run_root_uses_id_when_available(monkeypatch, tmp_path):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("INFERA_PREFLIGHT_RUN_ID", raising=False)
    assert mooncakeperf._run_root(str(tmp_path)) == str(tmp_path / "mooncakeperf")

    monkeypatch.setenv("INFERA_PREFLIGHT_RUN_ID", "run-42")
    assert mooncakeperf._run_root(str(tmp_path)) == str(tmp_path / "mooncakeperf" / "run-42")


def _proposal(operation="read", **variants):
    return {"operation": operation, "world": 2, "bindings": True, "variants": variants}


def test_mooncake_plan_rejects_rank_opcode_mismatch():
    plan = mooncakeperf._decide_plan([_proposal("read"), _proposal("write")], world=2)
    assert "read, write" in plan["error"]


def test_mooncake_plan_keeps_only_coordinated_variants():
    plan = mooncakeperf._decide_plan(
        [
            _proposal(rdma="", tcp="", **{"rdma-gpu0": "mixed GIDs", "rdma-gpu1": ""}),
            _proposal(rdma="", tcp="", **{"rdma-gpu0": ""}),
        ],
        world=2,
    )

    assert plan == {
        "world": 2,
        "operation": "read",
        "variants": {"rdma": [], "tcp": [], "rdma-gpu0": ["rank 0: mixed GIDs"]},
    }


def test_mooncake_current_ranks_share_plan_and_cannot_reuse_it(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    root = str(tmp_path / "fresh")
    local = _proposal(tcp="")
    monkeypatch.setattr(mooncakeperf, "_TARGET_TIMEOUT", 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(mooncakeperf._agree_plan, root, rank, 2, local) for rank in (1, 0)]
        assert [future.result(timeout=5) for future in futures] == [
            {"world": 2, "operation": "read", "variants": {"tcp": []}},
        ] * 2

    assert "already used" in mooncakeperf._agree_plan(root, 0, 2, local)["error"]
    assert "already joined" in mooncakeperf._agree_plan(root, 1, 2, local)["error"]


# The CPU (host-DRAM) baseline must mirror the aux/metadata buffers PD actually
# registers -- tens of MiB moved in <=16 KiB items -- NOT a 1 GiB MR that
# exceeds ulimit -l and silently ENOMEMs. GPU stays the 1 GiB KV-cache size.
def test_cpu_geometry_matches_production_aux_not_1gib():
    for mod in (mooncakeperf, moriperf):
        size, chunk, _ = mod._geom("cpu")
        assert chunk <= 16 << 10, f"{mod.__name__} cpu chunk should be a real aux item"
        assert size <= 64 << 20, f"{mod.__name__} cpu region must not be a 1 GiB MR"


def test_gpu_geometry_stays_kv_cache_sized():
    for mod in (mooncakeperf, moriperf):
        size, chunk, nchunk = mod._geom("gpu")
        assert size == 1 << 30  # 1 GiB VRAM, the real KV path
        assert chunk * nchunk == size


def test_verify_respects_passed_geometry():
    import numpy as np

    # A buffer stamped with the per-segment pattern for chunk/nchunk verifies;
    # a different geometry (wrong chunk boundaries) does not.
    chunk, nchunk = 16 << 10, 4
    arr = np.empty(chunk * nchunk, dtype=np.uint8)
    for i in range(nchunk):
        arr[i * chunk : (i + 1) * chunk] = mooncakeperf._chunk_byte(-1, i)
    assert mooncakeperf._verify(arr, -1, chunk, nchunk) is True
    assert mooncakeperf._verify(arr, -1, chunk * 2, nchunk) is False


def test_mooncake_spawn_replaces_non_utf8_native_logs(monkeypatch, tmp_path):
    from types import SimpleNamespace

    run_kwargs = {}

    def fake_run(*args, **kwargs):
        run_kwargs.update(kwargs)
        return SimpleNamespace(returncode=0, stdout="native log: \ufffd")

    monkeypatch.setattr(mooncakeperf.subprocess, "run", fake_run)

    rc, out = mooncakeperf._spawn(
        "initiator",
        str(tmp_path),
        "127.0.0.1:19001",
        "node-a",
        "tcp",
        "tcp",
        "read",
        "cpu",
        -1,
        "",
    )

    assert rc == 0
    assert out.endswith("\ufffd")
    assert run_kwargs["text"] is True
    assert run_kwargs["errors"] == "replace"


def test_mooncake_selected_gid_overrides_nic_probe(monkeypatch):
    monkeypatch.setattr(
        mooncakeperf, "_nics", lambda: (_ for _ in ()).throw(AssertionError("unexpected"))
    )
    monkeypatch.setenv("INFERA_PREFLIGHT_GID_INDEX", "3")

    assert mooncakeperf._ref_gid() == 3


def test_mooncake_invalid_selected_gid_warns_and_uses_detected_value(monkeypatch, capsys):
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.setattr(mooncakeperf, "_nics", lambda: ["mlx5_0"])
    monkeypatch.setattr(mooncakeperf, "_gid_index", lambda _: 7)
    monkeypatch.setenv("INFERA_PREFLIGHT_GID_INDEX", "not-an-integer")

    assert mooncakeperf._ref_gid() == 7
    assert "invalid INFERA_PREFLIGHT_GID_INDEX" in capsys.readouterr().err


def test_mooncake_selected_device_pins_gpu_variants(monkeypatch):
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.setattr(mooncakeperf, "_nics", lambda: ["mlx5_0"])
    monkeypatch.setenv("INFERA_PREFLIGHT_RDMA_DEVICE", "mlx5_0")

    variants = mooncakeperf._variants(2)

    assert variants[-2:] == [
        ("rdma-gpu0", "rdma", "gid", "gpu", 0, "mlx5_0"),
        ("rdma-gpu1", "rdma", "gid", "gpu", 1, "mlx5_0"),
    ]


def test_mooncake_selected_device_list_is_not_collapsed(monkeypatch):
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.setattr(mooncakeperf, "_nics", lambda: [f"ionic_{index}" for index in range(4)])
    monkeypatch.setenv("INFERA_PREFLIGHT_RDMA_DEVICE", "ionic_0,ionic_1,ionic_2,ionic_3")

    variants = mooncakeperf._variants(1)

    assert variants[0][-1] == "ionic_0"
    assert variants[1] == ("rdma-default", "rdma", "none", "cpu", -1, "ionic_0")
    assert variants[-1][-1] == "ionic_0,ionic_1,ionic_2,ionic_3"


def test_mooncake_gid_comes_from_the_variant_hca(monkeypatch):
    monkeypatch.delenv("INFERA_PREFLIGHT_GID_INDEX", raising=False)
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.setattr(mooncakeperf, "_nics", lambda: ["ionic_0", "ionic_1"])
    monkeypatch.setattr(mooncakeperf, "_gid_index", {"ionic_0": 2, "ionic_1": 5}.__getitem__)
    monkeypatch.setattr(mooncakeperf, "_gid_table", lambda _: ({}, []))

    assert mooncakeperf._ref_gid("ionic_1") == 5
    with pytest.raises(ValueError, match="ionic_0=2, ionic_1=5"):
        mooncakeperf._ref_gid("ionic_0,ionic_1")
    with pytest.raises(ValueError, match="different detected GID indices"):
        mooncakeperf._ref_gid()

    monkeypatch.setenv("INFERA_PREFLIGHT_GID_INDEX", "7")
    assert mooncakeperf._ref_gid("ionic_0,ionic_1") == 7


def test_mooncake_can_use_a_common_routable_gid(monkeypatch, tmp_path):
    from infera.tools.preflight.network import netperf

    monkeypatch.delenv("INFERA_PREFLIGHT_GID_INDEX", raising=False)
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.delenv("INFERA_PREFLIGHT_RDMA_DEVICE", raising=False)
    monkeypatch.setattr(netperf, "_IB", str(tmp_path))
    for device, preferred in [("ionic_0", 2), ("ionic_1", 5)]:
        port = tmp_path / device / "ports" / "1"
        (port / "gids").mkdir(parents=True)
        (port / "gid_attrs" / "types").mkdir(parents=True)
        for index, address in {
            0: "fe80:0000:0000:0000:0000:0000:0000:0001",
            3: "0000:0000:0000:0000:0000:ffff:0a00:0001",
            preferred: "fd00:0000:0000:0000:0000:0000:0000:0001",
        }.items():
            (port / "gids" / str(index)).write_text(address)
            (port / "gid_attrs" / "types" / str(index)).write_text("RoCE v2")
        assert netperf._gid_index(device) == preferred
    assert mooncakeperf._ref_gid() == 3


def test_mooncake_inherited_allow_list_excludes_other_visible_hcas(monkeypatch):
    monkeypatch.delenv("INFERA_PREFLIGHT_GID_INDEX", raising=False)
    monkeypatch.delenv("INFERA_PREFLIGHT_RDMA_DEVICE", raising=False)
    monkeypatch.setenv("MC_TE_FILTERS", "ionic_1")
    monkeypatch.setattr(mooncakeperf, "_nics", lambda: ["ionic_0", "ionic_1"])
    monkeypatch.setattr(mooncakeperf, "_gid_index", {"ionic_0": 2, "ionic_1": 5}.__getitem__)

    variants = mooncakeperf._variants(1)
    assert [variant[-1] for variant in variants] == ["ionic_1", "ionic_1", "", "ionic_1"]
    assert mooncakeperf._ref_gid() == 5


def test_mooncake_host_control_removes_only_the_gid_pin(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    launched = []

    def fake_run(args, **kwargs):
        launched.append((args, kwargs["env"]))
        return SimpleNamespace(returncode=0, stdout="")

    monkeypatch.setattr(mooncakeperf.subprocess, "run", fake_run)
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.setattr(mooncakeperf, "_nics", lambda: ["ionic_1"])
    monkeypatch.setenv("INFERA_PREFLIGHT_RDMA_DEVICE", "ionic_1")
    monkeypatch.setenv("MC_GID_INDEX", "9")

    host_variants = mooncakeperf._variants(0)[:2]
    for (_, protocol, mode, loc, gpu, dev), gid in zip(host_variants, (5, None)):
        mooncakeperf._spawn(
            "initiator",
            str(tmp_path),
            "127.0.0.1:19001",
            "node-a",
            protocol,
            mode,
            "read",
            loc,
            gpu,
            dev,
            gid,
        )

    (pinned_args, pinned_env), (default_args, default_env) = launched
    assert pinned_args == default_args
    assert json.loads(pinned_args[-1])["dev"] == "ionic_1"
    assert pinned_env.pop("MC_GID_INDEX") == "5"
    assert "MC_GID_INDEX" not in default_env
    assert pinned_env == default_env


def test_mooncake_automatic_gid_failure_preserves_observed_cause():
    rec = _mismatch_rec("rdma-default", None)
    rec.update(gb_s=None, reason="register_failed", dev="ionic_1")

    finding = mooncakeperf._finding(rec, "nodeA")

    assert finding.level == "warn"
    assert finding.details["reason"] == "register_failed"
    assert finding.details["dev"] == "ionic_1"
    assert finding.details["env"] == "automatic GID"


def test_mooncake_pinned_gid_failure_preserves_attempted_configuration():
    rec = _mismatch_rec("rdma", None)
    rec.update(gb_s=None, reason="register_failed", dev="ionic_1", gid_index=5, verified=None)

    finding = mooncakeperf._finding(rec, "nodeA")

    assert finding.level == "fail"
    assert finding.details["env"] == "MC_GID_INDEX=5"
    assert finding.details["verified"] is None


@pytest.mark.parametrize("supplied", [False, True])
def test_slurm_launcher_forwards_optional_rdma_settings(tmp_path, supplied):
    repo = Path(__file__).resolve().parents[3]
    mock_bin = tmp_path / "bin"
    mock_bin.mkdir()
    commands = {
        "srun": 'while [ "${1#-}" != "$1" ]; do shift; done\nexec "$@"\n',
        "docker": 'if [ "$1" = run ]; then printf "docker-argument:%s\\n" "$@"; fi\n',
        "rm": "exit 0\n",  # exercise argument forwarding without deleting an output path
    }
    for name, body in commands.items():
        script = mock_bin / name
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(0o755)
    optional = {
        "INFERA_PREFLIGHT_GID_INDEX": "3",
        "MC_TE_FILTERS": "ionic_1",
        "SLURM_JOB_ID": "12345",
    }
    env = {
        "PATH": f"{mock_bin}:{os.environ['PATH']}",
        "NODES": "node-a,node-b",
        "PARTITION": "test",
        "IMAGE": "example/preflight:unit-test",
        "DUMP_PATH": str(tmp_path / "report"),
        "STORAGE_PATH": str(tmp_path / "absent"),
    }
    if supplied:
        env.update(optional)
    result = subprocess.run(
        ["bash", str(repo / "infera/tools/preflight/run_preflight_slurm.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    args = [
        line.removeprefix("docker-argument:")
        for line in result.stdout.splitlines()
        if line.startswith("docker-argument:")
    ]
    forwarded = {args[i + 1] for i, arg in enumerate(args[:-1]) if arg == "-e"}
    assert "INFERA_PREFLIGHT_RDMA_DEVICE" in forwarded
    assert forwarded.intersection(optional) == (set(optional) if supplied else set())


@pytest.mark.parametrize(
    "other,expected",
    [
        ([(1, "IPv6"), (3, "IPv4")], 3),
        ([(3, "IPv6")], None),
        ([(1, "IPv6")], None),
    ],
)
def test_mooncake_gpu_ranks_agree_on_routable_slot_and_family(monkeypatch, other, expected):
    # Only rank 0 has an additional IPv4-only management HCA.
    tables = {"dual": {1: "IPv6", 3: "IPv4"}, "management": {3: "IPv4"}}
    monkeypatch.setattr(mooncakeperf, "_gid_table", lambda dev: (tables[dev], []))
    variants = {"rdma": "", "rdma-default": "", "tcp": "", "rdma-gpu0": ""}
    proposals = [
        dict(_proposal(**variants), gpu_gids=mooncakeperf._gpu_gids(list(tables))),
        dict(_proposal(**variants), gpu_gids=other),
    ]
    plan = mooncakeperf._decide_plan(proposals, world=2)
    assert all(not plan["variants"][label] for label in ("rdma", "rdma-default", "tcp"))
    if expected is None:
        assert "cross-rank GID" in plan["variants"]["rdma-gpu0"][0]
    else:
        assert plan["gpu_gid"] == expected
        assert not plan["variants"]["rdma-gpu0"]


def test_mooncake_explicit_rank_local_gpu_pins_are_preserved():
    explicit = dict(_proposal(**{"rdma-gpu0": ""}), gpu_gids=None)
    plan = mooncakeperf._decide_plan([explicit, explicit], world=2)
    assert not plan["variants"]["rdma-gpu0"]
    assert "gpu_gid" not in plan


@pytest.mark.parametrize(
    "cpu_gids,gpu_gids,expected",
    [
        # Both ranks can use 1/IPv6 or 3/IPv4: the agreed GPU slot wins, so this
        # rank's host baseline and GPU rows use one GID.
        ([[(1, "IPv6"), (3, "IPv4")]] * 2, [[(3, "IPv4")]] * 2, 3),
        # One rank has only IPv4 at 3: both ends of the host control use it.
        ([[(1, "IPv6"), (3, "IPv4")], [(3, "IPv4")]], None, 3),
        # No common slot and family: blocked like a GPU row.
        ([[(1, "IPv6")], [(3, "IPv4")]], None, "blocked"),
        # Verified explicit pins on every rank stay rank-local.
        ([None, None], None, "local"),
        # Mixed explicit and automatic selection is blocked.
        ([None, [(1, "IPv6")]], None, "blocked"),
    ],
)
def test_mooncake_host_memory_control_agrees_on_gid(cpu_gids, gpu_gids, expected):
    labels = ["rdma", "rdma-default", "tcp"] + (["rdma-gpu0"] if gpu_gids else [])
    proposals = [
        dict(
            _proposal(**dict.fromkeys(labels, "")),
            cpu_gids=cpu,
            gpu_gids=gpu_gids[rank] if gpu_gids else None,
        )
        for rank, cpu in enumerate(cpu_gids)
    ]
    plan = mooncakeperf._decide_plan(proposals, world=2)
    if expected == "blocked":
        assert "host-memory HCA" in plan["variants"]["rdma"][0]
        assert "cpu_gid" not in plan
    elif expected == "local":
        assert not plan["variants"]["rdma"]
        assert "cpu_gid" not in plan
    else:
        assert not plan["variants"]["rdma"]
        assert plan["cpu_gid"] == expected
