###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""Exercise both endpoints with real CPU buffers and an in-memory transport."""

from __future__ import annotations

import ctypes
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from infera.tools.preflight.network import mooncakeperf as probe


@pytest.fixture
def local_transport(monkeypatch):
    class Engine:
        corrupt = False
        fail = False

        def register_memory(self, ptr, size):
            return 0

        def get_rpc_port(self):
            return 19000

        def transfer(self, sources, destinations, sizes):
            if self.fail:
                return -1
            for src, dst, size in zip(sources, destinations, sizes):
                ctypes.memmove(dst, src, size)
            if self.corrupt:
                ctypes.memset(destinations[-1], 0, 1)
            return 0

        def batch_transfer_sync_read(self, host, local, remote, sizes):
            return self.transfer(remote, local, sizes)

        def batch_transfer_sync_write(self, host, local, remote, sizes):
            return self.transfer(local, remote, sizes)

    engine = Engine()
    monkeypatch.setattr(probe, "_engine", lambda *args: engine)
    monkeypatch.setattr(probe, "_mgmt_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(probe, "_geom", lambda loc: (256, 64, 4))
    monkeypatch.setattr(probe, "_MIN_SECONDS", 0.01)
    monkeypatch.setattr(probe, "_TARGET_TIMEOUT", 3)
    monkeypatch.setattr(probe, "_DONE_TIMEOUT", 3)
    return engine


def transfer_pair(path, operation):
    with ThreadPoolExecutor(max_workers=1) as pool:
        target = pool.submit(
            probe._target, str(path), "127.0.0.1:19000", "nodeB", "tcp", operation, "cpu", -1
        )
        result = probe._initiator(str(path), "tcp", operation, "cpu", -1)
        target.result(timeout=5)
    result.update(label="tcp", target="nodeB")
    return result


@pytest.mark.parametrize("operation", ["read", "write"])
@pytest.mark.parametrize("outcome", ["success", "corrupt", "fail"])
def test_transfer_pair_verifies_received_bytes(tmp_path, local_transport, operation, outcome):
    local_transport.corrupt = outcome == "corrupt"
    local_transport.fail = outcome == "fail"
    result = transfer_pair(tmp_path, operation)
    finding = probe._finding(result, "nodeA")
    if outcome == "success":
        assert result["verified"] is True
        assert result["gb_s"] is not None
        assert finding.level != "fail"
    else:
        assert finding.level == "fail"
        if outcome == "corrupt":
            assert result["verified"] is False
        else:
            assert result["reason"] == "transfer_failed"
            assert result["gb_s"] is None
    assert finding.message.startswith(
        "nodeA -> nodeB" if operation == "write" else "nodeB -> nodeA"
    )
    assert (tmp_path / "done").exists()
    if operation == "write":
        assert (tmp_path / "verify.json").exists()
    else:
        assert not (tmp_path / "verify.json").exists()


@pytest.mark.parametrize("payload", [None, "{", "null", "[]", "{}", '{"verified": 1}'])
def test_missing_or_invalid_write_verification_fails(
    tmp_path, local_transport, monkeypatch, payload
):
    # A target that accepts the write but never supplies valid verification.
    buf = probe._Buf("cpu", -1)
    (tmp_path / "target.json").write_text(
        json.dumps({"ok": True, "hostname": "peer", "addr": buf.ptr})
    )
    if payload is not None:
        (tmp_path / "verify.json").write_text(payload)
    monkeypatch.setattr(probe, "_wait_file", lambda path, timeout: Path(path).exists())
    result = probe._initiator(str(tmp_path), "tcp", "write", "cpu", -1)
    assert result["gb_s"] is not None
    assert result["verified"] is None
    assert result["reason"] == (
        "target_verification_timeout" if payload is None else "target_verification_invalid"
    )
    result.update(label="tcp", target="nodeB")
    assert probe._finding(result, "nodeA").level == "fail"


@pytest.mark.parametrize("run_id", [".", "..", "../old", "a/b", "a b"])
def test_run_id_cannot_escape_its_directory(tmp_path, monkeypatch, run_id):
    monkeypatch.setenv("INFERA_PREFLIGHT_RUN_ID", run_id)
    assert probe._run_root(str(tmp_path)) is None


def test_run_id_overrides_job_id(tmp_path, monkeypatch):
    monkeypatch.delenv("INFERA_PREFLIGHT_RUN_ID", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    assert probe._run_root(str(tmp_path)) == str(tmp_path / "mooncakeperf" / "123")
    monkeypatch.setenv("INFERA_PREFLIGHT_RUN_ID", "retry-2")
    assert probe._run_root(str(tmp_path)) == str(tmp_path / "mooncakeperf" / "retry-2")


@pytest.mark.parametrize("operation", ["", "invalid"])
def test_invalid_operation_is_rejected(operation):
    local = {"world": 1, "operation": operation, "bindings": True, "variants": {"tcp": ""}}
    assert "ranks must agree on read or write" in probe._decide_plan([local], 1)["error"]


def test_missing_rank_fails_agreement(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_wait_file", lambda path, timeout: Path(path).exists())
    root = str(tmp_path / "fresh")
    local = {"world": 2, "operation": "write", "bindings": True, "variants": {"tcp": ""}}
    early = probe._agree_plan(root, 0, 2, local)
    late = probe._agree_plan(root, 1, 2, local)
    assert early == late == {"error": "timed out waiting for rank 1 readiness"}


@pytest.fixture
def no_transfer_workers(monkeypatch):
    import sys
    from types import ModuleType

    mooncake = ModuleType("mooncake")
    mooncake.engine = ModuleType("mooncake.engine")
    monkeypatch.setitem(sys.modules, "mooncake", mooncake)
    monkeypatch.setitem(sys.modules, "mooncake.engine", mooncake.engine)
    monkeypatch.delenv("INFERA_PREFLIGHT_RUN_ID", raising=False)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("MC_TE_FILTERS", raising=False)
    monkeypatch.setattr(probe, "_kv_gpus", lambda: 1)
    monkeypatch.setattr(probe, "_nics", lambda: ["ionic_0"])
    monkeypatch.setattr(probe, "_gid_index", lambda _: 2)

    def unexpected(*args, **kwargs):
        pytest.fail("a rejected shared plan started a transfer worker")

    monkeypatch.setattr(probe, "_spawn", unexpected)


def test_late_rank_never_starts_workers_after_shared_abort(
    tmp_path, monkeypatch, no_transfer_workers
):
    monkeypatch.setattr(probe, "_wait_file", lambda path, timeout: Path(path).exists())
    early = probe.run(str(tmp_path), 0, 2, "node-a")
    late = probe.run(str(tmp_path), 1, 2, "node-b")

    assert early == late
    assert early[0].level == "fail"
    assert "timed out waiting for rank 1" in early[0].details["reason"]


def test_extra_rank_cannot_start_workers_with_a_smaller_plan(
    tmp_path, monkeypatch, no_transfer_workers
):
    root = probe._run_root(str(tmp_path))
    local = {"world": 2, "operation": "read", "bindings": True, "variants": {"tcp": ""}}
    monkeypatch.setattr(probe, "_TARGET_TIMEOUT", 2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        ranks = [pool.submit(probe._agree_plan, root, rank, 2, local) for rank in (0, 1)]
        assert [future.result(timeout=5) for future in ranks] == [
            {"world": 2, "operation": "read", "variants": {"tcp": []}}
        ] * 2

    # This rank has not joined before, but is outside the completed attempt's
    # world. It must never use the old plan to start a different schedule.
    def unexpected_barrier(*args):
        pytest.fail("an extra rank entered the transfer schedule")

    monkeypatch.setattr(probe, "_barrier", unexpected_barrier)
    result = probe.run(str(tmp_path), 2, 3, "node-c")
    assert result[0].level == "fail"
    assert "rank count disagrees with the shared plan" in result[0].details["reason"]


def test_barrier_timeout_aborts_all_later_transfer_steps(
    tmp_path, monkeypatch, no_transfer_workers
):
    from infera.tools.preflight.network import netperf

    root = Path(probe._run_root(str(tmp_path)))
    root.mkdir()
    plan = {"world": 2, "operation": "read", "variants": {"tcp": []}}
    monkeypatch.setattr(probe, "_agree_plan", lambda *args: plan)
    monkeypatch.setattr(probe, "_mgmt_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(netperf, "_BARRIER_TIMEOUT", 0)
    launched = []

    def spawn(role, *args):
        launched.append(role)
        return 0, ""

    monkeypatch.setattr(probe, "_spawn", spawn)
    early = probe.run(str(tmp_path), 0, 2, "node-a")
    assert launched == ["target"]
    assert (root / "state" / "aborted").exists()
    assert early[-1].level == "fail"
    assert "did not finish tcp" in early[-1].message
    assert (root / "bar" / "0_1_tcp" / "0").is_file()

    late = probe.run(str(tmp_path), 1, 2, "node-b")
    assert launched == ["target"]
    assert late[-1].level == "fail"
    assert "rank dropped out" in late[-1].message


def test_publish_once_does_not_require_hard_links(tmp_path, monkeypatch):
    import json

    def unsupported(*args, **kwargs):
        raise OSError("hard links are unsupported")

    monkeypatch.setattr(probe.os, "link", unsupported)
    destination = tmp_path / "record.json"
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(
            pool.map(lambda rank: probe._publish_once(str(destination), {"rank": rank}), (0, 1))
        )
    assert sorted(results) == [False, True]
    assert json.loads(destination.read_text()) == {"rank": results.index(True)}


@pytest.mark.parametrize("scoped", [False, True])
def test_mooncake_names_unscoped_host_control_hca(
    tmp_path, monkeypatch, no_transfer_workers, scoped
):
    if scoped:
        monkeypatch.setenv("MC_TE_FILTERS", "bnxt_re0,ionic_0")
    monkeypatch.delenv("INFERA_PREFLIGHT_RDMA_DEVICE", raising=False)
    monkeypatch.setattr(probe, "_nics", lambda: ["bnxt_re0", "ionic_0"])
    monkeypatch.setattr(probe, "_mgmt_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(probe, "_agree_plan", lambda *args: {"operation": "read", "variants": {}})
    findings = probe.run(str(tmp_path), 0, 2, "node-a")
    reported = [f.details["dev"] for f in findings if "unscoped" in f.message]
    assert reported == ([] if scoped else ["bnxt_re0"])


@pytest.fixture
def agreed_run(monkeypatch, tmp_path):
    """run() on rank 0 of 2 with a stubbed rendezvous and stubbed workers."""
    import sys
    from types import ModuleType

    mooncake = ModuleType("mooncake")
    mooncake.engine = ModuleType("mooncake.engine")
    monkeypatch.setitem(sys.modules, "mooncake", mooncake)
    monkeypatch.setitem(sys.modules, "mooncake.engine", mooncake.engine)
    for name in (
        "INFERA_PREFLIGHT_RUN_ID",
        "SLURM_JOB_ID",
        "MC_TE_FILTERS",
        "INFERA_PREFLIGHT_GID_INDEX",
        "INFERA_PREFLIGHT_RDMA_DEVICE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(probe, "_kv_gpus", lambda: 1)
    monkeypatch.setattr(probe, "_nics", lambda: ["ionic_0", "mlx5_0"])
    # On its own this rank would prefer 1/IPv6; the agreed plan says 3.
    tables = {"ionic_0": {1: "IPv6", 3: "IPv4"}, "mlx5_0": {1: "IPv6", 3: "IPv4"}}
    monkeypatch.setattr(probe, "_gid_table", lambda dev: (tables[dev], []))
    monkeypatch.setattr(probe, "_gid_index", lambda dev: 1)
    monkeypatch.setattr(probe, "_mgmt_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(probe, "_barrier", lambda *args: True)
    seen = {}

    def agree(root, rank, world, local):
        seen["local"] = local
        return {
            "world": 2,
            "operation": "read",
            "variants": {label: [] for label in local["variants"]},
            **seen.get("plan", {}),
        }

    launched = []

    def spawn(role, sig, hostname, host, protocol, env_kind, operation, loc, gpu_id, dev, gid):
        launched.append((Path(sig).name.split("_", 2)[2], gid))
        return 0, ""

    monkeypatch.setattr(probe, "_agree_plan", agree)
    monkeypatch.setattr(probe, "_spawn", spawn)
    monkeypatch.setattr(probe, "_load_result", lambda *args, **kwargs: {"label": args[1]})
    monkeypatch.setattr(probe, "_finding", lambda rec, host: None)
    return str(tmp_path), seen, launched


def test_run_publishes_and_uses_agreed_gids(agreed_run):
    dump, seen, launched = agreed_run
    seen["plan"] = {"gpu_gid": 3, "cpu_gid": 3}
    probe.run(dump, 0, 2, "node-a")
    assert seen["local"]["gpu_gids"] == [(1, "IPv6"), (3, "IPv4")]
    assert seen["local"]["cpu_gids"] == [(1, "IPv6"), (3, "IPv4")]
    gids = {}
    for label, gid in launched:
        gids.setdefault(label, set()).add(gid)
    # Both GPU rows and the pinned host-memory control use the agreed GID.
    assert gids["rdma-gpu0"] == {3}
    assert gids["rdma"] == {3}


def test_run_keeps_rank_local_host_gid_without_an_agreed_one(agreed_run):
    dump, seen, launched = agreed_run
    probe.run(dump, 0, 2, "node-a")
    assert {gid for label, gid in launched if label == "rdma"} == {1}
