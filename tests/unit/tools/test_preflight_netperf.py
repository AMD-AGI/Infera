###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT
###############################################################################
"""netperf degraded-link detection.

netperf FAILs only a fully unreachable (None) link; a link degraded to a
fraction of line rate would otherwise be reported green. ``_slow_link_findings``
warns on gross relative outliers below the node median, mirroring the GPU p2p
probe's within-node comparison.
"""

from __future__ import annotations

from infera.tools.preflight.network import netperf
from infera.tools.preflight.network.netperf import _slow_link_findings


def _rec(s_nic: int, c_nic: int, gb_s):
    return {
        "server": "srv",
        "s_nic": s_nic,
        "client": "cli",
        "c_nic": c_nic,
        "gb_s": gb_s,
    }


def test_no_warn_when_links_uniform():
    recs = [_rec(i, i, 40.0) for i in range(8)]
    assert _slow_link_findings(recs) == []


def test_warns_on_link_below_half_median():
    # Seven healthy ~40 GB/s links + one degraded 14 GB/s link (median 40).
    recs = [_rec(i, i, 40.0) for i in range(7)] + [_rec(7, 7, 14.0)]
    out = _slow_link_findings(recs)
    assert len(out) == 1
    assert out[0].level == "warn"
    assert "slow" in out[0].message
    assert out[0].details["gb_s"] == 14.0
    assert out[0].details["node_median"] == 40.0


def test_ignores_unreachable_links_for_median():
    # A None link is handled by the FAIL path, not here; it must not crash the
    # median computation nor be reported as "slow".
    recs = [_rec(i, i, 40.0) for i in range(6)] + [_rec(6, 6, None), _rec(7, 7, 15.0)]
    out = _slow_link_findings(recs)
    assert [f.details["gb_s"] for f in out] == [15.0]


def test_too_few_samples_no_warn():
    recs = [_rec(0, 0, 40.0), _rec(1, 1, 1.0)]
    assert _slow_link_findings(recs) == []


def test_wait_file_with_expired_deadline_checks_once(tmp_path):
    ready = tmp_path / "ready"
    ready.touch()
    assert netperf._wait_file(str(ready), 0)
    assert not netperf._wait_file(str(tmp_path / "missing"), 0)


def test_selected_device_filters_fabric_matrix(monkeypatch):
    monkeypatch.setattr(netperf.os, "listdir", lambda _: ["ionic_0", "mlx5_0"])
    monkeypatch.setenv("INFERA_PREFLIGHT_RDMA_DEVICE", "mlx5_0")

    assert netperf._nics() == ["mlx5_0"]


def test_selected_gid_overrides_first_nic(monkeypatch):
    monkeypatch.setattr(netperf, "_nics", lambda: ["mlx5_0"])
    monkeypatch.setattr(netperf, "have", lambda _: True)
    monkeypatch.setattr(netperf, "_mgmt_ip", lambda: "10.0.0.1")
    monkeypatch.setattr(
        netperf, "_gid_index", lambda _: (_ for _ in ()).throw(AssertionError("unexpected"))
    )
    monkeypatch.setenv("INFERA_PREFLIGHT_GID_INDEX", "3")

    assert netperf.detect_local() == {
        "mgmt_ip": "10.0.0.1",
        "nics": ["mlx5_0"],
        "gid": 3,
    }


def test_invalid_selected_gid_warns_and_uses_detected_value(monkeypatch, capsys):
    monkeypatch.setattr(netperf, "_nics", lambda: ["mlx5_0"])
    monkeypatch.setattr(netperf, "have", lambda _: True)
    monkeypatch.setattr(netperf, "_mgmt_ip", lambda: "10.0.0.1")
    monkeypatch.setattr(netperf, "_gid_index", lambda _: 7)
    monkeypatch.setenv("INFERA_PREFLIGHT_GID_INDEX", "not-an-integer")

    assert netperf.detect_local() == {
        "mgmt_ip": "10.0.0.1",
        "nics": ["mlx5_0"],
        "gid": 7,
    }
    assert "invalid INFERA_PREFLIGHT_GID_INDEX" in capsys.readouterr().err
