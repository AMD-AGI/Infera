"""sources.campaign_roots (config.analysis.v1): a campaign root recorded as seen inside a container is read on the
host through the path map (longest `from`, whole path components), and a model-extracted root is accepted under
a `to` root; every ownership check still applies."""

import os
import shutil
from pathlib import Path

import analysis_paths  # noqa: F401  (sys.path as o11y-run arranges)
from analysis_paths import FIX
from o11y_protocol import schemas
from o11y_sources import forge

MAP = [
    {"from": "/shared_nfs/alice", "to": "/perf_apps/alice"},
    {"from": "/shared_nfs", "to": "/srv/nfs"},
]


def _camp(tmp: Path, *parts: str) -> Path:
    """A KernelForge campaign copied under tmp, owner-only (copies get the umask's group bits)."""
    dst = tmp.joinpath(*parts)
    shutil.copytree(FIX / "forge" / "decode", dst)
    for d, _, files in os.walk(tmp):
        for p in [d, *(os.path.join(d, f) for f in files)]:
            os.chmod(p, os.stat(p).st_mode & ~0o022)
    return dst


def test_map_root_whole_components_longest_prefix_and_normalised():
    assert forge.map_root("/shared_nfs/alice/kf/runs", MAP) == "/perf_apps/alice/kf/runs"
    assert forge.map_root("/shared_nfs/alice", MAP) == "/perf_apps/alice"
    assert (
        forge.map_root("/shared_nfs/aliceX/kf", MAP) == "/srv/nfs/aliceX/kf"
    )  # not under /shared_nfs/alice
    assert forge.map_root("/shared_nfsX/kf", MAP) == "/shared_nfsX/kf"  # no `from` matches
    assert (
        forge.map_root("/shared_nfs/alice/../other/kf", MAP) == "/srv/nfs/other/kf"
    )  # `..` resolved first
    assert forge.map_root("/shared_nfs/alice/kf/../../../etc", MAP) == "/etc"
    assert forge.map_root("rel/kf", MAP) == "rel/kf"  # relative: unchanged, refused later
    assert forge.map_root("/a/b", [{"to": "/x"}]) == "/a/b"  # an entry without `from` maps nothing


def test_extracted_root_accepted_under_a_to_root_after_mapping(tmp_path):
    host = tmp_path / "host"
    camp = _camp(tmp_path, "host", "kf", "runs", "decode")
    cmap = [{"from": "/container/alice", "to": str(host)}]
    ext = {"campaign_root": "/container/alice/kf/runs/decode", "writer": {"source": "extracted"}}
    dirs, bad, _ = forge.discover([ext], [], cmap)
    assert bad == [] and dirs == [str(camp / "forge_experiments")]
    # without the map the same record is refused (outside every allowed base), never guessed
    dirs, bad, _ = forge.discover([ext], [], [])
    assert dirs == [] and "outside" in bad[0][1]
    # an extracted root that maps nowhere and lies outside every `to` root is refused
    other = _camp(tmp_path, "elsewhere", "decode")
    dirs, bad, _ = forge.discover(
        [{"campaign_root": str(other), "writer": {"source": "extracted"}}], [], cmap
    )
    assert dirs == [] and "sources.campaign_roots" in bad[0][1]


def test_escapes_refused(tmp_path):
    host = tmp_path / "host"
    _camp(tmp_path, "host", "kf", "decode")
    outside = _camp(tmp_path, "outside", "decode")
    cmap = [{"from": "/container/alice", "to": str(host)}]
    allowed = forge.allowed_bases([], [], cmap)
    dotdot = forge.map_root("/container/alice/../../" + str(outside.relative_to("/")), cmap)
    assert forge.campaign_root_problem(dotdot, allowed)  # `..` cannot climb out of the `to` root
    (host / "link").symlink_to(outside)  # a symlink inside the `to` root pointing elsewhere
    why = forge.campaign_root_problem(forge.map_root("/container/alice/link", cmap), allowed)
    assert why and "outside" in why


def test_forge_dir_behind_a_nested_link_out_of_the_root_is_not_read(tmp_path):
    """PR #252 review round 2 P1: the root is accepted, but a subdirectory below it links to another campaign
    of the same user elsewhere; that campaign is neither enumerated nor read."""
    root = _camp(tmp_path, "root", "op_in")
    other = _camp(tmp_path, "elsewhere", "op_out")
    (root.parent / "op_link").symlink_to(other)  # root/op_link -> elsewhere/op_out
    rec = {"campaign_root": str(root.parent), "writer": {"source": "written"}}
    assert forge.campaign_root_problem(str(root.parent)) is None
    assert forge.forge_dirs(str(root.parent)) == [str(root / "forge_experiments")]
    dirs, bad, _ = forge.discover([rec], [])
    assert bad == [] and dirs == [str(root / "forge_experiments")]
    root.rename(tmp_path / "moved")  # only the link is left: nothing to read
    assert "no forge_experiments" in forge.campaign_root_problem(str(root.parent))


def test_allowlisted_root_below_a_world_writable_parent_is_read_with_one_note(tmp_path):
    shared = tmp_path / "perf_apps"
    camp = _camp(tmp_path, "perf_apps", "alice", "kf", "decode")
    os.chmod(shared, 0o777)  # like /perf_apps: world-writable, not sticky
    cmap = [{"from": "/shared_nfs/alice", "to": str(shared / "alice")}]
    ext = {"campaign_root": "/shared_nfs/alice/kf/decode", "writer": {"source": "extracted"}}
    dirs, bad, notes = forge.discover([ext], [], cmap)
    assert bad == [] and dirs == [str(camp / "forge_experiments")]
    assert [n for _, n in notes if n.startswith("untrusted_path: ")] and "not sticky" in notes[0][1]
    os.chmod(camp / "forge_experiments" / "events.jsonl", 0o666)  # ownership checks still apply
    assert forge.discover([ext], [], cmap)[0] == []


def test_config_schema_and_did_you_mean():
    ok = {
        "v": 1,
        "sources": {
            "campaign_roots": [
                {"from": "/shared_nfs/alice", "to": "/perf_apps/alice"},
                {"to": "/x"},
            ]
        },
    }
    assert schemas.problems("config.analysis.v1", ok) == []
    assert schemas.defaults("config.analysis.v1")["sources"]["campaign_roots"] == []
    typo = schemas.problems(
        "config.analysis.v1", {"v": 1, "sources": {"campaign_roots": [{"form": "/a", "to": "/b"}]}}
    )
    assert any("did you mean 'from'" in p for p in typo), typo
    relative = schemas.problems(
        "config.analysis.v1", {"v": 1, "sources": {"campaign_roots": [{"to": "rel"}]}}
    )
    assert relative
