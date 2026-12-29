"""Keep identifier notations that the Wiki's projection once missed out of the public payload.

The projection replaces dotted private addresses, node names, site paths and scheduler job IDs. The
same identifiers also survived in other notations: hex-encoded rail GIDs, EUI-64 NIC GUIDs, NFS
export volumes and scheduler job IDs in logs, accounting rows and run notes. These checks scan every
published file, including decompressed gzip members, for those notations. Documentation values
(192.0.2.0/24 and 2001:db8::/32 GIDs, 00-00-5E-EF-10 EUI-64 GUIDs) and ``<allocation>`` pass.

A Handoff may publish an aliased source locator only if no ledger publishes the original path, and
a ledger may redact a path only if no Handoff publishes it, since both keep the same path digest.
"""

import gzip
import hashlib
import json
import re
from pathlib import Path

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
GENERATED = {
    WIKI / "graph/index.json",
    WIKI / "overview/relationships.svg",
    WIKI / "overview/relationships.zh-CN.svg",
}
STATES = (
    b"FAILED",
    b"COMPLETED",
    b"CANCELLED",
    b"TIMEOUT",
    b"PREEMPTED",
    b"NODE_FAIL",
    b"OUT_OF_MEMORY",
)

# name: (literals, at least one of which a file must contain, pattern)
CHECKS = {
    "private IPv4-mapped GID": (
        [b"ff:ff:"],
        rb"ff:ff:(?:0a:[0-9a-f]{2}|ac:1[0-9a-f]|c0:a8):[0-9a-f]{2}:[0-9a-f]{2}(?![0-9a-f:])",
    ),
    "unique-local or link-local GID": (
        [b"GID"],
        rb"GID\b[^\n]{0,40}?(?<![0-9a-f:])(?:f[cd](?::[0-9a-f]{2}){15}|fe:80(?::[0-9a-f]{2}){14})(?![0-9a-f:])",
    ),
    "EUI-64 interface identifier": (
        [b"ff:fe", b"fffe"],
        rb"(?<![0-9a-f:])(?:[0-9a-f]{2}:){3}ff:fe(?::[0-9a-f]{2}){3}(?![0-9a-f:])"
        rb"|(?<![0-9a-f:])[0-9a-f]{4}:[0-9a-f]{2}ff:fe[0-9a-f]{2}:[0-9a-f]{4}(?![0-9a-f:])"
        rb"|(?<![0-9a-f])[0-9a-f]{6}fffe[0-9a-f]{6}(?![0-9a-f])",
    ),
    "NIC node GUID": (
        [b"node_guid"],
        rb"node_guid[=:]\s*(?!0000:5eef:10)[0-9a-f]{4}(?::[0-9a-f]{4}){3}",
    ),
    "ibv_devices GUID": (
        [b"node GUID"],
        rb"(?m)^[ \t]*\w+_\d+[ \t]+(?!00005eef10)[0-9a-f]{16}[ \t]*$",
    ),
    "NFS export volume": ([b":/volumes/"], rb":/volumes/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"),
    "slurmstepd job ID": ([b"slurmstepd"], rb"slurmstepd: \[\d"),
    "scheduler accounting row": (
        list(STATES),
        rb"(?m)^\d{5,7}(?:\.\w+)?[ \t]+(?:" + b"|".join(STATES) + rb")\b",
    ),
    "scheduler job ID": (
        ["作业".encode(), b"job", b"Job"],
        "(?:作业|\\b[Jj]ob\\b)[\\s#:=（(]*\\d{5,7}\\b".encode(),
    ),
}
COMPILED = {name: (literals, re.compile(pattern)) for name, (literals, pattern) in CHECKS.items()}


def published_files():
    for path in sorted(WIKI.rglob("*")):
        if path.is_file() and not path.is_symlink() and path not in GENERATED:
            if "__pycache__" not in path.parts:
                yield path


def identifiers(data):
    for name, (literals, regex) in COMPILED.items():
        if any(literal in data for literal in literals):
            for match in regex.finditer(data):
                yield name, match


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_no_private_hardware_or_scheduler_identifiers():
    findings = []
    for path in published_files():
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        for name, match in identifiers(data):
            line = data.count(b"\n", 0, match.start()) + 1
            findings.append(f"{path.relative_to(WIKI)}:{line}: {name}")
    assert not findings, "\n".join(findings[:50])


def test_identifier_patterns_accept_documentation_values():
    allowed = [
        b"GID: (GID_Index 1) 00:00:00:00:00:00:00:00:00:00:ff:ff:c0:00:02:03",
        b"GID: (GID_Index 1) 20:01:0d:b8:00:00:00:00:00:00:00:00:00:00:00:01",
        b"node_guid=0000:5eef:1000:000a",
        b"    device          \t   node GUID\n    ionic_0         \t00005eef10000002\n",
        b"slurmstepd: [<allocation>.3]",
        b"<allocation> FAILED 0:9",
        "作业 <allocation>，GPU 1,2".encode(),
    ]
    # Synthetic values in the published notations; none is a real address, GUID, volume or job.
    rejected = [
        b"GID: (GID_Index 1) 00:00:00:00:00:00:00:00:00:00:ff:ff:c0:a8:00:01",
        b"GID: (GID_Index 1) fd:00:00:00:00:00:00:01:02:00:00:ff:fe:00:00:01",
        b"GID: (GID_Index 0) fe:80:00:00:00:00:00:00:12:34:56:78:9a:bc:de:f0",
        b"node_guid=0200:00ff:fe00:0001",
        b"    device          \t   node GUID\n    ionic_0         \t020000fffe000001\n",
        b"192.0.2.1:/volumes/00000000-0000-4000-8000-000000000001 /mnt nfs",
        b"slurmstepd: [12345.3]",
        b"123456 FAILED 0:9",
        "作业 123456，GPU 1,2".encode(),
        b"(job\n# 123456)",
    ]
    assert [value for value in allowed if any(identifiers(value))] == []
    assert [value for value in rejected if not any(identifiers(value))] == []


def test_ledgers_and_handoffs_agree_on_redacted_paths():
    aliased, clear = {}, {}
    for manifest in sorted(WIKI.glob("handoffs/*/*/SOURCE.json")):
        for row in json.loads(manifest.read_text(encoding="utf-8")).get("source_files", []):
            path, digest = row.get("source_path"), row.get("source_path_sha256")
            if path and digest:
                (clear if sha256(path) == digest else aliased)[digest] = manifest.parent.name
    findings = []
    for ledger in sorted((WIKI / "graph/source-coverage").glob("*.json")):
        for record in json.loads(ledger.read_text(encoding="utf-8"))["records"]:
            for item in record.get("provenance", {}).get("source_files", []):
                digest = item.get("path_sha256")
                key = f"{ledger.name} {record.get('id')}"
                if digest in aliased and not item.get("path_redacted"):
                    findings.append(
                        f"{key}: publishes the original of a path {aliased[digest]} aliases"
                    )
                if item.get("path_redacted") and digest in clear:
                    findings.append(f"{key}: redacts a path that {clear[digest]} publishes")
    assert not findings, "\n".join(findings)
