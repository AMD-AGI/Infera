"""Keep the measured overlay inputs of the GLM-5.2 vLLM optimization Handoffs reachable.

These Handoffs back positive Graph experiences, so an agent must be able to reach the code that
the experiences measured. Every helper script that a shipped launcher calls under a ``scripts/``
directory, every helper module that a shipped Python file imports, and every vLLM module that an
added line of a shipped overlay diff imports, must be published in the Wiki (identified by its
original source path in a ``SOURCE.json``) or declared in the Handoff's ``content/result.json``
``missing`` list. A declaration names the file and carries a ``revision:path:sha256`` locator, a
``handoffs/<model>/<id>`` reference to the Handoff that publishes it, or the statement that it is
absent from the pinned sources. A stock vLLM module that an overlay diff newly imports belongs in
``UPSTREAM_VLLM_MODULES``. The sync-skip overlay generator must also rebuild the measured overlay
from the vLLM v0.34.0 file that the a1 build recorded. Standard library only: no GPU, network or
vLLM checkout.
"""

import ast
import functools
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
HANDOFFS = WIKI / "handoffs"
CHECKED = (
    "glm-5-2/glm-vllm-sparse-metadata-syncskip",
    "glm-5-2/glm-vllm-sorted-exact-decode-topk",
    "glm-5-2/glm-vllm-gluon-indexer-flattened-rows",
)
# Packages that the vLLM image provides; anything else outside the standard library is a helper.
RUNTIME = frozenset({"aiter", "numpy", "torch", "triton", "vllm"})
# Stock vLLM modules that a checked overlay diff newly imports: the prefill CPU-tier diff of the
# sync-skip Handoff imports find_loaded_library from vLLM v0.34.0's vllm/utils/system_utils.py.
UPSTREAM_VLLM_MODULES: frozenset[str] = frozenset({"vllm.utils.system_utils"})
SCRIPT = re.compile(r"\bscripts/([\w.-]+\.py)\b")
VLLM_IMPORT = re.compile(
    r"^\+\s*(?:from\s+(vllm(?:\.\w+)*)\s+import\s+(.*)|import\s+(vllm(?:\.\w+)*))"
)
LOCATOR = re.compile(r"\b[0-9a-f]{40}:([^\s:]+):[0-9a-f]{64}\b")
REFERENCE = re.compile(r"\bhandoffs/([\w-]+/[\w-]+)")
ABSENT = "absent from the pinned sources"
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")

SYNC = HANDOFFS / "glm-5-2/glm-vllm-sparse-metadata-syncskip/content/items/artifacts"
# md5 of the image's vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py, as the a1 build
# recorded it (012-syncskip-build-test.txt, line 1).
SYNC_BASE_MD5 = "5225c3223fb0f288f8958ea8816ce507"


@functools.cache
def published_digests(model: Path) -> frozenset[str]:
    """Original digests that some Handoff of a model publishes as a file."""
    digests = set()
    for sibling in model.iterdir():
        manifest = sibling / "SOURCE.json"
        if not manifest.is_file():
            continue
        for row in json.loads(manifest.read_text(encoding="utf-8")).get("source_files", []):
            if (
                row.get("public_path")
                and row.get("source_sha256")
                and (sibling / row["public_path"]).is_file()
            ):
                digests.add(row["source_sha256"])
    return frozenset(digests)


def published_sources(handoff: Path) -> set[str]:
    """Original paths a Handoff publishes, including provenance rows (no public path) whose
    original bytes another Handoff of the model publishes and the README links."""
    rows = json.loads((handoff / "SOURCE.json").read_text(encoding="utf-8"))["source_files"]
    reused = published_digests(handoff.parent)
    return {
        row["source_path"]
        for row in rows
        if row.get("public_path") or (row.get("source_sha256") and row["source_sha256"] in reused)
    }


def mentions(text: str, name: str) -> bool:
    return re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", text) is not None


def declared(handoff: Path, name: str) -> bool:
    result = json.loads((handoff / "content/result.json").read_text(encoding="utf-8"))
    for item in result.get("missing", []):
        if not mentions(item, name):
            continue
        if ABSENT in item or any(path.endswith("/" + name) for path in LOCATOR.findall(item)):
            return True
        for reference in REFERENCE.findall(item):
            other = HANDOFFS / reference
            if (other / "SOURCE.json").is_file() and any(
                source.endswith("/" + name) for source in published_sources(other)
            ):
                return True
    return False


def resolves(handoff: Path, name: str) -> bool:
    published = any(source.endswith("/" + name) for source in published_sources(handoff))
    return published or declared(handoff, name)


def shell_code(text: str) -> str:
    """Drop comment lines and trailing comments, which name scripts without calling them."""
    code = []
    for line in text.splitlines():
        if not line.lstrip().startswith("#"):
            code.append(re.split(r"\s#", line, maxsplit=1)[0])
    return "\n".join(code)


def helper_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return {name for name in names if name not in sys.stdlib_module_names | RUNTIME}


def added_vllm_imports(diff: str) -> list[tuple[str, ...]]:
    """For each vLLM import that a diff adds, the dotted modules it may name.

    ``from P import N`` names module ``P.N`` or an attribute of module ``P``.
    """
    imports = []
    for line in diff.splitlines():
        match = VLLM_IMPORT.match(line)
        if line.startswith("+++") or not match:
            continue
        if match[3]:
            imports.append((match[3],))
            continue
        names = [part.split(" as ")[0].strip() for part in match[2].strip("() \\").split(",")]
        imports.append((match[1], *(f"{match[1]}.{name}" for name in names if name.isidentifier())))
    return imports


def payloads(handoff: Path, suffix: str) -> list[Path]:
    return sorted(
        path for path in (handoff / "content/items").rglob(f"*{suffix}") if path.is_file()
    )


@pytest.mark.parametrize("entry", CHECKED)
def test_launcher_scripts_are_published_or_declared(entry):
    handoff = HANDOFFS / entry
    launchers = payloads(handoff, ".sh")
    assert launchers, "the check expects the Handoff's launchers"
    unresolved = [
        f"{path.name}: scripts/{name}"
        for path in launchers
        for name in sorted(set(SCRIPT.findall(shell_code(path.read_text(encoding="utf-8")))))
        if not resolves(handoff, f"scripts/{name}")
    ]
    assert not unresolved, unresolved


@pytest.mark.parametrize("entry", CHECKED)
def test_python_helper_modules_are_published_or_declared(entry):
    handoff = HANDOFFS / entry
    unresolved = [
        f"{path.name}: {module}"
        for path in payloads(handoff, ".py")
        for module in sorted(helper_modules(path))
        if not resolves(handoff, f"{module}.py")
    ]
    assert not unresolved, unresolved


@pytest.mark.parametrize("entry", CHECKED)
def test_overlay_diff_imports_are_published_or_declared(entry):
    handoff = HANDOFFS / entry
    unresolved = [
        f"{path.name}: {modules[-1]}"
        for path in payloads(handoff, ".diff")
        for modules in added_vllm_imports(path.read_text(encoding="utf-8"))
        if not UPSTREAM_VLLM_MODULES.intersection(modules)
        and not any(resolves(handoff, module.replace(".", "/") + ".py") for module in modules)
    ]
    assert not unresolved, unresolved


def test_added_vllm_imports_name_the_module_or_its_attribute():
    diff = "\n".join(
        (
            "+++ b/vllm/v1/attention/ops/x.py",
            "+    from vllm.v1.attention.ops import new_kernel as k",
            "+    from vllm.v1.attention.ops.new_kernel import (",
            "+import vllm.envs",
            " from vllm.platforms import current_platform",
            "+import os",
        )
    )
    assert added_vllm_imports(diff) == [
        ("vllm.v1.attention.ops", "vllm.v1.attention.ops.new_kernel"),
        ("vllm.v1.attention.ops.new_kernel",),
        ("vllm.envs",),
    ]


def test_declarations_need_a_locator_reference_or_absence(tmp_path):
    handoff = tmp_path / "handoffs/model/entry"
    (handoff / "content").mkdir(parents=True)
    (handoff / "SOURCE.json").write_text(json.dumps({"source_files": []}), encoding="utf-8")
    result = handoff / "content/result.json"
    helper, dplb = "scripts/helper.py", "scripts/make_dplb_kv_overlay.py"
    for name, item, expected in (
        (helper, "`scripts/helper.py` is not shipped.", False),
        (helper, f"`scripts/helper.py` is {'0' * 40}:dir/scripts/helper.py:{'1' * 64}.", True),
        (helper, f"`scripts/helper.py` is {'0' * 40}:dir/scripts/other.py:{'1' * 64}.", False),
        (helper, f"`scripts/helper.py` is {ABSENT}.", True),
        (helper, f"`scripts/my_helper.py` is {ABSENT}.", False),
        # The referenced Handoff must publish the file; a sentence's full stop is not part of it.
        (dplb, f"`{dplb}` in handoffs/glm-5-2/glm-vllm-decode-kv-weighted-engine-lb.", True),
        (dplb, f"`{dplb}` in handoffs/glm-5-2/glm-vllm-sparse-metadata-syncskip.", False),
    ):
        result.write_text(json.dumps({"missing": [item]}), encoding="utf-8")
        assert declared(handoff, name) is expected, item


def lines(data: bytes) -> list[bytes]:
    return io.BytesIO(data).readlines()


def unapply(data: bytes, diff: bytes) -> bytes:
    """Reverse a plain unified diff strictly: every hunk must match at its recorded line."""
    source, rows, result, cursor, index = lines(data), lines(diff), [], 0, 0
    while index < len(rows):
        match = HUNK.match(rows[index])
        index += 1
        if not match:
            continue
        old, new = [], []
        while len(old) < int(match[2] or b"1") or len(new) < int(match[4] or b"1"):
            tag, text = rows[index][:1], rows[index][1:]
            index += 1
            assert tag in (b" ", b"-", b"+"), tag
            if tag != b"+":
                old.append(text)
            if tag != b"-":
                new.append(text)
        at = int(match[3]) - 1 if new else int(match[3])
        assert at >= cursor and source[at : at + len(new)] == new, f"hunk {match[0]!r}"
        result += source[cursor:at] + old
        cursor = at + len(new)
    return b"".join(result + source[cursor:])


def test_syncskip_generator_rebuilds_the_measured_overlay(tmp_path):
    overlay = (SYNC / "047-rocm_aiter_mla_sparse.py").read_bytes()
    base = unapply(overlay, (SYNC / "046-rocm_aiter_mla_sparse.py.diff").read_bytes())
    recorded = (SYNC / "012-syncskip-build-test.txt").read_text(encoding="utf-8").split()[0]
    assert hashlib.md5(base).hexdigest() == recorded == SYNC_BASE_MD5
    (tmp_path / "original.py").write_bytes(base)
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-B",
            str(SYNC / "044-make_syncskip_overlay.py"),
            str(tmp_path / "original.py"),
            str(tmp_path / "overlay.py"),
        ],
        check=True,
        timeout=60,
    )
    assert (tmp_path / "overlay.py").read_bytes() == overlay
