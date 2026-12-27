"""Keep the DeepSeek-V4.1 P7 uniform E4M3 KV Handoff rebuildable from its own files.

The measured P7 build replaced three SGLang files with full overlay copies that also
contain the P5 fused prefill epilogue, which no Handoff ships as a step of its own. The
Handoff therefore retains those three files byte-identically and keeps its P6/P7 diffs as
change records. These checks use the standard library only: no GPU, no network, no SGLang
checkout and no ``patch`` binary.
"""

import ast
import builtins
import hashlib
import io
import json
import re
import symtable
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
HANDOFFS = WIKI / "handoffs/deepseek-v4-1-flash"
HANDOFF = HANDOFFS / "dsv41-sglang-uniform-e4m3-kv"
CODE = HANDOFF / "content/items/code"
P4_PACKAGE = HANDOFFS / "dsv41-sglang-p4-vllm-sparse-prefill/content/items/code/p4_vsmla"

# md5 of the measured P7 overlay files, as the source overlays/README.md (P7 row) and
# MD5SUMS.txt record them. The P4 package files are the unchanged P7 copies.
MEASURED = {
    "overlay/deepseek_v4_backend_hip_radix.py": "58bf5fb00d2e0aedcb0ef7a38e5ec97c",
    "overlay/deepseek_v4.py": "259bb07e8fcb3af58c9963a36d0b14b4",
    "overlay/p4_vsmla/driver.py": "377257e66e9b27aaa5dc18c97b526450",
}
P4_UNCHANGED = {
    "__init__.py": "4bdff66dffbbf060628e1ae875c00cb1",
    "sparse_mla_fp8_gluon.py": "3cdda146f79c15d80e6d510eca945b73",
    "sparse_mla_gluon.py": "9d2cad75e8d81075954889c794f2c4f6",
}
# Reverse-applying each change record in turn gives the P6 and then the P5 file the source
# recorded (overlays/MD5SUMS_p6.txt, overlays/MD5SUMS_p4_p5_gemm.txt). The model did not
# change from P6 to P7.
CHANGE_RECORDS = {
    "overlay/deepseek_v4_backend_hip_radix.py": [
        ("p7_vs_p6_deepseek_v4_backend_hip_radix.diff", "b74190102b36bd144c25550199a272f8"),
        ("p6_vs_p5_backend.diff", "73e6a7cc273ad910ba3aa08730908785"),
    ],
    "overlay/p4_vsmla/driver.py": [
        ("p7_vs_p6_driver.diff", "2adcafd4edf5f5e63d221c1813554470"),
        ("p6_vs_p5_driver.diff", "8536d455db7f6216eb5ba3e8c75d9cee"),
    ],
    "overlay/deepseek_v4.py": [("p6_vs_p5_model.diff", "8e6ddcd7808fdf7f808d59a4fff7204e")],
}
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
MODULE_NAMES = frozenset(dir(builtins)) | {
    "__annotations__",
    "__builtins__",
    "__cached__",
    "__doc__",
    "__file__",
    "__loader__",
    "__name__",
    "__package__",
    "__path__",
    "__spec__",
}


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def lines(data: bytes) -> list[bytes]:
    """Split on newlines only, as diff does."""
    return io.BytesIO(data).readlines()


def hunks(diff: bytes) -> list[tuple[int, list[bytes], int, list[bytes]]]:
    """Parse a plain unified diff into (old start, old lines, new start, new lines)."""
    rows, parsed, index = lines(diff), [], 0
    while index < len(rows):
        match = HUNK.match(rows[index])
        index += 1
        if not match:
            continue
        old_count = int(match[2] or b"1")
        new_count = int(match[4] or b"1")
        old, new = [], []
        while len(old) < old_count or len(new) < new_count:
            tag, text = rows[index][:1], rows[index][1:]
            index += 1
            if tag not in (b" ", b"-", b"+"):
                raise ValueError(f"unsupported diff line {tag!r}")
            if tag != b"+":
                old.append(text)
            if tag != b"-":
                new.append(text)
        if len(old) != old_count or len(new) != new_count:
            raise ValueError("hunk body does not match its header")
        parsed.append((int(match[1]), old, int(match[3]), new))
    return parsed


def apply_hunks(data: bytes, diff: bytes, reverse: bool = False) -> bytes:
    """Apply a diff strictly: every hunk must match at its recorded line, without fuzz."""
    source, result, cursor = lines(data), [], 0
    for old_start, old, new_start, new in hunks(diff):
        start, expected, replacement = (new_start, new, old) if reverse else (old_start, old, new)
        at = start - 1 if expected else start
        if at < cursor or source[at : at + len(expected)] != expected:
            raise ValueError(f"hunk at line {start} does not match")
        result += source[cursor:at] + replacement
        cursor = at + len(expected)
    return b"".join(result + source[cursor:])


def _annotations(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arguments = node.args
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if argument is not None and argument.annotation is not None:
                    yield argument.annotation
            if node.returns is not None:
                yield node.returns
        elif isinstance(node, ast.AnnAssign):
            yield node.annotation


def undefined_names(source: str, filename: str) -> set[str]:
    """Names that no reachable scope binds, in the sense of pyflakes/ruff F821.

    Executed references use the compiler's own symbol tables, so a name that is a parameter
    of one function but read as a global in another is reported. Annotations, which
    ``from __future__ import annotations`` leaves unevaluated, must name something the
    module binds somewhere. Names inside string annotations are not parsed.
    """
    tree = ast.parse(source, filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names):
            raise ValueError(f"{filename}: a star import hides the module's names")
    top = symtable.symtable(source, filename, "exec")
    tables, pending = [], [top]
    while pending:
        table = pending.pop()
        tables.append(table)
        pending.extend(table.get_children())
    module, anywhere = set(MODULE_NAMES), set()
    for table in tables:
        for symbol in table.get_symbols():
            bound = symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
            if bound or symbol.is_parameter():
                anywhere.add(symbol.get_name())
            if bound and (table is top or symbol.is_declared_global()):
                module.add(symbol.get_name())
    found = {
        symbol.get_name()
        for table in tables
        for symbol in table.get_symbols()
        if symbol.is_referenced()
        and symbol.get_name() not in module
        and (table is top or symbol.is_global())
    }
    for annotation in _annotations(tree):
        for node in ast.walk(annotation):
            if isinstance(node, ast.Name) and node.id not in module | anywhere:
                found.add(node.id)
    return found


def test_retained_p7_files_match_their_source_digests_and_the_documented_steps():
    rows = json.loads((HANDOFF / "SOURCE.json").read_text(encoding="utf-8"))["source_files"]
    by_public = {row.get("public_path"): row for row in rows}
    for retained, measured in MEASURED.items():
        data = (CODE / retained).read_bytes()
        row = by_public[f"content/items/code/{retained}"]
        digest = hashlib.sha256(data).hexdigest()
        assert row["source_sha256"] == row["public_sha256"] == digest, retained
        assert row["source_path"].endswith(
            "/overlays/p7_vllm_kvfmt_decode/" + retained.removeprefix("overlay/")
        )
        assert md5(data) == measured, retained
    for name, measured in P4_UNCHANGED.items():
        assert md5((P4_PACKAGE / name).read_bytes()) == measured, name

    # Every copy step of the README names the md5 of the file it copies.
    copied = {}
    for row in (HANDOFF / "README.md").read_text(encoding="utf-8").splitlines():
        if not row.startswith("| 2. Copy |"):
            continue
        target, source, expected = (cell.strip() for cell in row.strip("|").split("|")[1:])
        target = target.strip("`")
        link = re.search(r"\]\((content/items/code/[^)]+)\)", source)
        local = HANDOFF / link[1] if link else P4_PACKAGE / Path(target).name
        copied[target] = md5(local.read_bytes())
        assert expected == f"`{copied[target]}`", target
    assert {Path(target).name for target in copied} == {
        "deepseek_v4_backend_hip_radix.py",
        "deepseek_v4.py",
        "driver.py",
        *P4_UNCHANGED,
    }


@pytest.mark.parametrize("retained", sorted(CHANGE_RECORDS))
def test_change_records_reverse_to_the_recorded_p6_and_p5_files(retained):
    readme = (HANDOFF / "README.md").read_text(encoding="utf-8")
    data = (CODE / retained).read_bytes()
    for name, recorded in CHANGE_RECORDS[retained]:
        diff = (CODE / "patches" / name).read_bytes()
        older = apply_hunks(data, diff, reverse=True)
        assert md5(older) == recorded, name
        assert recorded in readme, name
        assert apply_hunks(older, diff) == data, name
        data = older


@pytest.mark.parametrize(
    "path",
    sorted(CODE.rglob("*.py")) + sorted(P4_PACKAGE / name for name in P4_UNCHANGED),
    ids=lambda path: path.name,
)
def test_rebuild_python_files_have_no_undefined_names(path):
    assert undefined_names(path.read_text(encoding="utf-8"), str(path)) == set()


def test_undefined_name_check_catches_a_rebuild_without_the_p5_step():
    # Rebuilding P7 without P5 left the uniform-layout OPUS prefill reading p5_wo_a_mxfp8,
    # which only the P5 step adds to _forward_prefill_opus. Removing that parameter again
    # must be reported.
    source = (CODE / "overlay/deepseek_v4_backend_hip_radix.py").read_text(encoding="utf-8")
    signature = (
        "        inv_rope: Optional[Tuple[torch.Tensor, torch.Tensor]],\n"
        "        p5_wo_a_mxfp8: Optional[dict] = None,\n"
        "    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:\n"
    )
    assert source.count(signature) == 1
    broken = source.replace(signature, signature.replace(signature.splitlines(True)[1], ""))
    assert undefined_names(broken, "p5-less backend") == {"p5_wo_a_mxfp8"}
