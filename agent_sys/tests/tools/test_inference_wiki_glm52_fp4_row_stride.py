"""Keep the GLM-5.2 FP4 prefill row-stride Handoff's FP4 indexer files consistent.

Both serving arms mounted the fp4idx layer, a port of sglang#53424 to GLM-5.2 on SGLang
22b626be16. The candidate arm replaced only ``fp4_index_hip.py``, with the row-stride change.
The Handoff retains the baseline arm's ``fp4_index_hip.py``, the row-stride diff (003) and the
source's full fp4idx diff, which already contains the row-stride change. CI has no SGLang tree,
so these checks use only the retained files and the digests that the source and the README
record. They need no GPU, network, SGLang checkout or ``patch`` binary, and they show that:

* the retained baseline file plus the 003 diff give, byte for byte, the file whose digest the
  source records for the candidate arm's mount;
* reverse-applying the full diff's ``fp4_index_hip.py`` hunks to that file gives the digest that
  the README records for SGLang 22b626be16, so the full diff takes the upstream file to the
  candidate file, not to the baseline file, and the 003 diff no longer applies after it;
* the retained prefill ``environ.py`` diff defines the switch that the fp4idx layer reads, and
  the helper module that the operator bench imports is retained.

They do not rebuild the other eight fp4idx files, which needs an SGLang 22b626be16 tree. The
README records their digests.
"""

import ast
import hashlib
import io
import json
import re
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
HANDOFF = WIKI / "handoffs/glm-5-2/glm-sglmain-fp4-prefill-row-stride"
CODE = HANDOFF / "content/items/code"
ARTIFACTS = HANDOFF / "content/items/artifacts"
SOURCE_ROOT = "contributor/sglang-main-rebaseline-20261203/"
FP4_INDEX = "kernels/ops/attention/dsa/fp4_index_hip.py"
BASELINE = CODE / "patches-fp4idx" / FP4_INDEX
FULL_DIFF = CODE / "patches-fp4idx/sglang-fp4idx-on-22b626be16.diff"
TK_DIFF = ARTIFACTS / "003-sglang-fp4idx-tk-on-fp4idx.diff"
IX2_DIFF = CODE / "patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff"
HELPER = ARTIFACTS / "036-bench_fp4idx.py"
BENCH = ARTIFACTS / "004-bench_fp4_prefill_topk.py"
BENCH_RUNNER = ARTIFACTS / "005-bench_fp4_prefill_topk.sh"

# sha256 of fp4_index_hip.py in SGLang 22b626be16, as the baseline arm mounted it
# (patches-fp4idx) and as the candidate arm mounted it (patches-fp4idx-tk).
UPSTREAM = "aba460f90bfdf8a61d204fb14a607581c824c70dc81491db08f84a6480bf8074"
BASELINE_SHA = "a026cfecd501f16b24afdd8a76da0c4422c16cd0c829cd6933832b0e22cd0355"
CANDIDATE = "c1ca5a21ceddeaa8c711782324fe713f18c69e683141f23b2db2eb7b78d67180"
# sha256 of the srt/environ.py that the prefill mounted (patches-ix2).
PREFILL_ENVIRON = "9b69d7e6ab587abbbf337150c813d6594fd79939fb5328c2ef79469afb5e5447"
SWITCH = "SGLANG_USE_GLUON_DSA_PREFILL_LOGITS"
HUNK = re.compile(rb"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
STEP = re.compile(r"\| (\d)\. [^|]+ \| `([^`]+)` \| .* \| `([0-9a-f]{64})` \|$")

Hunk = tuple[int, list[bytes], int, list[bytes]]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lines(data: bytes) -> list[bytes]:
    """Split on newlines only, as diff does."""
    return io.BytesIO(data).readlines()


def file_hunks(diff: bytes) -> dict[str, list[Hunk]]:
    """Parse a plain or git unified diff into {new path: [(old start, old, new start, new)]}."""
    rows, parsed, current, index = lines(diff), {}, None, 0
    while index < len(rows):
        row = rows[index]
        index += 1
        if row.startswith(b"+++ "):
            name = row[4:].split(b"\t")[0].strip().decode()
            current = parsed.setdefault(name[2:] if name.startswith("b/") else name, [])
            continue
        match = HUNK.match(row)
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
        current.append((int(match[1]), old, int(match[3]), new))
    return parsed


def apply_hunks(data: bytes, hunks: list[Hunk], reverse: bool = False) -> bytes:
    """Apply hunks strictly: every hunk must match at its recorded line, without fuzz."""
    source, result, cursor = lines(data), [], 0
    for old_start, old, new_start, new in hunks:
        start, expected, replacement = (new_start, new, old) if reverse else (old_start, old, new)
        at = start - 1 if expected else start
        if at < cursor or source[at : at + len(expected)] != expected:
            raise ValueError(f"hunk at line {start} does not match")
        result += source[cursor:at] + replacement
        cursor = at + len(expected)
    return b"".join(result + source[cursor:])


def tk_hunks() -> list[Hunk]:
    parsed = file_hunks(TK_DIFF.read_bytes())
    assert list(parsed) == [f"python/sglang/{FP4_INDEX}"]
    return parsed[f"python/sglang/{FP4_INDEX}"]


def test_retained_files_match_their_source_digests():
    rows = json.loads((HANDOFF / "SOURCE.json").read_text(encoding="utf-8"))["source_files"]
    by_public = {row.get("public_path"): row for row in rows}
    retained = {
        FULL_DIFF: "patches/patches-fp4idx/sglang-fp4idx-on-22b626be16.diff",
        BASELINE: f"patches/patches-fp4idx/{FP4_INDEX}",
        IX2_DIFF: "patches/patches-ix2/sglang-47897-47872-52629-on-22b626be16.diff",
        TK_DIFF: "patches/patches-fp4idx-tk/sglang-fp4idx-tk-on-fp4idx.diff",
        HELPER: "scripts/bench_fp4idx.py",
    }
    for path, source in retained.items():
        row = by_public[path.relative_to(HANDOFF).as_posix()]
        digest = sha256(path.read_bytes())
        assert row["source_sha256"] == row["public_sha256"] == digest, path.name
        assert row["source_path"] == SOURCE_ROOT + source, path.name
    assert sha256(BASELINE.read_bytes()) == BASELINE_SHA


def test_row_stride_diff_turns_the_baseline_file_into_the_candidate_file():
    baseline = BASELINE.read_bytes()
    candidate = apply_hunks(baseline, tk_hunks())
    assert sha256(candidate) == CANDIDATE
    assert b"LOGITS_ROW_ALIGN = 256\n" in candidate
    assert b"LOGITS_ROW_ALIGN" not in baseline
    assert apply_hunks(candidate, tk_hunks(), reverse=True) == baseline


def test_full_fp4idx_diff_already_contains_the_row_stride_change():
    full = file_hunks(FULL_DIFF.read_bytes())
    assert len(full) == 9
    candidate = apply_hunks(BASELINE.read_bytes(), tk_hunks())
    upstream = apply_hunks(candidate, full[f"python/sglang/{FP4_INDEX}"], reverse=True)
    assert sha256(upstream) == UPSTREAM
    assert apply_hunks(upstream, full[f"python/sglang/{FP4_INDEX}"]) == candidate
    # After the full diff, the row-stride diff finds its change already in place.
    with pytest.raises(ValueError, match="does not match"):
        apply_hunks(candidate, tk_hunks())


def test_readme_records_the_rebuild_order_and_digests():
    steps: dict[str, list[tuple[str, str]]] = {}
    for row in (HANDOFF / "README.md").read_text(encoding="utf-8").splitlines():
        match = STEP.match(row)
        if match:
            steps.setdefault(match[2], []).append((match[1], match[3]))
    assert steps[FP4_INDEX] == [
        ("0", UPSTREAM),
        ("1", CANDIDATE),
        ("2", BASELINE_SHA),
        ("3", CANDIDATE),
    ]
    patched = {
        f"python/sglang/{name}" for name, rows in steps.items() if any(n == "1" for n, _ in rows)
    }
    assert patched == set(file_hunks(FULL_DIFF.read_bytes()))
    assert steps["srt/environ.py"] == [("4", PREFILL_ENVIRON)]


def test_prefill_environ_defines_the_switch_that_the_fp4idx_layer_reads():
    full = file_hunks(FULL_DIFF.read_bytes())
    indexer = full["python/sglang/srt/layers/attention/dsa/dsa_indexer_hip.py"]
    read = f"envs.{SWITCH}".encode()
    assert any(read in line for _, old, _, new in indexer for line in new if line not in old)
    environ = file_hunks(IX2_DIFF.read_bytes())["python/sglang/srt/environ.py"]
    definition = f"{SWITCH} = ".encode()
    assert any(
        line.strip().startswith(definition)
        for _, old, _, new in environ
        for line in new
        if line not in old
    )


def test_operator_bench_helper_and_fp4idx_symbol_are_retained():
    bench = BENCH.read_text(encoding="utf-8")
    assert "import bench_fp4idx as B" in bench
    assert "/fp4bench/bench_fp4idx.py" in BENCH_RUNNER.read_text(encoding="utf-8")
    ast.parse(HELPER.read_text(encoding="utf-8"), str(HELPER))
    assert "f4.aiter_has_fp4_mqa_logits()" in bench
    assert "def aiter_has_fp4_mqa_logits(" in BASELINE.read_text(encoding="utf-8")
