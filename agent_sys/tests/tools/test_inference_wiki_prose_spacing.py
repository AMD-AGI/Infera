"""Keep words and labels apart from the numbers they report in Graph prose.

PR 272 and PR 278 both published relationship and ledger text in which a word ran into its value,
for example 'headroom17.45 GB', 'TTFT7.677→6.627 s' and 'December5.'. A text search for the value
or the phrase misses such records. This check scans every prose field of the relationships
(graph/routes/*.json), the source ledgers (graph/source-coverage/*.json) and
graph/missing-handoffs.json, outside backticks, for three fusions:

- a lowercase word of four or more letters glued to a number, optionally through a sign;
- a month name or abbreviation glued to a day;
- TTFT, ITL or TPOT glued to a number.

Identifier fields (IDs, locators, paths, digests, run IDs, tags) are not prose and are skipped.
A match preceded by a letter, digit or identifier joiner, or followed by a letter, underscore or
hyphen, is part of an identifier such as fanin4-v3, mxfp4_quant_rt or idxf1a. Identifiers that
still match are listed in ALLOWED with the reason.
"""

import json
import re
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
    "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
FUSED = re.compile(
    r"(?<![A-Za-z0-9_\-./#:=+@])"
    r"(?:[a-z]{4,}|(?:" + MONTHS + r")|TTFT|ITL|TPOT)"
    r"[−+]?\d[\d.,]*(?![A-Za-z_\-])"
)
CODE = re.compile(r"`[^`]*`")
HEX = re.compile(r"[0-9a-f]{7,40}")
IDENTIFIER_KEYS = {
    "id", "lines", "handoff", "experience", "experiences", "routes", "run", "run_ids",
    "source_records", "relationship", "task", "tags", "signal_keys", "disposition",
    "handoff_status", "role", "packup", "source_author",
}  # fmt: skip
IDENTIFIER_SUFFIXES = ("_id", "path", "locator", "sha256", "revision", "manifest", "timestamp")

# Identifiers and expressions that legitimately put digits right after four or more letters.
ALLOWED = {
    "agrs5": "AITER AG/RS arm label (r6 '(agrs5)')",
    "dcpx6": "DCP fan-out configuration label",
    "driver619": "historical run label for the amdgpu 6.19 driver analysis",
    "dwave720": "decode-wave arm label",
    "exact64": "MX_QK exact64 kernel path",
    "fork13": "directory fork13/upstream-validate/results",
    "fused2": "fused indexer grouping kernel",
    "gemm1": "MoE GEMM stage 1",
    "gemm2": "MoE GEMM stage 2",
    "libamdhip64": "HIP runtime library name",
    "part2": "second part of the Muse vLLM external-host patch (route muse-vllm-exthost-part2)",
    "requests+0.83": "step-fit formula 27.5+0.592×requests+0.83×M",
    "startup+4": "'startup+4 cycles': startup plus four cycles",
}


def prose(value, key=None, path=""):
    """Yield (path, text) for every string that is not an identifier field."""
    if isinstance(value, str):
        if key not in IDENTIFIER_KEYS and not str(key).endswith(IDENTIFIER_SUFFIXES):
            yield path, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from prose(item, name, f"{path}.{name}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            label = item.get("id", index) if isinstance(item, dict) else index
            yield from prose(item, key, f"{path}[{label}]")


def fusions(text):
    """Return the fused word+number tokens in text, outside backticks and commit IDs."""
    masked = CODE.sub(lambda match: " " * len(match.group(0)), text)
    found = []
    for match in FUSED.finditer(masked):
        token = match.group(0).rstrip(".,")
        start = match.start()
        while start > 0 and not masked[start - 1].isspace():
            start -= 1
        end = match.end()
        while end < len(masked) and not masked[end].isspace():
            end += 1
        if HEX.fullmatch(masked[start:end].strip(".,;:()")):
            continue
        if token not in ALLOWED:
            found.append(token)
    return found


def graph_files():
    files = sorted((WIKI / "graph/routes").glob("*.json"))
    files += sorted((WIKI / "graph/source-coverage").glob("*.json"))
    return files + [WIKI / "graph/missing-handoffs.json"]


def test_graph_prose_keeps_words_and_numbers_apart():
    findings = []
    for file in graph_files():
        for path, text in prose(json.loads(file.read_text(encoding="utf-8"))):
            findings += [f"{file.relative_to(WIKI)}:{path}: {token}" for token in fusions(text)]
    assert not findings, "insert a space between the word and the number:\n" + "\n".join(findings)


@pytest.mark.parametrize(
    ("text", "token"),
    [
        ("Plan A raises postcapture headroom17.45 GB (10,864,128 KV tokens)", "headroom17.45"),
        ("at 1024 gives283 us transport and 1106 us layer versus410/1302 us", "gives283"),
        ("Request-count imbalance worsened1.02→1.45 ms", "worsened1.02"),
        ("(later baseline829,392, repeat831,215 near noise)", "baseline829,392"),
        ("per-rank D running8.35→9.79, D transfer-wait8.28→5.21", "running8.35"),
        ("miss 5,636.8→4,730.8 tokens (−16.07%), mean TTFT7.677→6.627 s", "TTFT7.677"),
        ("Sum of eight D NIC RX rates15.54→4.89 GB/s (−68.5%)", "rates15.54"),
        ("matched9,307 requests D allocation waiting−57.43%", "matched9,307"),
        ("GLM-5.2 source SGLang-main December5 original raw Chrome traces", "December5"),
        ("Nov18–19. GEM VMM import via dma-buf posix handle.", "Nov18"),
        ("AMD DEP8 composite recipe303,695 tok/s/GPU", "recipe303,695"),
        ("matched 9,091 trace turns with queue−43.78%, TTFT−22.63%.", "queue−43.78%"),
    ],
)
def test_fusions_from_the_review_are_detected(text, token):
    assert token.rstrip("%") in [found.rstrip("%") for found in fusions(text)]


@pytest.mark.parametrize(
    "text",
    [
        "Plan A raises postcapture headroom 17.45 GB (10,864,128 KV tokens)",
        "fanin4-v3 (four senders) passed 16/16 and fanin8-v3 passed 32/32",
        "Later c15 retains mxfp4_quant_rt directly; GLM-5.2 vLLM v0.34 on gfx950 with bf16",
        "nightly bbeefbde4d09, head 0a51b892; Mooncake faae8dd4 transfer route",
        "files under `results/headroom17.45/` and `sha256 0e9c1a37`",
        "MoE gemm2 is slower than gemm1; three nodes (idxf1a, idxf1b, idxf1c)",
        "C104 60,170, C120 64,331; mean TTFT 7.677→6.627 s; Nov 18–19",
    ],
)
def test_identifiers_and_spaced_values_pass(text):
    assert fusions(text) == []


# A SOURCE.json projection or disposition note is built from sentences; each must end with a
# period before the next one starts (HY-09). The sentence openers below are the ones the Wiki's
# notes use, including the notes appended for the translation and the name aliases.
RUN_TOGETHER = re.compile(
    r"[A-Za-z0-9)\]] (?=(?:Site identifiers|Parameterized site-specific|Additional cluster|"
    r"Source locator|Portable environment-based|Container|The site-root|Numeric doc|"
    r"NIC node|Private RDMA|Translated from Chinese|Contributor, maintainer)\b)"
)


def test_projection_notes_end_each_sentence():
    run_together = []
    for manifest in sorted(WIKI.glob("handoffs/*/*/SOURCE.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for row in data.get("source_files", []) + data.get("published_files", []):
            for key in ("projection", "disposition"):
                note = row.get(key)
                if isinstance(note, str) and RUN_TOGETHER.search(note):
                    run_together.append(f"{manifest.parent.name} {key}: {note[:120]}")
    assert run_together == [], "\n".join(run_together[:20])


@pytest.mark.parametrize(
    ("note", "fixed"),
    [
        (
            "original text with credential values parameterized Source locator uses a deployment alias.",
            "original text with credential values parameterized. Source locator uses a deployment alias.",
        ),
        (
            "public hygiene projection Translated from Chinese into English line by line.",
            "public hygiene projection. Translated from Chinese into English line by line.",
        ),
        (
            "modified for public release Contributor, maintainer and site names are replaced.",
            "modified for public release. Contributor, maintainer and site names are replaced.",
        ),
        (
            "Mounted by the Plan A kit (line 149) Contributor, maintainer and site names are replaced.",
            "Mounted by the Plan A kit (line 149). Contributor, maintainer and site names are replaced.",
        ),
    ],
)
def test_run_together_projection_is_detected(note, fixed):
    assert RUN_TOGETHER.search(note)
    assert not RUN_TOGETHER.search(fixed)
