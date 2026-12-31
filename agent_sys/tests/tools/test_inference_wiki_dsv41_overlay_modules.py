"""Keep the DeepSeek-V4.1 Handoffs' runtime overlay modules shipped or declared missing.

The contributor DSv4.1 serving Handoffs retain launch commands and arm scripts that switch on the
source's runtime overlay. Each ``instr/<module>.py`` is imported by its ``.pth`` file and patches
vLLM only when its switch is set: a ``VPD_*`` variable, ``AUX_STREAM_PRIORITY`` or
``VLLM_UVA_VMM``. An arm also adds modules to the mounted set through ``EXTRA_INSTR``. For every
switch and ``EXTRA_INSTR`` name in a retained script, a Handoff must either ship the module and its
``.pth`` file as SOURCE.json source rows, or name the module in ``content/result.json`` ``missing``
with a ``revision:path:sha256`` locator. The same applies to the files a shipped module loads, and to
the decode MoE table that ``AITER_CONFIG_FMOE`` names; a ``missing`` item may instead name, by its
relative path, the table excerpt that a sibling Handoff ships. A loaded file that is an unchanged
upstream file may instead be registered: its SOURCE.json row names ``upstream_repository``,
``upstream_revision`` and ``upstream_path`` and ships nothing. Standard library only: no GPU, no
network and no source checkout.
"""

import functools
import hashlib
import json
import re
from pathlib import Path

import pytest

WIKI = Path(__file__).resolve().parents[2] / "inference_wiki"
HANDOFFS = WIKI / "handoffs/deepseek-v4-1-flash"
SCRIPT_SUFFIXES = (".cmd", ".sh", ".sbatch", ".inc")

# Switch name (full match) -> overlay modules that read it. The first group of each module's
# environment reads in the source instr/ tree; a name that matches nothing fails the check.
SWITCHES = (
    (r"VPD_P_SPF(?:_\w+)?", ("p_spf",)),
    (r"VPD_P_MOE_CHUNK\w*", ("p_moe_chunk", "p_moe_chunk2", "p_moe_chunk3")),
    (r"VPD_P_FP8_COMBINE(?:_\w+)?", ("p_fp8_combine",)),
    (r"VPD_P_FP4_PASS\w*", ("p_fp4_passthrough",)),
    (r"VPD_P_FP4_DISPATCH2", ("p_fp4_dispatch2",)),
    (r"VPD_P_FP4_(?:DISPATCH|MIN_TOKENS|MAX_TOKENS)", ("p_fp4_dispatch", "p_fp4_dispatch2")),
    (r"VPD_P_SMLA_ROPE(?:_\w+)?", ("p_smla_rope",)),
    (r"VPD_P_REPLAY_COUNT(?:_\w+)?", ("p_replay_count",)),
    (r"VPD_D_A4W4_\w+", ("d_a4w4_dispatch",)),
    (r"VPD_D_TOPK1", ("d_topk_single",)),
    (r"VPD_D_SMLA_FLYDSL(?:_\w+)?", ("d_smla_flydsl",)),
    (r"VPD_D_CUSHION_\w+", ("d_alloc_cushion",)),
    (r"VPD_D_FP8_DISPATCH(?:_\w+)?", ("d_fp8_dispatch", "d_fp4_dispatch")),
    (r"VPD_D_FP4_DISPATCH(?:_\w+)?", ("d_fp4_dispatch",)),
    (r"VPD_FP8_COMBINE_G(?:_\w+)?", ("fp8_combine_g",)),
    (r"VPD_STEPLOG_\w+", ("vpd_steplog",)),
    (r"VPD_ENGRAM_XLEG(?:_\w+)?", ("engram_xleg",)),
    (r"VPD_UMBP_XFER_TIMING(?:_\w+)?", ("umbp_xfer_timing",)),
    (r"AUX_STREAM_PRIORITY", ("aux_prio",)),
    (r"VLLM_UVA_VMM(?:_MIN_BYTES)?", ("uva_vmm",)),
)
# Files a module imports or loads at run time, as source path suffixes.
REQUIRES = {
    "p_fp4_passthrough": ("/instr/mxfp4_quant_rt.py", "/instr/mxfp4_quant_rt.pth"),
    "d_a4w4_dispatch": ("/instr/mxfp4_quant_rt.py", "/instr/mxfp4_quant_rt.pth"),
    "p_smla_rope": (
        "/vendor/aiter7997-b7c8a1cc/aiter/ops/triton/attention/sparse_mla.py",
        "/vendor/aiter7997-b7c8a1cc/aiter/ops/triton/_gluon_kernels/gfx950/attention/"
        "sparse_mla_fp8.py",
    ),
    "d_smla_flydsl": (
        "/vendor/aiter8366-468965bd/aiter/ops/flydsl/sparse_mla_decode_fp8_h64.py",
        "/vendor/aiter8366-468965bd/aiter/ops/flydsl/kernels/sparse_mla_decode_fp8_h64.py",
    ),
}
ASSIGNMENT = re.compile(r"(?<![\w$])((?:VPD_|AUX_STREAM_PRIORITY|VLLM_UVA_VMM)\w*)=")
EXTRA_INSTR = re.compile(r'EXTRA_INSTR="\$\{EXTRA_INSTR:-\} ([^"]+)"')
LOOP = re.compile(r"\bfor\s+(\w+)\s+in\s+([^;]+);\s*do\b")
TEST = re.compile(r"\[\[.*?\]\]")
LOCATOR = re.compile(r"\b[0-9a-f]{40}:(contributor/[^\s:]+):[0-9a-f]{64}\b")
SIBLING_PAYLOAD = re.compile(r"\.\./([\w.-]+)/(content/items/codes?/[\w./-]+)")


def script_switches(text):
    """Return (switch names, EXTRA_INSTR module names) that a retained script sets."""
    switches, names, loops = set(), set(), {}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        line = TEST.sub(" ", line)  # [[ $x == VPD_A=* ]] filters a variable, it sets nothing
        if loop := LOOP.search(line):
            loops[loop[1]] = loop[2].split()
        switches.update(ASSIGNMENT.findall(line))
        for match in EXTRA_INSTR.finditer(line):
            for word in match[1].split():
                if word.startswith("$"):
                    names.update(loops.get(word.lstrip("$").strip("{}"), ()))
                else:
                    names.add(word)
    return switches, names


def modules_for(switch):
    for pattern, modules in SWITCHES:
        if re.fullmatch(pattern, switch):
            return modules
    return None


def sibling_table(handoff, text):
    """Whether a text names a sibling Handoff's shipped excerpt of a ``tuned_fmoe.csv`` source."""
    for name, public in SIBLING_PAYLOAD.findall(text):
        sibling, public = handoff.parent / name, public.rstrip(".")
        manifest = sibling / "SOURCE.json"
        rows = (
            json.loads(manifest.read_text(encoding="utf-8")).get("source_files", [])
            if manifest.is_file()
            else []
        )
        if any(
            row.get("public_path") == public
            and row.get("source_path", "").endswith("tuned_fmoe.csv")
            and (sibling / public).is_file()
            for row in rows
        ):
            return True
    return False


@functools.cache
def published_digests(model):
    """Original digests that some Handoff of a model publishes, by Handoff name."""
    out = {}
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
                out.setdefault(row["source_sha256"], set()).add(sibling.name)
    return out


def overlay_gaps(handoff):
    """List the overlay modules and loaded files that a Handoff neither ships nor declares.

    A file counts as shipped when this Handoff publishes it, or when its SOURCE.json keeps a
    provenance row (no public path) for original bytes that a sibling Handoff publishes: the
    README then links the sibling's copy instead of publishing the same bytes again.
    """
    content = handoff / "content"
    manifest = json.loads((handoff / "SOURCE.json").read_text(encoding="utf-8"))
    reused = published_digests(handoff.parent)
    shipped = {
        row["source_path"]
        for row in manifest.get("source_files", [])
        if "source_path" in row
        and (
            (row.get("public_path") and (handoff / row["public_path"]).is_file())
            or (
                "public_path" not in row
                and reused.get(row.get("source_sha256"), set()) - {handoff.name}
            )
        )
    }
    result = content / "result.json"
    missing = (
        json.loads(result.read_text(encoding="utf-8")).get("missing", [])
        if result.is_file()
        else []
    )
    declared = {path for item in missing for path in LOCATOR.findall(item)}
    registered = {
        row["source_path"]
        for row in manifest.get("source_files", [])
        if "source_path" in row
        and "public_path" not in row
        and {"upstream_repository", "upstream_revision", "upstream_path"} <= row.keys()
    }

    def present(suffix):
        return any(path.endswith(suffix) for path in shipped | declared | registered)

    def complete(module):
        pair = (f"/instr/{module}.py", f"/instr/{module}.pth")
        if any(path.endswith(pair[0]) for path in declared):
            return True
        return all(any(path.endswith(suffix) for path in shipped) for suffix in pair)

    gaps, wanted, fmoe = [], set(), False
    for script in sorted(content.rglob("*")):
        if not script.is_file() or script.suffix not in SCRIPT_SUFFIXES:
            continue
        text = script.read_text(encoding="utf-8", errors="replace")
        switches, names = script_switches(text)
        fmoe |= bool(re.search(r"(?<![\w$])AITER_CONFIG_FMOE=", text))
        for switch in sorted(switches):
            modules = modules_for(switch)
            if modules is None:
                gaps.append(f"{script.name}: unmapped overlay switch {switch}")
            else:
                wanted.add(modules)
        wanted.update((name,) for name in names)
    for modules in sorted(wanted):
        if not any(complete(module) for module in modules):
            gaps.append(f"overlay module {'|'.join(modules)} neither shipped nor declared missing")
            continue
        for module in modules:
            if complete(module):
                gaps.extend(
                    f"{module} loads {suffix}, which is neither shipped, registered upstream "
                    "nor declared missing"
                    for suffix in REQUIRES.get(module, ())
                    if not present(suffix)
                )
    if fmoe and not (
        any(path.endswith("tuned_fmoe.csv") for path in shipped)
        or any("/tune/dmoe/" in path for path in declared)
        or any(sibling_table(handoff, item) for item in missing)
    ):
        gaps.append("AITER_CONFIG_FMOE table neither shipped nor declared missing")
    return gaps


def overlay_handoffs():
    return sorted(
        handoff
        for handoff in HANDOFFS.iterdir()
        if (handoff / "SOURCE.json").is_file() and (handoff / "content").is_dir()
    )


@pytest.mark.parametrize("handoff", overlay_handoffs(), ids=lambda path: path.name)
def test_overlay_switches_map_to_shipped_or_declared_modules(handoff):
    assert overlay_gaps(handoff) == []


def test_scan_finds_the_k39_overlay():
    """The k39 f05 commands switch on its nine overlay modules plus the shared ones."""
    wanted = set()
    for name in ("017-decode.cmd", "020-prefill.cmd"):
        text = (HANDOFFS / "dsv41-k39-f05-serving/content/items/artifacts" / name).read_text(
            encoding="utf-8"
        )
        switches, _ = script_switches(text)
        wanted.update(module for switch in switches for module in modules_for(switch))
    assert {
        "p_spf",
        "p_moe_chunk2",
        "p_fp8_combine",
        "p_fp4_passthrough",
        "p_smla_rope",
        "d_a4w4_dispatch",
        "d_topk_single",
        "d_smla_flydsl",
        "d_alloc_cushion",
        "fp8_combine_g",
        "vpd_steplog",
        "aux_prio",
        "uva_vmm",
    } <= wanted


def test_shipped_overlay_modules_keep_source_bytes():
    """A shipped module equals its source file unless a site path was replaced by an alias."""
    for handoff in overlay_handoffs():
        manifest = json.loads((handoff / "SOURCE.json").read_text(encoding="utf-8"))
        for row in manifest.get("source_files", []):
            path = row.get("source_path", "")
            if "/instr/" not in path or "public_path" not in row:
                continue
            data = (handoff / row["public_path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == row["public_sha256"], row["public_path"]
            assert (
                row["public_sha256"] == row["source_sha256"]
                or b"WIKI_PATH_" in data
                or "names are replaced with neutral aliases"
                in row.get("projection", "") + row.get("disposition", "")
            ), f"{handoff.name}/{row['public_path']} differs from {path} without an alias"


def _handoff(tmp_path, script, source_files=(), missing=(), registered=()):
    handoff = tmp_path / "example"
    artifacts = handoff / "content/items/artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "001-arm.sh").write_text(script)
    rows = []
    for number, path in enumerate(source_files, 2):
        public = f"content/items/artifacts/{number:03d}-{path.rsplit('/', 1)[1]}"
        (handoff / public).write_text("x\n")
        rows.append({"source_path": path, "public_path": public})
    for path in registered:
        rows.append(
            {
                "source_path": path,
                "upstream_repository": "https://github.com/ROCm/aiter",
                "upstream_revision": "c" * 40,
                "upstream_path": path.split("/vendor/", 1)[1].split("/", 1)[1],
            }
        )
    (handoff / "SOURCE.json").write_text(json.dumps({"source_files": rows}))
    (handoff / "content/result.json").write_text(json.dumps({"missing": list(missing)}))
    return handoff


def test_unshipped_extra_instr_module_is_reported(tmp_path):
    script = '[[ " ${EXTRA_INSTR:-} " == *" p_spf "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} p_spf"\n'
    script += "P_ENV_X+=(VPD_P_SPF=1 VPD_P_SPF_LOOKAHEAD=1)\n"
    assert overlay_gaps(_handoff(tmp_path, script)) == [
        "overlay module p_spf neither shipped nor declared missing"
    ]


def test_shipped_pair_or_declared_locator_satisfies_the_switch(tmp_path):
    script = "P_ENV_X+=(VPD_P_SPF=1)\n"
    shipped = _handoff(tmp_path / "a", script, ["w/instr/p_spf.py", "w/instr/p_spf.pth"])
    assert overlay_gaps(shipped) == []
    half = _handoff(tmp_path / "b", script, ["w/instr/p_spf.py"])
    assert overlay_gaps(half) == ["overlay module p_spf neither shipped nor declared missing"]
    locator = f"{'a' * 40}:contributor/run/instr/p_spf.py:{'b' * 64}"
    declared = _handoff(tmp_path / "c", script, missing=[f"Not shipped: {locator}."])
    assert overlay_gaps(declared) == []


def test_loop_names_filters_unknown_switches_and_loaded_files(tmp_path):
    script = (
        "# VPD_D_TOPK1=1 in a comment sets nothing\n"
        "for _m in umbp_xfer_timing p_replay_count; do\n"
        '    [[ " ${EXTRA_INSTR:-} " == *" $_m "* ]] || EXTRA_INSTR="${EXTRA_INSTR:-} $_m"\n'
        "done\n"
        '_p=(); for _e in "${P_ENV_X[@]}"; do [[ $_e == VPD_P_FP4_DISPATCH=* ]] || _p+=("$_e"); '
        "done\n"
        "P_ENV_X+=(VPD_P_SMLA_ROPE=1 VPD_NEW_THING=1)\n"
        "D_ENV_X+=(AITER_CONFIG_FMOE=/tables/tuned_fmoe.csv)\n"
    )
    shipped = [
        f"w/instr/{name}.{suffix}"
        for name in ("umbp_xfer_timing", "p_replay_count", "p_smla_rope")
        for suffix in ("py", "pth")
    ]
    gaps = overlay_gaps(_handoff(tmp_path, script, shipped))
    assert gaps == [
        "001-arm.sh: unmapped overlay switch VPD_NEW_THING",
        "p_smla_rope loads /vendor/aiter7997-b7c8a1cc/aiter/ops/triton/attention/sparse_mla.py, "
        "which is neither shipped, registered upstream nor declared missing",
        "p_smla_rope loads /vendor/aiter7997-b7c8a1cc/aiter/ops/triton/_gluon_kernels/gfx950/"
        "attention/sparse_mla_fp8.py, which is neither shipped, registered upstream nor declared "
        "missing",
        "AITER_CONFIG_FMOE table neither shipped nor declared missing",
    ]


def test_registered_upstream_file_satisfies_a_loaded_file(tmp_path):
    script = "P_ENV_X+=(VPD_P_SMLA_ROPE=1)\n"
    module = ["w/instr/p_smla_rope.py", "w/instr/p_smla_rope.pth"]
    vendor = "w/instr/vendor/aiter7997-b7c8a1cc/aiter/ops/triton/"
    files = [
        vendor + "attention/sparse_mla.py",
        vendor + "_gluon_kernels/gfx950/attention/sparse_mla_fp8.py",
    ]
    assert overlay_gaps(_handoff(tmp_path / "a", script, module, registered=files)) == []
    assert overlay_gaps(_handoff(tmp_path / "b", script, module, registered=files[:1])) == [
        "p_smla_rope loads /vendor/aiter7997-b7c8a1cc/aiter/ops/triton/_gluon_kernels/gfx950/"
        "attention/sparse_mla_fp8.py, which is neither shipped, registered upstream nor declared "
        "missing"
    ]


def test_sibling_table_excerpt_satisfies_the_decode_table(tmp_path):
    script = "D_ENV_X+=(AITER_CONFIG_FMOE=/tables/tuned_fmoe.csv)\n"
    owner = tmp_path / "owner"
    (owner / "content/items/code").mkdir(parents=True)
    (owner / "content/items/code/rows.csv").write_text("x\n")
    row = {
        "source_path": "w/tune/dmoe/t/tuned_fmoe.csv",
        "public_path": "content/items/code/rows.csv",
    }
    (owner / "SOURCE.json").write_text(json.dumps({"source_files": [row]}))
    item = "Its changed rows: ../owner/content/items/code/rows.csv."
    assert overlay_gaps(_handoff(tmp_path, script, missing=[item])) == []
    assert overlay_gaps(_handoff(tmp_path / "b", script, missing=[item])) == [
        "AITER_CONFIG_FMOE table neither shipped nor declared missing"
    ]
