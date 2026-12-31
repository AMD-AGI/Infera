#!/bin/bash
# INSIDE the image (uid of the allocation user, HOME=$FR/home on node-local disk): Forge runtime for the decode KF campaigns.
#  1. venv $FR/venv over the image python (--system-site-packages: torch/triton/aiter/sglang stay the image's own;
#     a constraints file pins them so pip cannot replace them), Hyperloom [forge] editable from $FR/src/hyperloom, ruff
#  2. Claude CLI under $HOME/.local/bin; gateway check (credentials come from --env-file; never printed)
#  3. source/KB record $FR/state/forge_sources.json (KB_OPTION A or B) + runtime checks (forge-loop options)
# Idempotent: a finished step leaves a marker in $FR/state. Deletes nothing.
set -uo pipefail
: "${FR:?}"; : "${KB_OPTION:?}"; : "${KB_REL:?}"
IMG_PY=$(command -v python3)        # the image's interpreter (/opt/venv/bin/python3 in the nightly), before PATH changes
export HOME=$FR/home PATH=$FR/venv/bin:$FR/home/.local/bin:$PATH TMPDIR=$FR/tmp
mkdir -p "$HOME" "$TMPDIR" "$FR/state"
git config --global --get-all safe.directory 2>/dev/null | grep -qx "\*" || git config --global --add safe.directory "*"   # root over uid-owned checkouts ($HOME is the kit's own)
say() { echo "[ctr_setup $(date -u +%H:%M:%SZ)] $*"; }
if [ "$KB_OPTION" = B ]; then HL=$FR/src_fallback/hyperloom AK=$FR/src_fallback/aklr; else HL=$FR/src/hyperloom AK=$FR/src/aklr; fi
HL_SHA=$(git -C "$HL" rev-parse HEAD) || exit 2
AK_SHA=$(git -C "$AK" rev-parse HEAD) || exit 2
say "python $(command -v python3) $(python3 -c 'import sys; print(sys.version.split()[0])'); hyperloom $HL_SHA aklr $AK_SHA"

# 1. venv + Hyperloom
# the image python is itself a venv (/opt/venv): --system-site-packages does not chain to it, so a .pth line runs
# site.addsitedir on the image's site-packages (which also processes ITS .pth files: editable aiter/sglang installs)
[ -x "$FR/venv/bin/python" ] || "$IMG_PY" -m venv --system-site-packages "$FR/venv" || { say "venv failed"; exit 3; }
"$IMG_PY" -c 'import site; print("import site; " + "; ".join(f"site.addsitedir({p!r})" for p in site.getsitepackages()))' \
  > "$("$FR/venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')/maintainer_image_site.pth"
"$FR/venv/bin/python" -c 'import aiter, sglang, torch; print("venv sees", aiter.__file__, sglang.__file__)' 2>&1 | tail -1
MARK=$FR/state/venv_$HL_SHA.ok
if [ ! -f "$MARK" ]; then
  [ -x "$FR/venv/bin/python" ] || "$IMG_PY" -m venv --system-site-packages "$FR/venv" || { say "venv failed"; exit 3; }
  "$IMG_PY" - > "$FR/state/constraints.txt" <<'PY'
import importlib.metadata as md
for name in ("torch", "triton", "amd-aiter", "aiter", "sglang", "numpy", "pytorch-triton-rocm", "flydsl"):
    try:
        print(f"{name}=={md.version(name)}")
    except md.PackageNotFoundError:
        pass
PY
  say "constraints: $(tr '\n' ' ' < "$FR/state/constraints.txt")"
  "$FR/venv/bin/python" -m pip install -q -c "$FR/state/constraints.txt" -e "$HL[forge]" "ruff==0.15.12" \
    > "$FR/state/pip.log" 2>&1 || { tail -20 "$FR/state/pip.log"; say "pip install failed"; exit 3; }
  "$FR/venv/bin/python" - <<'PY' || exit 3
import torch, kernelforge
print("kernelforge", kernelforge.__file__, "torch", torch.__version__, "hip", torch.version.hip)
PY
  touch "$MARK"
fi
KF_FILE=$("$FR/venv/bin/python" -c 'import kernelforge; print(kernelforge.__file__)')
case "$KF_FILE" in "$HL"/*) say "kernelforge from $KF_FILE";; *) say "kernelforge resolves outside $HL: $KF_FILE"; exit 3;; esac

# 2. Claude CLI + gateway
if ! command -v claude >/dev/null; then
  curl -fsSL --connect-timeout 20 https://claude.ai/install.sh | bash > "$FR/state/claude-install.log" 2>&1 \
    || { tail -5 "$FR/state/claude-install.log"; say "claude CLI install failed"; exit 4; }
fi
say "claude $(claude --version 2>&1 | head -1)"
ans=$(timeout 120 claude -p "reply with the single word ok" --model "${FORGE_MODEL:?}" 2>&1 | tail -1)
case "$ans" in *[Oo][Kk]*) say "gateway OK (model $FORGE_MODEL)";; *) say "gateway check failed: ${ans:0:200}"; exit 4;; esac

# 3. sources / KB record + runtime capability check
KB=$AK/$KB_REL
[ -f "$KB/SKILL.md" ] || { say "KB entry missing: $KB/SKILL.md"; exit 5; }
[ -f "$KB/triton/SKILL.md" ] || say "WARN: no triton language entry under $KB"
dirty=$( (git -C "$HL" status --porcelain; git -C "$AK" status --porcelain -- "$KB_REL" harness/scripts/forge_task) | head -3)
[ -z "$dirty" ] || say "WARN: source checkouts have local changes: $dirty"
help=$("$FR/venv/bin/python" -m kernelforge.cli forge-loop --help 2>&1)
miss=""
for o in --kernel-backend --skill-dir --resume --snr-threshold --max-hours --program-md-file --invocation-spec-file \
         --driver --kernel --workspace --gpu --model; do
  grep -q -- "$o" <<<"$help" || miss="$miss $o"
done
[ -z "$miss" ] || { say "forge-loop lacks options:$miss"; exit 5; }
for c in forge-say forge-ablate forge-finalize; do
  "$FR/venv/bin/python" -m kernelforge.cli "$c" --help >/dev/null 2>&1 || say "WARN: kernelforge.cli $c missing"
done
"$FR/venv/bin/python" - "$FR/state/forge_sources.json" "$HL" "$HL_SHA" "$AK" "$AK_SHA" "$KB" "$KB_OPTION" "$KF_FILE" <<'PY'
import json, sys, datetime
out, hl, hls, ak, aks, kb, opt, kf = sys.argv[1:]
rec = {
    "hyperloom_revision": hls, "aklr_revision": aks, "hyperloom_repo": hl, "aklr_repo": ak,
    "aklr_knowledge": {"path": kb, "relative_path": kb[len(ak) + 1:]},
    "installed": {"module": kf, "source_path": hl},
    "resolution": {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "kb_option": opt,
        "hyperloom_declaration": {"path": "harness/scripts/forge_task/README.md", "ref": "AKLR", "kind": "branch"},
        "note": ("A: AKLR main (KB renamed to kernel-optimization-book in AKLR 7ce3f94 #455; the skill's check_forge.py "
                 "identity test accepts only name aklr-kb, so this record is written by the kit, not by check_forge) "
                 "+ Hyperloom AKLR branch head" if opt == "A" else
                 "B: the skill's suggested fallback pair (AKLR 5d59c935 / Hyperloom fa94e001), KB aklr-kb"),
    },
}
json.dump(rec, open(out, "w"), indent=2)
print("forge_sources.json written")
PY
say "SETUP DONE"
