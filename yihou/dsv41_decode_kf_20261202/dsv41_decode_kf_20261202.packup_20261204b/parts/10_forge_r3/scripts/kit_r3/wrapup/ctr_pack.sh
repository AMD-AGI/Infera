#!/bin/bash
# INSIDE a root container. usage: ctr_pack.sh OUTDIR(NFS, must contain "yihou")
# Bundles hold base..HEAD only (base = sealed workset incl. data, rebuilt by the kit; data on NFS kfcap_v3121).
# forge_experiments/analysis keeps only *.md (profiling dumps are GBs). Packs results from $FR (files < 5 MB; bigger files are listed, not copied) + git bundle and patches per engine. Deletes nothing.
set -uo pipefail
: "${FR:?}"; O=${1:?}; case "$O" in *yihou*) ;; *) echo "refuse: $O"; exit 2;; esac
mkdir -p "$O/patches" "$O/bundles"
R=$O/README.md
cat > "$R" <<'TXT'
# dsv41 decode KF final pack
Primary artifact: patches/<engine>/*.patch (git format-patch base..HEAD). They apply onto any rebuilt base
with the same TREE hash as below (a kit rebuild gives a different commit SHA, same tree).
bundles/<engine>.bundle hold base..HEAD and unpack only onto the exact base commit SHA (secondary).
Apply onto a rebuilt base (kit/build/make_ws.py build + engine checkout, data from NFS kfcap_v3121):
    git rev-parse HEAD^{tree}          # must equal the base tree below
    git apply --check patches/<engine>/*.patch && git am patches/<engine>/*.patch
| engine | base commit | base tree | commits | HEAD |
|---|---|---|---|---|
TXT
cd "$FR"
for e in runs/*/engine; do
  n=$(basename "$(dirname "$e")"); [ -d "$e/.git" ] || continue
  base=$(git -c safe.directory="*" -C "$e" rev-list --max-parents=0 HEAD | tail -1)
  git -c safe.directory="*" -C "$e" bundle create "$O/bundles/$n.bundle" "$base..HEAD" >/dev/null 2>&1
  mkdir -p "$O/patches/$n"; git -c safe.directory="*" -C "$e" format-patch -q -o "$O/patches/$n" "$base..HEAD"
  echo "| $n | $base | $(git -c safe.directory="*" -C "$e" rev-parse "$base^{tree}") | $(git -c safe.directory="*" -C "$e" rev-list --count "$base..HEAD") | $(git -c safe.directory="*" -C "$e" rev-parse --short HEAD) |" >> "$R"
  git -c safe.directory="*" -C "$e" log --format='%h %ad %s' --date=iso "$base..HEAD" > "$O/patches/$n/LOG.txt"
done
find runs remeasure remeasure_final state kit -type f -size +5M 2>/dev/null > "$O/big_files_not_copied.txt"
find runs remeasure remeasure_final state kit -type f -size -5M -not -path '*/aiter_cache/*' -not -path '*/.git/*' \
  \( -not -path '*/forge_experiments/analysis/*' -o -name '*.md' \) 2>/dev/null \
  | tar -czf "$O/forge_results.tgz" -T -
ls -la "$O" "$O/bundles"; du -sh "$O"
