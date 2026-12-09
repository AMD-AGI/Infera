#!/usr/bin/env bash
echo "force kit (2026-12-08): $0 is disabled here (it would move NFS KIT_LATEST/src/LATEST or the mirror ref local/dsv41-all); use the 12-05 kit" >&2; exit 2
# Runs HERE (a16-19), before or during the grant. Pushes to crusoe NFS $NFS (new names only, never overwrites a file a
# running process may read):
#   src/aklr_<stamp>.bundle  : upstream AMD-AGI/AKLR main (as ref "main") + every dorado269/AKLR dsv41-decode-* branch
#   src/LATEST               : name of the newest bundle (tiny pointer, replaced)
#   src/inferencex-e2e       : InferenceX @IX_SHA (sparse inferencex-e2e/infx), once
#   kit_<stamp>/ + KIT_LATEST: this kit
# Usage: stage_src.sh [kit-only]
set -euo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
L=/var/tmp/yihou/aklr_node; S=$(stamp)
ssh_l() { for h in spur005 spur006 spur007; do timeout 600 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "$@" && return 0; done; return 1; }

if [ "${1:-}" != kit-only ]; then
  M=$L/mirror; [ -d "$M" ] || git init -q --bare "$M"
  git -C "$M" fetch -q --prune https://github.com/AMD-AGI/AKLR.git +refs/heads/main:refs/heads/main
  git -C "$M" fetch -q --prune https://github.com/dorado269/AKLR.git '+refs/heads/dsv41-decode-*:refs/heads/dsv41-decode-*'
  git -C "$M" for-each-ref --format='%(objectname) %(refname:short)' refs/heads | tee "$L/bundle_$S.heads"
  git -C "$M" bundle create -q "$L/aklr_$S.bundle" --all
  ssh_l "mkdir -p $NFS/src && cat > $NFS/src/aklr_$S.bundle.part && mv $NFS/src/aklr_$S.bundle.part $NFS/src/aklr_$S.bundle && echo aklr_$S.bundle > $NFS/src/LATEST.new && mv $NFS/src/LATEST.new $NFS/src/LATEST" < "$L/aklr_$S.bundle"
  ssh_l "cat > $NFS/src/aklr_$S.heads" < "$L/bundle_$S.heads"
  echo "bundle aklr_$S.bundle staged"
  if ! ssh_l "test -d $NFS/src/inferencex-e2e/infx"; then
    tar -C "$L/src/inferencex" -c inferencex-e2e | ssh_l "tar -C $NFS/src -x"
    echo "inferencex-e2e @$IX_SHA staged"
  fi
fi
tar -C "$K" -c . | ssh_l "mkdir -p $NFS/kit_$S && tar -C $NFS/kit_$S -x && echo kit_$S > $NFS/KIT_LATEST.new && mv $NFS/KIT_LATEST.new $NFS/KIT_LATEST && ls $NFS/kit_$S"
echo "kit_$S staged"
