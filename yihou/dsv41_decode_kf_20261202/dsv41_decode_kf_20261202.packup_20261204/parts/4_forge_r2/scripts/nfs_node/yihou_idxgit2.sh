R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge/runs/dsv41_indexer_decode
find /mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge -maxdepth 4 -type d -name 'forge-lanes-*' 2>/dev/null | head; git -c safe.directory='*' -C $R/engine worktree list | head
t() { local s=$(date +%s%N); timeout 600 "$@" >/dev/null 2>&1; local rc=$?; echo "$(( ($(date +%s%N) - s) / 1000000 )) ms rc=$rc"; }
for W in $(git -c safe.directory='*' -C $R/engine worktree list | awk '{print $1}'); do
  echo "== $W"; cd "$W"
  echo "status: $(t git -c safe.directory='*' status --porcelain)"
  echo "diff --name-only: $(t git -c safe.directory='*' diff --name-only -z)"
done
