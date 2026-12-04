R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge/runs/dsv41_indexer_decode
ls -d $R/forge-lanes-* 2>/dev/null; ls $R/forge-lanes-*/ 2>/dev/null | head
W=$(ls -d $R/forge-lanes-*/*/ 2>/dev/null | head -1); [ -n "$W" ] || W=$R/engine
echo "worktree: $W"
git -c safe.directory='*' -C "$W" rev-parse --is-inside-work-tree
du -sh "$W" 2>/dev/null | tail -1
cd "$W"
s=$(date +%s.%N); timeout 600 git -c safe.directory='*' status --porcelain >/dev/null 2>&1; e=$(date +%s.%N); echo "git status: $(echo "$e - $s" | bc) s rc=$?"
s=$(date +%s.%N); timeout 600 git -c safe.directory='*' diff --name-only -z >/dev/null 2>&1; e=$(date +%s.%N); echo "git diff --name-only: $(echo "$e - $s" | bc) s"
git -c safe.directory='*' ls-files -s | awk '{print $4}' | grep -c "data/idx"
git -c safe.directory='*' ls-files | grep "data/idx" | head -2
