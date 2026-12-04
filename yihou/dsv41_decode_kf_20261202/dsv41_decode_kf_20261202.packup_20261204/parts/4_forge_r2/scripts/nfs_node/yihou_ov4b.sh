F=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; e=dsv41_mhc_boundary_decode; G="git -c safe.directory=* -C $F/runs/$e/engine"
c=$($G rev-parse --short HEAD); echo HEAD=$c
T=$F/ab_overlay4_mhc_$c; mkdir -p $T
$G archive $c -- $($G ls-tree --name-only $c | grep -v '^\.infera_forge_workset$\|^forge_experiments$') | tar -x -C $T
diff -q <(sed -n '/^def entry/,$p' $F/ab_overlay4/src/$e/mhc_decode.py) <(sed -n '/^def entry/,$p' $T/mhc_decode.py) && echo ENTRY_SAME || echo ENTRY_DIFF
diff <(grep -E '^_[A-Z_0-9]* = |^def _k2' $F/ab_overlay4/src/$e/mhc_decode.py) <(grep -E '^_[A-Z_0-9]* = |^def _k2' $T/mhc_decode.py) | head -8
