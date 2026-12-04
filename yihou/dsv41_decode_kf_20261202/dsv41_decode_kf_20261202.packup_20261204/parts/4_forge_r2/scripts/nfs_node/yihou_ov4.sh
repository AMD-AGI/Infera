F=/mnt/m2m_nobackup/yihou/dsv41_decode_kf/forge; O=$F/ab_overlay4; cd $F/runs; mkdir -p $O/src
for ec in $SEL; do e=${ec%%:*}; c=${ec#*:}
  G="git -c safe.directory=* -C $e/engine"; mkdir -p $O/src/$e
  $G archive $c -- $($G ls-tree --name-only $c | grep -v '^\.infera_forge_workset$\|^forge_experiments$') | tar -x -C $O/src/$e
  echo $c > $O/src/$e/COMMIT; echo "$e $c"
done
cp $F/ab_overlay3/sitecustomize.py $F/ab_overlay3/smoke_kfov.py $O/; chmod -R a+rwX $O
for e in dsv41_mhc_boundary_decode dsv41_sparse_mla_decode dsv41_mxfp8_gemm_decode; do
  diff -q <(sed -n '/^def entry/,$p' $F/ab_overlay3/src/$e/*_decode.py) <(sed -n '/^def entry/,$p' $O/src/$e/*_decode.py) >/dev/null && echo "$e entry() unchanged vs overlay3" || echo "$e entry() CHANGED vs overlay3"
done
