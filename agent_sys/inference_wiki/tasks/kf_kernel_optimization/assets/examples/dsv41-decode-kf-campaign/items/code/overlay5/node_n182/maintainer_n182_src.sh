OWNER_TAG=${OWNER_TAG:-wiki-artifact}   # your own name tag (container prefix / guards)
# node D: rebuild the five round-2 final checkouts (editable sources only) under $R/forge/ab_overlay5/src/<run>/ from the
# kit's stage engines + NFS final_r2_20261203 patches (workset / forge_experiments paths excluded). Deletes nothing.
set -u
R=${NODE_SCRATCH:?}/dsv41_decode_kf; N=${NFS_ROOT:?}/dsv41_decode_kf; P=$N/forge_status_consolidated/final_r2_20261203/patches
B=$R/forge/r2src_build; O=$R/forge/ab_overlay5/src; mkdir -p $B $O
for run in dsv41_mhc_boundary_decode dsv41_sparse_mla_decode dsv41_mxfp8_gemm_decode dsv41_moe_experts_decode dsv41_indexer_decode; do
  W=$B/$run; [ -e $W ] && { echo "exists $W"; continue; }
  cp -a $N/forge_kit/kit/stage/engine_$run $W
  git -C $W init -q; git -C $W -c user.name=${OWNER_TAG} -c user.email=${OWNER_TAG}@localhost add -A
  git -C $W -c user.name=${OWNER_TAG} -c user.email=${OWNER_TAG}@localhost commit -qm base
  n=0; for p in $P/$run/*.patch; do
    git -C $W apply --index --exclude='.infera_forge_workset/*' --exclude='forge_experiments/*' $p || { echo "FAIL $run $p"; break; }
    n=$((n+1)); done
  head=$(head -1 $P/$run/LOG.txt | cut -d' ' -f1)
  mkdir -p $O/$run; (cd $W && git ls-files -z | xargs -0 tar -cf - ) | tar -xf - -C $O/$run 2>/dev/null
  (cd $W && git diff --cached --name-only) > $O/$run/CHANGED_FILES.txt
  echo $head > $O/$run/COMMIT
  echo "$run: $n patches applied, HEAD $head, changed: $(tr '\n' ' ' < $O/$run/CHANGED_FILES.txt)"
done
