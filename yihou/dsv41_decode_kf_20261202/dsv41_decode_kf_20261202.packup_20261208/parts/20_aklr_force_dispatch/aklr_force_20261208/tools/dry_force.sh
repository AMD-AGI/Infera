#!/usr/bin/env bash
# dry_force.sh <force dir (layout of the NFS force_20261208 dir)> : CPU dry run of the force kit, no docker, no node.
# Sandbox under /var/tmp/yihou/aklr_force_20261208/dry_out/pass_<stamp>; docker / pgrep / spur_remote stubbed; git real.
#  A. chain_env.sh arms on vs force: D docker run identical except the checkout + measured-dir mount sources
#  B. real pd/go_cru_aklr.sh, arms on and force, on real clones of the bundle (CHAIN_RUNNER = dry/dry_s3.sh)
#  C. force_pass.sh end to end (go_cru_aklr.sh stubbed), incl. preflight refuse on a reused rid
#  D. wait_force.sh states done / fail / dead;  E. launch.sh command line
# Exit 1 on any failure. Writes only inside the sandbox.
set -u
FD=${1:?force dir}; KIT=$FD/kit_force
DR=/var/tmp/yihou/aklr_force_20261208/dry_out/pass_$(date -u +%Y%m%d-%H%M%S); mkdir -p "$DR"; fail=0
ok() { echo "  ok   $*"; }; bad() { echo "  FAIL $*"; fail=1; }
chk() { if grep -q -- "$2" "$1"; then ok "$3"; else bad "$3 (no '$2' in $1)"; fi; }
# --- stubs
mkdir -p "$DR/bin"
cat > "$DR/bin/docker" << 'EOF'
#!/usr/bin/env bash
# dry docker: image inspect ok; ps empty; run: a git-clone container is executed with /w -> the -v source; else printed
echo "docker $*" >> "$DRY_DOCKER_LOG"
case $1 in
  image|pull|stop) exit 0 ;;
  ps) exit 0 ;;
  run) w=""; args=("$@"); for ((i=0;i<${#args[@]};i++)); do [ "${args[$i]}" = -v ] && [[ "${args[$((i+1))]}" == *:/w ]] && w=${args[$((i+1))]%:/w}; done
       last=${args[-1]}; if [[ "$last" == *"git clone"* ]] && [ -n "$w" ]; then bash -ec "${last//\/w\//$w/}"; exit $?; fi
       echo "DRY docker run (not executed)"; exit 0 ;;
esac
exit 0
EOF
printf '#!/bin/sh\nexit 1\n' > "$DR/bin/pgrep"
cat > "$DR/bin/spur_remote" << 'EOF'
#!/usr/bin/env bash
# dry spur_remote: "squeue ..." -> RUNNING; "spur exec <job> -- bash -c X" -> run X locally; else print
c="$*"; case $c in squeue*) echo RUNNING ;; "spur exec "*) eval "${c#spur exec * -- }" ;; *) echo "DRY_REMOTE $c" ;; esac
EOF
chmod +x "$DR/bin/"*
export PATH=$DR/bin:$PATH DRY_DOCKER_LOG=$DR/docker.log
# fake NFS / node
N=$DR/nfs; mkdir -p "$N"; cp -a "$FD" "$N/force_20261208"
export FORCE_DRY_NFS=$N FORCE_DRY_PDROOT=$DR/pd FORCE_DRY_RUNS=$DR/pd/runs FORCE_DRY_LT=$DR/lt/triton_cache FORCE_DRY_OVL=$DR/ovl LOC=$DR/loc
mkdir -p "$FORCE_DRY_RUNS" "$LOC/models/DeepSeek-V4.1-Flash" "$FORCE_DRY_OVL/ab_overlay6"
for i in $(seq -w 1 48); do : > "$LOC/models/DeepSeek-V4.1-Flash/m$i.safetensors"; done; echo 1 > "$LOC/models/DeepSeek-V4.1-Flash/.complete"
printf '#!/bin/bash\necho GATE_PASS\n' > "$FORCE_DRY_OVL/smoke_idx_0523_run.sh"; : > "$FORCE_DRY_OVL/ab_overlay6/_ov_topk.py"
printf 'ab_overlay6:/kfov6\n' > "$FORCE_DRY_OVL/mounts.txt"; printf 'KFOV_OPS=smla\n' > "$FORCE_DRY_OVL/env.txt"
B=$N/force_20261208/src/aklr_force_20261208.bundle
git clone -q --branch local/dsv41-all-20261205-045150 "$B" "$DR/src_on"; git clone -q --branch local/dsv41-all-force-20261208 "$B" "$DR/src_force"

echo "== A. chain_env.sh on vs force (D docker run)"
for ARM in on force; do
  ( source "$KIT/env.sh"; OP=all; DIS=0; SRC=$DR/src_$ARM; A=$DR/a.$ARM; R=$DR/r.$ARM; T=s16-dry$ARM; CONC=320; JOB=1; KS=$KIT/pd; LT=$DR/lt
    D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
    mkdir -p "$R"; AKLR_MDIR=$N/force_20261208/$([ $ARM = on ] && echo measured_rid6 || echo measured_merged)
    DRY_OUT=$DR/chain; export DRY_OUT; CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh"; source "$KIT/pd/chain_env.sh"; cat "$DR/chain/s16-dry$ARM/s3.log"; cat "$R/aklr_arm.txt"
  ) > "$DR/A.$ARM.log" 2>&1
  grep '^DOCKER_RUN.*-d0 ' "$DR/A.$ARM.log" > "$DR/A.$ARM.d0"
done
chk "$DR/A.force.d0" "measured_merged:/aklr_measured:ro" "force: D mounts measured_merged at /aklr_measured"
chk "$DR/A.on.d0" "measured_rid6:/aklr_measured:ro" "on: D mounts measured_rid6 at /aklr_measured"
for a in on force; do chk "$DR/A.$a.d0" "AKLR_DISABLE=0" "$a: AKLR_DISABLE=0"; chk "$DR/A.$a.d0" "AKLR_TRACE=all" "$a: AKLR_TRACE=all"
  chk "$DR/A.$a.d0" "AKLR_MEASURED_DIR=/aklr_measured" "$a: AKLR_MEASURED_DIR"; done
norm() { sed -e 's/measured_rid6\|measured_merged/MDIR/g' -e 's/\.on\b\|\.force\b/.ARM/g' -e 's/dryon\|dryforce/dryARM/g' "$1"; }
if diff <(norm "$DR/A.on.d0") <(norm "$DR/A.force.d0") > "$DR/A.d0.diff"; then ok "D docker run on == force after normalising checkout/measured paths"
else bad "D docker run differs beyond paths: $DR/A.d0.diff"; fi
for r in p0 p1 rt; do
  if diff <(grep "^DOCKER_RUN.*-$r " "$DR/A.on.log" | norm /dev/stdin) <(grep "^DOCKER_RUN.*-$r " "$DR/A.force.log" | norm /dev/stdin) > /dev/null; then ok "$r identical"; else bad "$r differs"; fi; done

echo "== B. real go_cru_aklr.sh, arms on / force (setsid; its metrics poller is killed by PGID after)"
for ARM in on force; do
  setsid env SRC=$DR/src_$ARM AKLR_MDIR=$N/force_20261208/$([ $ARM = on ] && echo measured_rid6 || echo measured_merged) \
    CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh" DRY_OUT=$DR/goc bash "$KIT/pd/go_cru_aklr.sh" 1 "dgo${ARM:0:2}" all "$ARM" 320 > "$DR/B.$ARM.log" 2>&1 &
  pg=$!; wait $pg; rc=$?; kill -- -"$pg" 2> /dev/null
  [ $rc = 0 ] && ok "go_cru_aklr $ARM rc=0" || bad "go_cru_aklr $ARM rc=$rc ($DR/B.$ARM.log)"
  f=$FORCE_DRY_RUNS/s16-dgo${ARM:0:2}-2p1d4-stickyp2-mr1024-m085d084/aklr_arm.txt
  chk "$f" "arm=$ARM ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0" "$ARM: same 7 contract ids as aln6, AKLR_DISABLE=0"
  chk "$f" "head=$([ $ARM = on ] && echo 648f7597aacf9d247d7300a2e364d95a12c4a883 || echo 7cf8a017b9548164dc2e2b629ea9e8af5d1c127e)" "$ARM: checkout head"
  chk "$f" "measured_dir=$N/force_20261208/$([ $ARM = on ] && echo measured_rid6 || echo measured_merged)" "$ARM: measured_dir recorded"
done
diff <(grep '^new_schemas' "$FORCE_DRY_RUNS"/s16-dgoon-*/aklr_arm.txt) <(grep '^new_schemas' "$FORCE_DRY_RUNS"/s16-dgofo-*/aklr_arm.txt) > /dev/null \
  && ok "new_schemas identical on/force (12, as aln6)" || bad "new_schemas differ"

echo "== C. force_pass.sh end to end (go_cru_aklr stubbed)"
K2=$DR/kit_c; cp -a "$KIT" "$K2"
cat > "$K2/pd/go_cru_aklr.sh" << 'EOF'
#!/bin/bash
# stub: records the call, fakes a run dir + bench json
JOB=$1; NODE=$2; OP=$3; ARM=$4; CONC=$5; KS=$(cd "$(dirname "$0")" && pwd); source "$KS/../env.sh"
echo "CALL arm=$ARM tag=$NODE SRC=${SRC:-} AKLR_MDIR=${AKLR_MDIR:-} OVL_DIR=${OVL_DIR:-}" >> "$RES/pd/stub_calls.txt"
T=s16-$NODE-2p1d4-stickyp2-mr1024-m085d084; mkdir -p "$FORCE_DRY_RUNS/$T" "$FORCE_DRY_RUNS/$T-c320/bench"
echo "arm=$ARM" > "$FORCE_DRY_RUNS/$T/aklr_arm.txt"; echo '{}' > "$FORCE_DRY_RUNS/$T-c320/bench/inferencex_result.json"; exit 0
EOF
bash "$K2/force_pass.sh" 1 77 > "$DR/C.log" 2>&1; rc=$?
RS=$LOC/results_force_20261208
[ $rc = 0 ] && ok "force_pass rc=0" || bad "force_pass rc=$rc ($DR/C.log)"
chk "$RS/force_pass_r77.log" "FORCE_PASS_DONE rid=77 overlay_ran=1" "DONE marker"
chk "$RS/force_pass_r77.log" "checkout on: head 648f7597aacf9d247d7300a2e364d95a12c4a883 origin/main 13fecdce" "on clone verified"
chk "$RS/force_pass_r77.log" "checkout force: head 7cf8a017b9548164dc2e2b629ea9e8af5d1c127e origin/main 13fecdce" "force clone verified"
chk "$RS/force_pass_r77.log" "sha256 ok" "measured dirs sha256 verified"
chk "$RS/force_pass_r77.log" "gate rc=0 last: GATE_PASS" "overlay gate"
C=$RS/pd/stub_calls.txt
[ "$(cut -d' ' -f2,3 "$C" | tr '\n' ' ')" = "arm=on tag=aln77 arm=force tag=afo77 arm=overlay tag=alk77 " ] && ok "arm order + tags on/aln77, force/afo77, overlay/alk77" || bad "arm calls: $(cat "$C")"
chk "$C" "arm=on tag=aln77 SRC=$LOC/src/force_r77.on AKLR_MDIR=$LOC/force_20261208/r77/measured_rid6 OVL_DIR=\$" "on: checkout + measured_rid6, no overlay"
chk "$C" "arm=force tag=afo77 SRC=$LOC/src/force_r77.force AKLR_MDIR=$LOC/force_20261208/r77/measured_merged OVL_DIR=\$" "force: checkout + measured_merged"
chk "$C" "arm=overlay tag=alk77 SRC= AKLR_MDIR= OVL_DIR=$FORCE_DRY_OVL" "overlay: OVL_DIR only"
chk "$DR/docker.log" "compare.py on=/n/s16-aln77-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json force=/n/s16-afo77" "3-way compare arms"
[ -f "$FD/results" ] && bad "force_pass wrote into the source force dir" || ok "nothing written into the source force dir"
[ -d "$N/force_20261208/results" ] && ok "sync_results -> \$FNFS/results/<host>" || bad "no \$FNFS/results"
bash "$K2/force_pass.sh" 1 77 > "$DR/C2.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "FORCE_PASS_FAIL REFUSE" "$RS/force_pass_r77.log" && ok "reused rid refused (rc=$rc)" || bad "reused rid not refused"

echo "== D. wait_force.sh"
export SPUR_REMOTE=$DR/bin/spur_remote
timeout 60 bash "$KIT/wait_force.sh" 1 77 1 > "$DR/D1.log" 2>&1; rc=$?; [ $rc = 1 ] && ok "rid 77 log has FAIL (2nd run) -> exit 1" || bad "wait rc=$rc ($DR/D1.log)"
mkdir -p "$RS"; echo "x FORCE_PASS_DONE" > "$RS/force_pass_r78.log"; echo 1 > "$RS/force_pass_r78.pid"
timeout 60 bash "$KIT/wait_force.sh" 1 78 1 > "$DR/D2.log" 2>&1; rc=$?; [ $rc = 0 ] && ok "DONE -> exit 0" || bad "wait rc=$rc"
echo "x running" > "$RS/force_pass_r79.log"; sh -c 'exit 0' & dp=$!; wait $dp; echo $dp > "$RS/force_pass_r79.pid"
timeout 60 bash "$KIT/wait_force.sh" 1 79 1 > "$DR/D3.log" 2>&1; rc=$?; [ $rc = 2 ] && ok "dead pid, no marker -> exit 2" || bad "wait rc=$rc"
sleep 300 & lp=$!; echo $lp > "$RS/force_pass_r80.pid"; echo "x running" > "$RS/force_pass_r80.log"
( sleep 3; echo "x FORCE_PASS_DONE" >> "$RS/force_pass_r80.log" ) &
timeout 60 bash "$KIT/wait_force.sh" 1 80 1 > "$DR/D4.log" 2>&1; rc=$?; kill "$lp"
[ $rc = 0 ] && grep -q "running" "$DR/D4.log" && ok "running -> keeps polling -> DONE exit 0" || bad "wait rc=$rc"

echo "== E. launch.sh (spur_remote stub only prints)"
printf '#!/bin/sh\necho "DRY_REMOTE $*"\n' > "$DR/bin/spur_print"; chmod +x "$DR/bin/spur_print"
SPUR_REMOTE=$DR/bin/spur_print bash "$KIT/launch.sh" 123 force_pass.sh 123 13 > "$DR/E.log" 2>&1
grep -qF "kit=kit_force\ \&\&\ cp\ -r\ $N/force_20261208/\\\$kit" "$DR/E.log" && ok "launch copies \$FNFS/kit_force (not KIT_LATEST)" || bad "launch kit path ($DR/E.log)"
grep -qF "force_pass.sh\ 123\ 13" "$DR/E.log" && ok "launch passes args" || bad "launch args"
echo; echo "sandbox $DR"; [ $fail = 0 ] && echo "ALL OK" || { echo "FAILURES"; exit 1; }
