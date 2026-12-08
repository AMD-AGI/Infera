#!/usr/bin/env bash
# dry_force_v2.sh <force dir (layout of the NFS force_20261208b dir)> : CPU dry run of the force kit v2 (4 arms), no docker, no node.
# Sandbox under /var/tmp/yihou/aklr_force_20261208/dry_out/v2_<stamp>; docker / pgrep / spur_remote stubbed; git real.
#  A. chain_env.sh arms on / forces / force: D docker run on vs forces differs ONLY in the measured mount (after
#     normalising the per-tag names); on vs force only in checkout + measured mount; P0/P1/router identical
#  B. real pd/go_cru_aklr.sh, arms on / forces / force, on real clones of the bundle (CHAIN_RUNNER = dry/dry_s3.sh)
#  C. force_pass.sh end to end (go_cru_aklr.sh stubbed): order on, forces, force, overlay; reused rid refused;
#     an arm failure still writes the 4-way table
#  D. wait_force.sh states done / fail / dead / running->done / STALL (exit 4) / growth resets the stall clock
#  E. launch.sh command line;  F. pd/pass_criteria.py + pd/decode_steps_b20.py on synthetic D logs (+ real aln6 log)
# Exit 1 on any failure. Writes only inside the sandbox.
set -u
FD=${1:?force dir}; KIT=$FD/kit_force_v2; FN=force_20261208b
DR=/var/tmp/yihou/aklr_force_20261208/dry_out/v2_$(date -u +%Y%m%d-%H%M%S); mkdir -p "$DR"; fail=0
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
N=$DR/nfs; mkdir -p "$N"; cp -a "$FD" "$N/$FN"
export FORCE_DRY_NFS=$N FORCE_DRY_PDROOT=$DR/pd FORCE_DRY_RUNS=$DR/pd/runs FORCE_DRY_LT=$DR/lt/triton_cache FORCE_DRY_OVL=$DR/ovl LOC=$DR/loc
mkdir -p "$FORCE_DRY_RUNS" "$LOC/models/DeepSeek-V4.1-Flash" "$FORCE_DRY_OVL/ab_overlay6"
for i in $(seq -w 1 48); do : > "$LOC/models/DeepSeek-V4.1-Flash/m$i.safetensors"; done; echo 1 > "$LOC/models/DeepSeek-V4.1-Flash/.complete"
printf '#!/bin/bash\necho GATE_PASS\n' > "$FORCE_DRY_OVL/smoke_idx_0523_run.sh"; : > "$FORCE_DRY_OVL/ab_overlay6/_ov_topk.py"
printf 'ab_overlay6:/kfov6\n' > "$FORCE_DRY_OVL/mounts.txt"; printf 'KFOV_OPS=smla\n' > "$FORCE_DRY_OVL/env.txt"
B=$N/$FN/src/aklr_force_20261208.bundle
git clone -q --branch local/dsv41-all-20261205-045150 "$B" "$DR/src_on"; git clone -q --branch local/dsv41-all-force-20261208 "$B" "$DR/src_force"

mdir() { case $1 in on) echo "$N/$FN/measured_rid6" ;; *) echo "$N/$FN/measured_merged" ;; esac; }
srcd() { case $1 in force) echo "$DR/src_force" ;; *) echo "$DR/src_on" ;; esac; }   # forces = the on checkout

echo "== A. chain_env.sh on / forces / force (D docker run)"
for ARM in on forces force; do
  ( source "$KIT/env.sh"; OP=all; DIS=0; SRC=$(srcd $ARM); A=$DR/a.$ARM; R=$DR/r.$ARM; T=s16-dry$ARM; CONC=320; JOB=1; KS=$KIT/pd; LT=$DR/lt
    D=/sgl-workspace/sglang/python/sglang/srt; NIGHTLY=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; CI=lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111
    mkdir -p "$R"; AKLR_MDIR=$(mdir $ARM)
    DRY_OUT=$DR/chain; export DRY_OUT; CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh"; source "$KIT/pd/chain_env.sh"; cat "$DR/chain/s16-dry$ARM/s3.log"; cat "$R/aklr_arm.txt"
  ) > "$DR/A.$ARM.log" 2>&1
  grep '^DOCKER_RUN.*-d0 ' "$DR/A.$ARM.log" > "$DR/A.$ARM.d0"
  [ -s "$DR/A.$ARM.d0" ] || bad "$ARM: no D docker run in $DR/A.$ARM.log"
done
chk "$DR/A.on.d0" "measured_rid6:/aklr_measured:ro" "on: D mounts measured_rid6 at /aklr_measured"
chk "$DR/A.forces.d0" "measured_merged:/aklr_measured:ro" "forces: D mounts measured_merged at /aklr_measured"
chk "$DR/A.force.d0" "measured_merged:/aklr_measured:ro" "force: D mounts measured_merged at /aklr_measured"
for a in on forces force; do chk "$DR/A.$a.d0" "AKLR_DISABLE=0" "$a: AKLR_DISABLE=0"; chk "$DR/A.$a.d0" "AKLR_TRACE=all" "$a: AKLR_TRACE=all"
  chk "$DR/A.$a.d0" "AKLR_MEASURED_DIR=/aklr_measured" "$a: AKLR_MEASURED_DIR"; done
# on vs forces: one token per line; the per-tag names (container/run/local dirs, private checkout copy) normalised; the rest
# must differ in exactly one token, the measured mount.
tok() { tr ' ' '\n' < "$1"; }
tagn() { sed -e 's/dryforces\|dryforce\|dryon/dryARM/g' -e 's#/a\.forces:#/a.ARM:#; s#/a\.force:#/a.ARM:#; s#/a\.on:#/a.ARM:#'; }
diff <(tok "$DR/A.on.d0") <(tok "$DR/A.forces.d0") > "$DR/A.on-forces.raw.diff"
diff <(tok "$DR/A.on.d0" | tagn) <(tok "$DR/A.forces.d0" | tagn) > "$DR/A.on-forces.diff"
exp=$(printf '%s\n' "${N}/$FN/measured_rid6:/aklr_measured:ro" "${N}/$FN/measured_merged:/aklr_measured:ro")
got=$(grep -E '^[<>] ' "$DR/A.on-forces.diff" | cut -c3-)
[ "$got" = "$exp" ] && ok "D docker run on vs forces: only the measured mount differs ($DR/A.on-forces.diff)" \
  || bad "D docker run on vs forces differs beyond the measured mount: $DR/A.on-forces.diff"
diff <(tok "$DR/A.on.d0" | tagn | sed 's/measured_rid6\|measured_merged/MDIR/') <(tok "$DR/A.force.d0" | tagn | sed 's/measured_rid6\|measured_merged/MDIR/') > "$DR/A.on-force.diff"
[ ! -s "$DR/A.on-force.diff" ] && ok "D docker run on vs force: only the checkout copy + measured mount differ" || bad "on vs force: $DR/A.on-force.diff"
for r in p0 p1 rt; do for a in forces force; do
  if diff <(grep "^DOCKER_RUN.*-$r " "$DR/A.on.log" | tagn) <(grep "^DOCKER_RUN.*-$r " "$DR/A.$a.log" | tagn) > /dev/null; then ok "$r identical on/$a"; else bad "$r differs on/$a"; fi; done; done

echo "== B. real go_cru_aklr.sh, arms on / forces / force (setsid; its metrics poller is killed by PGID after)"
btag() { case $1 in on) echo dgon ;; forces) echo dgfs ;; force) echo dgfo ;; esac; }
for ARM in on forces force; do
  setsid env SRC=$(srcd $ARM) AKLR_MDIR=$(mdir $ARM) \
    CHAIN_RUNNER="bash $KIT/pd/dry/dry_s3.sh" DRY_OUT=$DR/goc bash "$KIT/pd/go_cru_aklr.sh" 1 "$(btag $ARM)" all "$ARM" 320 > "$DR/B.$ARM.log" 2>&1 &
  pg=$!; wait $pg; rc=$?; kill -- -"$pg" 2> /dev/null
  [ $rc = 0 ] && ok "go_cru_aklr $ARM rc=0" || bad "go_cru_aklr $ARM rc=$rc ($DR/B.$ARM.log)"
  f=$FORCE_DRY_RUNS/s16-$(btag $ARM)-2p1d4-stickyp2-mr1024-m085d084/aklr_arm.txt
  chk "$f" "arm=$ARM ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,dsv4_sparse_decode@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0" "$ARM: same 7 contract ids as aln6, AKLR_DISABLE=0"
  chk "$f" "head=$([ $ARM = force ] && echo 7cf8a017b9548164dc2e2b629ea9e8af5d1c127e || echo 648f7597aacf9d247d7300a2e364d95a12c4a883)" "$ARM: checkout head"
  chk "$f" "measured_dir=$(mdir $ARM)" "$ARM: measured_dir recorded"
done
for a in forces force; do
  diff <(grep '^new_schemas' "$FORCE_DRY_RUNS"/s16-dgon-*/aklr_arm.txt) <(grep '^new_schemas' "$FORCE_DRY_RUNS"/s16-$(btag $a)-*/aklr_arm.txt) > /dev/null \
    && ok "new_schemas identical on/$a (12, as aln6)" || bad "new_schemas differ on/$a"; done
grep -E '^(DOCKER_RUN.*-d0 )' "$DR/goc/s16-dgon-2p1d4-stickyp2-mr1024-m085d084/s3.log" > /dev/null 2>&1 || true

echo "== C. force_pass.sh end to end (go_cru_aklr stubbed)"
K2=$DR/kit_c; cp -a "$KIT" "$K2"
cat > "$K2/pd/go_cru_aklr.sh" << 'EOF'
#!/bin/bash
# stub: records the call, fakes a run dir + bench json; FAIL_ARM=<arm> makes that arm fail
JOB=$1; NODE=$2; OP=$3; ARM=$4; CONC=$5; KS=$(cd "$(dirname "$0")" && pwd); source "$KS/../env.sh"
echo "CALL arm=$ARM tag=$NODE SRC=${SRC:-} AKLR_MDIR=${AKLR_MDIR:-} OVL_DIR=${OVL_DIR:-}" >> "$RES/pd/stub_calls.txt"
[ "$ARM" = "${FAIL_ARM:-}" ] && exit 7
T=s16-$NODE-2p1d4-stickyp2-mr1024-m085d084; mkdir -p "$FORCE_DRY_RUNS/$T" "$FORCE_DRY_RUNS/$T-c320/bench"
echo "arm=$ARM" > "$FORCE_DRY_RUNS/$T/aklr_arm.txt"; echo '{}' > "$FORCE_DRY_RUNS/$T-c320/bench/inferencex_result.json"; exit 0
EOF
bash "$K2/force_pass.sh" 1 77 > "$DR/C.log" 2>&1; rc=$?
RS=$LOC/results_force_20261208b
[ $rc = 0 ] && ok "force_pass rc=0" || bad "force_pass rc=$rc ($DR/C.log)"
chk "$RS/force_pass_r77.log" "FORCE_PASS_DONE rid=77 overlay_ran=1" "DONE marker"
chk "$RS/force_pass_r77.log" "checkout on: head 648f7597aacf9d247d7300a2e364d95a12c4a883 origin/main 13fecdce" "on clone verified"
chk "$RS/force_pass_r77.log" "checkout force: head 7cf8a017b9548164dc2e2b629ea9e8af5d1c127e origin/main 13fecdce" "force clone verified"
chk "$RS/force_pass_r77.log" "sha256 ok" "measured dirs sha256 verified"
chk "$RS/force_pass_r77.log" "gate rc=0 last: GATE_PASS" "overlay gate"
C=$RS/pd/stub_calls.txt
[ "$(cut -d' ' -f2,3 "$C" | tr '\n' ' ')" = "arm=on tag=aln77 arm=forces tag=afs77 arm=force tag=afo77 arm=overlay tag=alk77 " ] \
  && ok "arm order + tags on/aln77, forces/afs77, force/afo77, overlay/alk77" || bad "arm calls: $(cat "$C")"
chk "$C" "arm=on tag=aln77 SRC=$LOC/src/force_r77.on AKLR_MDIR=$LOC/force_20261208/r77/measured_rid6 OVL_DIR=\$" "on: on checkout + measured_rid6, no overlay"
chk "$C" "arm=forces tag=afs77 SRC=$LOC/src/force_r77.on AKLR_MDIR=$LOC/force_20261208/r77/measured_merged OVL_DIR=\$" "forces: on checkout (648f7597) + measured_merged"
chk "$C" "arm=force tag=afo77 SRC=$LOC/src/force_r77.force AKLR_MDIR=$LOC/force_20261208/r77/measured_merged OVL_DIR=\$" "force: force checkout + measured_merged"
chk "$C" "arm=overlay tag=alk77 SRC= AKLR_MDIR= OVL_DIR=$FORCE_DRY_OVL" "overlay: OVL_DIR only"
chk "$DR/docker.log" "compare.py on=/n/s16-aln77-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json forces=/n/s16-afs77-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json force=/n/s16-afo77-2p1d4-stickyp2-mr1024-m085d084-c320/bench/inferencex_result.json overlay=/n/s16-alk77" "4-way compare, order on/forces/force/overlay"
chk "$DR/docker.log" "decode_steps_b20.py /n/s16-aln77-2p1d4-stickyp2-mr1024-m085d084 /n/s16-afs77-2p1d4-stickyp2-mr1024-m085d084 /n/s16-afo77-2p1d4-stickyp2-mr1024-m085d084 /n/s16-alk77" "4-way decode steps"
chk "$DR/docker.log" "pass_criteria.py on=/n/s16-aln77-2p1d4-stickyp2-mr1024-m085d084 forces=/n/s16-afs77-2p1d4-stickyp2-mr1024-m085d084 force=/n/s16-afo77-2p1d4-stickyp2-mr1024-m085d084\$" "pass criteria on the 3 AKLR arms (not overlay)"
[ -f "$RS/pd/all.r77.4way.md" ] && ok "4way summary written" || bad "no $RS/pd/all.r77.4way.md"
[ -e "$FD/results" ] && bad "force_pass wrote into the source force dir" || ok "nothing written into the source force dir"
[ -d "$N/$FN/results" ] && ok "sync_results -> \$FNFS/results/<host> (\$FNFS = $FN)" || bad "no \$FNFS/results"
bash "$K2/force_pass.sh" 1 77 > "$DR/C2.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "FORCE_PASS_FAIL REFUSE" "$RS/force_pass_r77.log" && ok "reused rid refused (rc=$rc)" || bad "reused rid not refused"
mkdir -p "$FORCE_DRY_RUNS/s16-afs75-2p1d4-stickyp2-mr1024-m085d084"
bash "$K2/force_pass.sh" 1 75 > "$DR/C3.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "REFUSE run tag afs75" "$RS/force_pass_r75.log" && ok "used forces tag afs75 refused" || bad "afs tag not in preflight"
FAIL_ARM=forces bash "$K2/force_pass.sh" 1 76 > "$DR/C4.log" 2>&1; rc=$?
[ $rc != 0 ] && grep -q "run_ab: STOP, arm forces failed" "$RS/force_pass_r76.log" && grep -q "FORCE_PASS_FAIL arm on/forces/force" "$RS/force_pass_r76.log" \
  && [ -f "$RS/pd/all.r76.4way.md" ] && ok "arm forces fails -> STOP, FAIL marker, 4way table of arm on still written" || bad "arm-failure path ($DR/C4.log)"
grep -q "arm=force tag=afo76" "$C" && bad "arm force ran after forces failed" || ok "no arm after the failed one"

echo "== D. wait_force.sh"
export SPUR_REMOTE=$DR/bin/spur_remote
timeout 60 bash "$KIT/wait_force.sh" 1 77 1 > "$DR/D1.log" 2>&1; rc=$?; [ $rc = 1 ] && ok "rid 77 log has FAIL (2nd run) -> exit 1" || bad "wait rc=$rc ($DR/D1.log)"
mkdir -p "$RS"; echo "x FORCE_PASS_DONE" > "$RS/force_pass_r78.log"; echo 1 > "$RS/force_pass_r78.pid"
timeout 60 bash "$KIT/wait_force.sh" 1 78 1 > "$DR/D2.log" 2>&1; rc=$?; [ $rc = 0 ] && ok "DONE -> exit 0" || bad "wait rc=$rc"
echo "x running" > "$RS/force_pass_r79.log"; sh -c 'exit 0' & dp=$!; wait $dp; echo $dp > "$RS/force_pass_r79.pid"
timeout 60 bash "$KIT/wait_force.sh" 1 79 1 > "$DR/D3.log" 2>&1; rc=$?; [ $rc = 2 ] && ok "dead pid, no marker -> exit 2" || bad "wait rc=$rc"
sleep 300 & lp=$!; echo $lp > "$RS/force_pass_r80.pid"; echo "x running" > "$RS/force_pass_r80.log"
( sleep 3; echo "x FORCE_PASS_DONE" >> "$RS/force_pass_r80.log" ) &
timeout 60 bash "$KIT/wait_force.sh" 1 80 1 > "$DR/D4.log" 2>&1; rc=$?
[ $rc = 0 ] && grep -q "running" "$DR/D4.log" && ok "running -> keeps polling -> DONE exit 0" || bad "wait rc=$rc"
# stall: live pid, no log grows -> exit 4 (STALL_S=3 s instead of 25 min)
echo $lp > "$RS/force_pass_r81.pid"; echo "x running" > "$RS/force_pass_r81.log"
t=$(date +%s); STALL_S=3 timeout 60 bash "$KIT/wait_force.sh" 1 81 1 > "$DR/D5.log" 2>&1; rc=$?
[ $rc = 4 ] && grep -q "^STALL: no log growth" "$DR/D5.log" && ok "no log growth for STALL_S -> exit 4 (STALL)" || bad "stall rc=$rc ($DR/D5.log)"
# growth of an arm's D server.log (run dir on the runs dir) resets the clock: appends for 8 s, STALL_S=4 -> exit 4 only after
echo $lp > "$RS/force_pass_r82.pid"; echo "x running" > "$RS/force_pass_r82.log"; mkdir -p "$FORCE_DRY_RUNS/s16-afs82-2p1d4-stickyp2-mr1024-m085d084/d0"
( for i in 1 2 3 4 5 6 7 8; do echo "Decode batch $i" >> "$FORCE_DRY_RUNS/s16-afs82-2p1d4-stickyp2-mr1024-m085d084/d0/server.log"; sleep 1; done ) &
t=$(date +%s); STALL_S=4 timeout 60 bash "$KIT/wait_force.sh" 1 82 1 > "$DR/D6.log" 2>&1; rc=$?; el=$(( $(date +%s) - t ))
[ $rc = 4 ] && [ $el -ge 11 ] && ok "D server.log growth keeps the waiter alive (exit 4 after ${el}s >= 8 s growth + 4 s)" || bad "growth reset rc=$rc el=${el}s ($DR/D6.log)"
kill "$lp"

echo "== E. launch.sh (spur_remote stub only prints)"
printf '#!/bin/sh\necho "DRY_REMOTE $*"\n' > "$DR/bin/spur_print"; chmod +x "$DR/bin/spur_print"
SPUR_REMOTE=$DR/bin/spur_print bash "$KIT/launch.sh" 123 force_pass.sh 123 13 > "$DR/E.log" 2>&1
grep -qF "kit=kit_force_v2\ \&\&\ cp\ -r\ $N/$FN/\\\$kit" "$DR/E.log" && ok "launch copies \$FNFS/kit_force_v2 from $FN (not KIT_LATEST)" || bad "launch kit path ($DR/E.log)"
grep -qF "force_pass.sh\ 123\ 13" "$DR/E.log" && ok "launch passes args" || bad "launch args"

echo "== F. pass_criteria.py + decode_steps_b20.py on synthetic D logs"
F=$DR/fx; mk() {  # mk <tag> <smla served> <smla nq> <smla inacc> <gemm served> <bp lines N:1280> <bp lines N:4608> <accept>
  local d=$F/s16-$1; mkdir -p "$d/d0" "$d-c320/bench"
  echo "06:18:25.991 NOTICE   Phase profiling (profiling) started | target: 60.0s duration" > "$d-c320/bench/client.log"
  { for i in $(seq 1 "$2"); do echo "[aklr op] pid=1 contract=dsv4_sparse_decode@1.0 scenario=s point=p$i result=served kernel=triton:k:h reason=-"; done
    for i in $(seq 1 "$3"); do echo "[aklr op] pid=1 contract=dsv4_sparse_decode@1.0 scenario=s point=q$i result=fallback kernel=- reason=not_qualified"; done
    for i in $(seq 1 "$4"); do echo "[aklr op] pid=1 contract=dsv4_sparse_decode@1.0 scenario=s point=r$i result=fallback kernel=- reason=inaccurate"; done
    for i in $(seq 1 "$5"); do echo "[aklr op] pid=1 contract=mxfp8_linear@1.0 scenario=s point=g$i result=served kernel=triton:mxfp8_linear_n4608_k5120:h reason=-"; done
    echo "[aklr plugin] pid=1 framework=sglang target=x.aiter_mxfp8_blockscaled_linear route=r result=fallback reason=out_of_contract"
    for i in $(seq 1 "$6"); do echo "[aiter] mxscale bpreshuffle M:1280, N:1280, K:5120, w_scale 32x32 is untuned on gfx950; x"; done
    for i in $(seq 1 "$7"); do echo "[aiter] mxscale bpreshuffle M:64, N:4608, K:5120, w_scale 32x32 is untuned on gfx950; x"; done
    for s in 30 40 50; do for r in 10 30 50; do echo "[2026-12-05 06:18:$s DP0 TP0 EP0] Decode batch, #running-req: $r, x, accept len: $8, accept rate: 0.5, x, gen throughput (token/s): 3000.00, #queue-req: 0"; done; done
  } > "$d/d0/server.log"; }
mk on 40 32 12 0 204 6 3.510; mk forces 84 0 0 0 204 6 3.505; mk force 84 0 0 30 204 0 3.509
python3 -I "$KIT/pd/pass_criteria.py" on=$F/s16-on forces=$F/s16-forces force=$F/s16-force > "$DR/F1.log" 2>&1 || bad "pass_criteria rc ($DR/F1.log)"
[ "$(grep -c '^- PASS' "$DR/F1.log")" = 7 ] && ! grep -q '^- FAIL' "$DR/F1.log" && ok "pass_criteria: expected arms -> 7 PASS, 0 FAIL" || bad "pass_criteria expected case ($DR/F1.log)"
chk "$DR/F1.log" "| on | 210 | 6 | N:1280 K:5120 x204, N:4608 K:5120 x6 | 0 | - | fallback:out_of_contract 1 | 40 | 32 | 12 |" "pass_criteria: bpreshuffle per (N,K) + our-5 subset + trace counts"
mk bad 40 32 12 0 204 6 3.60
python3 -I "$KIT/pd/pass_criteria.py" on=$F/s16-on forces=$F/s16-bad force=$F/s16-bad > "$DR/F2.log" 2>&1
[ "$(grep -c '^- FAIL' "$DR/F2.log")" -ge 4 ] && ok "pass_criteria: unforced logs -> FAIL lines" || bad "pass_criteria negative case ($DR/F2.log)"
python3 -I "$KIT/pd/decode_steps_b20.py" $F/s16-on $F/s16-forces $F/s16-bad > "$DR/F3.log" 2>&1 || bad "decode_steps rc ($DR/F3.log)"
chk "$DR/F3.log" "running   1-20   n=   3 step_ms median=" "decode_steps: bin 1-20"; chk "$DR/F3.log" "running  21-40" "decode_steps: bin 21-40"; chk "$DR/F3.log" "running  41-64" "decode_steps: bin 41-64"
chk "$DR/F3.log" "s16-forces: accept=3.505 diff=-0.005 ok" "accept within 0.02 -> ok"; chk "$DR/F3.log" "s16-bad: accept=3.600 diff=+0.090 ACCEPT_DIFFERS" "accept off by 0.09 -> ACCEPT_DIFFERS"
ALN6=${ALN6_LOG:-}
if [ -n "$ALN6" ] && [ -f "$ALN6" ]; then mkdir -p "$F/s16-aln6/d0"; ln -sfn "$ALN6" "$F/s16-aln6/d0/server.log"
  python3 -I "$KIT/pd/pass_criteria.py" on=$F/s16-aln6 > "$DR/F4.log" 2>&1
  chk "$DR/F4.log" "| on | 204 | 0 | N:1280 K:5120 x204 | 0 | - | fallback:out_of_contract 4 | 40 | 32 | 12 | 236 | 0 |" "pass_criteria on the real aln6 D log: 204 bpreshuffle (none on our 5), GEMM 0, smla 40/32/12"
fi
echo; echo "sandbox $DR"; [ $fail = 0 ] && echo "ALL OK" || { echo "FAILURES"; exit 1; }
