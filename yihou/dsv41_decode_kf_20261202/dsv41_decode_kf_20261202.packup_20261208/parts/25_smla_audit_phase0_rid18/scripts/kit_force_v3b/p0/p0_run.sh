#!/usr/bin/env bash
# p0_run.sh  (node host; gap_pass.sh step phase0, or alone via launch.sh <job> p0/p0_run.sh). Gap kit v3b 12-10.
# Extracts the PR #512 AKLR tree ($FNFS/src/aklr_pr_061ebd0e3.tgz, sha256 checked) node-local, runs in_container_p0.sh in
# a container of $IMG on GPUs $P0_GPUS (default 0,1,2,3; never 6,7: the burn), waits (container timeout DEADLINE_MIN+15),
# copies /out to $RES/phase0/<stamp>/ (synced to NFS). Markers in the log: PHASE0_DONE <dir> / PHASE0_FAIL <why>.
# Container yihou-dsv41-aklr-p0-<stamp> (--rm). Writes under $LOC/p0 and $RES/phase0 only. Never deletes.
set -uo pipefail
K=$(cd "$(dirname "$0")/.." && pwd); source "$K/env.sh"
G=${P0_GPUS:-0,1,2,3}; S=$(stamp); W=$LOC/p0/$S; O=$RES/phase0/$S; mkdir -p "$W/pr" "$W/cache" "$O"
TGZ=$FNFS/src/aklr_pr_061ebd0e3.tgz; WANT=17e480f9ae9a2c2bfb48b3dc31039c23d8ff30668977f9653ed8f14ca3414c18
case ",$G," in *,6,*|*,7,*) say "PHASE0_FAIL P0_GPUS $G includes 6 or 7 (burn GPUs)"; exit 1 ;; esac
[ "$(sha256sum "$TGZ" 2>/dev/null | cut -d' ' -f1)" = "$WANT" ] || { say "PHASE0_FAIL $TGZ sha256 != $WANT"; exit 1; }
tar -xzf "$TGZ" -C "$W/pr" || { say "PHASE0_FAIL extract $TGZ"; exit 1; }
docker image inspect "$IMG" > /dev/null 2>&1 || { say "PHASE0_FAIL image $IMG not on the node"; exit 1; }
docker_common "yihou-dsv41-aklr-p0-$S" "$G"
DOCKER_ARGS+=(-v "$K/p0:/kit:ro" -v "$W/pr:/w/pr" -v "$O:/out" -v "$W/cache:/cache" -e LANE_GPUS=0,1,2,3 -e TRIALS="${P0_TRIALS:-3}"
  -e DEADLINE_MIN="${P0_DEADLINE_MIN:-45}" -e MXQK_HOST="$HOST" -e MXQK_IMAGE="$IMG")
say "phase0: container yihou-dsv41-aklr-p0-$S on GPUs $G, out $O"
timeout $(( (${P0_DEADLINE_MIN:-45} + 15) * 60 )) docker run --rm --ulimit core=0 "${DOCKER_ARGS[@]}" --entrypoint bash "$IMG" /kit/in_container_p0.sh > "$O/run.log" 2>&1; rc=$?
sync_results
if [ -f "$O/DONE" ]; then say "PHASE0_DONE $O (lanes: $(tr '\n' ' ' < "$O/DONE"))"; exit 0; fi
say "PHASE0_FAIL rc=$rc $(cat "$O/STOP" 2>/dev/null) (see $O/run.log)"; exit 1
