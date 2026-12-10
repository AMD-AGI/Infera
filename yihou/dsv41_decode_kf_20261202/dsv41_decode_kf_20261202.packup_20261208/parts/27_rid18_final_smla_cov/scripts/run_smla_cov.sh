#!/usr/bin/env bash
# smla-cov (2026-12-10): GPU measurement of the dsv4_sparse_decode@1.0 schemas after adding compressed page size 256
# (dorado269/AKLR dsv41-smla-cov 76f023c26) and, optionally, the fewer-launches kernel.py EXPERIMENT (ce422ead8).
# Based on mxqk_validate3_20261209/run_validate3.sh (same image, same container options).
# Runs ON a crusoe compute node host. Copies this dir's v_all/ to a NEW node-local dir under /mnt/m2m_nobackup/yihou
# (docker cannot use NFS runtime dirs on crusoe), runs container yihou-dsv41-smlacov (--rm, 0.5.23 image by digest)
# on GPUs $GPUS (one tree per GPU, in parallel), waits for the in-container marker (ALL_DONE) or the container exiting
# or DEADLINE_MIN, then copies logs + reports + measured schemas to $RES/smla_cov/ and writes $RES/smla_cov/DONE (each
# tree's rc) or $RES/smla_cov/STOP (reason). Exit 0 on DONE, 1 on STOP.
# usage: RES=<results dir> [GPUS="0,1"] [TREES="cov lean"] [DEADLINE_MIN=40] [SCHEMA_GLOB=dsv4_sparse_decode_*_extra_page_size256_*] bash run_smla_cov.sh
#   run b (20261210b): page-256 schemas only by default, bench n_extra_pages 60000 (9 GB; run a OOMed at 52 GB)
#   TREES="cov" GPUS=0 measures the PR candidate only.
# Deletes nothing; refuses an existing work dir, output dir or container.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RES=${RES:?RES}; GPUS=${GPUS:-0,1}; TREES=${TREES:-cov lean}; DEADLINE_MIN=${DEADLINE_MIN:-40}
SCHEMA_GLOB=${SCHEMA_GLOB:-dsv4_sparse_decode_*_extra_page_size256_*}
DIG=sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
IMG=lmsysorg/sglang:v0.5.23-rocm10-mi35x@$DIG
NAME=yihou-dsv41-smlacov
W=/mnt/m2m_nobackup/yihou/smla_cov_$(date -u +%Y%m%d-%H%M%S)
O=$RES/smla_cov
say() { echo "$(date -u +%FT%TZ) [smla_cov $(hostname -s)] $*" | tee -a "$O/run.log"; }
stop() { say "STOP: $*"; echo "$*" > "$O/STOP"; exit 1; }
[ -e "$O" ] && { echo "$O exists; refusing"; exit 1; }
mkdir -p "$O"
n_trees=$(echo $TREES | wc -w); n_gpus=$(echo "$GPUS" | tr ',' ' ' | wc -w)
[ "$n_gpus" -ge "$n_trees" ] || stop "TREES ($TREES) needs $n_trees GPUs, GPUS=$GPUS"
for t in $TREES; do case "$t" in cov|lean) ;; *) stop "unknown tree $t" ;; esac; done
case "$W" in /mnt/m2m_nobackup/yihou/smla_cov_?*) ;; *) stop "bad W $W" ;; esac
case "$(hostname -s)" in crsuse2-m2m-*) ;; *) [ "${FORCE_HOST:-0}" = 1 ] || stop "not a crusoe compute node ($(hostname -s)); FORCE_HOST=1 to override" ;; esac
[ -d /mnt/m2m_nobackup ] && [ -w /mnt/m2m_nobackup ] || stop "/mnt/m2m_nobackup missing or not writable"
[ -e "$W" ] && stop "$W exists"
docker ps -a --format '{{.Names}}' | grep -qx "$NAME" && stop "container $NAME exists"
(cd "$HERE" && sha256sum -c --quiet SHA256SUMS) || stop "kit hashes ($HERE/SHA256SUMS)"
# the pools of the page-256 schemas are ~52 GB each: say what else holds the GPUs
for g in $(echo "$GPUS" | tr ',' ' '); do
  say "GPU $g before: $(rocm-smi -d "$g" --showmemuse 2>/dev/null | grep -m1 -i 'VRAM%' | tr -s ' ')"
done
mkdir -p "$W/cand" "$W/out" "$W/cache/home" "$W/cache/tmp" || stop "mkdir $W"
cp -r "$HERE/v_all" "$W/cand/v_all" || stop "copy v_all"
(cd "$W/cand/v_all" && [ -f validate_cov.sh ] && [ -f aklr_cov.tgz ] && [ -f aklr_lean.tgz ]) || stop "v_all copy incomplete"
docker image inspect "$IMG" > /dev/null 2>&1 || { say "pull $IMG"; timeout 600 docker pull "$IMG" > "$O/pull.log" 2>&1; } \
  || stop "image $IMG not on this node and pull failed (see $O/pull.log)"
say "work $W, GPUs $GPUS, trees $TREES, schemas $SCHEMA_GLOB, deadline ${DEADLINE_MIN} min"
docker run -d --rm --name "$NAME" --label owner=yihou --label yihou.kit=smla-cov \
  --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined --ulimit memlock=-1:-1 --shm-size 16g \
  --mount "type=bind,src=$W/cand,dst=/cand,readonly" --mount "type=bind,src=$W/out,dst=/out" \
  --mount "type=bind,src=$W/cache,dst=/cache" \
  -e HOME=/cache/home -e TMPDIR=/cache/tmp -e TRITON_CACHE_DIR=/cache/triton -e ROCR_VISIBLE_DEVICES="$GPUS" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONNOUSERSITE=1 \
  -e AKLR_SGLANG_PLUGIN=0 -e AKLR_VLLM_PLUGIN=0 -e AKLR_AITER_PLUGIN=0 -e AKLR_TRACE=0 -e TREES="$TREES" -e SCHEMA_GLOB="$SCHEMA_GLOB" \
  --entrypoint bash "$IMG" -c "timeout $((DEADLINE_MIN * 60 - 30)) bash /cand/v_all/validate_cov.sh; echo CTR_EXIT=\$? >> /out/validate_cov.rc" \
  > "$O/container_id.txt" || stop "docker run"
end=$(( $(date +%s) + DEADLINE_MIN * 60 ))
until grep -qE "ALL_DONE|CTR_EXIT" "$W/out/validate_cov.rc" 2>/dev/null || ! docker ps --format '{{.Names}}' | grep -qx "$NAME" \
      || [ "$(date +%s)" -ge "$end" ]; do sleep 10; done
docker ps --format '{{.Names}}' | grep -qx "$NAME" && { say "deadline: docker stop $NAME (own container)"; docker stop "$NAME" > /dev/null; }
cp "$W/out/"*.log "$W/out/validate_cov.rc" "$O/" 2>/dev/null
for t in $TREES; do [ -d "$W/out/validate_$t" ] && cp -r "$W/out/validate_$t" "$O/"; done
grep -H -E "bench: \[|audit: |validation (passed|failed)|Error|error:" "$O"/validate_*.log > "$O/summary.txt" 2>/dev/null
# per-row table from the measured schemas: tree, schema dir, rows, accuracy, speedup, us
python3 - "$O" > "$O/rows.tsv" 2> "$O/rows.err" <<'EOF'
import glob, json, sys
o = sys.argv[1]
print("tree\tschema\tn_tokens\taccuracy\tspeedup\tmicroseconds")
for p in sorted(glob.glob(f"{o}/validate_*/schemas/**/dsv4_sparse_decode_*/*.json", recursive=True)):
    tree = p[len(o) + 1:].split("/")[0][len("validate_"):]
    name = p.split("/")[-2].replace("dsv4_sparse_decode_", "").replace("_n_heads64_page_size256_n_indices128", "")
    for w in json.load(open(p))["workloads"]:
        print(tree, name, w["axes"]["n_tokens"], w.get("accuracy"), w.get("speedup"), w.get("microseconds"), sep="\t")
EOF
if grep -q ALL_DONE "$O/validate_cov.rc" 2>/dev/null; then cp "$O/validate_cov.rc" "$O/DONE"; say "DONE: $(tr '\n' ' ' < "$O/DONE")"; exit 0; fi
stop "no ALL_DONE marker (see $O/validate_cov.rc and logs)"
