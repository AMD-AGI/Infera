#!/usr/bin/env bash
# prval session: Phase-2 validation of the upstream PR "exthost part 2" (skip chunked-context metadata in ROCM_AITER_FA
# builders whose layers are all sliding-window). ONE cluster A node, run ON the node via setsid nohup after
# grant_start_cluster_a4.sh has staged the pinned image / base overlay / weights (empty queues). Modelled on
# kit/scripts/sd2/sd2_session.sh + kit/scripts/run_point2.sh.
#   step 0  checks + builds: pinned image present; deployed base rocm_aiter_fa.py == overlays/exthost_p2only/BASE_SHA256;
#           build_variant exthost + exthost_p2only; variant files == NFS overlay files; variants differ from the deployed
#           base in that one file only; import smoke of both variants in the pinned image (env off / on).
#   pull    background `docker pull vllm/vllm-openai-rocm:nightly` (latest nightly, for step U); the node tag :nightly
#           is restored to the pinned digest right after (serving configs reference the digest, not the tag).
#   warm    (PRVAL_WARMUP_S, default 900; 0 = off) one UNSCORED C58 screen point on each half in parallel
#           (g03 prval-base, g47 prval-p2) -- fresh-node first-run storm precaution (research/hosttier/first_run_storm.md;
#           mechanism not established). Tags end in -warmup; never compared.
#   step U  unit tests on 1 GPU (PRVAL_UNIT_GPU, default 0) in the pulled nightly image:
#           - record image digest, vllm version / commit, sha of the image's rocm_aiter_fa.py
#           - if it equals main's pre-patch file (exthost_p2/main_prepatch_rocm_aiter_fa.py): mount the PATCHED file
#             (exthost_p2/patched_rocm_aiter_fa.py) over the installed one; else dry-run upstream.vllm_only.patch on a
#             copy of the image's file, apply it if clean, and mount that (mode recorded); if it does not apply: record,
#             no patched run
#           - pytest tests/kernels/attention/test_rocm_aiter_fa.py (tests tree of our commit, exthost_p2/src_tests.tar)
#           - negative control: the new test against the UNPATCHED file (expect window / window-window to FAIL)
#           - kit/prval/lru/run_tests.sh if it exists (lru_split PR; interface: README.md)
#   step A  serving A/B on the preview base, C58 official 3600 s, host tier 512 GiB per half (both halves serving,
#           node total 1024 GiB): pair a  g03 prval-base / g47 prval-p2 ; pair b  g03 prval-p2 / g47 prval-base.
#           Per run: tok/s/GPU, parse_hd3 (sd3), storm_detect (sd3; needs C1DIAG lines, absent here -> reported as such),
#           storm_metrics (standard prompt-token counters sampled every 60 s), P2ONLY builder lines (scope check).
#   copy    everything to NFS results/prval_<stamp> (cp, no delete).
# Lease: each pair needs now + 2h45m (as sd2); warm-up only if warm-up + U + 2 pairs fit; U only if 30 min fit.
# Usage: [PRVAL_WARMUP_S=900] [PRVAL_UNIT_GPU=0] [PRVAL_SKIP_UNIT=0] [PRVAL_SKIP_AB=0] prval_session.sh <stop_by_iso>
set -u
SB="${1:?stop-by ISO time, e.g. 2026-11-24T06:00:00+00:00}"
NFS="${PRVAL_SHARED_ROOT:?absolute path of original staged shared kit}" K=$NFS/kit; PV=$K/prval; X=$PV/exthost_p2
D="${PRVAL_LOCAL_ROOT:?absolute allocated task-owned local root}" LR=$D/localroot
OWNER_TAG="${OWNER_TAG:-wiki-artifact}"
[[ "$NFS" = /* && "$D" = /* ]] || { echo "PRVAL paths must be absolute"; exit 2; }
PIN=vllm/vllm-openai-rocm@sha256:f049ae6061c2fbc180f441146daceea2ba1b980149eb8e887998412bd227b04e
TAGIMG=vllm/vllm-openai-rocm:nightly
B=$D/overlay/nightly7c3a9302-preview2ce439e
RAF=v1/attention/backends/rocm_aiter_fa.py
SHA_EXTHOST=e7ddcd50b0c9f7cad846e8205512dd353cf7541c2eae221dbb96638365a276ee
SHA_MAIN_PRE=94050f01fdb47f13b03104cbd06710cd2772667ffe6b18cd317acde87d7ed997
WARM_S="${PRVAL_WARMUP_S:-900}"; UGPU="${PRVAL_UNIT_GPU:-0}"
SKIP_U="${PRVAL_SKIP_UNIT:-0}"; SKIP_AB="${PRVAL_SKIP_AB:-0}"
STAMP=$(date -u +%m%dt%H%M); OUTN=$NFS/results/prval_$STAMP; OUTL=$LR/results/prval_$STAMP
W=$D/prval/unit_$STAMP
mkdir -p "$OUTN" "$OUTL" "$W"; L=$OUTL/session.log
say() { local m; m="$(date -u +%FT%TZ) $*"; echo "$m" >> "$L"; { echo "$m" >> "$OUTN/session.log"; } 2>/dev/null; echo "$m"; }
fits() { python3 -c "import datetime as d,sys;sys.exit(0 if d.datetime.now(d.timezone.utc)+d.timedelta(seconds=int(sys.argv[1]))<=d.datetime.fromisoformat(sys.argv[2]) else 1)" "$1" "$SB"; }
sha() { sha256sum < "$1" | cut -d' ' -f1; }

# ---- local root (as sd2_session.sh)
mkdir -p "$LR/runs" "$LR/results" "$LR/logs/points" "$LR/logs/client" "$LR/tmp"
[ -e "$LR/kit" ] || ln -s "$K" "$LR/kit"
[ "$(readlink "$LR/kit")" = "$K" ] || { say "FATAL $LR/kit is not a symlink to $K"; exit 2; }
cache_ok() { local d; for d in client-home datasets-agentx huggingface-agentx pycache-agentx xdg-agentx; do
  [ -d "$LR/cache/$d" ] || return 1; done; }
if [ ! -f "$LR/cache/.copied-${OWNER_TAG}" ] && ! cache_ok; then
  mkdir -p "$LR/cache" && cp -a "$NFS/cache/." "$LR/cache/" || { say "FATAL cache copy"; exit 2; }
  touch "$LR/cache/.copied-${OWNER_TAG}" 2>/dev/null || true
fi
cache_ok || { say "FATAL $LR/cache incomplete"; exit 2; }
if [ -f "$D/models/main/.complete-${OWNER_TAG}" ]; then MOD=$D/models
elif [ -d "${PRVAL_MODEL_DIR:-}" ]; then MOD=$PRVAL_MODEL_DIR
else echo "Set PRVAL_MODEL_DIR to the prepared model source"; exit 2; fi
export MAINTAINER_MVLLM_NFS=$LR MAINTAINER_MVLLM_MODELS=$MOD MAINTAINER_MVLLM_STOP_BY="$SB"
say "prval session $STAMP on $(hostname), local root $LR, models $MOD, stop-by $SB, warm ${WARM_S}s, unit GPU $UGPU"

# ---- step 0: checks + builds
docker image inspect "$PIN" > /dev/null 2>&1 || { say "FATAL pinned image $PIN not on this node (not staged)"; exit 3; }
PIN_ID=$(docker image inspect -f '{{.Id}}' "$PIN")
[ "$(docker image inspect -f '{{.Id}}' "$TAGIMG" 2>/dev/null)" = "$PIN_ID" ] || { docker tag "$PIN" "$TAGIMG"; say "re-tagged $TAGIMG -> pinned digest"; }
[ -d "$B/vllm" ] || { say "FATAL deployed base overlay $B missing (node not staged)"; exit 3; }
while read -r want f; do
  [ "$(sha "$B/vllm/$f")" = "$want" ] || { say "FATAL deployed $f is not the base the overlay was built on"; exit 3; }
done < "$K/overlays/exthost_p2only/BASE_SHA256"
bash "$K/scripts/build_variant.sh" exthost >> "$L" 2>&1
bash "$K/scripts/build_variant.sh" exthost_p2only >> "$L" 2>&1
[ "$(sha "$K/overlays/exthost/vllm/$RAF")" = "$SHA_EXTHOST" ] || { say "FATAL NFS exthost overlay file changed"; exit 3; }
while read -r want f; do
  [ "$(sha "$K/overlays/exthost_p2only/vllm/$f")" = "$want" ] || { say "FATAL NFS p2only overlay file != OVERLAY_SHA256"; exit 3; }
done < "$K/overlays/exthost_p2only/OVERLAY_SHA256"
[ "$(sha "$B-exthost/vllm/$RAF")" = "$SHA_EXTHOST" ] || { say "FATAL variant exthost stale on this node"; exit 3; }
[ "$(sha "$B-exthost_p2only/vllm/$RAF")" = "$(sha "$K/overlays/exthost_p2only/vllm/$RAF")" ] \
  || { say "FATAL variant exthost_p2only stale on this node"; exit 3; }
for v in exthost exthost_p2only; do
  dd=$(diff -rq -x __pycache__ "$B/vllm" "$B-$v/vllm" 2>&1)
  [ "$dd" = "Files $B/vllm/$RAF and $B-$v/vllm/$RAF differ" ] || { say "FATAL variant $v differs from the base beyond $RAF: $dd"; exit 3; }
done
say "step 0: variants built; each differs from the deployed base only in $RAF"
smoke() {  # smoke <variant> <env assignment or ''> <python expr>
  docker run --rm --name "${OWNER_TAG}-prval-smoke-$STAMP" --network none --device /dev/kfd --device /dev/dri --group-add video -v "$B-$1/vllm":/usr/local/lib/python3.12/dist-packages/vllm:ro \
    ${2:+-e "$2"} --entrypoint bash "$PIN" -c "cd /tmp && python3 -c 'import vllm.v1.attention.backends.rocm_aiter_fa as m; print(\"SMOKE\", $3)'" > "$W/smoke_$1_${2:-noenv}.log" 2>&1
  grep '^SMOKE' "$W/smoke_$1_${2:-noenv}.log" | tail -1
}
s1=$(smoke exthost "" 'm._MAINTAINER_EXT_HOSTFIX'); s2=$(smoke exthost_p2only "" 'm._MAINTAINER_EXT_P2ONLY')
s3=$(smoke exthost_p2only "MAINTAINER_EXT_P2ONLY=1" 'm._MAINTAINER_EXT_P2ONLY')
say "smoke: exthost env unset -> [$s1]; p2only env unset -> [$s2]; p2only MAINTAINER_EXT_P2ONLY=1 -> [$s3]"
[ "$s1" = "SMOKE False" ] && [ "$s2" = "SMOKE False" ] && [ "$s3" = "SMOKE True" ] || { say "FATAL import smoke; log tails: $(tail -n 3 "$W"/smoke_*.log | tr '\n' ' ')"; exit 4; }

# ---- background pull of the latest nightly (for step U); restore the node tag to the pinned digest right after
PULL_LOG=$W/pull.log
if [ "$SKIP_U" != 1 ]; then
  ( docker pull "$TAGIMG" > "$PULL_LOG" 2>&1; echo "pull_rc=$?" >> "$PULL_LOG"
    docker image inspect -f 'UNIT_IMAGE_ID={{.Id}}' "$TAGIMG" >> "$PULL_LOG" 2>&1
    docker image inspect -f 'UNIT_REPO_DIGESTS={{join .RepoDigests " "}}' "$TAGIMG" >> "$PULL_LOG" 2>&1
    docker tag "$PIN" "$TAGIMG"; echo "tag_restored_to=$PIN_ID" >> "$PULL_LOG" ) &
  PULL_PID=$!
  say "pull started (pid $PULL_PID)"
fi

# ---- runs
TAGS=""
run_point_sampled() {  # run_point_sampled <cfg> <client_tag> <mode> <dur>; blocks
  local cfg="$1" t="$2" mode="$3" dur="$4" port pid
  port=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['port'])" "$K/configs/$cfg")
  bash "$K/scripts/run_point2.sh" "$cfg" "$t" 58 "$mode" "$dur" --kv-offloading dram --cpu-dram-gb 512 < /dev/null >> "$L" 2>&1 &
  pid=$!
  bash "$PV/metrics_sampler.sh" "$port" "$OUTL/$t.prompt_samples.txt" "$pid" &
  wait "$pid"
}
report() {  # report <tag>
  local t="$1" log="$LR/runs/$1-srv/server.log"
  say "$t: $(python3 -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['request_metrics']['throughput']['per_gpu']['total_tput_tps'])" "$LR/results/$t/inferencex_result.json" 2>/dev/null || echo 'no result json')"
  python3 "$K/scripts/sd3/parse_hd3.py" "$log" > "$OUTL/$t.hd3.txt" 2>&1
  say "  $(python3 "$K/scripts/sd3/storm_detect.py" "$log" 2>&1 | tail -1)"
  say "  $(python3 "$PV/storm_metrics.py" "$OUTL/$t.prompt_samples.txt" 2>&1 | tail -1)"
  grep -o "MAINTAINER_EXT_P2ONLY active: builder [0-9]* layers, all windowed=[A-Za-z]*, skip chunk metadata=[A-Za-z]*" "$log" \
    | sort | uniq -c > "$OUTL/$t.p2only_builders.txt" 2>/dev/null
  say "  P2ONLY builder lines: $(tr -s ' \n' ' ' < "$OUTL/$t.p2only_builders.txt" 2>/dev/null)"
  grep -E "^(window|EXPOSED_GPU_IDLE|LRU|EngineCore GC gen2|GPU gap events)" "$OUTL/$t.hd3.txt" | head -8 | while read -r x; do say "  $x"; done
}

# warm-up (unscored), both halves in parallel
if [ "$SKIP_AB" != 1 ] && [ "$WARM_S" -gt 0 ] 2>/dev/null; then
  if fits $(( 1500 + WARM_S + 1800 + 2 * 9900 )); then
    w03="prval-base-g03-$STAMP-warmup-c58-scr"; w47="prval-p2-g47-$STAMP-warmup-c58-scr"
    say "warm-up start (unscored, ${WARM_S}s screen): $w03 + $w47"
    run_point_sampled prval-base-g03.json "$w03" screen "$WARM_S" & p1=$!
    run_point_sampled prval-p2-g47.json "$w47" screen "$WARM_S" & p2=$!
    wait "$p1" "$p2"
    for t in $w03 $w47; do report "$t"; TAGS="$TAGS $t"; done
    say "warm-up done"
  else
    say "warm-up SKIPPED: lease too short for warm-up + U + 2 pairs"
  fi
fi

# ---- step U: unit tests (1 GPU)
unit() {
  local mode img_sha vpath pre patched r
  [ -n "${PULL_PID:-}" ] && wait "$PULL_PID"
  grep -q '^pull_rc=0' "$PULL_LOG" || { say "U: docker pull failed: $(tail -3 "$PULL_LOG" | tr '\n' ' ')"; return 1; }
  UIMG=$(sed -n 's/^UNIT_IMAGE_ID=//p' "$PULL_LOG" | tail -1)
  [ "$(docker image inspect -f '{{.Id}}' "$TAGIMG")" = "$PIN_ID" ] || { say "FATAL $TAGIMG not restored to the pinned digest"; exit 5; }
  say "U: unit image $UIMG ($(sed -n 's/^UNIT_REPO_DIGESTS=//p' "$PULL_LOG" | tail -1)); node tag restored to pinned"
  mkdir -p "$W/src" "$W/hf" "$W/pip" "$W/img"
  tar -xf "$X/src_tests.tar" -C "$W/src"
  cp "$X/patched_rocm_aiter_fa.py" "$X/main_prepatch_rocm_aiter_fa.py" "$X/upstream.vllm_only.patch" "$X/COMMIT" "$W/"
  docker run --rm --name "${OWNER_TAG}-prval-uinfo-$STAMP" --network none -v "$W":/w --entrypoint bash "$UIMG" -c '
python3 - <<EOF > /w/image_info.txt 2>&1
import hashlib, importlib, os, vllm
p = os.path.dirname(vllm.__file__)
print("VLLM_PATH", p)
print("VLLM_VERSION", vllm.__version__)
try:
    v = importlib.import_module("vllm._version")
    print("VLLM_VERSION_TUPLE", getattr(v, "__version_tuple__", None), "COMMIT_ID", getattr(v, "__commit_id__", None))
except Exception as e:
    print("VLLM_VERSION_MODULE", repr(e))
f = os.path.join(p, "v1/attention/backends/rocm_aiter_fa.py")
print("RAF_SHA256", hashlib.sha256(open(f, "rb").read()).hexdigest())
EOF
cp "$(python3 -c "import os,vllm;print(os.path.dirname(vllm.__file__))")/v1/attention/backends/rocm_aiter_fa.py" /w/img/image_rocm_aiter_fa.py'
  say "U: $(tr '\n' ' ' < "$W/image_info.txt")"
  vpath=$(sed -n 's/^VLLM_PATH //p' "$W/image_info.txt"); img_sha=$(sed -n 's/^RAF_SHA256 //p' "$W/image_info.txt")
  [ -n "$vpath" ] && [ -n "$img_sha" ] || { say "U: could not read the image's vllm"; return 1; }
  if [ "$img_sha" = "$SHA_MAIN_PRE" ]; then
    mode=exact; pre=$W/main_prepatch_rocm_aiter_fa.py; patched=$W/patched_rocm_aiter_fa.py
  else
    diff -u "$W/main_prepatch_rocm_aiter_fa.py" "$W/img/image_rocm_aiter_fa.py" > "$W/image_vs_main_prepatch.diff"
    mkdir -p "$W/img/a/vllm/v1/attention/backends"
    cp "$W/img/image_rocm_aiter_fa.py" "$W/img/a/vllm/$RAF"
    if ( cd "$W/img/a" && patch -p1 --dry-run < "$W/upstream.vllm_only.patch" ) > "$W/patch_dry_run.txt" 2>&1 \
       && ( cd "$W/img/a" && patch -p1 < "$W/upstream.vllm_only.patch" ) >> "$W/patch_dry_run.txt" 2>&1; then
      mode=image+patch; pre=$W/img/image_rocm_aiter_fa.py; patched=$W/img/a/vllm/$RAF
    else
      mode=patch-does-not-apply; pre=$W/img/image_rocm_aiter_fa.py; patched=""
    fi
  fi
  say "U: mode=$mode (image file sha ${img_sha:0:12}, main pre-patch ${SHA_MAIN_PRE:0:12}; diff lines $(wc -l < "$W/image_vs_main_prepatch.diff" 2>/dev/null || echo 0))"
  pyt() {  # pyt <label> <file mounted as rocm_aiter_fa.py> <pytest args...>
    local lab="$1" f="$2"; shift 2
    docker run --rm --name "${OWNER_TAG}-prval-unit-$STAMP-$lab" --network host --ipc host --device /dev/kfd --device /dev/dri \
      --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES="$UGPU" -e HF_HOME=/w/hf \
      -e PIP_CACHE_DIR=/w/pip -e PYTHONDONTWRITEBYTECODE=1 -v "$W":/w -v "$f":"$vpath/$RAF":ro --entrypoint bash "$UIMG" -c "
cd /w/src && (python3 -c 'import pytest, tblib' 2>/dev/null || pip install -q pytest tblib) && python3 -m pytest --version
python3 -m pytest -p no:cacheprovider -rA --junitxml=/w/$lab.xml $*" > "$W/$lab.log" 2>&1
    r=$?
    if grep -q "ImportError while loading conftest\|ModuleNotFoundError" "$W/$lab.log" && [ ! -f "$W/$lab.retry" ]; then
      touch "$W/$lab.retry"; mv "$W/$lab.log" "$W/$lab.conftest_fail.log"
      say "U: $lab conftest import failed; retry with --noconftest"
      pyt "$lab" "$f" --noconftest "$@"; return $?
    fi
    say "U: $lab rc=$r: $(grep -E '^(=+ .*(passed|failed|error|skipped).* =+)$' "$W/$lab.log" | tail -1)"
    return $r
  }
  if [ -n "$patched" ]; then
    pyt patched_full "$patched" tests/kernels/attention/test_rocm_aiter_fa.py
    pyt unpatched_newtest "$pre" tests/kernels/attention/test_rocm_aiter_fa.py -k sliding_window_builder_skips_chunked_context
    say "U: negative control (expect window + window-window FAILED, full + window-full PASSED): $(grep -E '^(PASSED|FAILED) .*skips_chunked_context' "$W/unpatched_newtest.log" | tr '\n' ' ')"
  else
    say "U: upstream.vllm_only.patch does not apply to the image's file; no patched run (see patch_dry_run.txt)"
  fi
  if [ -f "$PV/lru/run_tests.sh" ]; then
    mkdir -p "$W/lru"
    PRVAL_IMAGE="$UIMG" PRVAL_GPU="$UGPU" PRVAL_OUT="$W/lru" PRVAL_STAMP="$STAMP" PRVAL_VLLM_PATH="$vpath" \
      bash "$PV/lru/run_tests.sh" "$W/lru" > "$W/lru.log" 2>&1
    say "U: lru run_tests.sh rc=$?: $(tail -1 "$W/lru.log")"
  else
    say "U: $PV/lru/run_tests.sh not present; lru tests skipped"
  fi
}
if [ "$SKIP_U" = 1 ]; then say "U SKIPPED (PRVAL_SKIP_UNIT=1)"
elif fits 1800; then unit || say "U ended early"
else say "U SKIPPED: lease too short"; fi
mkdir -p "$OUTN/unit"
( cd "$W" && find . -maxdepth 3 \( -name '*.log' -o -name '*.xml' -o -name '*.txt' -o -name '*.diff' -o -name COMMIT \) \
    -not -path './src/*' -not -path './hf/*' -not -path './pip/*' -print0 | xargs -0 -r cp --parents -t "$OUTN/unit/" ) 2>> "$L"

# ---- step A: two C58 official pairs
run_pair() {  # run_pair <label> <cfg03> <cfg47>
  local lab="$1" c03="$2" c47="$3" t03 t47 p1 p2
  fits $(( 600 + 9300 )) || { say "pair $lab SKIPPED: now + 2h45m > STOP_BY $SB"; return 1; }
  t03="${c03%.json}-$STAMP-$lab-c58-off"; t47="${c47%.json}-$STAMP-$lab-c58-off"
  say "pair $lab start: $t03 + $t47 (host 512 GiB each)"
  run_point_sampled "$c03" "$t03" official 3600 & p1=$!
  run_point_sampled "$c47" "$t47" official 3600 & p2=$!
  wait "$p1" "$p2"
  for t in $t03 $t47; do report "$t"; TAGS="$TAGS $t"; done
}
if [ "$SKIP_AB" != 1 ]; then
  run_pair a prval-base-g03.json prval-p2-g47.json || true
  run_pair b prval-p2-g03.json prval-base-g47.json || true
  python3 "$PV/summarize_ab.py" "$LR/results" \
    "a:prval-base-g03-$STAMP-a-c58-off:prval-p2-g47-$STAMP-a-c58-off" \
    "b:prval-base-g47-$STAMP-b-c58-off:prval-p2-g03-$STAMP-b-c58-off" > "$OUTL/summary.txt" 2>&1
  while read -r x; do say "$x"; done < "$OUTL/summary.txt"
fi

# ---- copy to NFS (cp, no delete)
cp -a "$OUTL"/*.txt "$OUTN/" 2>> "$L"
for t in $TAGS; do
  [ -d "$LR/results/$t" ] || continue
  mkdir -p "$OUTN/results" "$OUTN/logs/client" "$OUTN/logs/points" "$OUTN/runs/$t-srv"
  cp -a "$LR/results/$t" "$OUTN/results/" 2>> "$L"
  cp -a "$LR/logs/client/$t" "$OUTN/logs/client/" 2>> "$L"
  cp -a "$LR/logs/points/$t.log" "$OUTN/logs/points/" 2>> "$L"
  cp -a "$LR/runs/$t-srv/server.log" "$LR/runs/$t-srv/config.json" "$OUTN/runs/$t-srv/" 2>> "$L"
done
cp -a "$L" "$OUTN/session.local.log" 2>/dev/null
say "prval session done; NFS copy in $OUTN"
