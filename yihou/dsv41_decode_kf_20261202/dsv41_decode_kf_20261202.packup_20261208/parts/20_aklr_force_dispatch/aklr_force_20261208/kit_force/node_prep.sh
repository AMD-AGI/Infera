#!/usr/bin/env bash
# Phase 0 on the granted node (run via launch.sh <job> prep): pull the AKLR stack image (record its digest), stage the
# DeepSeek-V4.1-Flash weights to node-local NVMe (background), copy the InferenceX client and the AKLR bundle locally,
# and record the image's stack (sglang / aiter / triton / flydsl / torch, `sglang serve --help`).
# Idempotent: skips finished steps. Writes only under $LOC and $NFS/results.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd); source "$K/env.sh"
mkdir -p "$LOC"/{models,src,cache,home,state,runs,logs,gpu-stress-scratch} "$RES/prep"
P=$RES/prep; exec > >(tee -a "$P/prep.log") 2>&1
say "prep on $HOST job=$JOB kit=$K"
{ hostname; df -h "$LOC" | tail -1; rocm-smi --showuse --showmemuse 2>/dev/null | grep -E '^(GPU|card)|%' | head -20
  docker ps --format '{{.Names}} {{.Image}} {{.Status}}'; } > "$P/node_state_$(stamp).txt" 2>&1

# 1. weights -> node-local (background; same size check as the 1127 kit's stage_model.sh)
stage_model() {
  want=$(find "$MODEL_SRC" -type f ! -path '*/.cache/*' -printf '%s\n' | awk '{s += $1} END {print s}')
  if [[ -f "$MODEL/.complete" && "$(cat "$MODEL/.complete")" == "$want" ]]; then say "model already staged ($want B)"; return 0; fi
  free=$(df -B1 --output=avail "$LOC" | tail -1)
  (( free > want + 200000000000 )) || { say "ERROR not enough disk: free $free, need $want + 200 GB"; return 1; }
  mkdir -p "$MODEL"; t0=$(date +%s)
  (cd "$MODEL_SRC" && find . -type d ! -path './.cache*' -printf '%P\n' | while read -r d; do [ -n "$d" ] && mkdir -p "$MODEL/$d"; done)
  (cd "$MODEL_SRC" && find . -type f ! -path './.cache/*' -printf '%P\n') | xargs -P 24 -I{} cp -n --preserve=timestamps "$MODEL_SRC/{}" "$MODEL/{}"
  got=$(find "$MODEL" -type f ! -name .complete -printf '%s\n' | awk '{s += $1} END {print s}')
  dt=$(( $(date +%s) - t0 ))
  if [[ "$got" == "$want" ]]; then echo "$want" > "$MODEL/.complete"; say "model staged $((got/1000000000)) GB in ${dt}s"
  else say "ERROR model staging incomplete ($got of $want B after ${dt}s)"; return 1; fi
  sha256sum "$MODEL/config.json" > "$P/model_config.sha256"
}
stage_model > "$P/stage_model.log" 2>&1 &
SM=$!; echo "$SM" > "$P/stage_model.pid"

# 2. image
say "pulling $IMG"; t0=$(date +%s)
pull_image "$IMG" || { say "ERROR image pull failed"; exit 1; }
say "image ready in $(( $(date +%s) - t0 ))s"
docker image inspect "$IMG" --format '{{.Id}} {{json .RepoDigests}}' > "$P/image_digest.txt"

# 3. sources (node-local copies; NFS is read only here)
mkdir -p "$LOC/src"
cp -n "$(bundle_path)" "$LOC/src/" && say "bundle $(cat "$NFS/src/LATEST") copied"
[ -d "$LOC/src/inferencex-e2e" ] || cp -r "$NFS/src/inferencex-e2e" "$LOC/src/inferencex-e2e"

# 4. stack record (inside the image, never the host python)
docker run --rm --name "yihou-dsv41-aklr-prep-$(stamp)" ${JOB:+--label spur_job_id=$JOB} --device /dev/kfd --device /dev/dri \
  --entrypoint bash "$IMG" -c '
python3 - <<"PY"
import json, subprocess
from importlib.metadata import version, distribution
def v(p):
    try: return version(p)
    except Exception as e: return f"absent ({e.__class__.__name__})"
out = {p: v(p) for p in ["sglang", "amd-aiter", "triton", "flydsl", "torch", "transformers"]}
try:
    out["aiter_direct_url"] = distribution("amd-aiter").read_text("direct_url.json")
except Exception as e:
    out["aiter_direct_url"] = repr(e)
import torch
out["hip"] = torch.version.hip
out["gpus"] = [torch.cuda.get_device_properties(i).gcnArchName for i in range(torch.cuda.device_count())]
try:
    import aiter, os
    out["aiter_path"] = os.path.dirname(aiter.__file__)
    out["aiter_plugin"] = __import__("importlib").util.find_spec("aiter.plugin") is not None
except Exception as e:
    out["aiter_import"] = repr(e)
print(json.dumps(out, indent=1))
PY
cat /sgl-workspace/sglang/.git/HEAD 2>/dev/null; git -C /sgl-workspace/sglang rev-parse HEAD 2>/dev/null
git -C /sgl-workspace/aiter rev-parse HEAD 2>/dev/null
' > "$P/image_stack.txt" 2>&1
docker run --rm --name "yihou-dsv41-aklr-help-$(stamp)" ${JOB:+--label spur_job_id=$JOB} --entrypoint bash "$IMG" \
  -c 'sglang serve --help 2>&1 || python3 -m sglang.launch_server --help 2>&1' > "$P/sglang_serve_help.txt" 2>&1
say "stack: $(tr '\n' ' ' < "$P/image_stack.txt" | head -c 600)"

# 5. PD e2e prerequisites (pd/go_cru_aklr.sh): the overlays' base files must equal the image's (else re-port), plugin
#    entry points (SGLANG_PLUGINS=aklr on D drops any other), the flags the chain passes, router/client images.
docker run --rm --name "yihou-dsv41-aklr-chk-$(stamp)" ${JOB:+--label spur_job_id=$JOB} -v "$K/overlays_0523:/ov:ro" \
  --entrypoint bash "$IMG" -c '
S=/sgl-workspace/sglang/python/sglang/srt
for f in disaggregation/mooncake/conn.py:conn.py disaggregation/mooncake/utils.py:utils.py layers/engram.py:engram.py; do
  a=$(sha256sum "$S/${f%%:*}" | cut -c1-64); b=$(sha256sum "/ov/base/${f##*:}" | cut -c1-64)
  [ "$a" = "$b" ] && echo "BASE_OK ${f%%:*}" || echo "BASE_DIFF ${f%%:*} image=$a kit=$b"; done
python3 -c "from importlib.metadata import entry_points; print(\"plugins:\", [(e.name, e.value) for e in entry_points(group=\"sglang.srt.plugins\")])"
which sgl-router || echo "no sgl-router binary"
python3 -m sglang.launch_server --help > /tmp/h.txt 2>&1
for fl in --attn-dp-size --enable-dp-lm-head --enable-dp-attention-local-control-broadcast --load-balance-method --swa-prefix-tails \
  --enable-decoder-swa-bounded-replay --tokenizer-backend --image-processor-backend --engine-info-bootstrap-port --kv-events-config \
  --load-publish-endpoint --enable-hierarchical-cache --hicache-ratio --enforce-shared-experts-fusion --engram-config; do
  grep -q -- "$fl" /tmp/h.txt && echo "FLAG_OK $fl" || echo "FLAG_MISSING $fl"; done
' > "$P/pd_checks.txt" 2>&1
say "pd checks: $(grep -cE 'BASE_DIFF|FLAG_MISSING' "$P/pd_checks.txt") problems (engram-config missing is expected); $(grep -E 'BASE_DIFF|FLAG_MISSING|plugins' "$P/pd_checks.txt" | tr '\n' ' ')"
for i in lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111; do
  pull_image "$i" && say "pulled $i" || say "ERROR pull $i"; done

wait "$SM"; rc=$?
say "prep done (stage_model rc=$rc)"; sync_results
exit $rc
