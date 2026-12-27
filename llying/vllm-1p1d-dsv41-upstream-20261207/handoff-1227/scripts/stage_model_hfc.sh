#!/usr/bin/env bash
# stage_model_hfc.sh (12-14): stage_model.sh with the weights taken from the shared Hugging Face cache (module hfc,
# /mnt/hf_cache, read-only). Since 12-13 15:57 the flat copy /shared_nfs/huggingface_models/deepseek-ai/DeepSeek-V4.1-Flash
# holds the 48 safetensors only as symlinks into /shared_nfs/models/..., which does not exist; stage_model.sh's
# `find -type f` skipped them, staged ~16 MB and wrote .complete (job 419782 on v3-183). Same revision (314113f8) and the
# same destination ($MODEL on the node's NVMe, shared by w/ and w-up runs); symlinks are followed; every source file must
# then have the same size on the NVMe before .complete (the total source size) is written.
set -uo pipefail
source "$(dirname "$0")/env.sh"
SRC=${MODEL_HFC:-/mnt/hf_cache/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/314113f8a7dadb388215396ba5fbee2c610a04d6}
h=$(hostname -s)
[[ -d $SRC ]] || { echo "$h: $SRC is not visible"; exit 1; }
want=$(find -L "$SRC" -type f -printf '%s\n' | awk '{s += $1} END {printf "%.0f", s}')
nst=$(find -L "$SRC" -type f -name '*.safetensors' | wc -l)
(( nst == 48 )) || { echo "$h: $SRC has $nst safetensors, expected 48"; exit 1; }
if [[ -f "$MODEL/.complete" && "$(cat "$MODEL/.complete")" == "$want" ]]; then echo "$h: $MODEL already staged from the HF cache ($want bytes)"; exit 0; fi
rm -f "$MODEL/.complete"
mkdir -p "$MODEL"
t0=$(date +%s)
(cd "$SRC" && find -L . -mindepth 1 -type d -printf '%P\n' | while read -r d; do mkdir -p "$MODEL/$d"; done)
(cd "$SRC" && find -L . -type f -printf '%P\n') | xargs -P 24 -I{} cp -L --preserve=timestamps "$SRC/{}" "$MODEL/{}"
dt=$(( $(date +%s) - t0 ))
bad=$(cd "$SRC" && find -L . -type f -printf '%s %P\n' | while read -r s f; do [[ "$(stat -c %s "$MODEL/$f" 2>/dev/null)" == "$s" ]] || echo "$f"; done | wc -l)
if (( bad == 0 )); then
    echo "$want" > "$MODEL/.complete"
    echo "$h: staged $((want / 1000000000)) GB from the HF cache in ${dt} s ($((want / 1000000 / (dt > 0 ? dt : 1))) MB/s); safetensors on NVMe: $(ls "$MODEL"/*.safetensors | wc -l)"
else
    echo "$h: staging from the HF cache incomplete: $bad file(s) differ in size after ${dt} s"; exit 1
fi
