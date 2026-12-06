#!/bin/bash
# n04-29 end (forge2 12-05): results are already on /perf_apps (t3ab_r3o, t3loo_r3n); copy the LOO iteration jsons,
# stop + remove OUR tool3 containers by literal name, then delete our node-local dirs by LITERAL path (root-owned files:
# via a one-off root container of the same image), verify. Never touches other users' containers (e.g. glm53_yixingx).
set -uo pipefail
N=/perf_apps/yihou/dsv41_decode_kf/round3_oai; LOG=$N/r3_oai_clean.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
(cd /data/yihou/dsv41_decode_kf_t3/work_r3o/iterations && find abr3n_* -maxdepth 2 \( -name result_yihou.json -o -name launch_status.json \
  -o -name config_yihou.json -o -name steps_yihou.jsonl -o -path '*/kfov/*' \) | tar -cf - -T - | tar -xf - -C $N/t3loo_r3n) && say "LOO iteration files copied"
python3 $N/loo_table.py /data/yihou/dsv41_decode_kf_t3/work_r3o/iterations r3n > $N/t3loo_r3n/loo_table_r3n.md 2>&1; say "loo table written"
for c in yihou-dsv41-t3r3o yihou-dsv41-t3r3l; do
  docker ps -a --format '{{.Names}}' | grep -qx "$c" || continue
  docker stop -t 20 "$c" >/dev/null; docker rm "$c" >/dev/null && say "removed container $c"
done
docker run --rm -v /data/yihou:/data/yihou --entrypoint rm lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201 \
  -rf /data/yihou/dsv41_decode_kf_t3 /data/yihou/dsv41_sgl/models/DeepSeek-V4.1-Flash
say "deleted literal paths rc=$?"
rmdir /data/yihou/dsv41_sgl/models /data/yihou/dsv41_sgl 2>/dev/null
say "left in /data/yihou: $(ls /data/yihou | tr '\n' ' '); yihou containers: $(docker ps -a --format '{{.Names}}' | grep -c '^yihou-'); GPU use: $(rocm-smi --showuse | grep -o 'GPU use (%): [0-9]*' | grep -o '[0-9]*$' | tr '\n' ' ')"
say R3_OAI_CLEAN_DONE
