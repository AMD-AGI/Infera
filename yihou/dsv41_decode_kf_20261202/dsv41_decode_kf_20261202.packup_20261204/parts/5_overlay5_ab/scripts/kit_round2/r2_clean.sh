#!/bin/bash
# Round-2 final: stop the A/B (if still running), table + results to NFS, pack, stop all yihou containers, delete the
# node-local dir by literal path (root container), verify. Logs to the yihou-owned NFS node dir.
N=/shared_nfs/yihou/dsv41_decode_kf; NS=$N/forge_status_consolidated; R=/mnt/m2m_nobackup/yihou/dsv41_decode_kf
IMG=lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261201; LOG=$N/node/r2_clean.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
for p in $(pgrep -f r2_end_2300.local.sh) $(pgrep -f "ab_seq_v2.sh abr2"); do kill $p && say "killed runner pid $p"; done
docker stop -t 10 yihou-dsv41-t3ab2 >/dev/null 2>&1 && say "stopped t3ab2"
python3 $R/kit_t3/ab_table.py $R/work_t3/iterations abr2 > $NS/ab_table_abr2.md 2>&1; say "ab table written"
mkdir -p $N/t3_abc_20261203/r2_ab
(cd $R/work_t3/iterations && find ababr2_* -maxdepth 2 \( -name result_yihou.json -o -name launch_status.json -o -name config_yihou.json -o -name steps_yihou.jsonl -o -path '*/kfov/*' \) | tar -cf - -T - | tar -xf - -C $N/t3_abc_20261203/r2_ab)
cp $NS/ab_table_abr2.md $NS/r2_end.log $N/t3_abc_20261203/r2_ab/ 2>/dev/null
cp -r $R/forge/ab_overlay4/src $N/t3_abc_20261203/r2_ab/overlay4_src 2>/dev/null; cp $R/forge/ab_overlay4/sitecustomize.py $N/t3_abc_20261203/r2_ab/ 2>/dev/null
docker exec -i yihou-dsv41kf-monitor bash -s once < $N/node/yihou_ctr_sync.sh && say "final live sync"
docker exec -i yihou-dsv41kf-monitor bash -s $NS/final_r2_20261203 < $N/node/yihou_ctr_pack.sh > /dev/null 2>&1; say "pack: $(du -sh $NS/final_r2_20261203 | cut -f1)"
for c in $(docker ps --format '{{.Names}}' | grep -E '^yihou-(dsv41-|dsv41kf-|gpu-stress-)'); do docker stop -t 10 $c >/dev/null && say "stopped $c"; done
for c in $(docker ps -a --filter status=exited --format '{{.Names}}' | grep -E '^yihou-(dsv41-|dsv41kf-|gpu-stress-)'); do docker rm $c >/dev/null && say "removed exited $c"; done
docker run --rm -v /mnt/m2m_nobackup/yihou:/mnt/m2m_nobackup/yihou --entrypoint rm $IMG -rf /mnt/m2m_nobackup/yihou/dsv41_decode_kf
say "node-local after delete: $(ls /mnt/m2m_nobackup/yihou/ | tr '\n' ' ')"
say "containers: $(docker ps -a --format '{{.Names}}' | grep -c yihou) yihou; GPU use: $(rocm-smi --showuse | grep -o 'GPU use (%): [0-9]*' | grep -o '[0-9]*$' | tr '\n' ' ')"
say CLEAN_DONE
