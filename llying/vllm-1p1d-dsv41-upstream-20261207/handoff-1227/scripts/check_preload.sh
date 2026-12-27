#!/bin/bash
# check_preload.sh: run on the node (srun --overlap); for each decode worker (/dev/kfd holder under the decode serve process on
# :31301) print whether abrt_bt.so / hip_gem_alloc are mapped and the LD_PRELOAD / ABRT_BT_DIR it runs with.
docker exec lyl-dsv41-pd bash -c '
P=$(pgrep -f "cli.main serve .*--port 31301( |$)" | head -1)
kids() { for c in $(pgrep -P $1); do echo $c; kids $c; done; }
for p in $(kids $P); do
  ls -l /proc/$p/fd 2>/dev/null | grep -q kfd || continue
  echo "pid $p abrt_bt=$(grep -c abrt_bt.so /proc/$p/maps) gem=$(grep -c hip_gem_alloc /proc/$p/maps) $(tr "\0" "\n" < /proc/$p/environ | grep -E "^(LD_PRELOAD|ABRT_BT_DIR)=" | tr "\n" " ")"
done'
