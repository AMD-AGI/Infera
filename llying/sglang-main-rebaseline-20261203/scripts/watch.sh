#!/usr/bin/env bash
# Event stream for the monitor: my job state changes (not the DSV4 session's), and new lines of the summaries and
# queue runner logs. Polls line counts (tail -F on NFS misses lines). Runs until killed.
W=/home/liyingli/bench_agentx/sglang-main-20261203
T=/shared_nfs/liyingli/upstream-prs/mooncake-5584-test
declare -A seen
prev=""
first=1
while true; do
    cur=$(squeue -u liyingli -h -o "%i %j %T %N" 2>/dev/null | grep -vE "lyl-dsv41|lyl-rc-|lyl-vsrc" | sort)
    if [[ "$cur" != "$prev" ]]; then
        comm -13 <(echo "$prev") <(echo "$cur") | grep . | sed 's/^/JOB now: /'
        for j in $(comm -23 <(echo "$prev" | awk '{print $1}') <(echo "$cur" | awk '{print $1}')); do
            echo "JOB ended: $(sacct -j "$j" -X -n -o JobID,JobName%18,State,ExitCode,Elapsed,NodeList 2>/dev/null | tr -s ' ')"
        done
        prev=$cur
    fi
    for f in "$T"/builds/summary.txt "$T"/builds-r2/summary.txt "$T"/results/*/summary.txt "$W"/results/summary.txt "$W"/queue/RUNNER \
             "$W"/queue-burst/RUNNER "$W"/image/build-image.log "$W"/image/rt/build-rt.log; do
        [[ -f $f ]] || continue
        n=$(wc -l < "$f"); s=${seen[$f]:--1}
        if (( s < 0 && first )); then seen[$f]=$n; continue; fi   # existing content at start: skip
        (( s < 0 )) && s=0
        if (( n > s )); then sed -n "$((s + 1)),${n}p" "$f" | sed "s|^|$(basename "$(dirname "$f")")/$(basename "$f"): |"; seen[$f]=$n; fi
    done
    first=0
    sleep 30
done
