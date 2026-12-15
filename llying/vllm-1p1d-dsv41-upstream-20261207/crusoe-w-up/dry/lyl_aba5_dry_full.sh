#!/usr/bin/env bash
# dry run of pr_aba2.sh's set-up on the login node: docker stubbed (cat -> an overlay base file of the same name)
docker() {
  case "$*" in
    "image inspect"*) return 0 ;;
    *"--entrypoint python3"*) echo /usr/local/lib/python3.14/dist-packages/vllm ;;
    *"--entrypoint cat"*)
      local path=${@: -1} n
      if [[ $path == */dist-packages/vllm/* ]]; then
        n=vllm_$(echo ${path#/usr/local/lib/python3.14/dist-packages/vllm/} | tr / _)
        cat $(ls /shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/*/base/$n 2>/dev/null | head -1) 2>/dev/null
      else
        cat $(ls /shared_nfs/liyingli/vllm-pd-dpsk/w-up/overlay/prrope-44d/aiter/base/$(basename $path) 2>/dev/null | head -1) 2>/dev/null
      fi
      return 0 ;;
    *"--entrypoint test"*) return 0 ;;
    *) echo "unexpected docker $*" >&2; return 1 ;;
  esac
}
export -f docker 2>/dev/null
source /tmp/lyl_aba5_head.sh "$@"
echo "bad=$bad NAME_1=$NAME_1 NAME_2=$NAME_2"
for v in DOCK_1_a DOCK_1_b CARGS_1 DOCK_2_a DOCK_2_b CARGS_2; do declare -n r=$v; echo "$v (${#r[@]}): ${r[*]} ..."; unset -n r; done
