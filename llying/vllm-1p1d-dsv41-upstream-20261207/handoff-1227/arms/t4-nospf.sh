# t4-nospf (12-16) = t4-dmo.sh without shortest-prefill-first and the UMBP lookup prefetch (prefill on vLLM's default fcfs
# policy, UMBP lookup_prefetch_limit back to its default 0), the same way u16-nospf.sh removes them from u16-dmo.sh.
# The "PR off" arm for #72396 / #72397 in their tier-4 form, on the same image.
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/t4-dmo.sh
_pa=() _skip=0
for _x in "${P_ARGS_X[@]}"; do
    if ((_skip)); then _skip=0; continue; fi
    [[ $_x == --scheduling-policy ]] && { _skip=1; continue; }
    _pa+=("$_x")
done
P_ARGS_X=("${_pa[@]}")
UMBP_EXTRA_JSON=""
