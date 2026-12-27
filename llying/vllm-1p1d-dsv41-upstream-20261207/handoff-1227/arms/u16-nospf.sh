# u16-nospf (12-15) = u16 without shortest-prefill-first (#72396) and the UMBP lookup prefetch (#72397): prefill back to
# vLLM's default fcfs policy and UMBP lookup_prefetch_limit back to its default 0 (off). Everything else as u16-dmo.sh.
# Question (user 12-15 04:5x): does u16 need the two at c1152, where prefill is saturated (56 waiting per rank)?
source /shared_nfs/liyingli/vllm-pd-dpsk/w-up/arms/u16-dmo.sh
_pa=() _skip=0
for _x in "${P_ARGS_X[@]}"; do
    if ((_skip)); then _skip=0; continue; fi
    [[ $_x == --scheduling-policy ]] && { _skip=1; continue; }
    _pa+=("$_x")
done
P_ARGS_X=("${_pa[@]}")
UMBP_EXTRA_JSON=""
