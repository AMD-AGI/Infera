cd /sgl-workspace/aiter
echo "==== fm 1500-1520"; sed -n 1500,1520p aiter/fused_moe.py
echo "==== fm 3302-3348"; sed -n 3302,3348p aiter/fused_moe.py
echo "==== fm 3925-3945"; sed -n 3925,3945p aiter/fused_moe.py
echo "==== tuner 4755-4772"; sed -n 4755,4772p csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
echo "==== tuner 7030-7040"; sed -n 7030,7040p csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
echo "==== tuner main tail"; sed -n 7650,7684p csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
echo "==== base defaults"; grep -n "defaults\s*=\|\"warmup\"\|\"iters\"\|\"timeout\"\|\"errRatio\"\|\"batch\"" aiter/utility/base_tuner.py | head; grep -n "\"warmup\"\|\"iters\"\|untune_file\|tune_file\|errRatio" csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py | head
cd /sgl-workspace/sglang/python/sglang
echo "==== aiter_tuned_tables"; wc -l srt/utils/aiter_tuned_tables.py; sed -n 1,200p srt/utils/aiter_tuned_tables.py
grep -rn "aiter_tuned_tables" --include=*.py srt | head
echo "==== runner 225-250"; sed -n 225,250p srt/layers/moe/moe_runner/aiter.py; sed -n 598,615p srt/layers/moe/moe_runner/aiter.py
ls /sgl-workspace/sglang/python/sglang/srt/aiter_configs 2>/dev/null | head; find /sgl-workspace/sglang -name "*fmoe*.csv" | head
