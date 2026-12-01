cd /sgl-workspace/aiter
echo "==== default log"; grep -rn "2stage default\|stage default for" aiter/ | head
echo "==== base_tuner args"; sed -n 105,245p aiter/utility/base_tuner.py | grep -A4 "add_argument" | grep -v "^--$" | cut -c1-160
echo "==== moe_tune args"; sed -n 605,665p csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
grep -n "__main__" -A40 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py | head -60
echo "==== sglang"; cd /sgl-workspace/sglang/python/sglang
sed -n 405,560p srt/layers/moe/moe_runner/aiter.py
sed -n 1155,1175p srt/environ.py; sed -n 2310,2340p srt/environ.py
grep -n "A4W4\|a4w4\|PREFILL_MOE\|AITER_CONFIG" srt/environ.py | head -30
grep -rn "a4w4" --include=*.py srt/models/deepseek_v4* srt/layers/moe 2>/dev/null | head -30
