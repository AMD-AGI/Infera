cd /sgl-workspace/aiter
echo "==== tuner 4730-4810"; sed -n 4730,4810p csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
echo "==== which class at 4755"; awk 'NR<=4755 && /^class /{c=NR": "$0} NR<=4755 && /^    def /{d=NR": "$0} END{print c; print d}' csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
grep -n "^class " csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
echo "==== core 498-530"; sed -n 498,530p aiter/jit/core.py
echo "==== git log dsv41 csv"; git log --oneline -3 -- aiter/configs/model_configs/dsv41_fp8_tuned_fmoe.csv aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv 2>&1 | head
nproc; python3 -c "import pandas as pd; df=pd.read_csv('aiter/configs/model_configs/dsv41_fp8_tuned_fmoe.csv'); print(df[(df.expert==96)&(df.token==16384)].T.to_string())"
