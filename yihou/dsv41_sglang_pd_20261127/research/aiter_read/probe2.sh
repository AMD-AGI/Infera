cd /sgl-workspace/aiter
echo "==== fused_moe 999-1110"; sed -n 999,1110p aiter/fused_moe.py
echo "==== fused_moe 3350-3640"; sed -n 3350,3640p aiter/fused_moe.py
echo "==== core 150-340"; sed -n 150,340p aiter/jit/core.py
echo "==== core get_config_file"; grep -n "def get_config_file\|model_configs\|glob" aiter/jit/core.py | head -30
echo "==== dsv41 csv"; for f in aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv aiter/configs/model_configs/dsv41_fp4_untuned_fmoe.csv; do echo "## $f"; wc -l $f; head -3 $f; done
echo "## M values / keys in dsv41_fp4_tuned"; python3 - <<'PY'
import pandas as pd
for f in ["aiter/configs/model_configs/dsv41_fp4_tuned_fmoe.csv","aiter/configs/tuned_fmoe.csv"]:
    df=pd.read_csv(f)
    print(f, df.shape, list(df.columns))
    q=df[(df.get("model_dim")==5120)] if "model_dim" in df else df
    if len(q):
        cols=[c for c in ["gfx","cu_num","token","model_dim","inter_dim","expert","topk","act_type","dtype","q_dtype_a","q_dtype_w","q_type","use_g1u1","doweight_stage1","block_m","kernelName1","kernelName2","us","_tag"] if c in q.columns]
        print(q[cols].to_string(max_rows=120, max_colwidth=60))
PY
