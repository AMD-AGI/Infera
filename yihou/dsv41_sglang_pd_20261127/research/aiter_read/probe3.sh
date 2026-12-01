cd /sgl-workspace/aiter
echo "==== core 320-332"; sed -n 320,332p aiter/jit/core.py
echo "==== core 562-720"; sed -n 562,720p aiter/jit/core.py
echo "==== tiers/default log"; grep -n "_PADDED_M_TIERS\s*=\|using 2stage default\|def get_padded_M\|def _can_reroute_mxfp4_to_flydsl" aiter/fused_moe.py
L=$(grep -n "_PADDED_M_TIERS\s*=" aiter/fused_moe.py | head -1 | cut -d: -f1); sed -n "${L},$((L+6))p" aiter/fused_moe.py
L=$(grep -n "def get_padded_M" aiter/fused_moe.py | head -1 | cut -d: -f1); [ -n "$L" ] && sed -n "${L},$((L+25))p" aiter/fused_moe.py
L=$(grep -n "using 2stage default" aiter/fused_moe.py | head -1 | cut -d: -f1); sed -n "$((L-60)),$((L+5))p" aiter/fused_moe.py
echo "==== dsv41 summaries"; python3 - <<'PY'
import pandas as pd, glob
for f in sorted(glob.glob("aiter/configs/model_configs/dsv41_*fmoe.csv"))+["aiter/configs/tuned_fmoe.csv","aiter/configs/untuned_fmoe.csv"]:
    df=pd.read_csv(f); print("##",f,df.shape)
    g=[c for c in ["gfx","cu_num","model_dim","inter_dim","expert","topk","act_type","q_dtype_a","q_dtype_w","q_type","use_g1u1","doweight_stage1"] if c in df.columns]
    if "model_dim" in df: df=df[df.model_dim.isin([5120,4096,7168,8192])&(df.get("inter_dim",0).isin([2304,1152,576,4608,2048]) if "inter_dim" in df else True)]
    for k,s in df.groupby(g):
        print("  ",k, "tokens=",sorted(s.token.unique().tolist()))
        if "kernelName1" in s:
            for _,r in s.sort_values("token").iterrows():
                if r.token>=4096: print("      M=%d bm=%s us=%s k1=%s k2=%s"%(r.token,r.get("block_m"),r.get("us"),r.get("kernelName1"),r.get("kernelName2")))
PY
echo "==== tuner"; cat csrc/ck_gemm_moe_2stages_codegen/README.md | head -80
grep -n "add_argument\|def main\|flydsl\|a8w4\|afp8\|mp\b\|num_gpus\|--mp" csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py | head -80
wc -l csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
grep -n "add_argument" aiter/utility/base_tuner.py 2>/dev/null | head -40
ls aiter/utility | head -40
echo "==== sglang"; cd /sgl-workspace/sglang/python/sglang
grep -rn "AITER_CONFIG_FMOE\|resolve_activation_dtype\|AITER_SITUV2\|AITER_.*A4W4\|a4w4" --include=*.py . | head -40
