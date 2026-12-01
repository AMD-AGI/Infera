cd /sgl-workspace/aiter
python3 - <<'PY'
import pandas as pd, glob
fs=["aiter/configs/tuned_fmoe.csv"]+[p for p in sorted(glob.glob("aiter/configs/model_configs/*tuned_fmoe*.csv")) if "untuned" not in p]
for f in fs:
    df=pd.read_csv(f)
    q=df[(df.model_dim==5120)&(df.inter_dim==2304)]
    if len(q): print(f, q.groupby(["expert","topk","q_dtype_a"]).token.apply(lambda s:(min(s),max(s),len(s))).to_dict())
PY
grep -n "AITER_ONLINE_TUNE" -r aiter/*.py | head -3
