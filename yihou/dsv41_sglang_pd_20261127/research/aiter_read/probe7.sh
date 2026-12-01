cd /sgl-workspace/sglang/python/sglang
echo "==== tables 200-324"; sed -n 200,324p srt/utils/aiter_tuned_tables.py
echo "==== env 1050-1058"; sed -n 1050,1058p srt/environ.py
echo "==== intree dir"; ls -R srt/utils/aiter_tuned_configs | head -30
for f in srt/utils/aiter_tuned_configs/fmoe/*.csv; do echo "## $f"; python3 -c "
import pandas as pd,sys; df=pd.read_csv(sys.argv[1]); print(df.shape); print(df.groupby(['model_dim','inter_dim','expert','topk','q_dtype_a'])['token'].apply(lambda s: sorted(s.tolist())).to_string())" $f; done
echo "==== intree_tune"; sed -n 1,80p srt/models/deepseek_common/amd/aiter_intree_tune.py
echo "==== dsv4 a4w4 grep"; grep -rln "a4w4\|afp4\|A4W4" srt/models/deepseek_common srt/models/deepseek_v4*.py srt/layers/quantization/mxfp4*.py 2>/dev/null | head
grep -rn "A4W4\|a4w4" srt/models/deepseek_common/amd/*.py 2>/dev/null | head -20
