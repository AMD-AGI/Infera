"""Build the full aiter tables to point AITER_CONFIG_GEMM_BF16 / AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE
at (a user-set AITER_CONFIG_* bypasses both aiter's model_configs merge and SGLang's in-tree rows, so the file
must carry everything): bf16 = aiter merged table + SGLang in-tree rows + our tuned rows; mxscale = aiter merged
table with our tuned rows replacing same-key rows. Run inside the sglang image with no AITER_CONFIG_* set."""
import os, shutil, sys
import pandas as pd
from aiter.jit.core import AITER_CONFIGS
from sglang.srt.utils import aiter_tuned_tables as T

out = sys.argv[1]; bf16_rows = sys.argv[2]; mx_rows = sys.argv[3:]
os.makedirs(out, exist_ok=True)
stats, path = T.install_intree_table(T.GEMM_BF16, T.GEMM_BF16.csv_paths() + [bf16_rows], out_dir=out)
dst = os.path.join(out, "bf16_tuned_gemm.dsv41_router.csv"); shutil.copyfile(path, dst)
print("bf16", stats, "->", dst, len(pd.read_csv(dst)), "rows")
if mx_rows:
    os.environ.pop("AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE", None)
    base = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE_FILE)
    new = pd.concat([pd.read_csv(p) for p in mx_rows], ignore_index=True)
    key = ["gfx", "cu_num", "M", "N", "K", "w_scale_block"]
    kb = set(map(tuple, base[key].astype(str).values)); kn = set(map(tuple, new[key].astype(str).values))
    merged = pd.concat([base[~base[key].astype(str).apply(tuple, axis=1).isin(kn)], new[base.columns]], ignore_index=True)
    dst = os.path.join(out, "a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.dsv41_prefill.csv")
    merged.to_csv(dst, index=False)
    print("mxscale replaced", len(kn & kb), "added", len(kn - kb), "->", dst, len(merged), "rows")
