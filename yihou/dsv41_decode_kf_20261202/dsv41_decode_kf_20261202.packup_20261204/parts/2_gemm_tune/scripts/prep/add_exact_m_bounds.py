#!/usr/bin/env python3
"""Insert exact decode Ms into the M_BOUNDS of aiter Triton GEMM-AFP8WFP8_A32_W32X32 JSONs, so the
sweep installer (write_best_configs.py install: bounds = seed M_BOUNDS, assign_buckets puts each swept M
in M_LEQ_<smallest bound >= M>) writes one bucket per exact M instead of folding Ms into the
16/32-wide default buckets. Existing M_LEQ_* entries are kept; a bound with no M_LEQ_* key is skipped
by the loader (gemm_config_utils.py:107-111), so untuned new bounds fall through to the next bucket.
For an (N,K) with no specialized file (N=1280,K=5120) a seed file {DEFAULT_FALLBACK, M_BOUNDS} is created,
which seed_table() (tuning/kernels.py:164-184) then uses.

Run ONLY on a writable COPY of <aiter>/aiter/ops/triton/configs/gfx950/triton/gemm/gemm_afp8wfp8_a32_w32x32
inside the tuning container. Not run in prep (no GPU, no image).
Usage: python3 -I add_exact_m_bounds.py <family_dir> <triton_w32x32_exact_m.json> [--with-eager]
"""
import json
import os
import sys

STANDARD = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]


def main():
    fam, spec = sys.argv[1], sys.argv[2]
    with_eager = "--with-eager" in sys.argv[3:]
    want = json.load(open(spec))
    default = json.load(open(os.path.join(fam, "DEFAULT.json")))
    for nk, ms in want.items():
        exact = set(ms["graph"]) | (set(ms["eager"]) if with_eager else set())
        path = os.path.join(fam, f"GEMM-AFP8WFP8_A32_W32X32-{nk}.json")
        if os.path.exists(path):
            d = json.load(open(path))
        else:
            d = {"DEFAULT_FALLBACK": True}
        bounds = d.get("M_BOUNDS") or default.get("M_BOUNDS") or STANDARD
        new = sorted(set(bounds) | exact)
        d["M_BOUNDS"] = new
        with open(path, "w") as f:
            json.dump(d, f, indent=4)
            f.write("\n")
        print(f"{path}: +{len(set(new) - set(bounds))} bounds")


if __name__ == "__main__":
    main()
