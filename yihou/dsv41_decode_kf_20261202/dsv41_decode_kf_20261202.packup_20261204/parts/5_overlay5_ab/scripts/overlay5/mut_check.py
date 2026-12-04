import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_ov_mhc as t, _ov_mhc as o
f = o.k2_variant_kwargs
def g(*a):
    k = f(*a); k.pop("ROW_XCD", None); return k
o.k2_variant_kwargs = g
try:
    t.one(os.path.join(t.HERE, "_recon_mhc", "mhc_decode.py"), 108, 0, 1, {}); print("NOT DETECTED")
except AssertionError as e:
    print("mutation detected:", str(e)[:160])
