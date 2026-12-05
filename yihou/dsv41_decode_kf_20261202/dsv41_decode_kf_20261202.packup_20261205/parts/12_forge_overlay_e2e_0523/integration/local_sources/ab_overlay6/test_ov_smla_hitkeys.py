"""CPU unit test of _ov_smla.orig_hit_key / n_bucket (12-05: smla fallbacks visible by rows). python3 test_ov_smla_hitkeys.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _ov_smla as S
cases = {("untuned", 252): "smla_orig_untuned_n252", ("swa_only", 30): "smla_orig_swa_only_n30",
         ("width", 48): "smla_orig_width_n48", ("big", 1024): "smla_orig_big_nb1024", ("big", 1025): "smla_orig_big_nb2048",
         ("big", 16384): "smla_orig_big_nb16384", ("big", 16385): "smla_orig_big_nb32768", ("h", 48): "smla_orig_h",
         ("layout", 6): "smla_orig_layout", ("pinned", 6): "smla_orig_pinned"}
bad = [(k, S.orig_hit_key(*k), v) for k, v in cases.items() if S.orig_hit_key(*k) != v]
assert S.n_bucket(1) == 1 and S.n_bucket(2) == 2 and S.n_bucket(3) == 4
print("FAIL", bad) if bad else print("test_ov_smla_hitkeys OK", len(cases), "cases")
sys.exit(1 if bad else 0)
