p = "/var/tmp/yihou/aklr_pr/gemm/work_bshuf/gen_bshuf_schemas.py"
s = open(p).read()
a = '    assert rm.relative_path() == path.relative_to(op_dir).as_posix().__class__(rm.relative_path()), "row-major path"\n'
assert s.count(a) == 1
s = s.replace(a, "")
b = s[s.index("    # keep the measured fields"):s.index("    # 2 the b_shuffled schema")]
s = s.replace(b, '    assert not any(w.get("accuracy") is not None for w in raw["workloads"]), "measured schema: keep its numbers"\n'
                 "    path.write_text(rm.schema_text())\n")
open(p, "w").write(s)
print("ok")
