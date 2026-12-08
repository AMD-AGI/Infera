p = "/var/tmp/yihou/aklr_pr/gemm/work_bshuf/gen_bshuf_schemas.py"
s = open(p).read()
old = '''    row = OpContract.model_validate(raw)                      # the row-major schema
    point = row.point(row.workloads[0].axes)
    workloads = [{"axes": dict(w.axes)} for w in row.workloads]  # unmeasured: validate writes the measurements back
'''
new = '''    point = C.point_from_json(raw, raw["workloads"][0]["axes"])   # as ContractRegistry.parse_schema reads a schema
    workloads = raw["workloads"]                                    # unmeasured: validate writes measurements back
'''
assert s.count(old) == 1
s = s.replace(old, new).replace("from aklr.core.contract.op import OpContract\n", "")
open(p, "w").write(s)
print("ok")
