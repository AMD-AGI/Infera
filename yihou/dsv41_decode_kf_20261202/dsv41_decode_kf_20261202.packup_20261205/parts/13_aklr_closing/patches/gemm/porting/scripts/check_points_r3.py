"""Every (n, k, m) the r3 schemas list resolves to a config in the schema's own kernel source."""
import glob, json, importlib.util, sys, pathlib
n_ok = 0
for f in sorted(glob.glob(sys.argv[1] + "/aklr/plugins/sglang/layers/mxfp8_linear/impls/triton/*/*.json")):
    d = json.load(open(f))
    src = d["kernel"]["sources"][0]["content"]
    p = pathlib.Path(sys.argv[2]); p.write_text(src)
    spec = importlib.util.spec_from_file_location("k", p); k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
    n, kk = d["axes"]["n"]["value"], d["axes"]["k"]["value"]
    ms = [w["axes"]["m"] for w in d["workloads"]]
    for m in ms:
        kern, grid, meta = k._launch_for(m, n, kk); n_ok += 1
    print(d["name"], len(ms), ms)
print("resolved", n_ok)
