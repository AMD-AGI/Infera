import os, sys, time, traceback
import aiter.jit.core as core
mods = sys.argv[1:]
print("aiter from", core.__file__, flush=True)
for m in mods:
    t = time.time()
    try:
        a = core.get_args_of_build(m)
        core.build_module(md_name=m, srcs=a["srcs"], flags_extra_cc=a["flags_extra_cc"], flags_extra_hip=a["flags_extra_hip"],
                          flags_extra_hip_per_source=a.get("flags_extra_hip_per_source", {}), blob_gen_cmd=a["blob_gen_cmd"],
                          extra_include=a["extra_include"], extra_ldflags=a.get("extra_ldflags"), verbose=False,
                          is_python_module=True, is_standalone=False, torch_exclude=a.get("torch_exclude", False),
                          third_party=a["third_party"])
        print(f"BUILT {m} {time.time()-t:.0f}s", flush=True)
    except Exception:
        print(f"FAILED {m} {time.time()-t:.0f}s", flush=True); traceback.print_exc()
