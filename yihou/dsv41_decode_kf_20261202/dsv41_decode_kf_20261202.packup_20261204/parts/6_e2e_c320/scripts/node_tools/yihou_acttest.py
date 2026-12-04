# Does overlay5 activate (a) in a fresh interpreter on `import sglang...`, (b) in a multiprocessing spawn child the way
# SGLang starts scheduler ranks? Prints sitecustomize state + which _kfov entries are loaded. CPU only.
import multiprocessing as mp, sys, os
def rep(tag):
    import sitecustomize as s
    print(tag, "sc", s.__file__, "ops", getattr(s, "_OPS", None), "done", getattr(s, "_DONE", None),
          "ready", getattr(s, "_READY", None), "entries", sorted(getattr(s, "_ENTRY", {}).keys()),
          "flydsl", os.environ.get("FLYDSL_RUNTIME_CACHE_DIR"), flush=True)
def child():
    import sglang.srt.managers.scheduler  # noqa: F401   (what a scheduler rank imports)
    rep("spawn-child")
if __name__ == "__main__":
    rep("parent-before")
    try:
        import sglang.srt.managers.scheduler  # noqa: F401
    except Exception as e:
        print("parent import error", type(e).__name__, str(e)[:300])
    rep("parent-after")
    p = mp.get_context("spawn").Process(target=child); p.start(); p.join(); print("child exit", p.exitcode)
