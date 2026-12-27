# Decode kernel overlay: what / why / how

Both patches are reference excerpts. Adapt the hooks to the installed module paths
and replace the owner placeholder manually. Do not pass these excerpts to `git apply`.

## What
- `overlay-dispatcher.patch`: condensed excerpt of the runtime overlay that put the KF decode kernels (the kernel team's generated kernels) into an
  unmodified SGLang decode server (sitecustomize + `sys.meta_path` post-import hook, per-kernel env switches,
  forward-mode and shape gates, fail-safe guard). The full overlay (~8.7k lines incl. generated kernels) is not
  included: the kernels are GLM-5.2 / gfx950 specific.
- `module-path-alias.patch`: the 3-hunk fix that made the fused-indexer hook live on an image whose SGLang still keeps
  `Gfx950FusedIndexer` in `sglang.kernels.ops.attention.dsa.hip_gfx950.fused_decode` (upstream moved it to
  `sglang.srt.layers.attention.dsa.gfx950_fused_indexer` in 693d333), plus a guard so the class is patched once when
  both layouts exist.
## Why
- No SGLang source edits and no image rebuild: one read-only mount + `PYTHONPATH` + env switches on the decode leg,
  each kernel independently switchable for one-variable A/B runs.
- The gates encode the validity envelope of each candidate (shape x forward mode x layout x related env flags). The
  forward-mode gate exists because a non-verify call faulted the GPU.
- The guard and the `PATCH FAILED` path keep the server up if a candidate or a patch breaks; the per-shape log lines
  are the only proof a kernel ran.
## How (for a new model)
1. Write one patch function per hot op, wrapping the exact symbol the caller looks up at call time (module attribute
   vs class method; a `from x import f` binding taken before the patch is not affected).
2. Gate on the shapes you validated, the forward mode (wrap a caller that sees `forward_batch`), and every env flag
   that selects a different kernel downstream (here `SGLANG_OPT_USE_TOPK_V2`, `SGLANG_DSA_FUSE_TOPK`).
3. Log `rows=N -> KF|orig` once per (decision, shape), CHECK once vs the original outside graph capture, and log
   `installed` / `patched` per process.
4. Verify every target module name exists in the image (`python -c "import <module>"` inside the container) before
   an e2e run; otherwise the finder never fires.
