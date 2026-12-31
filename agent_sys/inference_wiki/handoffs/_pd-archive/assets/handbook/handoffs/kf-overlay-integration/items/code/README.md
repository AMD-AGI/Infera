# items/code
| file | what | why / how |
|---|---|---|
| `overlay/sitecustomize.py` | 15-line entry point placed first on `PYTHONPATH` in the decode container | execs the distribution's sitecustomize it shadows, then installs the overlay only if a switch is on |
| `overlay/infera_kernels/__init__.py` | the dispatcher (555 lines): meta-path import hook, forward-mode wrappers, one gated patch per kernel (sparse MLA, indexer logits, indexer top-k, MoE, DCP sparse, DCP indexer, fused indexer), live CHECK, `_guard` fallback, decision logs, DCP input-capture hook | copy of the overlay used for the kf/kd rounds (2026-10-23..25), logic unchanged; module, switch and log names follow the redacted kernel catalog (historically owner-prefixed) |

Not included here (each is in a child handoff if shipped at all): the candidate kernel modules the dispatcher loads lazily
(`kf_sparse_mla.py`, `kf_indexer.py`, `kf_moe.py`, `kf_fused_indexer.py`, `kf_dcp_sparse.py`, `kf_dcp_indexer.py` =
the integrated KF versions; see each `handoff:kf-campaign-*` patch / POINTER), the in-image kernel A/B script
(`handoff:kf-campaign-indexer` `items/code/integration/kbench.py`), and the fused-indexer module-path alias for images
older than upstream 693d333 (`handoff:kf-campaign-fused-indexer` `items/code/module_path_alias.diff`).

Notes for reuse on a new model:
- Patch the symbol the engine looks up at call time (module attribute or class method). Names already bound by
  `from x import f` in modules imported before the patch would not see it; patching inside the import hook, right
  after the target module executes, avoids that for later importers.
- The fused-indexer target in this copy is the newer module path only; register every known module path with a
  double-patch guard, and assert `patched <symbol>` once per process.
- The `DCP_SPARSE` gate has no forward-mode check; it relies on arguments only the DCP decode path passes. Add a mode
  check when adapting it.
- Python 3.10 path of the distribution sitecustomize is hard-coded; adjust for the target image.
