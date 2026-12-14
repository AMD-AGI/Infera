# Pointer: full sources of the MoE campaign

| artifact | where | identity |
|---|---|---|
| pristine kernel (production entry, reduced) | Infera kernel registry, GLM-5.2 catalog (AMD-AGI/Infera PR #221, open as of 2026-11-02, commits 3e1e94e6 + 7b1c28bf): `agent_sys/kernel_registry/catalogs/glm52/payload/tasks/moe_mxfp4/moe_mxfp4_kernel.pristine.py` | sha256 4f61d5d9..., 5,169 B |
| task files (program.md, driver.py) | same catalog: `payload/tasks/moe_mxfp4/` | program.md sha256 071cfc0f...; driver.py sha256 204b5fb5... |
| kept versions | same catalog: `payload/campaigns/moe_mxfp4/sources/<commit>.py` | iter 2 bfe29fde, iter 6 ef07a75c, iter 8 5536f6c9, iter 14 9cd51e60 (sha256 8df42081..., 66,476 B) |
| per-iteration KF artifacts | same catalog: `payload/campaigns/moe_mxfp4/best/iter_00{2,6,8}/`, `best/iter_014/` (forge.patch, benchmark.json, publication.json, validation.txt) | campaign ed2b3055ef40443b81e64d144e1cf0fc |
| rejected iterations | same catalog: `payload/campaigns/moe_mxfp4/rejected/iter_017/`, `iter_018/` | correct, not faster |
| overlay used for e2e | same catalog: `payload/overlay/base/` (`sitecustomize.py` + the overlay package `__init__.py`; named `infera_kernels` in the redacted derivative) | `__init__.py` sha256 a3579ef4... |
| catalog record | `agent_sys/kernel_registry/catalogs/glm52/kernels/moe_mxfp4/kernel.json` | versions, integration (activation = the MoE overlay switch, `INFERA_KERNEL_MOE=1` in redacted naming; rollback = unset + restart) |

Notes:
- The catalog imports historical evidence; nothing was re-run during import (reproducibility marked incomplete).
  Workset fixtures are referenced by workspace-local URIs plus sha256 (not shipped; the four `moe_mxfp4_routed_topk9_e257_h6144_i512_bs{8,10,12,14}_verify.safetensors`
  routing blobs, 14-24 KB each).
- A redacted publishable derivative of the catalog exists as an uncommitted follow-up (overlay renamed
  `infera_kernels`, switches `INFERA_KERNEL_*`); its source bytes differ from the tested ones and need GPU
  re-validation before reuse.
- An upstream sglang port of this MoE candidate (shape-gated module under `kernels/ops/moe/`, runner hook, a
  gfx950 test) was being staged locally after 2026-10-30; no PR had been opened as of 2026-11-02.
