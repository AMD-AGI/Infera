Earlier, at c508ebb609, on MI355X (gfx950), ROCm image with this vLLM commit, `HIP_VISIBLE_DEVICES=2,3` (UVA tests) and `2,3,6,7` (Engram tests):

```
pytest -q tests/kernels/core/test_uva.py -k hip_vmm
3 passed, 37 deselected, 3 warnings in 3.12s

pytest -q tests/kernels/core/test_uva.py
1 failed, 35 passed, 4 skipped, 4 warnings in 12.68s
FAILED tests/kernels/core/test_uva.py::test_staged_write_token_buffers[False]
```
The one failure also happens on the base commit 899943466f without this PR (`1 failed, 32 passed, 4 skipped, 4 warnings in 11.97s`, `ValueError: Pointer argument (at 0) cannot be accessed from Triton (cpu tensor?)`). It is test-order dependent with 2 visible GPUs and passes alone (`2 passed` for `-k token_buffers`).

```
pytest -q tests/distributed/test_engram_dp_shard.py      # 4 GPUs, Engram HIP VMM tables via the moved helpers
37 passed, 4 warnings in 56.92s
```

`ruff check` / `ruff format --check` (0.17.6) are clean on the changed files. `mypy` reports no issues in the 3 changed source files.

New tests (`tests/kernels/core/test_uva.py`, ROCm only):
- `test_uva_buffer_hip_vmm` (skipped where HIP VMM host memory is unavailable): a 5x300000 int32 buffer spread over several HIP VMM chunks is not hipHostMalloc memory and is zero-initialized. CPU writes (`.cpu` and `.np`) are visible on the GPU and GPU writes are visible on the CPU. Freeing it unmaps it (`/proc/self/maps`). A `StagedWriteTensor(uva_instead_of_gpu=True)` applies its staged writes into it.
- `test_uva_buffer_hip_vmm_falls_back_to_pinned[below_min_bytes|allocation_fails]`: small buffers, and buffers whose allocation fails, are pinned and still work.
