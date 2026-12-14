# M01 — Mooncake PR #4340 ported to Mooncake faae8dd4 (HIP IPC relocation for sub-allocated buffers)

What: `hip_transport.{h,cpp}` hunks of upstream Mooncake PR #4340 (head e8062249) verbatim, plus the
`transfer_engine_impl.cpp` unregister hunks hand-rebased onto faae8dd4; NVLink/MUSA/test hunks dropped (not compiled
under USE_HIP).

Why: HIP opens an IPC handle at the ALLOCATION BASE. faae8dd4 relocated a destination with the registered pointer,
so a buffer registered at an interior offset of a larger allocation (common with the PyTorch caching allocator)
was written (ptr - base) bytes too low, with rc=0. Proven by a two-process TransferEngine pair test with one
interior 64 MiB region (misplaced before, correct after; 9/9 writes rc=0). In GLM-5.2 production a registration
logger showed 0 interior regions, so the bug was latent there; the fix was kept as the safe transport.

How: apply to a faae8dd4 checkout (`git apply --check` first), build Mooncake with USE_HIP, assert in the build that
the offset path is present, and verify the loaded engine .so sha256 inside both engine containers. Both peers must
run it: interior buffers publish a 72-byte handle (64 B handle + uint64 offset); an older peer rejects that form.
Upstream status at the time: PR #4340 open/approved; alternative approach Mooncake #3548.
