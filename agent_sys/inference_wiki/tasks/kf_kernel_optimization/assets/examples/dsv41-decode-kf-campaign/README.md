# DeepSeek-V4.1 decode validated KernelForge operator improvements

## Purpose

Independent positive workset benchmark results with exact sealed reference gates; retain observed operator improvement at measured graph buckets and numerical-reference scope.

## Result

Round 3 source measured mHC 2.0432x/2.0309x, sparse MLA 1.5223x/1.652x and indexer 1.3409x/1.4068x for S/M bins. Retained round-2 records satisfy correctness and above-noise gates.

[Selected measured result](items/result/summary.json).

The qualified in-process bundles preserve matched B32 reference/candidate steps of 33.284→32.221 ms (round 1), 33.315→31.797 ms (round 2 three-op), 33.373→31.475 ms (round 2 six-op), and 33.664→31.303 ms (round 3 six-op). In B32 leave-one-out measurements retaining the round-2 GEMM and MoE contributed 0.561 and 0.189 ms respectively; the source's four-run incumbent variation was 0.122 ms. These are tested bundle contributions, within their exact graph bucket and sealed reference gates. Independent serving qualification and the actual image are separate.

## Reproduction

Use the [recorded procedure](items/command) with the supplied kit.

## Boundary

Qualify each exact kernel, shape, engagement gate and target image. The measurements support operator scope; serving effectiveness has a separate qualification.
