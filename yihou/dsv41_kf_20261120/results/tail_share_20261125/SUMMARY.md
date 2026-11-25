# How much of the zero-copy workset baseline is still harness (2026-11-25 ~10:50Z, v3-140 GPU 4, graph replay)

`debug/tail_share.py`: baseline `run()` timed with and without its Triton packing-tail launch (vLLM has no such launch).

| op | T | run() ms | without tail ms | tail share |
|---|---|---|---|---|
| bf16_decode | 180/258/318/384 | 0.0146/0.0155/0.0163/0.0172 | 0.0121/0.0131/0.0141/0.0146 | 13-18% |
| mxfp8_decode | 180/258/318/384 | 0.0151/0.0164/0.0178/0.0185 | 0.0124/0.0135/0.0145/0.0150 | 18-19% |

Round-3 mid-run candidates (verify_r3mid_*, same GPU, graph replay): bf16_decode 4cbea2d 0.0121/0.0131/0.0132/0.0135 ms;
mxfp8_decode a8150ba 0.0124/0.0141/0.0143/0.0152 ms. Both fuse the tail into the forked HIP kernel ("bf16tail").
Against the baseline WITHOUT the tail (the part vLLM runs), the candidates are ~1.00-1.08x (bf16) and ~0.95-1.01x
(mxfp8): the "1.3x" decode gain is mostly the removed harness launch. Different runs; differences of a few % are noise.
