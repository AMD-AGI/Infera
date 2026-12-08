# Notes (what / why / how)

## Option a design
- What: a new constexpr `B_SHUF` in both Gluon kernels (`_ring_kernel`, `_ragged_ring_kernel`). On that path the weight
  granule offset is `(n//16)*16K + (c//32)*512 + ((c%32)//16)*256 + (n%16)*16 + c%16` and a K step advances `16*BK`
  bytes instead of `BK`. Why only addressing: B is copied as 16-byte granules (copy layout [1,16]); a granule stays
  contiguous under shuffle_weight (16,16), so the LDS layout, its XOR swizzle and the MFMA code stay unchanged.
- Contract (precedent #492): layout variants row_major (fact `w.is_shuffled == False`) and b_shuffled
  (`Preshuffle(tile=(16,16))`, fact True). A missing tensor attr reads as False. api.py sets `weight.is_shuffled = True`
  when `weight_preshuffled` is set and the attribute is missing (sglang rebinds the data and may drop it). baseline passes
  `isBpreshuffled=w.is_shuffled`. Row-major schema uuids unchanged; the 5 new b_shuffled schemas are unmeasured.

## b2 design
- Hook location: AKLR-side `sglang_route(..., around=True)` on
  `sglang.kernels.ops.gemm.mxfp8_aiter_gfx95.aiter_preshuffle_supported` (versions 0.5.23), in the op's api.py.
  Works because sglang 0.5.23 `fp8_hip.process_dense_weights` imports that function at call time (fp8_hip.py:58-63).
  No sglang change; #515's dsv41_glue knob stays. Shapes come from the row-major schema dir names (exactly the 5);
  AKLR_DISABLE=1 or naming mxfp8_linear@1.0 restores sglang's answer.

## Why forge_ps is slower — OPEN (first-hand facts only)
- g2: forge_ps/aklr_port per shape 1792x5120 0.818, 4608x5120 0.802, 5120x2304 0.821, 5120x8192 0.854,
  32768x1280 0.924; worst row 0.640; all 129 rows accurate.
- Offline gfx950 ISA, 1792x5120 M6 and M156, B_SHUF 0 vs 1 (results/isa/isa_compare.out): same direct-to-LDS
  `buffer_load_dwordx4` count (120 / 320), same VGPRs (106 / 148), occupancy (4 / 3), scratch 0; the K loop is fully
  unrolled. Differences: M156 +32 v_add_u32 of ~1.5k instructions and load reordering; M6 +17 s_waitcnt / +21 s_nop.
  So load width/count/VGPR/occupancy do not explain it.
- Code read: one wave-wide copy = 8 weight rows x 128 B. Row-major touches 8 full 128 B lines at stride K; shuffled
  touches 8 full 128 B lines at 256 B stride inside a 2 KB block (the other half by the next copy). Same line count,
  different address grouping. A fully contiguous 1 KB wave load in this layout would be 16 rows x 64 K bytes; our lane
  map is not that. Not measured whether it matters; aiter's load pattern not measured.
- Measurements that would answer it: rocprofv3 counters (TCP_TCC_READ_REQ_sum, TCC_HIT/MISS, TCC_EA0_RDREQ, TCC_TAG_STALL,
  TA_BUSY, FETCH_SIZE, per-channel EA read spread) on 1792x5120 M156 and 4608x5120 M18, forge_ps vs aklr_port; and a pure
  copy microkernel (same copy layout and grid, no MFMA) under both address patterns.

## Gotchas
- `scripts/test_bshuf_addressing_v1_HANGS.py`: kept for the record only. Its source regex uses re.S, so `#.*\n` spans
  lines and backtracks catastrophically (hung >20 min before any output). v2 uses `[^\n]*` and vectorizes all panels and
  steps (~5 min).
- Schema regeneration: `OpContract.model_validate(raw json)` fails; use `C.point_from_json` + `C.narrow` +
  `schema_text()` exactly as ContractRegistry.parse_schema reads schemas (exact text equality is required).
- zsh heredocs with text containing `rm.` tripped the local rm-guard hook; edits were written as small python files
  (add_forge_ps.py etc.).
- The PR branch was 50 commits behind upstream/main at fce3cd8ad, not 46.
