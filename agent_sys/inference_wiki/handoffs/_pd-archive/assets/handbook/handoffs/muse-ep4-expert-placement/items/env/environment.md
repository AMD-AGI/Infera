# Environment (placeholder form) — EP4 expert placement, Muse Spark, 2026-11-12

## Hardware
- Single nodes, 8 x AMD Instinct MI355X each; the server uses GPUs 0-3 (`HIP_VISIBLE_DEVICES=0,1,2,3`), TP4/EP4.
- Runs: node A (`<node-A>`): m1, h1, e1, perm-config profile p1; node B (`<node-B>`): identity profile (base trace);
  node C (`<node-C>`): h2; offline correctness checks on one GPU of node C.
- Colocated: no prefill/decode split, no RDMA/KV transfer. Hardware/driver snapshots were not captured in this phase.

## Software
| Component | Value | How known |
|---|---|---|
| Server image | `${IMAGE}` = `lmsysorg/sglang-rocm:muse-spark-open-mi355-1106@sha256:d231181df079a5b271a0459d024492c84a36caf8cb26ee019abad29e17eea4d2` | pack-up environment |
| Client image | `python@sha256:e70237b264442328526ff29d6b3c43bd8abcf6cbab78a949322fb69b7d91d6b6` + AgentX replay harness | pack-up environment |
| Model | `${MODEL_DIR}` Muse Spark 816B-A42B MXFP4, HF `c7bc74fd64371315a091bc15f9723882eead0dc1` (484 GB node-local) | pack-up environment |
| Draft | `${DRAFT_DIR}` DFlash, HF `46c90f412549c472941a68382d91a99e5e6372a0` | pack-up environment |
| Overlay: histogram logger | `mxfp4_compact_a4_moe.py` sha256 `c0fd733f5212d4f46f1d2c7a2e692c3a553620cd553b0434ad430ab553535e45` over image file sha256 `b835bf30b7c4d22d002f3963b25db9e9950157313e705ab482b53766e341014b` at `/sgl-workspace/sglang/python/sglang/kernels/ops/moe/mxfp4_compact_a4_moe.py` | patch README + SHA256 |
| Overlay: EP perm | `model.py` sha256 `23761765a2e3aee0840b4ae13a540c30333a9cc38e00e6a0458c64215e114ef4` over image file sha256 `4db441d29bbb985805db4a5d67e377c481f8cdb2b8a151e9d7e28493be224ed1` at `/sgl-workspace/sglang/python/sglang/srt/rocm_muse_spark/model.py` | patch README + SHA256, config |
| Perm table | `perm_ep4.json` sha256 `0b024c86b6fcaa86be1b8f71257aae05240dc97a9bea8b3c6db5a9a5d67d8b39` (fitted on h1); identity table `identity_perm_ep4.json` sha256 `61cb5385b087042b45c7719055965fbb82203bae76c98a64456c2be1b83a5b78` | patch SHA256 |
| Analysis tools | `ep4_analyze.py` sha256 `78bb645e1b84eb67aaa229443fa4837760aa8b8bf396e6f41ff866b049350fd7` (numpy, CPU only); `ep_trace_cmp.py` sha256 `649b956162f1ac5ef5bc5a0e2143173be09b7ec80d3ead93d78ef2e34bdfb8cd` (stdlib) | sha256sum of the copies in `items/code/` |

## Server configuration (new base, both arms)
- Args: `--tensor-parallel-size 4 --expert-parallel-size 4 --page-size 128 --hicache-size 310 --swa-full-tokens-ratio 0.2
  --schedule-policy shortest-prefill-first --max-running-requests 80 --cuda-graph-max-bs-decode 80
  --chunked-prefill-size 16384 --max-prefill-tokens 16384 --prefill-decode-interval 24 --stream-interval 20
  --mem-fraction-static 0.86` (+ HiCache on).
- Env: `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
  `SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`, `SGLANG_WARMUP_TIMEOUT=1800`, `HIP_VISIBLE_DEVICES=0,1,2,3`,
  `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1`, `HSA_ENABLE_SCRATCH_ASYNC_RECLAIM=0`.
- Acceptance (launcher, `"simulation": true`): `SGLANG_SIMULATE_ACC_LEN=4.05`, `SGLANG_SIMULATE_ACC_METHOD=match-expected`,
  `SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`.
- B arm adds: perm overlay mounted read-only + `SGLANG_YIHOU_KF2_EP_PERM=<perm json path in the container>`.
- A arm (m1) carried a behaviour-neutral, env-gated match-stats overlay (two cache files) not present in B.

Config files (pack-up `configs/`, sha256):
| config | sha256 |
|---|---|
| `infx1106-tp4-nb-ep4perm-c40-v026e1.json` (B) | `cecb840ae72bfeaf734e5e01217e03ad243e102e375b3b0547161f190dbd1ba7` |
| `infx1106-tp4-ms-foow-c40-v026m1.json` (A) | `9591446ae66fe14c2e1cace8bee4dd02bbdfea35baf0357da76644ad33c6e4ad` |
| `infx1106-tp4-a4hist-c40-v026h1.json` (histograms) | `73c07c033e5cc1274839de09cefa18ccc6d00c981ae1e94734739316d250e884` |
| `infx1106-tp4-prof-ep4-v026p1.json` (perm profile) | `e0ca65425253279f748df71db0543b8323fc1b784fd1583e40a62955f636172b` |
| `infx1106-tp4-nb-c40-r1a.json` / `infx1106-tp4-nb-ep4perm-c40-r1b.json` (staged replicate) | `69ea15f73e8f80bc1d4be7283ae8995309f4ebd7319c1bcbbd76c656280a6694` / `3316bf379ee1a27ea063d7a331668843600a373c67d38dd384fe5242d0ee32b2` |

## Benchmark
InferenceX AgentX replay, dataset `semianalysisai/cc-traces-weka-062126`, closed loop C40, official mode 3600 s with 10
warmups per lane; score = per-GPU total tok/s (total / 4). Histogram runs: 900 s screens, unscored.

## External artefacts (not copied; large)
| artefact | location | sha256 |
|---|---|---|
| Histogram dumps h1 (37 npz) | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/iterations/infx1106-tp4-a4hist-c40-v026h1/a4hist/` | not recorded |
| Histogram dumps h2 (39 npz) | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/iterations/infx1106-tp4-a4hist-c40-v003h2/a4hist/` | not recorded |
| Fits | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/kf2/phase3/ep4_v026h1_a/`, `ep4_v003h2_transfer/`, `ep4_v003h2_self/` | not recorded |
| Server logs | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/iterations/<tag>/server.log` | not recorded |
| Perm-config traces (cluster) | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/profiles/infx1106-tp4-prof-ep4-v026p1-traces/` | not recorded |
| Perm-config traces (workstation copy) | `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027/kf2/runs/phase3/prof_ep4/tp{0,1,2,3}.trace.json.gz` | `7443934228445a8a690a2bb774ebc02099e47f86d97fbeb0ee4da156eddb340b`, `6b6c9f53857d714498589efa9549583bf25f703ad1966db70f8450b944a60001`, `8d1efc3042a6f189a6456714c3ee8b4b5b37a9fd6384e117d58ae56163e0370f`, `8a37cfb06f62316bd20d16ae16ef86a4153d7c3056a62190135bf2a3b1579f70` |
| Identity traces (base) | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/profiles/infx1106-tp4-prof-f-v3006p1-traces/` | not recorded |
| Offline check outputs | `${SHARED_ARCHIVE}/muse_agentx_opt_20261027/kf2/phase3/e1-20261112T085618Z/` (perm), `h3-20261112T053406Z/` (logger) | not recorded |
| Pack-up (configs, patches, scripts) | `${WORKSTATION_ARCHIVE}/muse_agentx_opt_20261027.packup_20261112/` (`SHA256SUMS` inside) | per file |
