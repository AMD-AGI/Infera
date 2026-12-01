# Q1: UMBP implementation in the vLLM reference vs the SGLang image (2026-11-30)

Abbreviations: VS = local vLLM source `yihou/dsv41_vllm_pd_20261119/source/vllm` (HEAD 7a62ca066);
SG = `yihou/dsv41_sglang_pd_20261127/debug/sgl6be/python/sglang` (image source, 6be0d75);
REF = crusoe `/shared_nfs/yihou/dsv41_vllm_pd_20261119/llying_repro/w/logs/pd1p1d-c640-r4-a4w4p-1124T1544`;
KIT = crusoe `llying_repro/infera-240c72a4f/examples/vllm_1p1d_dsv41_flash` (same text as local infera `examples/vllm_1p1d_dsv41_flash`).

## Answer
- vLLM reference: UMBP is the MoRI library (first-hand). The connector is vLLM's in-tree `UMBPStoreConnector`;
  the client comes from `mori.cpp`, and the server is the `umbp_standalone_server` binary that ships inside the `mori` package.
- SGLang image source: the UMBP integration is also MoRI (`import mori.umbp`, needs BUILD_UMBP=ON) (first-hand).
- **None of our SGLang runs used UMBP** (first-hand, 276 server.log files): `hicache_storage_backend` is None everywhere.
  So SGLang HiCache L2 uses the default torch host allocator and has no UMBP/MoRI storage tier. In vLLM it is a 449 GB MoRI UMBP DRAM pool.
- Whether `mori.umbp` (BUILD_UMBP=ON) is importable in the SGLang image `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`:
  **not established**. No run imported it and no pip list of the image was found. The `mori` package itself does load there:
  19 runs started with `disaggregation_transfer_backend='mori'` (8 prefill + 11 decode logs).

## (a) vLLM reference: evidence
1. REF/prefill.cmd sets kv_transfer_config to MultiConnector[MooncakeConnector (infera.engine.vllm.gem_mooncake),
   `{"kv_connector":"UMBPStoreConnector","kv_role":"kv_both","kv_connector_extra_config":{"mode":"standalone","endpoint":"unix:///umbp-host/umbp/standalone.grpc.sock"}}`],
   and env `UMBP_STANDALONE_ADDRESS=unix:///umbp-host/umbp/standalone.grpc.sock`. decode.log has 0 "umbp" lines, so UMBP runs on prefill only.
2. Connector registration: VS `vllm/distributed/kv_transfer/kv_connector/factory.py:258-262`
   registers "UMBPStoreConnector" -> `vllm.distributed.kv_transfer.kv_connector.v1.umbp`.
3. Client is MoRI: VS `.../v1/umbp/runtime/standalone.py:171-182`:
   `from mori.cpp import (UMBPClient, UMBPConfig, UMBPDeploymentMode, UMBPStandaloneProcessConfig)` ...
   `raise RuntimeError("Standalone UMBP requires MORI built with BUILD_UMBP=ON")`; it sets `standalone.auto_start = False` (line 188).
   Embedded mode also uses `mori.cpp` (`runtime/embedded.py:353,864`).
4. The image runs the same code. REF/prefill.log lines carry the same file:line as VS:
   `[standalone.py:572] UMBP standalone worker attached to unix:///umbp-host/umbp/standalone.grpc.sock` (VS standalone.py:572), and
   `[standalone.py:459] UMBP standalone transfers are refused while 4 timed-out transfer(s) are still blocked in MORI` (VS 459-461).
   The image vLLM build was not compared with VS commit by commit. The matching line numbers are the only evidence of a match.
5. Server launch: KIT/common.sh:98-102 (crusoe copy; local copy is lines 98-102 too):
   `P=$(python3 -c 'import mori, os; print(os.path.dirname(mori.__file__))') && ... UMBP_STANDALONE_ADDRESS=$UMBP_SOCK
    UMBP_DRAM_CAPACITY=$((gb*1000000000)) UMBP_DRAM_USE_HUGEPAGES=0 UMBP_SSD_ENABLED=0 MORI_UMBP_LOG_LEVEL=INFO ... exec $P/umbp_standalone_server $UMBP_SOCK > $LOG_DIR/umbp.log`
   (UMBP_GB default 449). Comment at line 90: "the binary ships inside MORI". The image check
   `infera-240c72a4f/deploy/docker/scripts/verify_vllm_dsv41_image.sh:35-37` fails the build if `$mori/umbp_standalone_server` is missing.
   Pipeline: `llying_repro/w/scripts/pipeline5.sh:41` sets UMBP_DIR=/dev/shm/yihou-dsv41-umbp; image `infera-vllm-dsv41:240c72a4f-nightly-9c1d45c2` (w/scripts/env.sh:18).
6. REF/umbp.log (the MoRI server log):
   `[umbp] [info] [UMBP] embedded deployment: node_id='embedded-crsuse2-m2m-v3-033-28-0' DRAM=428199 MiB page=64 KiB (no master)`,
   `[StandaloneServer] listening grpc=unix:///umbp-host/umbp/standalone.grpc.sock ...`,
   `[DRAMTier] host memory registered for GPU access: 428199 MiB in 68.5 s (2/2 devices gatherable)`,
   `registered GPU IPC client_id=umbp-521-0 ... device=0` / `umbp-522-0 ... device=1` (the two prefill DP ranks).
7. MoRI version (second-hand, llying's base-image inspect `research/colleagues/llying_20261120/.../00-pull-inspect/image.txt:16-17`):
   `MORI_BRANCH: v1.2.3.post1`, `MORI_REPO: https://github.com/ROCm/mori.git`. This is the base image, which may differ from the infera-built image.
8. VS docs `docs/features/umbp_store_connector_usage.md:4,9,54-60`: "MORI built with UMBP (BUILD_UMBP=ON), importable as mori";
   "Launch the server from your MORI installation ... umbp_standalone_server"; line 96: "The connector never launches the server."

## (b) SGLang image source: evidence
1. Imports: SG `srt/mem_cache/storage/umbp/umbp_store.py:31-33`
   `"""Import UMBPClient from mori.umbp (requires mori built with BUILD_UMBP=ON)."""` / `import mori.umbp as umbp_mod`;
   `umbp_host_allocator.py:26-33` (`import mori.umbp`, else RuntimeError "Build mori with BUILD_UMBP=ON").
   vLLM imports `mori.cpp` and SGLang imports `mori.umbp`. These are different Python entry points of the same MoRI library;
   whether both point to the same compiled module was not checked.
2. Registration: SG `srt/mem_cache/storage/backend_factory.py:282-286` registers storage backend **"mori"** -> `umbp.umbp_store.UMBPStore`.
   To use it: `--hicache-storage-backend mori`.
3. Standalone configuration: `umbp_store.py:491-493` `standalone_address = extra.get("standalone_address") or env UMBP_STANDALONE_ADDRESS`;
   `master_address` (or UMBP_MASTER_ADDRESS) selects distributed mode and cannot be combined with standalone (`:497-501`).
   Allowed extra_config keys are listed at `umbp_store.py:136-215` ("standalone_address" at :188). Unknown keys only log a warning.
   `umbp_direct_linker.py:141-261` reads the same `standalone_address` / UMBP_STANDALONE_ADDRESS (:202-203),
   requires load_mode layer_wise (:146), and forces ssd_enabled/cache_remote_fetches False.
   Pass it as `--hicache-storage-backend-extra-config '{"standalone_address":"unix:///..."}'` (that server arg exists in server_args dicts).
4. The host allocator follows the storage backend: SG `srt/mem_cache/pool_host/common.py:179-194` `get_allocator_type()` returns
   `hicache_storage_backend or "default"`. Only "mori" selects `UMBPHostTensorAllocator` (`:124-131,154-162`, with a fallback to torch.empty).
   With no backend set, the allocator is the plain `HostTensorAllocator`.

## (b') What our SGLang runs actually used (first-hand)
A python scan on the crusoe login node read all `runs/*/*/server.log` with a `server_args=` line (276 logs). Counts per
(disaggregation_mode, enable_hierarchical_cache, hicache_storage_backend, disaggregation_transfer_backend):
```
146 ('decode',  False, None, 'mooncake')
 68 ('prefill', False, None, 'mooncake')
 39 ('prefill', True,  None, 'mooncake')
 11 ('decode',  False, None, 'mori')
  8 ('prefill', False, None, 'mori')
  4 ('null',    False, None, 'mooncake')
```
No log matched `umbp|UMBPHost|mori.umbp`. Example: `runs/s12-v3037r18-base-c768f/p0/server.log` has `'hicache_ratio': 1.5`,
`'hicache_mem_layout': 'page_first'`, `'hicache_storage_backend_extra_config': None`; its cmd.txt has only
`--enable-hierarchical-cache --hicache-ratio 1.5`. Our scripts (`scripts/go_r9.sh`, `go_r10ab*.sh`, `go_r12ab.sh`, `go_r21host.sh`) never pass `--hicache-storage-backend`.
The only "UMBP" hits under runs/ are vLLM runs (`runs/e2-r2cru-11211415/bench/server.log`: `kv_connector='UMBPStoreConnector'`).
`grep -l mori runs/*/p0/*.txt` hits only cmd.txt files with `--disaggregation-transfer-backend mori` (e.g. `runs/s3a-v3066-p4d4-c256f/p0/cmd.txt`),
which is the MoRI-IO KV transfer and not UMBP.

## Implication for the comparison (observation only)
In the vLLM reference, the prefill host KV tier is a MoRI UMBP standalone DRAM pool: 449 GB, shared by both P DP ranks, 64 KiB pages.
On prefill, SGLang used HiCache L2 (hicache-ratio x device KV) with the torch allocator, in 39 prefill logs, and no UMBP.
The two engines' host tiers therefore differ in implementation and in size. The effect on hit rate is not measured here.

## Open / not established
- Whether `mori.umbp` with BUILD_UMBP=ON and `umbp_standalone_server` exist in `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-20261111`.
  To check, on a held node: `docker run --rm <img> python3 -c "import mori, os; import mori.umbp; print(mori.__file__); print(os.listdir(os.path.dirname(mori.__file__)))"`.
- The MoRI version in the infera vLLM image and in the SGLang image.
