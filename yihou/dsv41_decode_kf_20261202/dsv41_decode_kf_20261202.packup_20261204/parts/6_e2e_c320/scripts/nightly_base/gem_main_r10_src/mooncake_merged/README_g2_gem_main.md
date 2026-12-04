# g2_gem_main (2026-12-01 11:45Z)
AMD_GEM Mooncake custom mem pool overlay (ws/gem/overlay/new, base = SGLang 6be0d75ae, verified identical to ws/gem/overlay/base)
3-way merged onto SGLang main be59d5659e (nightly v1.0.0-rocm724-mi35x-20261201). utils.py clean. conn.py: 1 conflict - main
refactored the per-layer custom-pool transfer into copies (helpers set_transfer_blocks/process_layer deleted); resolved = main's code
with our condition `and self.custom_mem_pool_type != "AMD_GEM"`. NFS: /shared_nfs/yihou/dsv41_vllm_pd_20261119/ws/gem_main
(libhip_gem_alloc.so copied unchanged from ws/gem; overlay/new/{utils,conn}.py = merged/). Use PD_GEM_DIR=<that>.
