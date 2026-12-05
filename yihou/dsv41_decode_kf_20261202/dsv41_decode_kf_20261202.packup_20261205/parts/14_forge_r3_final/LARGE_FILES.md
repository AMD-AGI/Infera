# LARGE_FILES - referenced, not copied

| abs path | size | sha256 | why / how to fetch |
|---|---|---|---|
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/final_r3_20261204/forge_results.tgz | 27,889,310 B | 63e0d8ab1e25fdcc785c65a2df329cbfd679855100d5267b503b640379f8c57a | full Forge run dirs (engine/, forge_experiments/, lanes, JIT .so/.o, re-measure dirs). > 4 MB. The `remeasure_final/*` members (HEAD sources) ARE extracted into `kernel_src_r3_heads/`. Fetch: `spur_remote.sh 'cat <path>' > <yihou dir>/forge_results.tgz` then `sha256sum` |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/forge_status_r3/live/ | 47 MB (du) | n/a | per-op live mirror (patches, bundle, events, forge.log); superseded by final pack except forge.log / events; stream with `tar -cf -` if needed |
| crusoe:/shared_nfs/yihou/dsv41_decode_kf/kfcap_v3121/ (routing.pt + 63 idx chains) | 53 GB | routing.pt 1c6a1330c91cb3df63eda99698416af7abad11490769604c5518e25ca1c4d47d (391,589 B) | MoE/indexer capture data (r3_node_prep.sh input); routing.pt also excluded from `kernel_src_r3_heads/.../dsv41_moe_experts_decode/.../data/` |
| openai:/perf_apps/yihou/dsv41_decode_kf/round3_oai/ | unknown (not reachable from here) | n/a | staging for the round-3 tool3 A/B on openai (kit_stage, final pack copy, ab_overlay6_r3 prebuilt root); local equivalents: `forge/port0523/ovl_0523/ab_overlay6/root` (rebuilt HEADs) |
| /var/tmp/yihou/r3final_src_3548397.tar | 2,375,680 B | n/a | packup scratch (the extracted content is in `kernel_src_r3_heads/`) |
