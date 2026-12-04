# dsv41 decode KF final pack
Primary artifact: patches/<engine>/*.patch (git format-patch base..HEAD). They apply onto any rebuilt base
with the same TREE hash as below (a kit rebuild gives a different commit SHA, same tree).
bundles/<engine>.bundle hold base..HEAD and unpack only onto the exact base commit SHA (secondary).
Apply onto a rebuilt base (kit/build/make_ws.py build + engine checkout, data from NFS kfcap_v3121):
    git rev-parse HEAD^{tree}          # must equal the base tree below
    git apply --check patches/<engine>/*.patch && git am patches/<engine>/*.patch
| engine | base commit | base tree | commits | HEAD |
|---|---|---|---|---|
| dsv41_indexer_decode | f503fb2f001d478c431154b255bdb3181f4e40cd | 873599ef46185613a8ad3f8c9656ab0d37870bc6 | 9 | 894edf9 |
| dsv41_mhc_boundary_decode | 1849b21cd5c220c1bf7b937869304e916dc48cca | be30fc685d7b2886352d8f8fdf7f65bd369d9012 | 19 | bd6b9b8 |
| dsv41_moe_experts_decode.v1_prefillleak_0655 | c4288364b91298becab8a075db40c4cee61048f5 | 65c63cfebedba83bbe3a6a462b19469b05674de4 | 0 | c428836 |
| dsv41_moe_experts_decode.v2_guard60_0705 | 924de594e91d6503f37b515ebe5ba2004682a265 | d321ead96b8683c36d1baf8c75f1418c1ae51e43 | 0 | 924de59 |
| dsv41_moe_experts_decode.v3_noattr_0712 | 4145c30c92091f042381378b1644f841d3822b89 | 17f8332b6256d77f00b930b0de2dcbeec8fedaf7 | 0 | 4145c30 |
| dsv41_moe_experts_decode | 5a0e86776ae91be5cc75072612be688f73209c5e | d357e570e9462751a9bb5ed1acd84f15306c83c1 | 12 | 9b32018 |
| dsv41_mxfp8_gemm_decode | ac3cd7007b9eaf87c116fa6351a65833dd7cfa4b | 0c47cb1ae011ba7caa7b99e32bf3a3a544d337c8 | 9 | 264bf67 |
| dsv41_sparse_mla_decode | 43b87cf92ce29f8dc352218a5495be55c6bba35b | 1f2e3010554db6065f054b4c79e696a9d1d67bc2 | 12 | 711a545 |
