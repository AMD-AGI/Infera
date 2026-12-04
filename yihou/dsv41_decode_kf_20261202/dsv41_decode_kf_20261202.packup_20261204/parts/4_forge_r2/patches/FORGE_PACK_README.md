# dsv41 decode KF final pack
Primary artifact: patches/<engine>/*.patch (git format-patch base..HEAD). They apply onto any rebuilt base
with the same TREE hash as below (a kit rebuild gives a different commit SHA, same tree).
bundles/<engine>.bundle hold base..HEAD and unpack only onto the exact base commit SHA (secondary).
Apply onto a rebuilt base (kit/build/make_ws.py build + engine checkout, data from NFS kfcap_v3121):
    git rev-parse HEAD^{tree}          # must equal the base tree below
    git apply --check patches/<engine>/*.patch && git am patches/<engine>/*.patch
| engine | base commit | base tree | commits | HEAD |
|---|---|---|---|---|
| dsv41_indexer_decode.r2a_gitdata_1725 | 9661d13704132f6ae18372446300a37ef714b1be | cec604f16acc57dfa16ff4ef26af04b6e670ca68 | 1 | 426a60f |
| dsv41_indexer_decode | f5275471d44fffdcd277c1c51aded743380d767f | 519df3320d3732f93f8237411728a29e743dde19 | 4 | 607d64c |
| dsv41_mhc_boundary_decode | ddbf2ccfe3436bd738169f015538ad36aeb79f8f | a742818b912ffa17aab4541505a510da73c8b211 | 17 | 9c51a1a |
| dsv41_moe_experts_decode | 2625fce410f7a8930d845edb3c2a7a9e9014df0c | 3b62c03cfb5bdfeabe063361c50afd9f6a1afb18 | 9 | 97b6aa9 |
| dsv41_mxfp8_gemm_decode | 85d75fc47da693d2f43b2fe9b8b816016621b0a1 | 3222b14248184c8f654fd9b8b3a245c5c0e438cf | 15 | 950c607 |
| dsv41_sparse_mla_decode | 2e29cc5e6ad92b3e408f98ddd3072bda09532884 | 1f2e3010554db6065f054b4c79e696a9d1d67bc2 | 7 | 7c59eef |
