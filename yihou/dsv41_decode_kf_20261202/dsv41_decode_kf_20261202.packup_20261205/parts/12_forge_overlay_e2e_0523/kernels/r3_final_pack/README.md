# dsv41 decode KF final pack
Primary artifact: patches/<engine>/*.patch (git format-patch base..HEAD). They apply onto any rebuilt base
with the same TREE hash as below (a kit rebuild gives a different commit SHA, same tree).
bundles/<engine>.bundle hold base..HEAD and unpack only onto the exact base commit SHA (secondary).
Apply onto a rebuilt base (kit/build/make_ws.py build + engine checkout, data from NFS kfcap_v3121):
    git rev-parse HEAD^{tree}          # must equal the base tree below
    git apply --check patches/<engine>/*.patch && git am patches/<engine>/*.patch
| engine | base commit | base tree | commits | HEAD |
|---|---|---|---|---|
| dsv41_indexer_decode | d61d24022a6082c869feabe7c3b559023393f517 | 519df3320d3732f93f8237411728a29e743dde19 | 8 | 7a52496 |
| dsv41_mhc_boundary_decode | 8a20570448ffda6aef36fb41f4345c094224df63 | a742818b912ffa17aab4541505a510da73c8b211 | 22 | 3391e7d |
| dsv41_moe_experts_decode | e326a598436a32b709fc2eea3340512bd70280cc | 3b62c03cfb5bdfeabe063361c50afd9f6a1afb18 | 2 | 43cfc93 |
| dsv41_mxfp8_gemm_decode | 46fa06956e8beef3bc7e48b8fa656d62328e15a7 | 3222b14248184c8f654fd9b8b3a245c5c0e438cf | 7 | 02f7f9d |
| dsv41_sparse_mla_decode | b08289a36c4da2962372eabc92d3d2e08d7d86b0 | 1f2e3010554db6065f054b4c79e696a9d1d67bc2 | 8 | 5385992 |
