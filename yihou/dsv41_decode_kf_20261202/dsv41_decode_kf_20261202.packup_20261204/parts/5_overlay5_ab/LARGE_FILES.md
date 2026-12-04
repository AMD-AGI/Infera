# Large / not-copied files (user decides)

Dir hashes = sha256 of `find . -type f -print0 | sort -z | xargs -0 sha256sum` output (computed 2026-12-04).
L = /home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/ab_overlay5

| path | size | files | sha256 | why it matters |
|---|---|---|---|---|
| L/ref/aiter_main_826369e9a | 282,451,542 B | 9316 | dir 6e3610dc...19872349 (git HEAD 826369e9ab3fd2a52a88239122901512c6e6262d) | source for the topk build (138 manifest files used, topk_main_manifest.sha256). 2nd copy: NFS /shared_nfs/yihou/dsv41_decode_kf/refs/aiter_main (963 MB, same HEAD) |
| L/ref/aiter_img_581579ab | 242,124,606 B | 8324 | dir 58d5d7a6...8f964bb0 (git HEAD 581579ab51ca26ddd4a08a6aa6aa983a78aaf276) | image aiter reference for shim authors; reproducible from the image / ROCm/aiter git |
| L/ref/raw_main | 503,924 B | 11 | dir 20040764...4f249344 | raw main topk sources the shim author diffed |
| L/_recon_moe | 1,808,557 B | 66 | dir 733a31de...3323e5f | shim author's moe reconstruction; RUNPLAN says identical to root_r2/src (copied) |
| L/_recon_smla | 627,400 B | 109 | dir a2454e45...37d2314 | same, smla |
| L/_recon_mhc | 71,565 B | 19 | dir a3395bc7...92537a54 | same, mhc |
| L/_ov_indexer_recon | 119,510 B | 20 | dir 3a1eae16...0ce271fd | same, indexer |
| L/src | 1,224,078 B | 17 | dir 48c32a83...15b4237e | shim authors' moe/gemm checkouts (identical to root_r2/src per RUNPLAN) |
| L/root_r2/_work | 1,412,059 B | 110 | dir 4a59db41...85279f848b9 | rebuild_src.py scratch git trees |
| L/_it | 246,519 B | 1256 | dir 71b5cd20...93bdd | integration-test scratch (leak/badcommit cases) |
| crusoe NFS /shared_nfs/yihou/dsv41_decode_kf/node/n182_topk_build2.out | 2,827,695 B (mtime 2026-12-04 02:33:45Z) | 1 | 8e113fc1c25fd69116b0e4edd6cd990178e2c0d5024f33ba9605236415b4237e | full log of the successful topk build (try 2) incl. the false step-4 exit (N2) |

Full dir hashes:
- aiter_main_826369e9a 6e3610dca0685ec2216c3ac939a97029c609ccae2fa47c364d4a853c19872349
- aiter_img_581579ab 58d5d7a6fd3e1350688afb612ced6d3c67e0003364d64248403c0ec08f964bb0
- raw_main 20040764b7b02078aeeb84ab5237d0970d946ddd5538f8541b62baae4f249344
- _recon_moe 733a31de89d958ffd2917f9c97d5008287ed49f02675a8f4e703c34b53323e5f
- _recon_smla a2454e4567cde4c95ff29463efe4dad0669b41958af30cffe977016af37d2314
- _recon_mhc a3395bc78654b123cdd91c7a481478fe1e9e0af7a4142943a8cfd98492537a54
- _ov_indexer_recon 3a1eae161f1ea8df01d58401409633f7e32981964fcea96ac122b76d0ce271fd
- src 48c32a8361ba1604c379638fa0cb9490cfab3b33e20091f6e2405115f8cf7b64
- root_r2/_work 4a59db410b5513df2e59d2b62f441267b65b0e91aaae6e50f421785279f848b9
- _it 71b5cd204f9a389073ffd67c1d0013da1690f14291450e5acdf00ba379b93bdd

Lost (not a file to copy): the built topk .so (v3-182 node-local $R/cache_t3/aiter_topk_main/jit/module_moe_topk_kfmain.so).
Node cleaned and released; no copy found on NFS (`find /shared_nfs/yihou/dsv41_decode_kf -name 'module_moe_topk_kfmain*'`
returned nothing). Rebuild with REPRODUCE step 4.
