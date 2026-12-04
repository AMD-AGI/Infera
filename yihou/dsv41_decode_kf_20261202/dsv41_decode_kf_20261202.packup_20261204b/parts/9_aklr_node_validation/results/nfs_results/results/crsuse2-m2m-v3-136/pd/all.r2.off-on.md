# AKLR e2e all run 2, c320, AKLR image, arms: off on
op=all arm=off ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,fused_moe@1.0,mxfp8_linear@1.0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261204-143849 head=1199e61fd57a5349167fc673f74187f39281a2e5 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5
op=all arm=on ids=deepseek_v4_hc_boundary_norm_mxfp8@1.0,dsv4_indexer_plain_verify@1.0,dsv4_indexer_reindex_verify@1.0,dsv4_indexer_source_verify@1.0,fused_moe@1.0,mxfp8_linear@1.0 AKLR_DISABLE=0 src=/mnt/m2m_nobackup/yihou/aklr_node/src/all.pr.20261204-143849 head=1199e61fd57a5349167fc673f74187f39281a2e5 img=lmsysorg/sglang:v0.5.23-rocm10-mi35x@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| metric |  |
|---|
| tok/s/GPU |  |
| out tok/s/GPU |  |
| TPOT p50 ms |  |
| TPOT p90 ms |  |
| ITL p50 ms |  |
| ITL p90 ms |  |
| intvty p50 |  |
| TTFT p50 s |  |
| TTFT p90 s |  |
| qps mean |  |
| OSL mean |  |
| duration s |  |

Traceback (most recent call last):
  File "/k/decode_steps_b20.py", line 9, in <module>
    client = open(f"{run}-c320/bench/client.log", errors="replace").read()
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
FileNotFoundError: [Errno 2] No such file or directory: '/n/s16-alf2-2p1d4-stickyp2-mr1024-m085d084-c320/bench/client.log'

## AKLR serving on D, arm off (AKLR_TRACE, distinct points per process)
## /n/s16-alf2-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 0
  hook line: ...mponents.dspark_verify.TargetVerifyExecutor._forward_prepared_verify, sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 0 | 0 | - | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 0 | 0 | - | - |
| dsv4_indexer_reindex_verify@1.0 (PR) | 0 | 0 | - | - |
| dsv4_indexer_source_verify@1.0 (PR) | 0 | 0 | - | - |
| fused_moe@1.0 (PR) | 0 | 0 | - | - |
| mxfp8_linear@1.0 (PR) | 0 | 0 | - | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|

main (non-PR) schemas served: 0

| plugin target | results |
|---|---|

PR contracts with NO served point: deepseek_v4_hc_boundary_norm_mxfp8@1.0, dsv4_indexer_plain_verify@1.0, dsv4_indexer_reindex_verify@1.0, dsv4_indexer_source_verify@1.0, fused_moe@1.0, mxfp8_linear@1.0

## AKLR serving on D, arm on (AKLR_TRACE, distinct points per process)
## /n/s16-aln2-2p1d4-stickyp2-mr1024-m085d084/d0/server.log
processes with [aklr op] lines: 0
  hook line: ...mponents.dspark_verify.TargetVerifyExecutor._forward_prepared_verify, sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__, outside their version policy

| contract | served points | fallback points | fallback reasons | kernels served |
|---|---|---|---|---|
| deepseek_v4_hc_boundary_norm_mxfp8@1.0 (PR) | 0 | 0 | - | - |
| dsv4_indexer_plain_verify@1.0 (PR) | 0 | 0 | - | - |
| dsv4_indexer_reindex_verify@1.0 (PR) | 0 | 0 | - | - |
| dsv4_indexer_source_verify@1.0 (PR) | 0 | 0 | - | - |
| fused_moe@1.0 (PR) | 0 | 0 | - | - |
| mxfp8_linear@1.0 (PR) | 0 | 0 | - | - |

| served schema | contract | language | origin | served points |
|---|---|---|---|---|

main (non-PR) schemas served: 0

| plugin target | results |
|---|---|

PR contracts with NO served point: deepseek_v4_hc_boundary_norm_mxfp8@1.0, dsv4_indexer_plain_verify@1.0, dsv4_indexer_reindex_verify@1.0, dsv4_indexer_source_verify@1.0, fused_moe@1.0, mxfp8_linear@1.0
