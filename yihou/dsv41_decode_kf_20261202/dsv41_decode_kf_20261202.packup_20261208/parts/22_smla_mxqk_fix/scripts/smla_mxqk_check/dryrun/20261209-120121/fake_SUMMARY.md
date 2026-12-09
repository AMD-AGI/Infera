# dsv4_sparse_decode MX_QK check

lanes rc: fake 0;  

## mxqk_inv_rope.jsonl  device FAKE host FAKE image FAKE

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| inv_rope eps? | 180 | base | 5.0 | 0/2 | 40.0 | 2/2 | 5.0 |
| inv_rope eps? | 180 | q_no384 | 5.0 | 0/2 | 40.0 | 2/2 | 5.0 |
| inv_rope eps? | 180 | kexp127 | 5.0 | 0/2 | 40.0 | 2/2 | 5.0 |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|
| inv_rope eps? | 180 | 50.00 | 52.00 | 1.040 | 2 |

## validate_mx_on

report missing (/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/smla_mxqk_check/dryrun/20261209-120121/fake_out/validate_mx_on/report.md)

## validate_mx_off

report missing (/home/yihou/dev/git.16-19/infera.dsv41/yihou/dsv41_decode_kf_20261202/forge/smla_mxqk_check/dryrun/20261209-120121/fake_out/validate_mx_off/report.md)

