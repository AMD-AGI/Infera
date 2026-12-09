# dsv4_sparse_decode MX_QK check

lanes rc: validate_mx_on 2; validate_mx_off 2; mxqk_plain 0; mxqk_inv_rope 0;  

## mxqk_inv_rope.jsonl  device AMD Instinct MI355X host smci355-ccs-aus-n06-33 image lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| inv_rope eps128 | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_no384": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c0": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c1": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c2": "Attribu | | | | |
| inv_rope eps128 | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_no384": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c0": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c1": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c2": "Attribu | | | | |
| inv_rope eps128 | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_no384": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c0": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c1": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c2": "Attribu | | | | |
| inv_rope eps128 small | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps128 small | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps128 small | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps256 | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps256 | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps256 | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps64 | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps64 | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| inv_rope eps64 | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|

## mxqk_plain.jsonl  device AMD Instinct MI355X host smci355-ccs-aus-n06-33 image lmsysorg/sglang@sha256:cff45eca86da10fbe140f85df196ef241e932bbae8036afa45942e633c3ed6c5

| schema | n_tokens | case | MX on SQNR dB (min over trials) | on passed | MX off SQNR dB | off passed | on vs off SQNR |
|---|---|---|---|---|---|---|---|
| plain eps128 | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_no384": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c0": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c1": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c2": "Attribu | | | | |
| plain eps128 | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_no384": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c0": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c1": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c2": "Attribu | | | | |
| plain eps128 | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_no384": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c0": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c1": "AttributeError: 'NoneType' object has no attribute 'zero_'", "q_c2": "Attribu | | | | |
| plain eps128 small | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps128 small | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps128 small | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps256 | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps256 | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps256 | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps64 | 180 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps64 | 192 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |
| plain eps64 | 240 | ERRORS | {"base": "AttributeError: 'NoneType' object has no attribute 'zero_'"} | | | | |

| schema | n_tokens | MX on us (median) | MX off us (median) | off / on time (>1: F1 slower) | trials |
|---|---|---|---|---|---|

## validate_mx_on

report missing (/out/validate_mx_on/report.md)

## validate_mx_off

report missing (/out/validate_mx_off/report.md)

