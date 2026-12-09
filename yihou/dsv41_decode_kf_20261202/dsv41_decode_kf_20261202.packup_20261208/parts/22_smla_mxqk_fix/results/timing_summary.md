# L3 timing/accuracy summary (computed 2026-12-09 from cand_results/try_*.jsonl; medians of 3 trials, us; AKLR clock)

Full KV pool (> 2 GiB, 64-bit gather), extra_page_size 128, openai smci355-ccs-aus-n06-33 GPU 4.
"on" = MX_QK on at rows 180/192/240 (as shipped); "off" = MX_QK off (= F1). snr_on = base-case output SQNR vs the contract
Reference (floor 25 dB); MX off is 51.4 dB (inv_rope) / 53.1 dB (plain) in every row.

| candidate | schema | row | on us | off us | off/on | snr_on dB |
|---|---|---|---|---|---|---|
| c00_orig (shipped) | inv_rope | 180 | 54.6 | 55.4 | 1.015 | 5.09-5.11 |
| c00_orig (shipped) | inv_rope | 192 | 55.0 | 56.1 | 1.021 | 5.07-5.11 |
| c00_orig (shipped) | inv_rope | 240 | 59.3 | 60.0 | 1.012 | 5.09-5.12 |
| c00_orig (shipped) | plain | 180 | 49.6 | 50.5 | 1.017 | 4.60-4.61 |
| c00_orig (shipped) | plain | 192 | 50.3 | 51.1 | 1.016 | 4.60-4.62 |
| c00_orig (shipped) | plain | 240 | 53.6 | 54.2 | 1.010 | 4.60-4.61 |
| c02_exact64 (fix) | inv_rope | 180 | 53.3 | 55.3 | 1.039 | 36.65-36.71 |
| c02_exact64 (fix) | inv_rope | 192 | 53.9 | 56.1 | 1.041 | 36.65-36.69 |
| c02_exact64 (fix) | inv_rope | 240 | 57.6 | 60.1 | 1.044 | 36.66-36.72 |
| c02_exact64 (fix) | plain | 180 | 48.2 | 50.4 | 1.045 | 36.04-36.06 |
| c02_exact64 (fix) | plain | 192 | 49.0 | 51.1 | 1.043 | 36.03-36.06 |
| c02_exact64 (fix) | plain | 240 | 51.8 | 54.2 | 1.047 | 36.05-36.05 |

Per-trial ranges (from the .log files): fix on inv_rope 53.2-58.0 us, plain 48.1-52.0 us. Shipped-on / fix-on = 1.02-1.03.
