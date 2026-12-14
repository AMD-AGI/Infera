# Harvest scripts (what / why / how)

- `mk_untuned.py <engine log> <out dir>`: writes `decode_bf16_untuned_gemm.csv` (aiter a16w16 tuner input:
  `M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle`, one row per distinct shape) and `decode_bf16_untuned_fmoe.csv`
  (fused-MoE tuner input from the "using 2stage default for (...)" lines). Why: the tuner wants exactly the shapes
  the engine falls back on at the real operating point; the engine log is the only complete record of them.
  How: run on the full log of the leg you tune (decode or prefill); it prints the row counts.
- `untuned_parse.py <log> [...]`: groups the same fallback lines by (N, K, out dtype, preshuffle) and prints the M
  values and the fallback library per group. Use it first to size the job (decode: tens of shapes; prefill: thousands
  of exact M values -> bucketed tuning).
- Both regexes match the aiter log format of the image we ran (`shape is M:.., N:.., K:.. dtype='..' otype='..'
  bias=.., scaleAB=.., bpreshuffle=.., not found tuned config ...`). Check the format string in your aiter
  (`aiter/tuned_gemm.py`) before relying on them.
- Run with `python3 -I` on logs you did not produce yourself.
