# items/code

| file | what | why | how |
|---|---|---|---|
| `harvest_untuned.py` | parses aiter's BF16 fallback lines (and fused-MoE "2stage default" lines) from engine logs into the tuner's untuned csv; `--exclude` drops shapes already in earlier tuned csvs | the fallback log is the cheapest exact list of shapes the engine hits without a tuned row | `python3 -I harvest_untuned.py <log> --out <dir> [--exclude a.csv b.csv]`; derived from the GLM-5.2 harvest scripts; on the llr32 fallback extract it reproduces the csv #2 input exactly (49 rows) |
| `check_tuned_csv.py` | pre-mount checks: file name, columns, gfx/cu_num, libtype mix, duplicate keys inside your files and against every csv aiter would merge, optional FlyDSL catalog check, and a lookup simulation (exact / gl0 / gl1 / MISS) of the harvested shapes | a duplicate key fails engine start-up; a wrong name or gfx/cu_num silently does nothing | `python3 -I check_tuned_csv.py --aiter-configs <aiter>/aiter/configs --mine <tuned.csv> --shapes <untuned.csv>`; run inside the serving image to read its own configs |

Both mirror aiter 5ce8f6218 (`aiter/jit/core.py`, `aiter/tuned_gemm.py`, `csrc/py_itfs_cu/gemm_common.cu`). Re-read
those in your image; if the log format string or `getPaddedM` changed, adjust the regexes / `padded_m`.
Stdlib only.
