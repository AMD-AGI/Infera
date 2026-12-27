# Analysis scripts (read-only, python3, stdlib only)
- `ts.py`: parses SGLang `Prefill batch` / `Decode batch` log lines and the client's profiling window (aiperf
  profile_export.jsonl). Edit RUNS to your run directory names under `raw/`.
- `state.py`: steady-window table per run (P computed vs cached tokens/s, hit, #queue-req; D #running-req,
  #transfer-req, gen throughput). Usage: `python3 state.py [skip_seconds=360]` from the directory holding ts.py and raw/.
- `reuse_dist.py`: per-routing-key LRU reuse distance (distinct context tokens touched between two turns of a
  conversation) from the client trace; compare with router tree capacity (chars / bytes-per-token) and engine cache.
