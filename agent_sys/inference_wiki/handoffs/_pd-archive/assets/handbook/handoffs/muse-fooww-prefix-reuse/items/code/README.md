# code/ — what, why, how

| file | what | why |
|---|---|---|
| `infx1106-tp4-c40-o139nr.json` | phase-3 arm A config (FOOWW off), as run | exact flags / env of the reference arm |
| `infx1106-tp4-fooww-c40-o139nrf.json` | phase-3 arm B config (FOOWW on), as run | differs from arm A only by `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1` (and tag/purpose) |
| `infx1106-tp4-ms-foow-c40-v026m1.json` | FOOWW arm with the match-stats overlay | shows the overlay entry (`file_overlays`, sha-pinned) + `SGLANG_YIHOU_KF2_MATCH_STATS=50` |
| `prefill_stats.py` | TP0 scheduler-log summary: new / cached tok/h, >= 16k batches/h, cached per new-seq, queue mean | the mechanism table in README (Result) |
| `match_stats.py` | differences the cumulative `[kf2-match]` counters of TP0 over the window | the match-stats table; needs the overlay below |

Config keys are inputs to the Muse harness `server_launch.py` (not included): `env` and `args` become container env and
`--<key> <value>` of `python3 -m sglang.launch_server`; `"hicache": true` adds `--enable-hierarchical-cache
--hicache-write-policy write_through --hicache-io-backend kernel --hicache-mem-layout page_first` (size from `args`);
`"simulation": true` adds `SGLANG_SIMULATE_ACC_LEN=4.05 SGLANG_SIMULATE_ACC_METHOD=match-expected
SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token`. `items/command` spells this out.

The match-stats overlay itself (kf2-swamid-r0: `unified_radix_cache.py` 175 KB, `swa.py` 65 KB) is not copied; see
`../result/artefacts.md` for path and sha256. With `SGLANG_YIHOU_KF2_SWA_MID` unset and only
`SGLANG_YIHOU_KF2_MATCH_STATS=N` set it only adds counters (design intent per its README; the node-C pair's +6.3 % is in
line with the other two pairs). It targets the 1106/1020 `unified_radix_cache.py`; re-port for another SGLang version.

Usage: `python3 prefill_stats.py [--skip 10] server.log[.gz] ...`; `python3 match_stats.py [--skip 10] server.log[.gz] ...`
(`--skip` = minutes after the first TP0 decode line).

The three configs are verbatim copies (sha256 equal to the phase-3 pack's SHA256SUMS); one `purpose` string names a
short cluster node id, kept to preserve the hash.
