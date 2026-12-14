# Heterogeneous-ISL support in the in-process decode bench: the code that IS the change

What: the minimal set of edits that let the in-process decode bench (handoff:tool-inprocess-step-bench,
`bench/profile_decode.py` + `bench/topology.py` + `bench/batch_state.py` + `scripts/verify_point.py`)
decode a batch whose requests have different input lengths. Bench commit bce29162; footprint per the
implementation record 278 insertions / 42 deletions in 7 modified files plus 2 new files
(`bench/isl_spec.py`, copied verbatim next to this note, and its test file); `git show --stat bce29162`
(which also includes the README and the two new files) reports 822 insertions / 44 deletions over 10 files. ~170 production lines + ~110 test lines against a
~90-line estimate; the overrun was in `compare_server.py` (shared parser leaked the new flag),
`verify_point.py` (the gate had 70000 hard-coded) and the README.

Why it is small: four first-hand code reads (F1-F4, README "Result") showed that the SGLang side
(attention backend, CUDA graphs, simulated acceptance, worker progress) is already ragged-safe; only the
bench's own bookkeeping assumed a uniform batch.

File names below drop the bench's personal result-file suffix: `config_<suffix>.json`,
`result_<suffix>.json`.

## 1. The assertion that rejected a ragged batch (topology.py, before)

```python
valid = valid and len(set(accept_lens)) == 1 and len(set(previous_lens)) == 1
```

Two clauses that look symmetric and are not. The `accept_lens` half is true by upstream construction
(F2) and is KEPT. Only the `previous_lens` half is removed.

## 2. Cross-rank progress signature (topology.py, after)

```python
_DIGEST_MOD = (1 << 61) - 1

def lens_digest(values):
    """Order-sensitive rolling hash; fits int64. Divergence in ANY position or in
    ordering changes the digest, which element-0 comparison could not detect."""
    digest = 0
    for value in values:
        digest = (digest * 1000003 + int(value) + 1) % _DIGEST_MOD
    return digest

def rank_progress_signature(iteration, previous_lens, accept_lens, new_lens, final_lens):
    """Never raise locally before the collective: encode invalid state instead."""
    if isinstance(final_lens, int):
        final_lens = [final_lens] * len(new_lens)  # uniform-ISL callers (compare_server.py)
    sized = len(final_lens) == len(new_lens)
    valid = bool(previous_lens) and len(previous_lens) == len(accept_lens) == len(new_lens) and sized
    valid = valid and len(set(accept_lens)) == 1          # F2: kept
    valid = valid and all(1 <= count <= 6 for count in accept_lens)
    valid = valid and all(new == old + count for old, count, new in zip(previous_lens, accept_lens, new_lens))
    # Each request finishes at its own isl_i + output_len, so completion is elementwise.
    complete = sized and bool(new_lens) and all(new >= final for new, final in zip(new_lens, final_lens))
    return [int(valid), iteration, len(previous_lens), lens_digest(previous_lens),
            accept_lens[0] if accept_lens else -1, lens_digest(new_lens), int(complete)]
```

- Fields 3 and 5 were `previous_lens[0]` / `new_lens[0]`: an element-0 check that cannot see divergence
  anywhere else. Hand-checked: `lens_digest([70,800,90])` differs from `[90,800,70]` and `[70,801,90]`;
  the old element-0 field was identical for all three.
- Order-sensitive on purpose: Plan 1 guarantees the same order on every rank, so an ordering divergence is
  a bug.
- Still 7 int64s, so the all_gather buffers need no resize.
- "Never raise before the collective": a local raise on one rank while the others enter `all_gather` is a
  hang, not an error; invalid state is encoded in field 0 and compared after the gather.
- Amendment found during integration: the completion field used one scalar `final_len`; with a ragged
  batch each request finishes at `isl_i + output_len`, hence `final_lens` (a list).
- `aggregate_rank_summaries` equality tuple: `"input_len"` replaced by `"input_lens"` and
  `"input_len_uniform"` added (stronger equality, same check).

## 3. Worker progress check (batch_state.py) - UNCHANGED (F4)

```python
def validate_worker_progress(previous_lens, accept_lens, new_lens):
    if not (len(previous_lens) == len(accept_lens) == len(new_lens)):
        raise ValueError("Worker sequence-length vectors have different batch sizes")
    expected = [length + count for length, count in zip(previous_lens, accept_lens)]
    if list(new_lens) != expected:
        raise ValueError(f"Worker sequence progress mismatch: expected {expected}, got {new_lens}")
```

Called every measured iteration with `accounting.seq_lens` (bookkeeping = `input_lens + emitted`) and
`result.new_seq_lens.cpu().tolist()` (the worker's actual lengths read off the GPU). It was already
elementwise, so it reconciles a ragged batch per request with no change.

## 4. Accounting (batch_state.py) - the only change in that file

```python
@dataclass
class DecodeAccounting:
    batch_size: int
    input_lens: list  # one entry per request; a bare int is broadcast (uniform-ISL callers)
    output_len: int
    ...
    @property
    def seq_lens(self):
        return [base + count for base, count in zip(self.input_lens, self.emitted)]

    def summary(self, elapsed_seconds):
        ...
        "input_len": self.input_lens[0] if self.input_len_uniform else None,
        "input_lens": list(self.input_lens),
        "input_len_uniform": self.input_len_uniform,
```

`input_len` is `None` for a mixed run on purpose: downstream tools read that field as "the ISL of this
run", and any single number (mean, max, first) would be a false statement in the result file.

`required_token_capacity(batch_size, input_len, output_len, page_size, reserve)` stays scalar
(`batch_size * ceil_page(input_len + output_len + reserve)`); the caller passes `max(input_lens)` (F3).

## 5. Allocation and bootstrap (profile_decode.py)

```python
# Allocation is uniform-max on purpose. prepare_for_extend() below runs before the
# per-request truncation, so every row is sized for the longest request and shorter ones
# simply over-reserve. Consequence worth knowing: a mixed batch costs the same KV as an
# all-max batch, so heterogeneity buys capacity headroom nowhere.
max_input_len = max(args.input_lens)
num_tokens = required_token_capacity(local_batch_size, max_input_len, args.output_len, page_size, reserve)
...
batch.prepare_for_extend()  # allocation and page mappings only; no model prefill
for req, length in zip(reqs, args.input_lens):
    req.origin_input_ids = req.origin_input_ids[:length]
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.set_extend_range(length - 1, length)
    req.kv_committed_len = length
```

Bootstrap (one real last-prompt-token target+draft forward over the synthetic prefix):
`seq_lens_cpu = torch.tensor(lengths)` instead of `torch.full`, `seq_lens_sum = sum(lengths)`,
`prefix_lens = [length - 1 for length in lengths]`, and `out_cache_loc` gathered with a per-row column
index `req_to_token[req_pool_indices, columns]` instead of one shared column.

`run_rank`: `final_lens = [length + args.output_len for length in args.input_lens]` passed at both
`check_rank_progress` call sites (warm-up and measured); the progress log prints
`context_min=... context_max=...` instead of `seq_lens[0]`.

## 6. Resolve once in the parent

```python
def resolve_input_lens(args):
    """Resolve the ISL spec ONCE in the parent, then ship the vector to every rank."""
    topology = DecodeTopology(args.tp_size, args.ep_size, args.batch_size, args.enable_dp_attention)
    text = args.input_len_spec if args.input_len_spec is not None else str(
        DEFAULT_INPUT_LEN if args.input_len is None else args.input_len)
    spec = parse_isl_spec(text)
    lens = spec.generate(topology.local_batch_size, args.seed)
    if min(lens) < 2:
        raise ValueError("every input length must be at least 2 for a populated-prefix bootstrap")
    args.input_lens = lens
    return spec
```

Runs before `mp.spawn`; the list is pickled to all ranks, so rank agreement holds by construction, and a
malformed spec fails in about a second instead of after model load + graph capture. `--input-len` and
`--input-len-spec` together -> `Pass either --input-len or --input-len-spec, not both`.

## 7. Result-file and gate changes

- `config_<suffix>.json` gains `input_len_spec_resolved` (= `describe()`) and `input_lens_realized` only
  when a spec was given, so a uniform run stays byte-compatible with older result files.
- `compare_server.py` (server-equivalence check) builds `seq_lens` from the scalar and now rejects
  `--input-len-spec` explicitly rather than silently measuring a uniform batch.
- `verify_point.py`: `--expect-heterogeneous` (requires `input_len_uniform == False` and
  `len(input_lens) == C`), `--expect-output-len`, and `--expect-accept` (was a module constant tied to
  OSL 10000; `realized_accept_length` depends on the iteration count, not on `--accept-length` alone).

## 8. Tests (CPU only)

`python3 -m pytest tests -q` -> `60 passed, 40 subtests passed` (26 before the change). Cases that matter:
heterogeneous-but-identical ranks PASS; one rank differing in a NON-ZERO position FAILS (what the old
element-0 check missed); same multiset in a different order FAILS; non-uniform `accept_lens` still FAILS;
`final_lens` length mismatch is encoded, not raised; `generate()` leaves `random.getstate()` unchanged;
`isl_spec` imported in a subprocess leaves `torch` / `numpy` / `sglang` out of `sys.modules`.
