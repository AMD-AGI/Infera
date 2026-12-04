# Adaptive decode Top-K kernel, dispatched by one measured gate

The decode path now has four candidate kernels and no single one wins the shape space, so this adds the kernel behind a table of measured row intervals keyed by `(arch, CU count, emit, k, width)`. An `(arch, CU count)` pair the table does not name keeps today's behaviour exactly.

## How the dispatch works

Two public entry points reach the decode path, and they do not share a call chain: `topk_select()` routes its `decode` arm straight into the FlyDSL host and never passes through `top_k_per_row_decode()`. So the gate sits in both, and both ask one function rather than deciding for themselves, which is what keeps them from disagreeing about a shape.

```
  top_k_per_row_decode()              topk_select()
  aiter/ops/topk.py                   aiter/ops/topk_select.py
          |                              |- argmax / small_k / plain
          |                              |- stream
          |                              \- decode
          |                                   |
          |                                   v
          |                     flydsl_top_k_per_row_decode()
          |                     aiter/ops/flydsl/topk/topk_per_row.py
          |                                   |
    [gate here]                         [gate here]
          |                                   |
          +-----------------+-----------------+
                            v
              decode_backend_for_call()   <- the only decision
                            |
     +----------------------+---------------------+
     v                      v                     v
  adaptive               single               upstream
  (in a band of          (in upstream's       (not ours; the dispatch
   the measured           single-launch gate,  below picks the port
   table, looked up       read at the          where enabled, else the
   at the bound, rounded  physical width)      HIP/C++ kernel)
   up to a measured
   width)
```

The gate never names the fallback kernel itself: it answers "not ours" and upstream's existing dispatch picks, which is the port on gfx950 and gfx1250 and the HIP/C++ kernel elsewhere. That is also why a caller wanting values never reaches the adaptive kernel, which emits indices only. Only `top_k_per_row_decode()` has that dispatch below it. In `topk_select()` the decode arm is already chosen, so "not ours" leaves the single-launch kernel.

## `max_row_len`, and what a caller has to pass

A decode buffer is allocated once at the model's maximum context and a call fills whatever part of it the requests need. `seq_lens` is device-resident, so the host cannot read it without a sync, and the adaptive kernel picks its tier, part count and workspace on the host before launch. Given only the buffer, it builds a short row as if it were a full one.

So the new argument states the longest live row in the batch. A serving stack that assembles the batch already has it -- it is `max(seqLens)`. No caller in aiter passes it yet, so nothing reaches the new kernel until a stack opts in. The tables below declare it.

- **It sizes the launch, not the read.** Every row is still read to its own `seq_lens` entry, so a bound below the longest live row stays correct and only runs a smaller config; a bound above it costs the win, not the answer.
- **Any bound works.** The bands are measured at 4096, 8192, 16384, 20000, 32768 and the powers of two to 1048576; the gate looks a bound up at the next of these and configures the kernel there, never past the buffer. A bound below 4096 declines the adaptive kernel; one above 1048576 takes the 1048576 band. A band is fitted on every buffer that rounds to it, not only on its own width, because main's kernel can change in between: on gfx950 unordered below 131072 main runs the one-block kernel, not the single-launch one the 131072 band was measured against.
- **`None` declines the adaptive kernel and nothing else.** The single-launch bands keep reading the physical width they were fitted on, so a call that passes nothing routes exactly where it routes today.
- **It never changes a result**, only which kernel produces it.

A bound above a row costs that row less than it used to. Under compaction, a row shorter than `compact_min` reads its own row instead of filling and re-reading the candidate buffer. Up to 32 rows `compact_min` is 10240 per cooperating part, capped so that a row as long as the bound still compacts; past 32 rows it stays at `short_max + 1`. A row as long as the bound therefore runs as before: on gfx950 the diagonal slice moved by a geomean of 0.9993 over 1000 cells, and the three cells more than 3% slower are in a shape the gate declines. On gfx942 this change was A/B-tested with the adaptive arm over all 3,875 cells: on MI308X (80 CU) the 489 gated cells re-timed at a geomean of about 1.00 (worst 0.92x, still 1.5-4.6x ahead of main's kernel); on MI300A (228 CU) the 1,903 gated cells average 1.021, too noisy to read per cell. The bands were kept.

The kernel keeps its cross-workgroup counters and histograms in a control buffer, and the last workgroup out of each row zeroes that row again. Eager launches share one per device and stream. A graph capture takes its own from the graph's pool, zeroed by the graph on every replay, and drops its stream's eager buffers; it needs no warm-up.

## Results

**Refit for the rounded bound.** The gate looks a bound up at the next measured width, so a band speaks for every buffer that rounds up to it, and main's kernel can differ between two widths. A band is kept only where the adaptive kernel is not behind main's kernel at every live length, on every buffer that rounds to it, on every card that reads the entry. Swept on this head with FlyDSL 0.5.0 and bound = buffer, as under graph capture: every measured width and 20 buffers between them, on both sides of main's thresholds (6144 to 786432), each against main's kernel at that buffer, at live lengths 4096, 8192, 12288, 16384, 24576, 32768, 49152, W/4, W/2 and full; then rows of mixed length on the buffers between widths (25, 50 or 80 % of rows full and the rest 4096, random lengths, one full row among 4096s). Cells within 0.90-1.03x were re-timed with 3 seeds x 2 rounds. Rows are measured at powers of two; a band keeps the rows between two only when both win. The earlier refit's slices keep the 1.05x rule and are re-scored through the new entries. t1, the graph timer below; each cell is cells taken, geomean over them, worst cell, and no taken cell is behind main:

| slice | MI355X, gfx950, 256 CU | MI350X, gfx950, 256 CU (same entry) | MI300A, gfx942, 228 CU | MI308X, gfx942, 80 CU |
|---|---|---|---|---|
| diagonal | 84, 1.66x, 1.09x | 84, 1.68x, 1.10x | 287, 2.23x, 1.18x | -- |
| padded, bound = live | 221, 1.55x, 1.03x | 221, 1.58x, 1.03x | 1291, 1.95x, 1.04x | -- |
| padded, bound = width | 730, 1.51x, 1.01x | 730, 1.54x, 1.02x | 2341, 1.87x, 1.00x | -- |
| bound past 1M | 36, 2.28x, 1.33x | 36, 2.30x, 1.34x | -- | -- |
| ragged | 5, 2.83x, 2.12x | 5, 2.88x, 2.14x | 23, 3.32x, 1.52x | -- |
| every width and 20 buffers between | 2093, 1.45x, 1.00x | 2093, 1.47x, 1.00x | 6687, 1.69x, 1.00x | 4474, 1.72x, 1.01x |
| mixed-length rows, buffers between | 381, 2.05x, 1.08x | 381, 2.08x, 1.08x | 1639, 2.49x, 1.05x | 1080, 2.53x, 1.02x |

MI308X has only the last two sweeps on this head, and MI300A's past-1M run was not kept. The entries this replaces were behind main on the same between-width sweep, mostly where main's kernel changes inside a rounding interval and at 512K and 1M with live 32768, which the earlier sweeps had not measured. The refit only removes bands; one more MI308X band (unordered k4096, 32768 at 128-512 rows) is dropped because mixed-length rows ran 0.98x there on the re-time. Shapes are (emit, k, rows, buffer) on the between-width sweep:

| device | shapes taken, before / after | behind main, before / after | worst before |
|---|---|---|---|
| MI355X | 387 / 238 | 75 / 0 | 0.82x |
| MI350X | 387 / 238 | 64 / 0 | 0.84x |
| MI300A | 924 / 842 | 33 / 0 | 0.78x |
| MI308X | 568 / 507 | 24 / 0 | 0.83x |

MI300X was not refit: no such card was available. The tables below predate this refit.

"Cells taken" counts grid cells. For a bound a stack would pass, the share is lower. Over 2000 bounds log-uniform in [32K, 1M], 1 to 512 rows and a 1M buffer (the gate alone, on the host):

| card | stable k256 | stable k512-2048 | stable k4096 | unstable k256 | unstable k512-2048 | unstable k4096 |
|---|---|---|---|---|---|---|
| previous tables, any card | 0 % | 0 % | 12-16 % | 0-12 % | 8 % | 0 % |
| MI308X | 29.9 % | 9.8 % | 26.4 % | 27.9 % | 29.9 % | 10.2 % |
| MI300A | 39.8 % | 13.8 % | 32.2 % | 37.8 % | 39.8 % | 6.2 % |
| MI355X / MI350X | 0 % | 4.0 % | 28.4 % | 0 % | 14.2 % | 10.0 % |

On gfx950, stable k256 stays declined: at every width, some bound = width cell with a short live row is behind main (0.43x to 0.99x on the two cards), while a tight bound wins up to 6.55x at 1 to 8 rows. The gate cannot tell the two apart.

Every cell is scored, not only the ones the gate takes. A band takes a cell when the kernel is no slower than the best of the four and at least 1.05x faster than what runs there today; a smaller margin is noise. Every entry had to satisfy that on **both** slices below, so a cell that only clears it on the diagonal is not in the table. Nothing is behind on either slice.

A ratio is today's kernel over this PR's, so a declined cell is 1.00x by construction and the geomean covers every cell. Each card's own grid and per-cell winners are below.

Protocol: all four arms are timed the same way on every cell, in one session per card, under graph replay (16 copies x 30 iterations x 3); a cell's number is the median of 3 repeats, with the arm order rotated between blocks. The upstream FlyDSL arm is main's, #6329 included. Measured with FlyDSL 0.3.4.1; main now pins 0.5.0, which these numbers have not been re-taken on. The per-row compaction above was A/B'd on 0.4.0, adaptive arm only.

**On the diagonal**, where the buffer is exactly full.

| device | cells | cells taken | geomean | worst cell | behind |
|---|---|---|---|---|---|
| MI308X, gfx942, 80 CU | 1000 | 453 | 1.41x | 1.00x | 0 |
| MI300A, gfx942, 228 CU | 1000 | 430 | 1.40x | 1.00x | 0 |
| MI350X, gfx950, 256 CU | 1000 | 294 | 1.18x | 1.00x | 0 |

**On padded buffers**, a 1048576 buffer holding a shorter live row with `max_row_len` set to that length, which is what production allocates and what a serving stack would pass. Same table, looked up at the bound.

| device | cells | cells taken | geomean | worst cell | behind |
|---|---|---|---|---|---|
| MI308X, gfx942, 80 CU | 900 | 418 | 1.36x | 1.00x | 0 |
| MI300A, gfx942, 228 CU | 900 | 389 | 1.33x | 1.00x | 0 |
| MI350X, gfx950, 256 CU | 900 | 254 | 1.16x | 1.00x | 0 |

Every entry is added by this PR. MI300X (gfx942, 304 CU) has no entry until it is refit with the bound at the buffer width. Cards with no entry are untouched.

The bound is what makes the second table look like the first. Holding the live length fixed and widening the buffer to 1048576 should be free, and for the kernels that read `seq_lens` on the device it is; the adaptive kernel pays for it on the host unless it is told. Median of the padded cell over the diagonal cell of the same live length, over the 900 cells where the two differ:

| arm | MI308X 80 CU | MI300A 228 CU | MI350X 256 CU |
|---|---|---|---|
| `radix_topk_one_block`, the HIP/C++ kernel | 1.00 | 1.00 | 1.00 |
| upstream FlyDSL decode (#6329's kernel above width 20000) | 1.00 | 1.00 | 1.01 |
| the FlyDSL port of it (#5363) | 1.00 | 1.00 | 1.00 |
| adaptive, host config built from the buffer width | 1.04 | 1.06 | 1.04 |
| **adaptive, host config built from `max_row_len`** | **1.00** | **1.00** | **1.00** |

**#6329's own cases**: its 18 shapes at k 2048 in both emit modes, mixed batches included, timed its way (one graph replay plus a sync, median of 31, median of 3 rounds) with `max_row_len` set to the longest live row. Ratio is main's routing over this PR's.

| device | cases | adaptive taken | geomean | worst | mixed batches |
|---|---|---|---|---|---|
| MI308X, 80 CU | 36 | 7 | 1.16x | 0.99x | 1.00x to 1.01x |
| MI300A, 228 CU | 36 | 10 | 1.21x | 0.99x | 0.99x to 1.01x |
| MI350X, 256 CU | 36 | 11 | 1.12x | 0.99x | 0.99x to 1.49x |

### MI308X -- gfx942, 80 CU

1000 cells on the diagonal and 900 padded, every combination of:

- k: 256, 512, 1024, 2048, 4096
- width: 4096, 8192, 16384, 20000, 32768, 65536, 131072, 262144, 524288, 1048576
- rows: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
- emit: ordered, unordered

Per k and emit mode, over the cells of each. `padded` holds the same live length inside a 1048576 buffer with `max_row_len` set to it; every table after this one is the diagonal.

| k | emit | diagonal | padded | cells taken (diagonal) |
|---|---|---|---|---|
| 256 | ordered | 1.53x | 1.53x | 46 / 100 |
| 256 | unordered | 1.36x | 1.33x | 31 / 100 |
| 512 | ordered | 1.28x | 1.30x | 48 / 100 |
| 512 | unordered | 1.28x | 1.19x | 35 / 100 |
| 1024 | ordered | 1.30x | 1.34x | 48 / 100 |
| 1024 | unordered | 1.31x | 1.22x | 35 / 100 |
| 2048 | ordered | 1.36x | 1.38x | 48 / 100 |
| 2048 | unordered | 1.34x | 1.24x | 35 / 100 |
| 4096 | ordered | 2.16x | 1.99x | 83 / 100 |
| 4096 | unordered | 1.40x | 1.28x | 44 / 100 |

Geomean on the diagonal over every k and both emit modes at each shape. `--` is a shape the gate declines everywhere, which runs exactly what it runs today.

| width \ rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| **4096** | -- | -- | -- | -- | -- | -- | -- | 1.62 | 1.88 | 1.94 |
| **8192** | 1.05 | 1.05 | 1.05 | -- | -- | -- | -- | 1.79 | 2.00 | 2.10 |
| **16384** | 1.16 | 1.16 | 1.18 | 1.12 | 1.09 | 1.11 | 1.10 | 1.84 | 2.10 | 2.26 |
| **20000** | 1.19 | 1.19 | 1.15 | 1.12 | 1.12 | 1.12 | 1.11 | 1.94 | 2.14 | 2.27 |
| **32768** | 1.72 | 1.65 | 1.53 | 1.28 | 1.11 | 1.06 | 1.06 | 1.13 | 1.15 | 1.17 |
| **65536** | 2.63 | 2.47 | 2.40 | 1.97 | 1.76 | 1.12 | 1.08 | 1.09 | 1.09 | 1.09 |
| **131072** | 3.13 | 3.01 | 2.81 | 2.21 | 1.32 | 1.15 | 1.11 | 1.11 | 1.11 | 1.11 |
| **262144** | 4.03 | 4.03 | 3.43 | 2.24 | 1.16 | 1.26 | 1.13 | 1.13 | 1.13 | 1.13 |
| **524288** | 3.01 | 2.81 | 1.90 | 1.12 | 1.07 | 1.21 | 1.13 | 1.13 | 1.13 | 1.13 |
| **1048576** | 3.04 | 2.79 | 1.33 | 1.16 | 1.14 | 1.22 | 1.14 | 1.14 | 1.14 | 1.14 |

Measured winner per cell on the diagonal.

| fastest on | kernel |
|---|---|
| 545 cells | adaptive (this PR) |
| 264 cells | the FlyDSL port of it (#5363) |
| 190 cells | upstream FlyDSL decode (#6329's kernel above width 20000) |
| 1 cells | `radix_topk_one_block`, the HIP/C++ kernel |

### MI300A -- gfx942, 228 CU

1000 cells on the diagonal and 900 padded, every combination of:

- k: 256, 512, 1024, 2048, 4096
- width: 4096, 8192, 16384, 20000, 32768, 65536, 131072, 262144, 524288, 1048576
- rows: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
- emit: ordered, unordered

Per k and emit mode, over the cells of each. `padded` holds the same live length inside a 1048576 buffer with `max_row_len` set to it; every table after this one is the diagonal.

| k | emit | diagonal | padded | cells taken (diagonal) |
|---|---|---|---|---|
| 256 | ordered | 1.60x | 1.55x | 50 / 100 |
| 256 | unordered | 1.40x | 1.35x | 28 / 100 |
| 512 | ordered | 1.22x | 1.24x | 47 / 100 |
| 512 | unordered | 1.25x | 1.14x | 30 / 100 |
| 1024 | ordered | 1.26x | 1.27x | 47 / 100 |
| 1024 | unordered | 1.28x | 1.16x | 30 / 100 |
| 2048 | ordered | 1.32x | 1.32x | 47 / 100 |
| 2048 | unordered | 1.31x | 1.19x | 30 / 100 |
| 4096 | ordered | 2.14x | 1.93x | 79 / 100 |
| 4096 | unordered | 1.45x | 1.30x | 42 / 100 |

Geomean on the diagonal over every k and both emit modes at each shape. `--` is a shape the gate declines everywhere, which runs exactly what it runs today.

| width \ rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| **4096** | -- | -- | -- | -- | -- | -- | -- | -- | 1.17 | 1.18 |
| **8192** | 1.05 | 1.05 | 1.05 | 1.05 | 1.05 | -- | -- | -- | 1.64 | 1.60 |
| **16384** | 1.16 | 1.16 | 1.17 | 1.12 | 1.10 | 1.10 | 1.10 | 1.22 | 1.35 | 1.32 |
| **20000** | 1.19 | 1.19 | 1.15 | 1.12 | 1.10 | 1.11 | 1.11 | 1.30 | 1.46 | 1.35 |
| **32768** | 1.71 | 1.61 | 1.24 | 1.13 | 1.12 | 1.05 | 1.06 | 1.06 | 1.08 | 1.06 |
| **65536** | 2.53 | 2.37 | 2.33 | 2.10 | 1.99 | 1.41 | 1.11 | 1.09 | 1.09 | 1.08 |
| **131072** | 3.04 | 2.98 | 2.76 | 2.65 | 2.19 | 1.64 | 1.17 | 1.12 | 1.11 | 1.11 |
| **262144** | 4.04 | 3.77 | 3.44 | 3.12 | 2.23 | 1.33 | 1.25 | 1.14 | 1.12 | 1.12 |
| **524288** | 3.13 | 3.03 | 2.81 | 2.30 | 1.10 | 1.30 | 1.31 | 1.14 | 1.13 | 1.12 |
| **1048576** | 3.17 | 2.94 | 2.73 | 1.20 | 1.15 | 1.34 | 1.36 | 1.15 | 1.13 | 1.13 |

Measured winner per cell on the diagonal.

| fastest on | kernel |
|---|---|
| 525 cells | adaptive (this PR) |
| 299 cells | the FlyDSL port of it (#5363) |
| 175 cells | upstream FlyDSL decode (#6329's kernel above width 20000) |
| 1 cells | `radix_topk_one_block`, the HIP/C++ kernel |

### MI350X -- gfx950, 256 CU

1000 cells on the diagonal and 900 padded, every combination of:

- k: 256, 512, 1024, 2048, 4096
- width: 4096, 8192, 16384, 20000, 32768, 65536, 131072, 262144, 524288, 1048576
- rows: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512
- emit: ordered, unordered

Per k and emit mode, over the cells of each. `padded` holds the same live length inside a 1048576 buffer with `max_row_len` set to it; every table after this one is the diagonal.

| k | emit | diagonal | padded | cells taken (diagonal) |
|---|---|---|---|---|
| 256 | ordered | 1.22x | 1.19x | 29 / 100 |
| 256 | unordered | 1.23x | 1.17x | 20 / 100 |
| 512 | ordered | 1.08x | 1.09x | 28 / 100 |
| 512 | unordered | 1.08x | 1.08x | 23 / 100 |
| 1024 | ordered | 1.11x | 1.11x | 28 / 100 |
| 1024 | unordered | 1.11x | 1.11x | 23 / 100 |
| 2048 | ordered | 1.15x | 1.15x | 28 / 100 |
| 2048 | unordered | 1.14x | 1.14x | 23 / 100 |
| 4096 | ordered | 1.47x | 1.42x | 57 / 100 |
| 4096 | unordered | 1.25x | 1.23x | 35 / 100 |

Geomean on the diagonal over every k and both emit modes at each shape. `--` is a shape the gate declines everywhere, which runs exactly what it runs today.

| width \ rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| **4096** | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| **8192** | 1.02 | 1.02 | 1.01 | -- | -- | -- | -- | -- | -- | -- |
| **16384** | 1.09 | 1.09 | 1.09 | -- | -- | -- | -- | -- | -- | -- |
| **20000** | 1.01 | 1.02 | 1.01 | 1.01 | 1.03 | 1.03 | 1.03 | -- | -- | -- |
| **32768** | 1.05 | 1.03 | 1.03 | 1.03 | 1.02 | -- | -- | -- | -- | -- |
| **65536** | 1.57 | 1.52 | 1.51 | 1.33 | 1.20 | 1.13 | 1.03 | -- | -- | -- |
| **131072** | 2.03 | 2.01 | 1.82 | 1.72 | 1.50 | 1.19 | 1.10 | 1.04 | 1.05 | 1.02 |
| **262144** | 2.28 | 2.24 | 1.96 | 1.85 | 1.31 | 1.09 | 1.10 | 1.09 | 1.06 | 1.04 |
| **524288** | 2.44 | 2.34 | 2.30 | 1.68 | 1.28 | 1.09 | 1.13 | 1.09 | 1.05 | 1.04 |
| **1048576** | 2.59 | 2.54 | 1.94 | 1.20 | 1.15 | 1.09 | 1.14 | 1.10 | 1.06 | 1.04 |

Measured winner per cell on the diagonal.

| fastest on | kernel |
|---|---|
| 439 cells | adaptive (this PR) |
| 354 cells | the FlyDSL port of it (#5363) |
| 207 cells | upstream FlyDSL decode (#6329's kernel above width 20000) |
| 0 cells | `radix_topk_one_block`, the HIP/C++ kernel |

## Verification

- `op_tests/test_topk_per_row.py` (every section, main's decode and split-reuse tests included), `test_topk_per_row_stable.py` pass on MI355X, MI350X, MI300A and MI308X at the head; `test_topk_select.py` passed on the revisions listed under PR Self-Review.
- The adaptive section: host-side rules of the gate on a synthetic table and on every card's bands; then, on a card the table carries, every band at a corner small enough to allocate, eager and under graph replay, packed and `next_n=2`, with the launch itself checked at both entry points.
- Kernel edge cases: the control buffer is all zero after every launch and replay; a grid smaller than the part count, so waiting workgroups take over every part past it; a `seq_lens` entry past the width; a bound below the live rows; NaN ranking; stable early stop; and the candidate-buffer builds no band corner reaches, with rows either side of the short-row limit in one launch.
- Decode runs on every backend when the node-wide CU count asserts, as on a node that lists an iGPU beside the card; checked on MI308X.
- `op_tests/op_benchmarks/flydsl/bench_topk_per_row_decode.py` times all four arms on seeded inputs and checks each against `torch.topk` after the eager call and every replay.
- Across the sweeps above, every arm's output was checked against `torch.topk` over each row's live slice: 5700 cells over 3 cards, no incorrect result. On the 2700 padded cells everything past the live length held a poison value, so a read past `seq_lens` would have come back as a wrong answer rather than a plausible one.

## What is still open

- **Ragged batches are calibrated optimistically.** The gate decides once per call on the longest row, because the kernel is configured once per launch, and the sweeps below hold uniform batches. Before #6329, a row that would win 1.31x on its own measured 0.66x when a much longer row shared its batch. Of #6329's mixed batches above, the bands take one (MI350X, unordered, 8 x 512K + 8 x 4K, 1.49x) and the rest run what they run today. Ragged batches are measured on MI355X and MI300A at the measured widths, one row of 128K to 1M among 7 to 511 rows of 4096, every k and emit, 280 cells each: the bands take 5 and 23, none behind main. Mixed-length rows on the buffers between widths are measured on all four cards (Results). Correctness is unaffected; the win is not.
- **A bound far above the live rows costs the win.** With `max_row_len` at the buffer width the gate reads the widest band whatever the batch holds. On all four cards the refit above keeps that from costing time: no taken bound = buffer cell is behind main.
- **A bound below the buffer is measured on the measured widths only.** The between-width sweeps hold bound = buffer, as under graph capture; a tighter bound, as an eager caller passing `max(seqLens)` would give, is covered by the bound = live slice.
- **gfx1250 is unmeasured** and has no entry, so the gate declines it and it runs exactly what it runs today. gfx950 is measured at one CU count.
- **CI.** The routing test skips without a device, and the widest band edges are too large to allocate inside a unit test. The adaptive section adds about 63 s of cold FlyDSL compile to a run (87.9 s cold, 24.8 s warm on MI355X). The forced-takeover test shrinks the grid, so no owner arrives after its part was taken; that path is exercised only by a co-residency stress run outside CI.
- **Indices only.** Emitting values is a kernel change, not proposed here.
- **Configuring from the buffer width alone**, without `max_row_len`, is left to a follow-up PR.

## PR Self-Review

### Reviewed revision

5a53b29f1

### Behavior and intent

Decode top-k gains a fourth kernel, the adaptive one, chosen by `decode_backend_for_call()` from a table of measured row intervals keyed by `(arch, CU count, emit, k, width)`. No single existing decode kernel wins across the shape space (see Results), so a fixed rule leaves time on the table. The bound is looked up at the next measured width, so any bound reaches the bands that cover it. The adaptive kernel is reached only when the caller passes `max_row_len`, the card is in the table and only indices are asked for; every other call routes exactly as it does today, and no result changes, only which kernel produces it.

### Validation and unverified scope

At `5a53b29f1`, FlyDSL 0.5.0, torch 2.10, `HIP_VISIBLE_DEVICES=0`:

| Command | MI355X (gfx950, 256 CU) | MI350X (gfx950, 256 CU) | MI300A (gfx942, 228 CU) | MI308X (gfx942, 80 CU) |
|---|---|---|---|---|
| `python op_tests/test_topk_per_row.py` (every section) | passed (506 s) | passed (501 s) | passed (384 s) | passed (246 s) |
| `python op_tests/test_topk_per_row_stable.py` | ALL PASS | ALL PASS | ALL PASS | ALL PASS |

`5a53b29f1` changes the gate's tables and comments and one test; `test_topk_select.py` and the plugin tests were not re-run on it.

Earlier revisions, same three topk tests unless noted:

| Revision | Card | FlyDSL, torch | Result |
|---|---|---|---|
| `d14c61fbf` | MI300A, MI355X | 0.5.0, 2.10 | `test_topk_per_row.py` and `test_topk_per_row_stable.py` pass |
| `d23b7fd38` | MI350X (gfx950, 256 CU) | 0.5.0, 2.13 | the three topk tests pass; plugin tests 119 passed at `4d63ae596`, and `d23b7fd38` changes only the gate table |
| `c5600a7` | MI355X (gfx950, 256 CU) | 0.4.1 | pass; also `test_flydsl_herd.py` 32 passed, 40 skipped, and `test_moe_topk_gating.py` |
| `3a3262ae4` | MI355X, MI300A (gfx942, 228 CU) | 0.4.2, 2.10 | pass; on MI300A `test_topk_select.py` logs one `FULL-ROWS GRAPH FAILED` (the `stream` arm does not take n=32768 k=512 on gfx942) and exits 0, as before the refit |
| `518eb05cb` | MI350X | 0.4.2, 2.13 | pass; two-GPU checks skip on a one-GPU node |
| `98987e97d` | MI308X (gfx942, 80 CU) | 0.5.0, 2.10 | pass; the same `FULL-ROWS GRAPH FAILED` line, exit 0 |
| `4bd49daff` | MI350X | 0.5.0, 2.13 | `test_topk_per_row.py` pass, forced-takeover test included |
| `71f1a2c7d` | MI350X | 0.5.0, 2.10 | benchmark smoke on the R slice and 32K / 64K padded cells, 4 arms, no incorrect result; under torch 2.13 its graph replay aborts on this node (`HSA_STATUS_ERROR_INVALID_PACKET_FORMAT`) |

Before the merge, the same tests and the benchmark sweeps ran on MI308X, MI300A and MI350X, as in Verification above: 5700 cells against `torch.topk`, no incorrect result.

Unverified: gfx1250 and MI300X (no table entry, so neither takes the adaptive path); a bound below the buffer on the buffers between widths; CI runners without a device skip the routing test; the per-GPU adaptive launcher has not run on a node with two GPUs.

### PR-specific question

No dependency is added; the FlyDSL pin moved to 0.5.0 on main, not here. No C++/HIP source changes, so the AITER JIT modules build as before. The adaptive kernel is FlyDSL, compiled on first use into `FLYDSL_RUNTIME_CACHE_DIR`. `aiter/jit/utils/chip_info.py` gains `get_cu_num_device()`, a runtime per-device CU count that honours `CU_NUM`; `get_build_targets()` is unchanged. `top_k_per_row_decode()` gains `max_row_len`, so its plugin route (#7874) moves to version 2 and `tests/plugin_contracts.json` records the new signature; version 1 is not superseded, since a provider written for it would be handed an argument it does not take.

- Clean cache: at `c5600a7`, a full run from an empty `FLYDSL_RUNTIME_CACHE_DIR` wrote 394 files.
- Existing cache: `python op_tests/test_topk_per_row.py --sections adaptive` on that directory passed in 25 s with no file written.

### Changed op tests

- `op_tests/test_topk_per_row.py`: adds the `adaptive` section. It checks the gate's rules on a synthetic table and on every card's bands, the launch at both entry points, mixed-CU nodes, the control buffer staying zero after every launch and replay (an unwarmed capture included), a `seq_lens` entry past the width, a bound below the live rows, NaN ranking and stable NaN ties, stable early stop, the candidate-buffer build, a grid smaller than the part count, and concurrent replays in both emit modes. A 900 s `faulthandler` dump around the section turns a hang into a traceback. `test_decode_bound_rounds_up` checks the rounding: a bound off the grid takes the next measured width and is configured there, never past the buffer; below 4096 it declines, past 1M the 1M band; every carried band admits the bounds that round to it. The ragged cells skip a batch that no band of the k group takes, and the `next_n=2` cells skip a band too narrow for one two-row sequence. No other test reaches the adaptive kernel or `decode_backend_for_call()`.
- `op_tests/test_topk_per_row_stable.py`: adds 524288 with `max_row_len=524288` for each k and tie level, at the fewest rows the card's band admits there, and asserts that it reaches the adaptive kernel wherever the card's table has such a band. It is the stable tie-breaking check that reaches that kernel; the existing shapes pass no bound and never reach it.
- `op_tests/op_benchmarks/flydsl/bench_topk_per_row_decode.py`: new. It times the four arms (adaptive, single, oneblock, hip) on the A1-A4, R (ragged) and B slices, padded widths from 32K, and checks each against `torch.topk` after the eager call and every replay. The band table was fitted from its output; no existing benchmark compares the decode arms cell by cell, which is what re-fitting the table on a new card needs. `--widths`, `--live` and `--bound` (`width`, `live` or a number) re-create any buffer, live length and bound, the refit's included.



