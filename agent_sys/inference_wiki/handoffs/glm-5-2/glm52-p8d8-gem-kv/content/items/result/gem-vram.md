| case | driver | headroom before | headroom after GEM pin | headroom after reg | reported free after reg | real free after reg | MRs | reg s | new stream probe | error | last line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g4-gem-dmabuf-40 | 6.16.13 | 287.25 | 247.25 | 247.0 | 247.23 | 0.56 | 40 | 10.2 | memset ok; memset ok; memset ok; memset ok; hipMalloc 2 MiB ok |  | exit 0 |
| g5-gem-dmabuf-150 | 6.16.13 | 287.25 | 137.25 | 137.0 | 137.23 | 0.56 | 150 | 10.6 | memset ok; memset ok; memset ok; memset ok; hipMalloc 2 MiB ok |  | exit 0 |
