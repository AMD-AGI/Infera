| case | driver | headroom before | headroom after GEM pin | headroom after reg | reported free after reg | real free after reg | MRs | reg s | new stream probe | error | last line |
|---|---|---|---|---|---|---|---|---|---|---|---|
| g0-kfd-dmabuf-40 | 6.16.13 | 287.25 |  | 207.25 | 207.38 | 40.45 | 40 | 0.2 | memset ok; memset ok; memset ok; memset ok; hipMalloc 2 MiB ok |  | exit 0 |
| g2-kfd-dmabuf-150 | 6.16.13 | 287.25 |  | 0.0 | 0.0 | 137.7 | 150 | 0.5 |  |  | exit 139 |
