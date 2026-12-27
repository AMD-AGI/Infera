# main — calibprof_server_profile

Build the team-calibrated rocprofiler-sdk fork (jiejingzhangamd/rocm-systems) inside the serving image, smoke it on one GPU, then trace a bounded window of decode steps of a live SGLang (Muse) server under AgentX load and turn it into a per-phase, per-kernel table.

This task runs nothing itself; its work is its subgraph.

| task | agent | inputs | outputs | goal |
|---|---|---|---|---|
| `calibprof_profile` | ai | — | calibprof_server_profile | Build the calibrated profiler, smoke it, trace 20 VERIFY steps of the server, publish the table. |

## Example shipped with this package

- `dsv41-calibprof-c320-decode` in `assets/examples/`: calibrated live DeepSeek-V4.1 Flash SGLang VERIFY capture, rank tables and validator evidence.
