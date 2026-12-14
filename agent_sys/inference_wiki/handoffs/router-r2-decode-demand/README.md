# R2: pick the decode DP rank by in-flight input/KV demand

**Tags** `kind:handoff` `agent_sys_type:handoff` `main_propose:e2e`

**Primary evidence** [Archived record](../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/README.md)

## Purpose

R2 is a router policy for PD-disaggregated serving with a data-parallel-attention (DPA) decode instance. Each new request goes to the decode DP rank with the least *in-flight input-token demand* (tokens already booked on that rank plus this request's tokens). Without KV information from the decode, the default (legacy) pick is a smoothed round-robin by recent dispatch count (code-read by a teammate, sub-item D). R2 is the router switch `--decode-input-demand on` (Infera PR

## Run and environment

- [Recorded environment](../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/env/environment.md)

## Results

- [Recorded result](../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/result/summary.json)

## Reproduction

- [Archived command](../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/command)

## Limitations

- [Watch out](../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/items/watchout)

## Evidence

- [Primary evidence record](../_pd-archive/assets/handbook/handoffs/router-r2-decode-demand/README.md)
