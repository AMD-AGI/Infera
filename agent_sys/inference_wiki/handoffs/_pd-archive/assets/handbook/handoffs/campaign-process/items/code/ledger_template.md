# Master optimization ledger - template (what / why / how)

What: the skeleton of the single ledger that ran the GLM-5.2 campaign (one row per optimization).
Why: it stops rejected ideas from being re-run, makes external idea lists auditable item by item, and gives every
new session the current best, the noise band and the next plan in one place.
How: copy it into the workspace at the start of the campaign; append a row after every run
(`items/command ledger-row ...`); update section F at every pause / machine release.

```
# <model> PD <shape> (<prefill-node> -> <decode-node>) optimization ledger - tried / not tried / can try

Goal: <throughput only | throughput under latency SLO | ...> (who decided, date).
Score = <metric definition>; acceptance <real | simulated N.NN (no correctness claim)>.
Run-to-run spread: <+-x % at C<n> (k runs each of ...)>.
Status: KEPT | NEUTRAL-KEPT | REJECTED | FAILED | N/A | TODO | OPEN | NO (reason).
Current best: <run id> at C<n>, mean of <k> = <value> (<v1> / <v2> / <v3>).
Sources: [OWN] own idea; [TM] teammate kit; [IX] InferenceX; [ATOM]; [R] external report item P<n>; [PR] PR item <n>.

## A. Applied / measured (in order)
| # | Optimization | Source | Run | Result (score; vs previous; qps, ISL, TTFT/TPOT, stage metric) | Status |

## B. External list items not covered in A
| Item | Status | Reason / plan |

## C. / D. Other candidate lists
| Item | Status | Plan |

## E. Experiment schedule
| Order | Run | Change (one variable vs <base>) | Prep | ETA |

## F. Status at pause / release and next plan (dated)
```

Example rows as they were written on GLM-5.2 (scores tok/s/chip, simulated acceptance):

```
| 11 | prefill --pp-async-batch-depth 1 | TM / R P6-equivalent | llr11 | 42,506 (+2.5 %) | KEPT |
| 12 | decode radix cache + router session-affinity both | ATOM/R P1 | llr12 | 40,814 (-4.0 %, DP-rank imbalance) | REJECTED |
| P6b prefill max-running 16 | NO | prefill #running-req is always 0 in our logs (cap does not bind, INFERENCE) |
```
