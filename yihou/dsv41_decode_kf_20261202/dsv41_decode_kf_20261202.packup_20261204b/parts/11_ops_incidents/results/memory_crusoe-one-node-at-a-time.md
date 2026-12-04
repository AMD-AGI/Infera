---
name: crusoe-one-node-at-a-time
description: From 2026-12-05 (after the 12-04 AKLR + Forge round-3 batch) hold at most ONE crusoe node at a time; openai DCPT nodes may be used in addition
metadata:
  node_type: memory
  type: feedback
  originSessionId: 7849b4d4-4426-4249-a296-715632164df7
  modified: 2026-12-04T15:28:12.756Z
---

User 2026-12-04 ~15:20Z (dsv41 decode KF): the current batch (Forge round 3 on v3-194 + AKLR A/B on v3-221) may finish as is;
after it ends, at most ONE crusoe machine at a time. A crusoe machine may run alongside openai (DCPT) machines.

**Why:** crusoe capacity is scarce/shared (quota pressure, idle-release incidents); openai DCPT is a separate pool.
**How to apply:** before any `pool.py request --cluster crusoe`, check `pool.py status` for another live crusoe request; if one
exists, wait, release it first, or request `--cluster openai` instead. Supersedes the older "max 3 crusoe nodes" rule
([[pool-renewal-old-node-release-kills-replacement]]).
