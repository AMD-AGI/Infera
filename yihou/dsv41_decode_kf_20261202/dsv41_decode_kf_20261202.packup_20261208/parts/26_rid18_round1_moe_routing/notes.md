# Notes, part 26

**A numerically wrong attention kernel can make the model look faster.**
- What: wrong attention output changed MoE routing. Tokens concentrated on fewer experts: effective experts per layer went from 83 to 53, so decode MoE read fewer expert weights and ran ~17% faster.
- Why it hid: simulated accept and a trace-forced OSL hide the wrong outputs from every KPI.
- How to apply: compare MoE routing statistics, as well as accuracy, before trusting an e2e speedup from a new attention or normalization kernel.

**Look downstream.** Per-op e2e attribution must cover the whole step, not only the replaced op. For three days I attributed the gap to smla kernel time (forced dispatch, single-window profiles) and never looked downstream.
