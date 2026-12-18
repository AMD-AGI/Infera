# GLM-5.2 DPA kernel overlay and measured serving comparison

**Tags** `scope:di` `goal:max-tput` `kind:handoff` `stage:d` `deployment:single-node` `engine:sglang` `hardware:mi355x` `model:glm-5-2` `arch:mla` `arch:dsa` `arch:moe` `arch:mtp` `workload:agentic` `bottleneck:kernel` `method:dpa` `method:kernel-forge` `method:workset` `method:ab-testing`

Source ID `glm52-dpa-kernel-e2e` came from the source repository's release
tree as an unsealed historical handoff. The [archived evidence](content/README.md)
includes all retained baseline and candidate records, kernel dispatch audits,
the three-operator overlay, pinned file hashes, checker and licenses.
Its text describes both repeat comparisons and the settings they used.

Candidate TPOT fell in both repeats with the overlay enabled. TTFT p50 rose,
and request errors were present in three of four records. MTP acceptance was
simulated. This comparison establishes a bundle-level performance result in
that historical environment with those gates. Real-acceptance correctness,
per-operator contribution and independent GPU validation of the archived
overlay are separate follow-up checks.

From `content/`, run `python3 items/scripts/check_example.py` to verify the
retained hashes, completed runs, dispatch gates and reported TPOT direction.
Then read [REPRODUCE.md](content/items/REPRODUCE.md) for the pinned launch and
rollback procedure. The historical image inventory gives a configuration ID,
and the original image and benchmark material need separately provisioned
access. Preserve the measured A/B as evidence when replacing those inputs.
