# Notes, part 28

**Lost the node between passes.**
- What: rid 19 ended at 11:37Z and the next pass's inputs were not ready.
- How to apply: prepare the next pass's inputs before the current pass ends, or release the node at the end.

**The AKLR arm warm-up is long.** The AKLR arm's D warm-up (JIT at graph capture) took ~15-20 min after P was healthy. An arm boundary into an AKLR arm nearly hit the 30-min idle release at 10:48Z. Order the arms so that the AKLR warm-up follows the shortest teardown.
