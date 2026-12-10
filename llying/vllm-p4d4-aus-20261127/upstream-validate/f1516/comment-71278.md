Updated:

- The packed gather no longer returns early from `prepare()`. It now runs in place of the EP group's dispatch and returns its result the same way, so everything after the gather (including #69616's fused shared-expert id localization) applies to both paths, whichever PR lands first. New test: `test_packed_prepare_returns_through_the_common_tail`.
- Merged #71277's per-model opt-in; the pack switch only acts on the MXFP4 dispatch path, so it is GLM-5.x only as well.

The description has the details.
