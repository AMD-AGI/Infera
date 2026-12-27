# Validate load evidence

Recompute caps, bin shares, graph buckets, VERIFY and draft row counts
from the client and decoder extracts. Check unique bin identifiers and
match attention-DP rank count to the observed rank labels. The profiling
input gate checks rank identities again against baseline placement.

Adapted from Infera Knowledge PR #22 at revision
`3a34d35b9e25c3e924d498ea5180d4f61a4cc046`. Verify the origin of the
attached measurements independently.
