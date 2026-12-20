# Evidence provenance

The original KB entry was a draft historical `pd_lever_finding` record. Its structural
validation passed at packaging. The source content digest is
`6f5f8a9d914808854fd35542e997c9a7deebd95c4b2b16589710062ed7fa1657`.
That digest identifies the original tree. This edition has a smaller
file set and rephrased host and replay notes.

The archived gate, score, RDMA counter excerpt, and both GPU allocation
tables are byte-for-byte copies from the sanitized source bundle.
The summary keeps the numerical fields and removes the site label.
The verifier, original one-GPU reproduction and Python adapter retain
their source bytes. The C allocator retains the original implementation
with one site reference removed from a comment. The included license
is copied from the same source. The entrypoint
exposes the retained verifier and diagnostic. The site-specific two-node
staging files, original tarball and raw scored trace remain held.
