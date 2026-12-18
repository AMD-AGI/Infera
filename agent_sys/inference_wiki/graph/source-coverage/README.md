# Source review and migration records

The source-disposition ledgers record the reviewed materials that led to the
current graph relationships, reusable Tasks and Handoffs. The
[maintenance protocol](../../MAINTENANCE.md) defines the review procedure.

A record identifies the source and its disposition as a relationship,
diagnostic observation, repeated evidence or held material. Use the linked
relationship to read the applicable cause, executable solution, diagnostic
methods and independent experiences. Source-relative locators preserve the
original record context.

The `previous-revision/` directory preserves the earlier compiled source
views for reproducible review of this migration, including the legacy GLM
tables and cross-model comparison summaries. Their commands describe
revision `918dc7e09` in the Git history. The current [shared graph](../README.md)
and its relationship records are the authoritative routing interface.

## Pre-merge TODO

Before merging the Wiki PR, relocate remaining source locators and required
evidence from `previous-revision/` into canonical Handoffs or the source
review ledgers. Check the relationship sources, individual experiences and
review ledger references, then retire the temporary migration snapshot.
Regenerate and validate the Graph and Wiki indexes and resolve the PR checklist.

## Review ledgers

- [Legacy corpus](legacy-corpus.json) accounts for the earlier compiled
  source rows, including the GLM lever table and cross-model observations.
- [New source reviews](new-reviews.json) account for Knowledge PRs 21 and
  23, including their diagnostic evidence, negative results and proposals.
- [Previously held packages](previously-held.json) track the disposition
  of the seven previously held source names.

The [source inventory](../../workflows/reference/reviewed-evidence.md)
records checked revisions and acquisition boundaries. The latest
[adoption ledger entry](../../versions.json) records the unified UTC cutoff
and cumulative adopted Knowledge PR numbers.
