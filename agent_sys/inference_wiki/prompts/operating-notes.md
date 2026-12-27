# Operational and publication notes

**Tags** `scope:di` `goal:max-tput` `kind:notes` `stage:all` `method:packup` `method:cleanup` `method:correctness`

## Make an experiment reproducible

Keep a run manifest with the effective image digest, source revisions,
patches, checkpoint/tokenizer, engine and router configs, parallelism, GPU
inventory, driver and fabric, benchmark revision, phase windows, concurrency,
real or simulated acceptance mode, and reservation size. Fingerprint the
actual worker configuration. Record whether the target kernel, connector,
scheduler or cache path executed.

Check GPU ownership before measuring. An idle-looking peer process can retain
HBM, a graph cache, or an RDMA registration. Confirm both legs are healthy and
use the intended transfer transport. When capture or compilation is slow,
allow a controlled startup window of about 30 minutes for large CUDA/HIP
graph configurations when the budget permits. Check process liveness,
worker logs, active compiler tasks and a task-owned build directory's changes
at intervals. Use the agreed timeout and diagnose stalls before retrying.

If some benchmark values use simulated acceptance, keep their ledger rows,
tables, plots and reports visibly marked. Use exact final-stack real
acceptance and representative boundary tests for correctness and deployment
qualification. See [serving validation](../workflows/reference/validation.md).

## Manage disk and keep evidence

Put temporary downloads, logs, compiler and profiler caches, report output,
and container mounts in a task-owned directory on storage with verified
capacity. Set per-tool cache and temp paths inside that directory. After a
round, retain the manifest, reproduction material and compact evidence, then
remove only disposable artifacts whose normalized targets are within your
authorized artifact root and satisfy the site's deletion policy. Where the
project policy requires a particular path substring or explicit approval, apply
that guard to every resolved target. Record the retained artifacts and reclaimed space. Preserve originals
used by a handoff and other workloads' data.

## Review a handoff before publication

1. Use the public [experiment-result-packup skill](../../tools/skill/experiment-result-packup/SKILL.md)
   for the local reproduction bundle. Use the
   [handoff packup skill](../../tools/skill/agent-sys-handoff-packup/SKILL.md) for
   an agent_sys handoff. Select the producing task and kind and run its
   applicable validators. Record absent evidence and any validator limits.
2. For public sharing, author portable procedures from transferable methods
   and evidence admitted under the [public release eligibility rules](../MAINTENANCE.md#public-release-eligibility).
   Route site settings through documented inputs. Preserve applicable
   attribution, licenses and genuine source provenance.
3. Inspect the exact outgoing diff and generated artifacts including chart
   data, trace arguments, image metadata, log excerpts and HTML source.
   Remove secrets, internal endpoints, identifying host details, private
   session prompts and local machine paths. Preserve verified, authorized
   knowledge-repository relative paths, source revisions, original digests
   and PR numbers for traceability. Keep source originals in authorized storage.
4. Ask a fresh reader to follow the public procedure with the documented
   dependencies. Run CPU-only checks where available and report which steps
   require a GPU deployment. See the [report example](../handoffs/by-model/README.md)
   and [tagging and evidence guide](../tags.md).
