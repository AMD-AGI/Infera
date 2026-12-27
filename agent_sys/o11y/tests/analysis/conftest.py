"""Analysis tests (o11y_job, o11y_sources, o11y_extract, o11y_log, o11y_facts, o11y-launch). Not collected by
`pytest agent_sys/tests`; the agent_sys CI job runs them in a step of their own:
`python -m pytest agent_sys/o11y/tests/analysis`."""

import analysis_paths  # noqa: F401  (sys.path as o11y-run sets it)
