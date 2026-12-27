# SPDX-License-Identifier: MIT
"""Keep ASTK and installer tests independent of the caller's Knowledge policy."""

import pytest


@pytest.fixture(scope="session", autouse=True)
def _neutral_knowledge_policy(tmp_path_factory):
    project = tmp_path_factory.mktemp("agent_sys_project")
    (project / ".git").mkdir()
    with pytest.MonkeyPatch.context() as env:
        env.setenv("CLAUDE_PROJECT_DIR", str(project))
        env.delenv("INFERA_AGENT_SYS_PRIVATE_KNOWLEDGE", raising=False)
        yield
