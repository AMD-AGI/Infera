# SPDX-License-Identifier: MIT
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Live test fixture for tests that start inside a previously authorized Claude session."""

import os
import sys
import uuid
from pathlib import Path

from door_paths import authorize

if __name__ == "__main__":
    if not os.environ.get("O11Y_LIVE_RUN") and os.environ.get("O11Y_LIVE") != "1":
        raise SystemExit("This helper is only for the isolated o11y live tests.")
    sid = str(uuid.uuid4())
    identity = authorize(Path(os.environ["AGENT_SYS_HOME"]), sid, os.getpid())
    # The hook grant is bound to this process. Keep its pid and start time.
    argv = sys.argv[1:]
    if Path(argv[0]).name == "o11y-launch":
        os.environ.update(identity)
    i = argv.index("--") if "--" in argv else len(argv)
    argv[i:i] = ["--session-id", sid]
    os.execvp(argv[0], argv)
