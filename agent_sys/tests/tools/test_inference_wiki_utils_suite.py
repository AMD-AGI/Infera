"""Collect the Wiki-local diagnostic and ledger suite under agent_sys's configured testpaths.

CI runs ``python -m pytest tests`` from agent_sys, which never reaches
``inference_wiki/utils/tests``. As test_inference_wiki_native.py does for the
specialist suites, import each module here and re-export what it defines: its
tests, and the module fixtures those tests request by name.
"""

import importlib
import sys
from pathlib import Path

SUITE = Path(__file__).resolve().parents[2] / "inference_wiki" / "utils" / "tests"
FILES = sorted(SUITE.glob("test_*.py"))


def suite_members():
    """Return each module's own public members; a repeated name would shadow a test."""
    sys.path.insert(0, str(SUITE))
    members, tests = {}, {}
    for file in FILES:
        # A regular import lets pytest rewrite the module's assertions.
        module = importlib.import_module(file.stem)
        own = {
            name: member
            for name, member in vars(module).items()
            if not name.startswith("_") and getattr(member, "__module__", None) == module.__name__
        }
        if repeated := own.keys() & (members.keys() | globals().keys()):
            raise RuntimeError(f"{file.name} repeats names {sorted(repeated)}")
        members.update(own)
        tests[file.name] = sorted(name for name in own if name.startswith("test_"))
    return members, tests


MEMBERS, TESTS = suite_members()
globals().update(MEMBERS)


def test_wiki_utils_suite_is_collected():
    """A moved or emptied suite must not drop out of CI silently."""
    assert FILES and all(TESTS.values()), TESTS
