"""Tie every measured number to the code that produced it.

Standard library only. Every simulator script that prints a measurement can also write it to
a JSON record through :func:`write_record`, which stamps the git commit and the time. That is
the rule the project follows for published numbers: a figure in the README or in ``docs/``
must come from a record under ``results/`` produced by a named script at a named commit.

The commit is marked ``-dirty`` only when **code** differs from it — anything under
``source/``, ``scripts/`` or ``configs/``. Editing a document while an experiment runs does
not change what the experiment measured, so it does not taint the record.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any

from .paths import REPO_ROOT

__all__ = ["CODE_PATHS", "git_commit", "write_record"]

CODE_PATHS = ("source", "scripts", "configs")
"""Tracked paths whose uncommitted changes would make a measurement unreproducible."""


def git_commit(root: Path = REPO_ROOT) -> str:
    """Return ``HEAD``, suffixed ``-dirty`` if tracked code differs from it.

    Args:
        root: Repository root.

    Returns:
        The commit hash, ``<sha>-dirty``, or ``"unknown"`` without git.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def write_record(path: Path, script: str, record: dict[str, Any]) -> Path:
    """Write a measurement record as JSON, stamped with its provenance.

    Args:
        path: Destination file; parent directories are created.
        script: The producing script, repository-relative.
        record: The measurements. Must be JSON-serialisable.

    Returns:
        The path written.
    """
    stamped = {
        "script": script,
        "git_commit": git_commit(),
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **record,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stamped, indent=2) + "\n", encoding="utf-8")
    return path
