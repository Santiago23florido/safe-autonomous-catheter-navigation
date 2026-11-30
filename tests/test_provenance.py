"""Measurement records carry the commit that produced them.

Standard library only.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab import provenance  # noqa: E402


def test_the_commit_is_a_hash_with_an_optional_dirty_mark() -> None:
    """``<40 hex>`` or ``<40 hex>-dirty`` in a git checkout."""
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", provenance.git_commit())


def test_only_code_paths_taint_a_record() -> None:
    """Documents do not change what an experiment measured; code does."""
    assert set(provenance.CODE_PATHS) == {"source", "scripts", "configs"}
    assert all((ROOT / path).is_dir() for path in provenance.CODE_PATHS)


def test_a_record_is_stamped_and_round_trips() -> None:
    """The written file is JSON with the script, commit and time ahead of the data."""
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "nested" / "record.json"
        provenance.write_record(target, "scripts/example.py", {"value": 1.5})
        data = json.loads(target.read_text(encoding="utf-8"))
    assert data["script"] == "scripts/example.py"
    assert data["value"] == 1.5
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", data["utc"])
    assert data["git_commit"] == provenance.git_commit()
