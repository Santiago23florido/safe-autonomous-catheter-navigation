"""List the gym tasks this project registers.

Runs in well under a second and needs **no simulator**. The task registration uses string
entry points, so gymnasium records the names without importing the environment module, and
this script never touches Isaac Lab, torch or USD.

Isaac Lab's own ``scripts/environments/list_envs.py`` filters on the substring ``"Isaac"``
in the task id, so it will not show these. That is why this script exists.

Usage (Windows PowerShell)::

    python .\\scripts\\list_tasks.py
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXTENSION_ROOT = _REPO_ROOT / "source" / "catheter_nav_lab"
if str(_EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXTENSION_ROOT))

import catheter_nav_lab.tasks  # noqa: F401  registers the tasks
import gymnasium as gym

HEAVY_MODULES = ("isaaclab", "isaacsim", "omni", "pxr", "torch")
"""Modules that must not have been imported by the time this script prints."""


def main() -> int:
    """Print every registered task and confirm nothing heavyweight was imported.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    tasks = sorted(
        task_id for task_id in gym.registry if task_id.startswith("CatheterNav")
    )

    print("=" * 78)
    print("Registered tasks")
    print("=" * 78)
    for task_id in tasks:
        spec = gym.registry[task_id]
        print(f"  {task_id}")
        print(f"      entry point : {spec.entry_point}")
        for key, value in spec.kwargs.items():
            print(f"      {key:<12}: {value}")

    leaked = sorted(
        {name.split(".")[0] for name in sys.modules} & set(HEAVY_MODULES)
    )

    checks = {
        "at least one task is registered": len(tasks) > 0,
        "every entry point is a string, not an imported class": all(
            isinstance(gym.registry[task_id].entry_point, str) for task_id in tasks
        ),
        "no simulator module was imported": leaked == [],
    }

    print()
    for description, passed in checks.items():
        label = "PASS" if passed else "FAIL"
        print(f"  [{label}] {description}")
    if leaked:
        print(f"        imported: {leaked}", file=sys.stderr)

    ok = all(checks.values())
    label = "PASS" if ok else "FAIL"
    print(f"\nVERDICT: {label}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
