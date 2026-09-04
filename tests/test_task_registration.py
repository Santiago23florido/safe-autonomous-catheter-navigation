"""Task registration, and the laziness that makes it cheap.

Registering a gym task should cost nothing. These tests assert that importing the task
package puts the id in the registry without importing the environment, Isaac Lab, USD or even
torch — which is what lets ``scripts/list_tasks.py`` run in a fraction of a second on a
machine with no simulator, and what keeps the rest of this suite honest.

Needs ``gymnasium`` only.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

gym = pytest.importorskip("gymnasium")

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

import catheter_nav_lab.tasks  # noqa: E402, F401  registers the task
from catheter_nav_lab.tasks.direct.catheter_nav import TASK_ID  # noqa: E402

HEAVY_MODULES = ("isaaclab", "isaacsim", "omni", "pxr", "torch")


def test_the_task_is_registered() -> None:
    """The id is in the gym registry after importing the package."""
    assert TASK_ID in gym.registry


def test_the_id_names_the_task_it_is() -> None:
    """The id says what the task is and which workflow it uses.

    Also documents the deliberate absence of the ``Isaac-`` prefix: Isaac Lab's own
    ``list_envs.py`` filters on that substring, so this task will not appear there, which is
    why the project ships its own ``list_tasks.py``.
    """
    assert TASK_ID == "CatheterNav-Arch-Direct-v0"
    assert not TASK_ID.startswith("Isaac-")


def test_entry_points_are_strings_not_classes() -> None:
    """Both entry points are strings, so gymnasium imports nothing until ``make`` is called.

    Passing the class object here instead would import the environment module at
    registration time and drag Isaac Lab in with it, which would make every test in this
    suite conditional on having a simulator.
    """
    spec = gym.registry[TASK_ID]
    assert isinstance(spec.entry_point, str)
    assert isinstance(spec.kwargs["env_cfg_entry_point"], str)


def test_entry_points_name_modules_that_exist() -> None:
    """A string entry point cannot be checked by the import system, so check it here.

    A typo would otherwise surface only when someone tried to construct the environment,
    which needs a GPU and thirty seconds of simulator startup.
    """
    spec = gym.registry[TASK_ID]
    for entry in (spec.entry_point, spec.kwargs["env_cfg_entry_point"]):
        module_path, _, symbol = entry.partition(":")
        relative = Path(*module_path.split(".")).with_suffix(".py")
        assert (EXTENSION_ROOT / relative).is_file(), f"{module_path} does not exist"
        text = (EXTENSION_ROOT / relative).read_text(encoding="utf-8")
        assert f"class {symbol}" in text, f"{symbol} is not defined in {module_path}"


def test_registration_imports_nothing_heavyweight() -> None:
    """Importing the task package leaves the simulator and torch out of ``sys.modules``.

    Run in a subprocess so the result does not depend on what an earlier test imported. This
    is the property the whole registration design exists to deliver.
    """
    code = (
        f"import sys; sys.path.insert(0, r'{EXTENSION_ROOT}');"
        "import catheter_nav_lab.tasks;"
        f"print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in {HEAVY_MODULES!r})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", f"registration imported: {result.stdout.strip()}"


def test_the_environment_checker_is_disabled() -> None:
    """The gym env checker is off.

    It would try to sample the action space and step a single environment on construction,
    which is meaningless for a vectorised Isaac Lab environment and costs a simulator step to
    discover.
    """
    assert gym.registry[TASK_ID].disable_env_checker is True


def test_the_declared_observation_width_matches_the_layout() -> None:
    """The observation width is derived from the layout table, not asserted beside it.

    Read from source rather than imported, because importing the cfg module would pull in
    Isaac Lab and break the property the test above guarantees.
    """
    source = (
        EXTENSION_ROOT
        / "catheter_nav_lab/tasks/direct/catheter_nav/catheter_nav_env_cfg.py"
    ).read_text(encoding="utf-8")
    assert "OBSERVATION_DIM = sum(width for _, width, _ in OBSERVATION_LAYOUT)" in source
    assert "observation_space = OBSERVATION_DIM" in source
    # The layout entries are (name, width, description); count the widths that appear.
    widths = [
        int(part)
        for line in source.splitlines()
        if line.strip().startswith('("') and line.count('"') >= 4
        for part in [line.split(",")[1].strip()]
        if part.isdigit()
    ]
    assert sum(widths) == 38, f"the layout totals {sum(widths)}, expected 38"
