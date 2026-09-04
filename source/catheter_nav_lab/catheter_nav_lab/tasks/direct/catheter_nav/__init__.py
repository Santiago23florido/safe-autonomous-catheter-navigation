"""Registration for the catheter navigation task.

Standard library plus ``gymnasium``, and nothing else. This module registers the task with
**string** entry points, so gymnasium records the names and does not import the environment
module until :func:`gymnasium.make` is actually called.

That is what lets ``scripts/list_tasks.py`` and ``tests/test_task_registration.py`` run in a
fraction of a second on a machine with no simulator, and it is asserted in the test suite:
importing this module must leave ``isaaclab``, ``omni`` and even ``torch`` out of
``sys.modules``.
"""

from __future__ import annotations

import gymnasium as gym

__all__ = ["TASK_ID"]

TASK_ID = "CatheterNav-Arch-Direct-v0"
"""Gym id for the Phase 1 task.

Named for what it is: traversing the aortic **arch**, with a **direct** workflow.

Note that it does not carry the ``Isaac-`` prefix, so it will not appear in Isaac Lab's own
``scripts/environments/list_envs.py``, which filters on that substring. This project ships
its own ``scripts/list_tasks.py`` instead. Renaming to ``Isaac-CatheterNav-Arch-Direct-v0``
is the one-line change if upstream-tool visibility is ever wanted.
"""

gym.register(
    id=TASK_ID,
    entry_point=f"{__name__}.catheter_nav_env:CatheterNavEnv",
    disable_env_checker=True,
    kwargs={
        # A string, not a class. Passing the class here would import the environment module
        # at registration time and drag Isaac Lab in with it.
        "env_cfg_entry_point": f"{__name__}.catheter_nav_env_cfg:CatheterNavEnvCfg",
    },
)
