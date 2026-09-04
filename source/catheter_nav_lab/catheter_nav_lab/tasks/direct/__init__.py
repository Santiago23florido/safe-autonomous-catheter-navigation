"""Direct-workflow tasks.

Direct rather than manager-based because Isaac Lab has no cost manager, and expressing a
constrained MDP through the reward manager would fold the constraint into the objective,
which is exactly what the formulation forbids.
"""

from __future__ import annotations

from . import catheter_nav  # noqa: F401  registers the task on import

__all__ = ["catheter_nav"]
