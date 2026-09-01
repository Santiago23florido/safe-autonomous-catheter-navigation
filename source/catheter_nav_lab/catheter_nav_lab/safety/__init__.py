"""The constraint side of the constrained MDP.

:mod:`~catheter_nav_lab.safety.cost_spec` is standard library only and holds the thresholds
and the budget, so it is re-exported eagerly. :mod:`~catheter_nav_lab.safety.cost_terms`
needs ``torch`` and is reached through the ``__getattr__`` below, which keeps the thresholds
readable on a machine with no GPU stack installed.

Neither module imports Isaac Lab. The cost model is the part of the safety argument that
most needs to be inspectable, so it is deliberately testable against hand-built tensors with
no simulator anywhere in the picture.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .cost_spec import (
    COST_LIMIT,
    COST_SPEC,
    EPISODE_LENGTH_S,
    FORCE_PERFORATION,
    FORCE_SAFE,
    FORCE_TERMINATE,
    LAMBDA_INIT,
    LAMBDA_LEARNING_RATE,
    CostSpec,
)

if TYPE_CHECKING:  # pragma: no cover - import only needed for type checking
    from .cost_terms import CostBreakdown, compute_cost, peak_wall_force

__all__ = [
    "COST_LIMIT",
    "COST_SPEC",
    "EPISODE_LENGTH_S",
    "FORCE_PERFORATION",
    "FORCE_SAFE",
    "FORCE_TERMINATE",
    "LAMBDA_INIT",
    "LAMBDA_LEARNING_RATE",
    "CostBreakdown",
    "CostSpec",
    "compute_cost",
    "peak_wall_force",
]

_LAZY_TERMS = {"CostBreakdown", "compute_cost", "peak_wall_force"}


def __getattr__(name: str):
    """Expose the torch-dependent symbols only when they are asked for."""
    if name in _LAZY_TERMS:
        from . import cost_terms

        return getattr(cost_terms, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
