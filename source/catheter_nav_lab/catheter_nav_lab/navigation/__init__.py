"""Task-space navigation quantities derived from the centreline.

Everything here needs ``torch`` and is reached through the ``__getattr__`` below, so
importing the package costs nothing on a machine without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import only needed for type checking
    from .progress import (
        CenterlineTensors,
        ProjectionResult,
        lookahead_tangents,
        project_to_centerline,
    )

__all__ = [
    "CenterlineTensors",
    "ProjectionResult",
    "lookahead_tangents",
    "project_to_centerline",
]

_LAZY_PROGRESS = set(__all__)


def __getattr__(name: str):
    """Expose the torch-dependent symbols only when they are asked for."""
    if name in _LAZY_PROGRESS:
        from . import progress

        return getattr(progress, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
