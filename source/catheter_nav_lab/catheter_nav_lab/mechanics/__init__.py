"""Rod mechanics that the articulation does not provide on its own.

Today that is the discrete-elastic-rod twist (:mod:`.torsion`). Everything here needs
``torch`` and is reached through the ``__getattr__`` below, so importing the package costs
nothing on a machine without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import only needed for type checking
    from .torsion import (
        TorsionCoupling,
        coupling_efforts,
        node_quaternion,
        node_twist,
        quat_multiply,
        shaft_twist,
        swing_twist_angle,
        twist_energy,
        ujoint_twist,
        ujoint_twist_gradient,
    )

__all__ = [
    "TorsionCoupling",
    "coupling_efforts",
    "node_quaternion",
    "node_twist",
    "quat_multiply",
    "shaft_twist",
    "swing_twist_angle",
    "twist_energy",
    "ujoint_twist",
    "ujoint_twist_gradient",
]

_LAZY_TORSION = set(__all__)


def __getattr__(name: str):
    """Expose the torch-dependent symbols only when they are asked for."""
    if name in _LAZY_TORSION:
        from . import torsion

        return getattr(torsion, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
