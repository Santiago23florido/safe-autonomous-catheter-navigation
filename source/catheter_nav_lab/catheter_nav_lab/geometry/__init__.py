"""Vascular phantom geometry.

:mod:`~catheter_nav_lab.geometry.vessel_spec` is standard library only and holds the
anatomy as data, so it is re-exported here eagerly. :mod:`~catheter_nav_lab.geometry.centerline`
and :mod:`~catheter_nav_lab.geometry.tube_mesh` need ``numpy`` and ``trimesh``, so they are
reached through the module-level ``__getattr__`` below. Importing this package therefore
costs nothing on a machine that only wants to read the anatomy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .vessel_spec import (
    AORTIC_ARCH,
    CIRCUMFERENTIAL_SEGMENTS,
    STATION_SPACING,
    WALL_THICKNESS,
    BranchSpec,
    VesselSpec,
    control_radii,
    supra_aortic_branches,
)

if TYPE_CHECKING:  # pragma: no cover - import only needed for type checking
    from .centerline import Centerline, build_centerline

__all__ = [
    "AORTIC_ARCH",
    "CIRCUMFERENTIAL_SEGMENTS",
    "STATION_SPACING",
    "WALL_THICKNESS",
    "BranchSpec",
    "Centerline",
    "VesselSpec",
    "build_centerline",
    "control_radii",
    "supra_aortic_branches",
]

_LAZY_CENTERLINE = {"Centerline", "build_centerline"}


def __getattr__(name: str):
    """Expose the numpy-dependent symbols only when they are asked for."""
    if name in _LAZY_CENTERLINE:
        from . import centerline

        return getattr(centerline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
