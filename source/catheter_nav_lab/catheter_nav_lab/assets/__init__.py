"""Simulation assets: the vessel phantom and the catheter.

The mesh export and USD conversion helpers in
:mod:`~catheter_nav_lab.assets.phantom_usd` keep Isaac Lab inside their function bodies,
so that module is safe to import anywhere. :mod:`~catheter_nav_lab.assets.phantom` imports
Isaac Lab at module scope and is reached only through the ``__getattr__`` below.

The split matters: it is what lets a test import the contact offsets and the mesh export
path without a simulator, while the scene configuration that consumes them stays one
attribute access away for the code that does have one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .catheter_spec import (
    ARMATURE,
    BENDING_DAMPING,
    BENDING_STIFFNESS,
    CATHETER_SPEC,
    CATHETER_SPEC_RIGID,
    CATHETER_SPECS,
    TWIST_ARMATURE,
    TWIST_DAMPING,
    TWIST_STIFFNESS,
    CatheterSpec,
    bending_stiffness,
    tip_deflection,
    tip_twist,
)
from .catheter_urdf import build_catheter_urdf, write_catheter_urdf
from .catheter_usd import convert_catheter_urdf
from .phantom_usd import (
    PHANTOM_CONTACT_OFFSET,
    PHANTOM_REST_OFFSET,
    convert_branch_meshes,
    convert_vessel_mesh,
    export_phantom_meshes,
)

if TYPE_CHECKING:  # pragma: no cover - import only needed for type checking
    from .catheter import (
        CATHETER_CFG,
        CONTACT_SENSOR_CFG,
        TIP_BODY_NAME,
        get_catheter_cfg,
        get_contact_sensor_cfg,
    )
    from .phantom import PHANTOM_CFG, branch_cfgs, get_phantom_cfg

__all__ = [
    "ARMATURE",
    "BENDING_DAMPING",
    "BENDING_STIFFNESS",
    "CATHETER_CFG",
    "CATHETER_SPEC",
    "CATHETER_SPECS",
    "CATHETER_SPEC_RIGID",
    "CONTACT_SENSOR_CFG",
    "PHANTOM_CFG",
    "PHANTOM_CONTACT_OFFSET",
    "PHANTOM_REST_OFFSET",
    "CatheterSpec",
    "bending_stiffness",
    "branch_cfgs",
    "build_catheter_urdf",
    "convert_branch_meshes",
    "convert_catheter_urdf",
    "convert_vessel_mesh",
    "export_phantom_meshes",
    "get_catheter_cfg",
    "get_contact_sensor_cfg",
    "get_phantom_cfg",
    "TIP_BODY_NAME",
    "TWIST_ARMATURE",
    "TWIST_DAMPING",
    "TWIST_STIFFNESS",
    "tip_deflection",
    "tip_twist",
    "write_catheter_urdf",
]

_LAZY_PHANTOM = {"PHANTOM_CFG", "branch_cfgs", "get_phantom_cfg"}
_LAZY_CATHETER = {
    "CATHETER_CFG",
    "CONTACT_SENSOR_CFG",
    "TIP_BODY_NAME",
    "get_catheter_cfg",
    "get_contact_sensor_cfg",
}


def __getattr__(name: str):
    """Expose the Isaac Lab dependent symbols only when they are asked for."""
    if name in _LAZY_PHANTOM:
        from . import phantom

        return getattr(phantom, name)
    if name in _LAZY_CATHETER:
        from . import catheter

        return getattr(catheter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
