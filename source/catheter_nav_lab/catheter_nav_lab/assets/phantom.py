"""Isaac Lab scene configuration for the vessel phantom.

Tier 3: this module imports Isaac Lab at module scope and is therefore reached only
through the lazy ``__getattr__`` in :mod:`catheter_nav_lab.assets`. No test imports it.

The phantom is spawned per environment rather than once globally. ``InteractiveScene``
places each environment at its own origin, so a single global phantom would sit at exactly
one of them and every other environment would have a catheter navigating open space.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

from ..paths import AORTA_USD_PATH, BRANCH_USD_PATHS
from .phantom_usd import PHANTOM_CONTACT_OFFSET, PHANTOM_REST_OFFSET

__all__ = [
    "PHANTOM_CFG",
    "branch_cfgs",
    "get_phantom_cfg",
]


def get_phantom_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Phantom",
    usd_path: str | None = None,
) -> AssetBaseCfg:
    """Build the scene configuration for the aortic phantom.

    Returned as a bare :class:`~isaaclab.assets.AssetBaseCfg`, not a ``RigidObjectCfg``.
    ``InteractiveScene`` handles a bare ``AssetBaseCfg`` by calling the spawner directly
    and creating no Python handle, which is the cheapest path and exactly right here: the
    phantom is kinematic and never queried, and everything physical about it is already
    baked into the USD stage by :func:`~catheter_nav_lab.assets.phantom_usd.convert_vessel_mesh`.

    Note that the collision approximation is deliberately *not* set here. It cannot be:
    ``UsdFileCfg`` has no ``mesh_collision_props`` field, so the exact triangle mesh has to
    be baked at conversion time. The offsets are re-applied here because
    ``CollisionPropertiesCfg`` on the spawner does exist and re-stating them keeps the
    scene self-describing.

    Args:
        prim_path: Prim path template. The default places one phantom per environment.
        usd_path: Override for the stage location. Defaults to the generated phantom.

    Returns:
        The phantom scene configuration.
    """
    return AssetBaseCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path or AORTA_USD_PATH),
            # The phantom does not need contact reporting. The sensor is attached to the
            # catheter links, and PhysX reports a contact once, from the side that asked.
            activate_contact_sensors=False,
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
                contact_offset=PHANTOM_CONTACT_OFFSET,
                rest_offset=PHANTOM_REST_OFFSET,
            ),
        ),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)),
    )


def branch_cfgs(prim_root: str = "{ENV_REGEX_NS}/Branches") -> dict[str, AssetBaseCfg]:
    """Build visual-only configurations for the supra-aortic trunks.

    No colliders, for the reason recorded in
    :func:`~catheter_nav_lab.assets.phantom_usd.convert_branch_meshes`: the ostia are not
    cut into the aortic shell in Phase 1, so the branches cannot be entered, and giving
    them colliders would place a wall across the arch lumen where each stub passes through
    it. They are spawned anyway because an arch without its trunks reads as the wrong
    anatomy, and because Phase 2 needs the prims to already be in the right place.

    Args:
        prim_root: Parent prim path template for the branch prims.

    Returns:
        A mapping from branch name to its scene configuration.
    """
    configs: dict[str, AssetBaseCfg] = {}
    for name, usd_path in BRANCH_USD_PATHS.items():
        configs[name] = AssetBaseCfg(
            prim_path=f"{prim_root}/{name}",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(usd_path),
                activate_contact_sensors=False,
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0)
            ),
        )
    return configs


PHANTOM_CFG = get_phantom_cfg()
"""The Phase 1 aortic phantom, one per environment, exact triangle collider."""
