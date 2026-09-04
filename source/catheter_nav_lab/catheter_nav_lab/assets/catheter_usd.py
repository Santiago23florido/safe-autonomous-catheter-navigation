"""Convert the generated catheter URDF into a USD articulation.

Isaac Lab is imported inside the function, so this module stays importable without a
simulator.

The importer configuration below is where several Isaac Lab 2.3.2 traps live, and each one
produces a plausible-looking articulation if you get it wrong. They are documented at the
point of use rather than in a wiki, because that is where they will be read.
"""

from __future__ import annotations

from pathlib import Path

from ..paths import CATHETER_URDF_PATH, CATHETER_USD_PATH
from .catheter_spec import CONTACT_OFFSET, REST_OFFSET

__all__ = ["convert_catheter_urdf", "write_contact_offsets"]


def convert_catheter_urdf(
    urdf_path: Path = CATHETER_URDF_PATH,
    usd_path: Path = CATHETER_USD_PATH,
    force: bool = False,
) -> Path:
    """Convert the catheter URDF into a USD articulation.

    **Joint gains are set to zero here, deliberately.** The importer's
    ``_set_joint_drive_stiffness`` multiplies revolute stiffness by ``pi / 180`` because its
    internal unit is degrees, so a value written here does not mean what it says. The real
    bending stiffness is applied later through ``ImplicitActuatorCfg``, which Isaac Lab
    writes through the PhysX tensor API in newton metres per radian. Splitting the stiffness
    definition between the two places is how a shaft ends up 57 times too soft.

    **``joint_drive=None`` is not the same as zero gains.** Passing ``None`` skips the
    importer's joint parameter pass entirely and leaves its own default stiffness of 35810
    in place with no damping. The configuration below therefore states zero explicitly.

    **``fix_base`` has no default.** It is ``MISSING`` in the config class, so it must be
    set. The catheter's base is the drive stage outside the patient, which does not move,
    so it is fixed.

    **``self_collision`` stays off**, and that is what makes the contact sensor readable:
    with no link-to-link contacts and no ground plane in the scene, every force the sensor
    reports on a catheter link is a force from the vessel wall. The whole cost channel rests
    on that. The price is that a looped catheter passes through itself, which is a Phase 2
    problem.

    Args:
        urdf_path: Input description.
        usd_path: Output stage.
        force: Re-run the conversion even when the stage already exists.

    Returns:
        The path to the produced USD stage.

    Raises:
        FileNotFoundError: If the URDF has not been generated yet.
    """
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    if not urdf_path.is_file():
        raise FileNotFoundError(
            f"{urdf_path} does not exist; run write_catheter_urdf() first"
        )

    # One output directory per asset, for the same reason as the phantom: the importer
    # writes instanceable geometry to a fixed sub-path relative to usd_dir.
    usd_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = UrdfConverterCfg(
        asset_path=str(urdf_path),
        usd_dir=str(usd_path.parent),
        usd_file_name=usd_path.name,
        force_usd_conversion=force,
        make_instanceable=False,
        fix_base=True,
        root_link_name="base",
        # Every link carries an explicit <inertial>, so no density fallback is wanted. With
        # 0.0 a link that somehow lacked one would become a zero-mass body; the URDF test
        # asserts that none does.
        link_density=0.0,
        merge_fixed_joints=False,
        convert_mimic_joints_to_normal_joints=False,
        collision_from_visuals=False,
        collider_type="convex_hull",
        self_collision=False,
        # Capsules instead of cylinders: a capsule has no rim, so a link cannot catch on a
        # triangle edge of the vessel wall. It does not move the joint origins, so the
        # kinematics and the 0.320 m tip position are unaffected.
        replace_cylinders_with_capsules=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="none",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
    )
    converter = UrdfConverter(cfg)
    produced = Path(converter.usd_path)
    write_contact_offsets(produced)
    return produced


def write_contact_offsets(
    usd_path: Path,
    contact_offset: float = CONTACT_OFFSET,
    rest_offset: float = REST_OFFSET,
) -> int:
    """Write the contact offsets into the generated stage, where they will stick.

    This exists because setting ``collision_props`` on the spawner does **not** work for
    this asset, and fails quietly. The Isaac Sim URDF importer authors each link's
    geometry under an instanced ``visuals``/``collisions`` scope, and Isaac Lab's
    ``modify_collision_properties`` skips instanced prims, logging a warning among
    hundreds of startup lines and moving on. The result is a catheter that silently keeps
    PhysX's default 0.02 m contact offset -- larger than the entire 0.011 m lumen radius
    of the descending aorta, so every link would be permanently in contact and the cost
    channel would report a constant force that means nothing.

    The fix is to author the offsets in the layer that actually holds the geometry,
    before it is ever referenced as an instance. The importer writes that layer next to
    the stage under ``configuration/``.

    Args:
        usd_path: The stage produced by the importer.
        contact_offset: Contact offset in metres.
        rest_offset: Rest offset in metres.

    Returns:
        The number of collision prims modified.

    Raises:
        ValueError: If the offsets are not ordered as PhysX requires, or if no collision
            prim was found -- which would mean the catheter has no colliders at all.
    """
    from pxr import PhysxSchema, Usd, UsdPhysics

    if not contact_offset > rest_offset:
        raise ValueError(
        f"PhysX requires contact_offset > rest_offset, got {contact_offset} and "
        f"{rest_offset}"
        )

    layers = sorted((usd_path.parent / "configuration").glob("*_physics.usd"))
    targets = layers or [usd_path]

    modified = 0
    for layer in targets:
        stage = Usd.Stage.Open(str(layer))
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            physx.CreateContactOffsetAttr().Set(contact_offset)
            physx.CreateRestOffsetAttr().Set(rest_offset)
            modified += 1
        stage.GetRootLayer().Save()

    if modified == 0:
        raise ValueError(
            f"no collision prim found under {usd_path}; the catheter has no colliders"
        )
    return modified
