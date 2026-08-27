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

__all__ = ["convert_catheter_urdf"]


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
    return Path(converter.usd_path)
