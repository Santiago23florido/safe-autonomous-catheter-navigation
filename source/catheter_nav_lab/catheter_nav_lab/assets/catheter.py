"""Isaac Lab articulation configuration for the catheter.

Tier 3: Isaac Lab is imported at module scope, so this module is reached only through the
lazy ``__getattr__`` in :mod:`catheter_nav_lab.assets` and is never imported by a test.

This is where the bending stiffness is finally applied. It is deliberately *not* applied at
URDF conversion time: the importer multiplies revolute stiffness by ``pi / 180`` because its
internal unit is degrees, whereas ``ImplicitActuatorCfg`` values reach PhysX through the
tensor API in newton metres per radian and mean what they say.

The bending joints are configured as actuators but are never commanded. ``Articulation``
initialises every joint position target to zero, so an implicit PD holding a zero target is
exactly a torsional spring pulling the shaft towards straight. That is the whole passive
bending model, and it is why there are 78 bending "actuators" and only 2 actions.

The 39 twist joints are the same kind of implicit spring with one difference: their target
is **not** zero. :class:`catheter_nav_lab.mechanics.torsion.TorsionCoupling` rewrites it every
physics step so that the spring acts on the discrete-elastic-rod twist rather than on the
joint coordinate, and adds the small bend-twist coupling efforts on the bending joints.
Anything that steps this articulation without calling it is running the uncorrected model.
"""

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import ContactSensorCfg

from ..paths import catheter_asset_paths
from .catheter_spec import (
    ARMATURE,
    BENDING_DAMPING,
    CATHETER_SPEC,
    INSERTION_SPEED_MAX,
    ROLL_RATE_MAX,
    TWIST_ARMATURE,
    CatheterSpec,
)
from .catheter_urdf import BEND_LIMIT, TWIST_LIMIT

__all__ = [
    "CATHETER_CFG",
    "CONTACT_SENSOR_CFG",
    "SOLVER_POSITION_ITERATIONS",
    "TIP_BODY_NAME",
    "TIP_OFFSET_LOCAL",
    "get_catheter_cfg",
    "get_contact_sensor_cfg",
    "tip_frame_w",
    "tip_position_w",
]

TIP_BODY_NAME = f"link_{CATHETER_SPEC.segment_count - 1:02d}"
"""Name of the distal link. ``link_39`` at the default chain size."""

TIP_OFFSET_LOCAL = (CATHETER_SPEC.segment_length, 0.0, 0.0)
"""Offset from the distal link's frame origin to the physical tip, in the link frame.

Measured, not assumed, and it is a genuine trap. Every link frame sits at the **proximal**
end of its segment, so ``body_link_pos_w`` for ``link_39`` reports a point 0.312 m from the
root — one full segment short of the 0.320 m catheter. Eight millimetres is comparable to
the lumen radius, so using the frame origin as the tip would put the reported tip position
most of a vessel radius behind the truth, and would bias wall clearance and progress in the
same direction everywhere.

Use :func:`tip_position_w` rather than reading ``body_link_pos_w`` directly.
"""

SOLVER_POSITION_ITERATIONS = 16
"""PhysX position solver iterations for the articulation.

A 40-link chain is a long kinematic loop for an iterative solver: an error at the base
propagates through 80 joints before it reaches the tip, and too few iterations show up as a
shaft that sags under its own spring forces rather than settling straight.

16 is the starting point, not a measurement. ``scripts/validate_bending.py`` sweeps
4, 8, 16 and 32 and reports the deflection error at each, so the value can be chosen from
data rather than from caution.
"""

SOLVER_VELOCITY_ITERATIONS = 1
"""PhysX velocity solver iterations. One is the Isaac Lab default and there is no reason to
raise it: the catheter is heavily over-damped, so velocity-level error has nothing to
accumulate into."""


def _twist_damping(spec: CatheterSpec, armature: float) -> float:
    """``2 zeta sqrt(k_t J_eff)`` at ``zeta = 2`` for a given twist armature.

    Recomputed rather than read from :data:`~.catheter_spec.TWIST_DAMPING` so that a variant
    with a different Poisson ratio, or an armature sweep, keeps the same damping ratio.
    """
    radius_sq = (spec.outer_diameter / 2.0) ** 2 + (spec.inner_diameter / 2.0) ** 2
    inertia = spec.segment_mass * radius_sq / 2.0 + armature
    return 4.0 * math.sqrt(spec.twist_stiffness * inertia)


def get_catheter_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Catheter",
    usd_path: str | None = None,
    spawn_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    spawn_rotation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    spec: CatheterSpec = CATHETER_SPEC,
) -> ArticulationCfg:
    """Build the catheter articulation configuration.

    Args:
        prim_path: Prim path template. The default places one catheter per environment.
        usd_path: Override for the stage location. Defaults to the stage generated for
            ``spec``.
        spawn_position: Root position of the fixed base, in the environment frame.
        spawn_rotation: Root orientation as a ``(w, x, y, z)`` quaternion.
        spec: Which catheter. :data:`~.catheter_spec.CATHETER_SPEC` has a twist joint at
            every node; :data:`~.catheter_spec.CATHETER_SPEC_RIGID` is the Phase 1 chain.

    Returns:
        The catheter articulation configuration.
    """
    actuators = {
        "proximal": ImplicitActuatorCfg(
            joint_names_expr=["joint_insertion", "joint_roll"],
            # Zero stiffness with non-zero damping is velocity control: the drive tracks
            # a velocity target and holds no position. That matches a real catheter
            # driver, which advances at a commanded rate rather than to a commanded
            # depth.
            stiffness=0.0,
            damping={"joint_insertion": 500.0, "joint_roll": 0.02},
            effort_limit_sim={"joint_insertion": 5.0, "joint_roll": 0.05},
            velocity_limit_sim={
                "joint_insertion": INSERTION_SPEED_MAX,
                "joint_roll": ROLL_RATE_MAX,
            },
        ),
        "bending": ImplicitActuatorCfg(
            joint_names_expr=["joint_bend_.*"],
            stiffness=spec.bending_stiffness,
            damping=BENDING_DAMPING,
            armature=ARMATURE,
            # The spring must be able to exert its own torque at full deflection;
            # clipping it would make the shaft go limp exactly where it is most bent.
            effort_limit_sim=2.0 * spec.bending_stiffness * BEND_LIMIT,
            velocity_limit_sim=100.0,
        ),
    }
    if spec.torsional_compliance:
        actuators["twist"] = ImplicitActuatorCfg(
            joint_names_expr=["joint_twist_.*"],
            stiffness=spec.twist_stiffness,
            damping=_twist_damping(spec, TWIST_ARMATURE),
            armature=TWIST_ARMATURE,
            effort_limit_sim=2.0 * spec.twist_stiffness * TWIST_LIMIT,
            velocity_limit_sim=100.0,
        )

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path or catheter_asset_paths(spec.name)[1]),
            # Required: without it the contact sensor raises at initialisation, because no
            # prim carries PhysxContactReportAPI and there is nothing for it to bind to.
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                # A catheter (density around 1100 to 1200) in blood (1060) is very nearly
                # neutrally buoyant: the net body force is about 5 % of weight. Simulating
                # full gravity without simulating the fluid that cancels it is a larger
                # error than simulating neither, and it would bend the shaft downwards in a
                # way no real catheter does.
                disable_gravity=True,
                max_depenetration_velocity=0.1,
                enable_gyroscopic_forces=False,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                articulation_enabled=True,
                # Off, and the cost channel depends on it: with no link-to-link contacts and
                # no ground plane in the scene, every force the contact sensor reports comes
                # from the vessel wall. The price is that a looped shaft passes through
                # itself, which the joint limits make unlikely and Phase 2 should revisit.
                enabled_self_collisions=False,
                solver_position_iteration_count=SOLVER_POSITION_ITERATIONS,
                solver_velocity_iteration_count=SOLVER_VELOCITY_ITERATIONS,
                fix_root_link=True,
            ),
            # No collision_props here, deliberately, and this is a trap worth naming.
            # Setting them on the spawner does nothing for this asset and fails quietly: the
            # URDF importer authors each link's geometry under an instanced visuals/collisions
            # scope, and Isaac Lab's modify_collision_properties skips instanced prims with a
            # warning buried in the startup log. The catheter would silently keep PhysX's
            # 0.02 m default, which is larger than the 0.011 m lumen radius of the descending
            # aorta. The offsets are written into the generated stage instead, by
            # catheter_usd.write_contact_offsets.
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=spawn_position,
            rot=spawn_rotation,
            # Fully inserted would start the tip at the goal; zero starts it at the vessel
            # entrance with the whole shaft still outside. The environment overrides this
            # per reset.
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        # 1.0 means the soft limit equals the hard limit. The bending joints are passive and
        # should be free to reach their stops; a soft limit would add an invisible extra
        # spring near the end of travel and quietly stiffen the shaft where it bends most.
        soft_joint_pos_limit_factor=1.0,
        actuators=actuators,
    )


def get_contact_sensor_cfg(
    prim_path: str = "{ENV_REGEX_NS}/Catheter/link_.*",
    history_length: int = 3,
) -> ContactSensorCfg:
    """Build the contact sensor that feeds the safety cost.

    The prim path regex matches ``link_*`` and deliberately not ``aux_*``, ``base`` or
    ``carrier``. The auxiliary bodies have no collider, and the two drive bodies are outside
    the patient, so including them would only pad the force tensor with zeros and shift
    every body index by two.

    ``history_length`` covers the physics substeps inside one control step, so a contact
    that happens mid-decimation and is gone by the end of it is still seen. Without it the
    cost would miss exactly the brief, sharp contacts that matter most.

    Args:
        prim_path: Prim path regex for the sensed bodies.
        history_length: Number of past readings to retain.

    Returns:
        The contact sensor configuration.
    """
    return ContactSensorCfg(
        prim_path=prim_path,
        update_period=0.0,  # every physics step
        history_length=history_length,
        max_contact_data_count_per_prim=4,
        track_air_time=False,
        track_pose=False,
        track_contact_points=False,
        track_friction_forces=False,
        debug_vis=False,
    )


CATHETER_CFG = get_catheter_cfg()
"""The catheter: 40 links, passive bending and twist springs, two actuated joints."""

CONTACT_SENSOR_CFG = get_contact_sensor_cfg()
"""Contact reporting on all 40 shaft links."""


def tip_frame_w(articulation, tip_body_id: int):
    """Return the world pose of the distal link frame.

    Args:
        articulation: An initialised :class:`~isaaclab.assets.Articulation`.
        tip_body_id: Body index of :data:`TIP_BODY_NAME`.

    Returns:
        A ``(position, quaternion)`` pair of ``(num_envs, 3)`` and ``(num_envs, 4)`` tensors,
        the quaternion in ``(w, x, y, z)`` order.
    """
    return (
        articulation.data.body_link_pos_w[:, tip_body_id],
        articulation.data.body_link_quat_w[:, tip_body_id],
    )


def tip_position_w(articulation, tip_body_id: int):
    """Return the world position of the physical catheter tip.

    The distal link's frame origin sits at its *proximal* end, so the tip is one segment
    length further along the link's +X axis. See :data:`TIP_OFFSET_LOCAL` for why reading
    ``body_link_pos_w`` directly is wrong by 8 mm.

    Args:
        articulation: An initialised :class:`~isaaclab.assets.Articulation`.
        tip_body_id: Body index of :data:`TIP_BODY_NAME`.

    Returns:
        A ``(num_envs, 3)`` tensor of tip positions in the world frame.
    """
    import torch
    from isaaclab.utils.math import quat_apply

    position, quaternion = tip_frame_w(articulation, tip_body_id)
    offset = torch.tensor(TIP_OFFSET_LOCAL, device=position.device, dtype=position.dtype)
    return position + quat_apply(quaternion, offset.expand_as(position))
