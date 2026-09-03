"""Configuration for the catheter navigation environment.

Tier 3. Imported only through ``gym.make``, never by a test: the task registration in
``__init__.py`` uses a string entry point, so gymnasium does not import this module until an
environment is actually constructed.

**Why Direct rather than manager-based.** Isaac Lab has no cost manager. Its managers are
action, command, curriculum, event, observation, recorder, reward and termination — and
``RewardManager`` *sums* its terms into the reward, which is precisely what a CMDP forbids.
Expressing a cost through it would either fold the constraint into the objective or require a
bespoke manager plus an override of ``ManagerBasedRLEnv.step``. A direct environment writes
the cost to ``extras`` in six lines and keeps the two quantities visibly separate.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from catheter_nav_lab.assets.catheter import get_catheter_cfg, get_contact_sensor_cfg
from catheter_nav_lab.assets.catheter_spec import (
    CATHETER_SPEC,
    CONTROL_DECIMATION,
    INSERTION_SPEED_MAX,
    PHYSICS_DT,
    ROLL_RATE_MAX,
)
from catheter_nav_lab.assets.phantom import get_phantom_cfg
from catheter_nav_lab.safety.cost_spec import COST_SPEC, EPISODE_LENGTH_S
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

__all__ = ["CatheterNavEnvCfg", "OBSERVATION_LAYOUT", "OBSERVATION_DIM"]

OBSERVATION_LAYOUT: tuple[tuple[str, int, str], ...] = (
    ("tip_position", 3, "tip position in the environment frame, metres"),
    ("tip_forward", 3, "tip +X axis in the environment frame, unit"),
    ("tip_linear_velocity", 3, "tip linear velocity, m/s"),
    ("tip_angular_velocity", 3, "tip angular velocity, rad/s"),
    ("insertion", 1, "insertion joint position over its range, [0, 1]"),
    ("insertion_rate", 1, "insertion joint velocity over V_MAX, [-1, 1]"),
    ("roll_sin_cos", 2, "sine and cosine of the roll angle"),
    ("roll_rate", 1, "roll joint velocity over W_MAX"),
    ("progress", 1, "centreline arclength over total length, [0, 1]"),
    ("lateral_offset", 2, "tip offset in the (normal, binormal) frame, metres"),
    ("wall_clearance", 1, "lumen radius minus offset minus shaft radius, metres"),
    ("lookahead_5mm", 3, "centreline tangent 5 mm ahead, in the tip frame"),
    ("lookahead_15mm", 3, "centreline tangent 15 mm ahead, in the tip frame"),
    ("lookahead_30mm", 3, "centreline tangent 30 mm ahead, in the tip frame"),
    ("goal_direction", 3, "unit vector from tip to goal, in the tip frame"),
    ("goal_distance", 1, "distance from tip to goal, metres"),
    ("previous_action", 2, "the action applied on the previous step"),
    ("tip_force", 1, "log1p(tip contact force / F_safe)"),
    ("shaft_force", 1, "log1p(peak shaft contact force / F_safe)"),
)
"""The observation vector, slot by slot.

Written as data rather than as comments so that ``scripts/smoke_env.py`` can print the layout
alongside the measured values, and so the total is derived rather than asserted.

Three design notes.

The **look-aheads are expressed in the tip frame**, which makes the policy invariant to where
the phantom sits in the world. They are the reinforcement-learning analogue of the operator's
fluoroscopic view: without them a policy can only react to contact after it happens, which is
exactly the behaviour a safety constraint is meant to prevent.

The **roll angle is reported as (sin, cos)** rather than as an angle, so the +-10 turn range
carries no discontinuity for the policy to trip over.

The **contact forces are included on purpose**. An agent that cannot observe the
constraint-relevant quantity cannot satisfy the constraint, and a CMDP that hides its own
cost signal from the policy is asking for a controller with no way to close the loop.
"""

OBSERVATION_DIM = sum(width for _, width, _ in OBSERVATION_LAYOUT)
"""Total observation width. 38 at the current layout."""

LOOKAHEAD_DISTANCES = (0.005, 0.015, 0.030)
"""Look-ahead distances in metres, matching the three ``lookahead_*`` observation slots.

5, 15 and 30 mm span from just past the tip to about one arch radius ahead, which is roughly
the range a fluoroscopic view conveys.
"""


@configclass
class CatheterNavSceneCfg(InteractiveSceneCfg):
    """Scene: one phantom, one catheter and one contact sensor per environment.

    ``replicate_physics`` stays at its default ``True``, which is one of the main reasons the
    catheter is an articulation rather than a finite-element deformable: a deformable would
    force it off and make cloning expensive.
    """

    phantom = get_phantom_cfg()
    catheter = get_catheter_cfg()
    contact_sensor = get_contact_sensor_cfg()

    dome_light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.92, 0.95))


@configclass
class CatheterNavEnvCfg(DirectRLEnvCfg):
    """The Phase 1 catheter navigation task: traverse the aortic arch.

    Phase 1 deliberately ships **no reward**. ``_get_rewards`` returns zeros and
    ``tests/test_phase_scope.py`` enforces it. The environment, the observation, the
    termination conditions and the cost channel are the deliverable; the objective is a Phase
    2 decision that should be made against a characterised environment rather than ahead of
    one.
    """

    decimation = CONTROL_DECIMATION
    episode_length_s = EPISODE_LENGTH_S

    action_space = 2
    observation_space = OBSERVATION_DIM
    state_space = 0

    sim: SimulationCfg = SimulationCfg(
        dt=PHYSICS_DT,
        render_interval=CONTROL_DECIMATION,
        gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(
            # The catheter disables gravity per-body, so the scene value only affects
            # anything that might be added later.
            enable_external_forces_every_iteration=True,
        ),
    )

    # 16 environments is the declared default for an 8 GB card carrying 80 degrees of freedom
    # and a 13824-triangle static collider per environment. scripts/smoke_env.py measures the
    # actual throughput and peak VRAM so the number can be raised from data.
    scene: InteractiveSceneCfg = CatheterNavSceneCfg(num_envs=16, env_spacing=0.6)

    insertion_speed_max = INSERTION_SPEED_MAX
    """Action scale for slot 0, metres per second."""

    roll_rate_max = ROLL_RATE_MAX
    """Action scale for slot 1, radians per second."""

    lookahead_distances = LOOKAHEAD_DISTANCES
    """Look-ahead distances in metres."""

    cost = COST_SPEC
    """The constraint specification. Reported through ``extras``, never added to the reward."""

    goal_tolerance = 0.005
    """Distance from the goal counted as success, in metres.

    5 mm is roughly a third of the aortic root radius: close enough that a catheter tip is
    unambiguously at the sinotubular junction, loose enough that it does not demand
    sub-millimetre control the actuation cannot deliver.
    """

    initial_insertion_range = (0.0, 0.02)
    """Insertion at reset, sampled uniformly in metres.

    A small spread rather than a fixed zero so that episodes do not all begin from an
    identical state, which would let a policy memorise an open-loop trajectory.
    """

    catheter_radius = CATHETER_SPEC.outer_radius
    """Shaft outer radius, used for wall clearance."""

    def __post_init__(self) -> None:
        """Wire the viewer to the phantom and validate the derived sizes."""
        self.viewer.eye = (0.30, -0.35, 0.18)
        self.viewer.lookat = (0.0, 0.0, 0.08)
        if self.observation_space != OBSERVATION_DIM:
            raise ValueError(
                f"the observation width {self.observation_space} does not match the layout "
                f"total {OBSERVATION_DIM}"
            )
