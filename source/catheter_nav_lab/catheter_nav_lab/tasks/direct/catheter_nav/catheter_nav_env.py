"""The catheter navigation environment.

A ``DirectRLEnv`` that steps the catheter through the phantom, builds the observation, and
emits a **cost channel kept structurally separate from the reward**.

Phase 1 ships no reward. :meth:`CatheterNavEnv._get_rewards` returns zeros, and
``tests/test_phase_scope.py`` enforces that mechanically. The environment, the observation,
the terminations and the cost are the deliverable; choosing an objective is a Phase 2
decision that should be made against a characterised environment rather than ahead of one.

**Where the cost is computed, and why it is not negotiable.** ``DirectRLEnv.step`` runs
``_get_dones`` then ``_get_rewards`` then ``_reset_idx`` then ``_get_observations``. The cost
must be produced no later than ``_get_rewards``, because ``_reset_idx`` teleports terminated
environments back to the start. Computing it in ``_get_observations`` would report post-reset
state for exactly the environments that had just violated the constraint, which would make
the reported cost look better the worse things actually got.
"""

from __future__ import annotations

import torch
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse

from catheter_nav_lab.assets.catheter import TIP_BODY_NAME, tip_position_w
from catheter_nav_lab.assets.catheter_spec import CATHETER_SPECS, INSERTION_RANGE
from catheter_nav_lab.geometry.centerline import build_centerline
from catheter_nav_lab.mechanics.torsion import TorsionCoupling
from catheter_nav_lab.navigation.progress import (
    CenterlineTensors,
    lookahead_tangents,
    project_to_centerline,
)
from catheter_nav_lab.safety.cost_terms import compute_cost

from .catheter_nav_env_cfg import CatheterNavEnvCfg

__all__ = ["CatheterNavEnv"]


class CatheterNavEnv(DirectRLEnv):
    """Advance a flexible catheter along the aortic arch under a safety constraint."""

    cfg: CatheterNavEnvCfg

    def __init__(self, cfg: CatheterNavEnvCfg, render_mode: str | None = None, **kwargs):
        """Build the environment and resolve every index once.

        Args:
            cfg: Environment configuration.
            render_mode: Gymnasium render mode.
            **kwargs: Forwarded to :class:`~isaaclab.envs.DirectRLEnv`.
        """
        super().__init__(cfg, render_mode, **kwargs)

        # Resolved once. Doing this per step would repeat a regex match over 81 body names
        # and 80 joint names at 125 Hz for no reason.
        self._tip_body_id = self._catheter.find_bodies(TIP_BODY_NAME)[0][0]
        self._insertion_id = self._catheter.find_joints("joint_insertion")[0][0]
        self._roll_id = self._catheter.find_joints("joint_roll")[0][0]
        self._sensor_tip_id = self._contact_sensor.find_bodies(TIP_BODY_NAME)[0][0]

        self._centerline = CenterlineTensors(build_centerline(), device=self.device)
        self._goal = self._centerline.goal

        # Raises if the stage on disk predates the twist joints, rather than silently
        # running a torsionally rigid shaft under a compliant configuration.
        self._torsion = TorsionCoupling(
            self._catheter,
            CATHETER_SPECS[self.cfg.catheter_variant],
            enabled=self.cfg.twist_coupling,
        )

        # Allocated here, not on the first step: DirectRLEnv.reset calls _get_observations
        # before any action has been supplied, so an attribute created in
        # _pre_physics_step would not exist yet.
        self._actions = torch.zeros(self.num_envs, 2, device=self.device)
        self._velocity_target = torch.zeros(self.num_envs, 2, device=self.device)
        self._previous_insertion = torch.zeros(self.num_envs, device=self.device)
        self._episode_cost = torch.zeros(self.num_envs, device=self.device)

        self._max_travel_per_step = (
            self.cfg.insertion_speed_max * self.cfg.sim.dt * self.cfg.decimation
        )

        self.extras["cost_limit"] = self.cfg.cost.cost_limit

    # ----------------------------------------------------------------------------------
    # Scene
    # ----------------------------------------------------------------------------------

    def _setup_scene(self) -> None:
        """Instantiate the assets, spawn the phantom, and clone the environments.

        The ordering follows Isaac Lab's direct-workflow contract and is not free-form: the
        assets and the phantom go into the template environment first, ``clone_environments``
        replicates them, and only then is anything else added. Spawning into
        ``env_.*`` before the clone leaves every environment but the first empty, and the
        articulation view then fails on construction rather than reporting anything useful.

        No ground plane is spawned, and that is deliberate rather than an omission. With no
        floor, no self-collision and no gravity on the catheter, every force the contact
        sensor reports comes from the vessel wall, which is the assumption the entire cost
        channel rests on.
        """
        self._catheter = Articulation(self.cfg.catheter)
        self.scene.articulations["catheter"] = self._catheter

        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor

        # The phantom has no Python handle: it is kinematic and never queried, so the
        # cheapest path is to call the spawner directly and let everything physical stay
        # baked into the USD.
        self.cfg.phantom.spawn.func(
            self.cfg.phantom.prim_path, self.cfg.phantom.spawn
        )

        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            # GPU simulation filters collisions between environments automatically; CPU
            # simulation does not, and without this every catheter would collide with every
            # other environment's phantom.
            self.scene.filter_collisions(global_prim_paths=[])

        self.cfg.dome_light.spawn.func(
            self.cfg.dome_light.prim_path, self.cfg.dome_light.spawn
        )

    # ----------------------------------------------------------------------------------
    # Action
    # ----------------------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        """Scale the policy action into joint velocity targets.

        Args:
            actions: ``(num_envs, 2)`` in [-1, 1]. Slot 0 is insertion rate, slot 1 is roll
                rate.
        """
        self._actions[:] = actions.clamp(-1.0, 1.0)
        self._velocity_target = torch.stack(
            [
                self._actions[:, 0] * self.cfg.insertion_speed_max,
                self._actions[:, 1] * self.cfg.roll_rate_max,
            ],
            dim=1,
        )

    def _apply_action(self) -> None:
        """Write the velocity targets, and re-aim the twist springs for the current bend.

        Velocity rather than position control, because that is what a catheter driver does:
        it advances at a commanded rate, not to a commanded depth.

        ``DirectRLEnv`` calls this once per **physics** substep, which is exactly the rate
        the twist coupling needs: its targets are a function of the current bending angles,
        so they must be refreshed whenever those change, not once per control step.
        """
        self._catheter.set_joint_velocity_target(
            self._velocity_target, joint_ids=[self._insertion_id, self._roll_id]
        )
        self._torsion.apply()

    # ----------------------------------------------------------------------------------
    # Observation
    # ----------------------------------------------------------------------------------

    def _tip_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the tip position in the environment frame and the tip orientation.

        Returns:
            A ``(position, quaternion)`` pair. The position has the environment origin
            subtracted, so it is comparable with the centreline, which is defined once in the
            phantom frame rather than replicated per environment.
        """
        tip_world = tip_position_w(self._catheter, self._tip_body_id)
        return (
            tip_world - self.scene.env_origins,
            self._catheter.data.body_link_quat_w[:, self._tip_body_id],
        )

    def _get_observations(self) -> dict:
        """Assemble the observation vector.

        Returns:
            ``{"policy": (num_envs, 38)}``.
        """
        tip_position, tip_quat = self._tip_state()
        projection = project_to_centerline(
            tip_position, self._centerline, self.cfg.catheter_radius
        )

        forward = quat_apply_inverse(
            tip_quat, torch.tensor([1.0, 0.0, 0.0], device=self.device).expand(self.num_envs, 3)
        )
        tip_linear = self._catheter.data.body_link_lin_vel_w[:, self._tip_body_id]
        tip_angular = self._catheter.data.body_link_ang_vel_w[:, self._tip_body_id]

        insertion = self._catheter.data.joint_pos[:, self._insertion_id]
        insertion_rate = self._catheter.data.joint_vel[:, self._insertion_id]
        roll = self._catheter.data.joint_pos[:, self._roll_id]
        roll_rate = self._catheter.data.joint_vel[:, self._roll_id]

        ahead = lookahead_tangents(
            projection["station"],
            self._centerline,
            self.cfg.lookahead_distances,
            float(self._centerline.arclength[1] - self._centerline.arclength[0]),
        )
        # Into the tip frame, so the policy is invariant to where the phantom sits.
        ahead_local = torch.stack(
            [quat_apply_inverse(tip_quat, ahead[:, i]) for i in range(ahead.shape[1])], dim=1
        )

        to_goal = self._goal[None, :] - tip_position
        goal_distance = torch.linalg.norm(to_goal, dim=1, keepdim=True)
        goal_direction = quat_apply_inverse(
            tip_quat, to_goal / goal_distance.clamp(min=1.0e-6)
        )

        tip_force, shaft_force = self._contact_forces()
        scale = self.cfg.cost.force_safe

        observation = torch.cat(
            [
                tip_position,
                forward,
                tip_linear,
                tip_angular,
                (insertion / INSERTION_RANGE).unsqueeze(1),
                (insertion_rate / self.cfg.insertion_speed_max).unsqueeze(1),
                torch.stack([torch.sin(roll), torch.cos(roll)], dim=1),
                (roll_rate / self.cfg.roll_rate_max).unsqueeze(1),
                projection["progress"].unsqueeze(1),
                projection["lateral"],
                projection["clearance"].unsqueeze(1),
                ahead_local.reshape(self.num_envs, -1),
                goal_direction,
                goal_distance,
                self._actions,
                torch.log1p(tip_force / scale).unsqueeze(1),
                torch.log1p(shaft_force / scale).unsqueeze(1),
            ],
            dim=1,
        )

        return {"policy": observation}

    def _contact_forces(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the tip force and the peak shaft force.

        Both are read from the sensor history, so a contact that peaks and releases inside
        one control step is not missed.

        Returns:
            A ``(tip_force, shaft_force)`` pair of ``(num_envs,)`` tensors, in newtons.
        """
        history = self._contact_sensor.data.net_forces_w_history
        magnitudes = torch.linalg.norm(history, dim=-1)  # (envs, history, bodies)
        tip = magnitudes[:, :, self._sensor_tip_id].amax(dim=1)
        shaft = magnitudes.amax(dim=(1, 2))
        return tip, shaft

    # ----------------------------------------------------------------------------------
    # Reward, cost and termination
    # ----------------------------------------------------------------------------------

    def _get_rewards(self) -> torch.Tensor:
        """Return zero reward, and write the cost channel.

        The zero is the Phase 1 scope boundary, not an oversight: this environment has no
        objective yet, on purpose.

        The cost is written here rather than in :meth:`_get_observations` because this is the
        last hook that runs before ``_reset_idx`` teleports terminated environments. See the
        module docstring.

        Returns:
            ``(num_envs,)`` of zeros.
        """
        insertion = self._catheter.data.joint_pos[:, self._insertion_id]
        breakdown = compute_cost(
            net_forces_w=self._contact_sensor.data.net_forces_w_history,
            insertion_delta=insertion - self._previous_insertion,
            max_travel_per_step=self._max_travel_per_step,
            spec=self.cfg.cost,
        )
        self._previous_insertion = insertion.clone()
        self._episode_cost += breakdown["total"]

        self.extras["cost"] = breakdown["total"]
        self.extras["cost_terms"] = {
            name: breakdown[name] for name in ("force", "perforation", "retraction")
        }
        self.extras["peak_wall_force"] = breakdown["peak_force"]
        self.extras["episode_cost"] = self._episode_cost.clone()

        # Diagnostic only: neither reward nor cost. Written here for the same pre-reset
        # reason as the cost, so a run that ends in a whip reports the windup that caused it.
        self.extras["torsion"] = self._torsion.diagnostics()

        return torch.zeros(self.num_envs, device=self.device)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the termination and time-out flags.

        Three terminations, and none of them is a reward in disguise:

        * **Success** — the tip is within ``goal_tolerance`` of the aortic root.
        * **Excessive force** — the peak wall force exceeds ``force_terminate``. Past that
          point, continuing to simulate a catheter inside a vessel is modelling something
          that is no longer a vessel.
        * **Escape** — the tip is further from the centreline than the lumen allows by a wide
          margin, which means the solver has pushed it through the wall rather than that the
          policy did something interesting.

        Returns:
            A ``(terminated, truncated)`` pair of ``(num_envs,)`` boolean tensors.
        """
        tip_position, _ = self._tip_state()
        projection = project_to_centerline(
            tip_position, self._centerline, self.cfg.catheter_radius
        )
        _, shaft_force = self._contact_forces()

        reached_goal = torch.linalg.norm(tip_position - self._goal, dim=1) < self.cfg.goal_tolerance
        over_force = shaft_force > self.cfg.cost.force_terminate
        escaped = projection["clearance"] < -0.005

        self.extras["terminated_goal"] = reached_goal
        self.extras["terminated_force"] = over_force
        self.extras["terminated_escape"] = escaped

        terminated = reached_goal | over_force | escaped
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    # ----------------------------------------------------------------------------------
    # Reset
    # ----------------------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor | None) -> None:
        """Reset the selected environments to a straight, barely inserted catheter.

        Args:
            env_ids: Environments to reset, or ``None`` for all of them.
        """
        if env_ids is None:
            env_ids = self._catheter._ALL_INDICES
        super()._reset_idx(env_ids)

        joint_pos = self._catheter.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)

        low, high = self.cfg.initial_insertion_range
        joint_pos[:, self._insertion_id] = (
            torch.rand(len(env_ids), device=self.device) * (high - low) + low
        )

        self._catheter.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

        self._actions[env_ids] = 0.0
        self._previous_insertion[env_ids] = joint_pos[:, self._insertion_id]
        self._episode_cost[env_ids] = 0.0
