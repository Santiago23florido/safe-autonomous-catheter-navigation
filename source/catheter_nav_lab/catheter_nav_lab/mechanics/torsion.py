"""Discrete-elastic-rod twist on a chain of revolute joints.

Tier 2: ``torch`` only. Nothing here imports Isaac Lab; :class:`TorsionCoupling` talks to the
articulation through four duck-typed members (``joint_names``, ``data.joint_pos``,
``set_joint_position_target`` and ``set_joint_effort_target``), so the whole module is unit
tested without a simulator.

**The problem this solves.** Every interior node of the catheter is three coincident
revolute joints applied in the order pitch ``a`` (about +Y), yaw ``b`` (about +Z) and twist
``t`` (about +X of the bent frame, the child link's own axis)::

    R_node = Ry(a) Rz(b) Rx(t)

The pitch/yaw pair is a universal (Cardan) joint, and ``Ry(a) Rz(b)`` is **not** a pure
bend. Decompose it into a swing (a rotation about an axis perpendicular to the shaft, which
is exactly the discrete parallel transport ``P_i`` of Bergou et al. 2008, section 4.2.2) and
a twist about the child's axis::

    q_y(a) q_z(b) = q_swing  q_x(tau),   tau(a, b) = 2 atan2(sin(a/2) sin(b/2),
                                                         cos(a/2) cos(b/2))

So the physical twist at the node — the angle between the child's material frame and the
parent's material frame parallel-transported onto it, Bergou's ``m_i`` — is

    m = t + tau(a, b)

not ``t``. Three consequences follow, and this module handles each:

1. **The spring must act on m.** The elastic energy is ``E = 1/2 k_t m^2``. An implicit PD
   on the twist joint holding a zero target would instead store ``1/2 k_t t^2`` and, when a
   bent shaft spins, would turn the Cardan offset into a cogging torque of up to
   ``k_t beta^2 / 4`` per node. Setting the target to ``-tau(a, b)`` every physics step
   makes the stiff part of the spring act on ``m`` and keeps it implicit, which is what
   keeps it stable at ``omega dt ~ 1``.
2. **The coupling is part of the physics, not a correction to hide.** ``E`` depends on ``a``
   and ``b`` through ``tau``, so the generalised forces on the bending joints include
   ``-k_t m d(tau)/da`` and ``-k_t m d(tau)/db``. Omitting them leaves a non-conservative
   force field. They are applied as feed-forward joint efforts; they are small (``~ b/2`` and
   ``a/2`` times the twist torque), so applying them explicitly is stable.
3. **The torsionally rigid chain has the same offset with nowhere to put it.** With no twist
   joint, ``m = tau(a, b)`` at every node, and the tip spins relative to the commanded roll
   by ``sum_i tau(a_i, b_i)``. That is the Cardan error of the Phase 1 model, and
   :func:`shaft_twist` measures it from joint positions alone.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import torch

from ..assets.catheter_spec import CatheterSpec
from ..assets.catheter_urdf import bend_joint_names, twist_joint_names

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


# --------------------------------------------------------------------------------------
# Closed-form kinematics of one node
# --------------------------------------------------------------------------------------


def ujoint_twist(pitch: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Return the intrinsic twist ``tau(a, b)`` of a pitch-then-yaw universal joint.

    The twist about the child's axis left over after removing the swing (the parallel
    transport) from ``Ry(a) Rz(b)``. For small angles ``tau ~ a b / 2``; it vanishes when
    either joint is at zero, which is why a chain bending in a principal plane hides it.

    Args:
        pitch: Pitch joint angle ``a`` in radians, any shape.
        yaw: Yaw joint angle ``b`` in radians, broadcastable against ``pitch``.

    Returns:
        ``tau`` in radians, in ``(-pi, pi)``.
    """
    half_a, half_b = 0.5 * pitch, 0.5 * yaw
    return 2.0 * torch.atan2(
        torch.sin(half_a) * torch.sin(half_b), torch.cos(half_a) * torch.cos(half_b)
    )


def ujoint_twist_gradient(
    pitch: torch.Tensor, yaw: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(d tau / d a, d tau / d b)`` in closed form.

    With ``s = sin``, ``c = cos`` of the half angles and
    ``D = c_a^2 c_b^2 + s_a^2 s_b^2``::

        d tau / d a = s_b c_b / D,      d tau / d b = s_a c_a / D

    ``D`` is bounded away from zero whenever ``|a|, |b| < pi``, which the 60 degree bending
    limits guarantee with a wide margin (``D >= 0.5`` there).

    Args:
        pitch: Pitch joint angle ``a`` in radians.
        yaw: Yaw joint angle ``b`` in radians.

    Returns:
        The two partial derivatives, each shaped like the broadcast of the inputs.
    """
    s_a, c_a = torch.sin(0.5 * pitch), torch.cos(0.5 * pitch)
    s_b, c_b = torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)
    denominator = (c_a * c_b) ** 2 + (s_a * s_b) ** 2
    return s_b * c_b / denominator, s_a * c_a / denominator


def quat_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Hamilton product of ``(w, x, y, z)`` quaternions, batched over leading dimensions.

    Args:
        left: ``(..., 4)``.
        right: ``(..., 4)``.

    Returns:
        ``left * right``, ``(..., 4)``.
    """
    w1, x1, y1, z1 = left.unbind(-1)
    w2, x2, y2, z2 = right.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def node_quaternion(
    pitch: torch.Tensor, yaw: torch.Tensor, twist: torch.Tensor | None = None
) -> torch.Tensor:
    """Return the relative rotation ``Ry(a) Rz(b) Rx(t)`` of one node as a quaternion.

    This is the convention the URDF generator emits (pitch, then yaw, then twist, each about
    the axis of the frame the previous joint produced) and that
    ``scripts/validate_torsion.py`` checks against the body poses PhysX actually reports.

    Args:
        pitch: ``a`` in radians.
        yaw: ``b`` in radians.
        twist: ``t`` in radians, or ``None`` for a node with no twist joint.

    Returns:
        ``(..., 4)`` unit quaternions in ``(w, x, y, z)`` order.
    """
    zeros = torch.zeros_like(pitch)
    q_y = torch.stack([torch.cos(0.5 * pitch), zeros, torch.sin(0.5 * pitch), zeros], dim=-1)
    q_z = torch.stack([torch.cos(0.5 * yaw), zeros, zeros, torch.sin(0.5 * yaw)], dim=-1)
    quaternion = quat_multiply(q_y, q_z)
    if twist is not None:
        q_x = torch.stack([torch.cos(0.5 * twist), torch.sin(0.5 * twist), zeros, zeros], dim=-1)
        quaternion = quat_multiply(quaternion, q_x)
    return quaternion


def swing_twist_angle(quaternion: torch.Tensor) -> torch.Tensor:
    """Return the twist angle about +X in the swing-twist decomposition ``q = swing twist``.

    The twist component is the normalised projection ``(w, x, 0, 0)``; its angle is
    ``2 atan2(x, w)``, wrapped into ``(-pi, pi]``. Applied to the relative rotation between
    two adjacent links this is the discrete-elastic-rod twist ``m_i``, independent of any
    joint parameterisation, which is what makes it the reference the tests and the
    simulator check are measured against.

    Args:
        quaternion: ``(..., 4)`` in ``(w, x, y, z)`` order.

    Returns:
        The twist angle in radians.
    """
    angle = 2.0 * torch.atan2(quaternion[..., 1], quaternion[..., 0])
    return torch.remainder(angle + torch.pi, 2.0 * torch.pi) - torch.pi


# --------------------------------------------------------------------------------------
# Energy, forces and diagnostics over a whole shaft
# --------------------------------------------------------------------------------------


def node_twist(pitch: torch.Tensor, yaw: torch.Tensor, twist: torch.Tensor | None) -> torch.Tensor:
    """Return the discrete-elastic-rod twist ``m_i = t_i + tau(a_i, b_i)`` at every node.

    Args:
        pitch: ``(..., nodes)`` pitch angles.
        yaw: ``(..., nodes)`` yaw angles.
        twist: ``(..., nodes)`` twist joint angles, or ``None`` for a rigid chain.

    Returns:
        ``(..., nodes)`` twists in radians.
    """
    tau = ujoint_twist(pitch, yaw)
    return tau if twist is None else twist + tau


def shaft_twist(
    pitch: torch.Tensor, yaw: torch.Tensor, twist: torch.Tensor | None = None
) -> torch.Tensor:
    """Return the total twist of the shaft, ``sum_i m_i``, per environment.

    This is ``theta^n - theta^0`` in Bergou's notation: how far the tip's material frame has
    rotated about the tangent relative to the proximal frame carried along the centreline
    without twisting. For the compliant shaft it is the elastic **windup**; for the rigid
    Phase 1 chain it is the **Cardan error**, the amount by which the tip spin differs from
    the commanded roll purely through the universal-joint kinematics.

    Args:
        pitch: ``(..., nodes)`` pitch angles.
        yaw: ``(..., nodes)`` yaw angles.
        twist: ``(..., nodes)`` twist joint angles, or ``None`` for a rigid chain.

    Returns:
        ``(...)`` total twist in radians.
    """
    return node_twist(pitch, yaw, twist).sum(dim=-1)


def twist_energy(
    pitch: torch.Tensor, yaw: torch.Tensor, twist: torch.Tensor, stiffness: float
) -> torch.Tensor:
    """Return the stored twisting energy ``sum_i k_t m_i^2 / 2``, per environment.

    Bergou et al. (2008) write the same energy as ``sum_i beta m_i^2 / lbar_i``; with equal
    links ``lbar_i = 2 L`` and ``beta / L = k_t``, the two agree term by term.

    Args:
        pitch: ``(..., nodes)`` pitch angles.
        yaw: ``(..., nodes)`` yaw angles.
        twist: ``(..., nodes)`` twist joint angles.
        stiffness: ``k_t`` in N.m/rad.

    Returns:
        ``(...)`` energy in joules.
    """
    return 0.5 * stiffness * node_twist(pitch, yaw, twist).square().sum(dim=-1)


def coupling_efforts(
    pitch: torch.Tensor, yaw: torch.Tensor, twist: torch.Tensor, stiffness: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the bend-twist coupling efforts on the pitch and yaw joints.

    ``Q_a = -dE/da = -k_t m d(tau)/da`` and likewise for ``b``. The twist joint's own
    generalised force, ``-k_t m``, is produced implicitly by PhysX from the target set by
    :class:`TorsionCoupling`; these two are what remains for the energy to be conservative.

    Args:
        pitch: ``(..., nodes)`` pitch angles.
        yaw: ``(..., nodes)`` yaw angles.
        twist: ``(..., nodes)`` twist joint angles.
        stiffness: ``k_t`` in N.m/rad.

    Returns:
        A ``(pitch_effort, yaw_effort)`` pair in N.m, each ``(..., nodes)``.
    """
    moment = stiffness * node_twist(pitch, yaw, twist)
    d_pitch, d_yaw = ujoint_twist_gradient(pitch, yaw)
    return -moment * d_pitch, -moment * d_yaw


# --------------------------------------------------------------------------------------
# The articulation-facing driver
# --------------------------------------------------------------------------------------


class _ArticulationData(Protocol):
    joint_pos: torch.Tensor


class _Articulation(Protocol):
    """The four members of ``isaaclab.assets.Articulation`` this module uses."""

    joint_names: Sequence[str]
    data: _ArticulationData

    def set_joint_position_target(self, target: torch.Tensor, joint_ids=None) -> None: ...

    def set_joint_effort_target(self, target: torch.Tensor, joint_ids=None) -> None: ...


class TorsionCoupling:
    """Make the twist springs act on the discrete-elastic-rod twist, every physics step.

    Resolves the pitch, yaw and twist joint indices once, by name, node by node. Then, on
    each :meth:`apply`:

    * sets each twist joint's position target to ``-tau(a, b)``, so the implicit spring
      ``k_t (target - t)`` equals ``-k_t m``;
    * sets each bending joint's feed-forward effort to the coupling term from
      :func:`coupling_efforts`, so the total force field is the gradient of
      ``E = sum 1/2 k a^2 + 1/2 k b^2 + 1/2 k_t m^2``.

    On a torsionally rigid chain :meth:`apply` is a no-op and only :meth:`diagnostics` does
    anything, which is what lets one environment class run both variants for an ablation.

    Call :meth:`apply` before ``write_data_to_sim`` in every physics substep, not once per
    control step: the target is a function of the current bend, and a target four substeps
    stale is a spring acting on the wrong quantity for most of a control period.

    Args:
        articulation: An initialised articulation, or anything with the members above.
        spec: The catheter the articulation was generated from. Its joint names and its
            ``twist_stiffness`` are used, so they cannot drift from the asset's.
        enabled: ``False`` leaves the twist springs on the raw joint coordinate (target 0),
            which is the uncorrected ablation, and adds no coupling effort.

    Raises:
        ValueError: If the articulation's joints do not match ``spec`` — most often a stage
            generated before the torsion revision, which has no twist joints.
    """

    def __init__(
        self, articulation: _Articulation, spec: CatheterSpec, enabled: bool = True
    ) -> None:
        self._articulation = articulation
        self.compliant = spec.torsional_compliance
        self.twist_stiffness = spec.twist_stiffness
        self.enabled = bool(enabled)
        self.node_count = spec.segment_count - 1

        names = list(articulation.joint_names)
        pitch_names, yaw_names = bend_joint_names(spec)
        twist_names = twist_joint_names(spec)
        expected = set(pitch_names) | set(yaw_names) | set(twist_names)
        missing = sorted(expected - set(names))
        unexpected = sorted(
            name for name in names if name.startswith("joint_twist_") and name not in expected
        )
        if missing or unexpected:
            raise ValueError(
                f"the articulation does not match catheter spec '{spec.name}': "
                f"missing {missing[:3]}{'...' if len(missing) > 3 else ''}, "
                f"unexpected {unexpected[:3]}{'...' if len(unexpected) > 3 else ''}. "
                "A stage generated before the torsion revision has no twist joints; "
                "rebuild it with: python scripts/build_catheter.py --force"
            )

        self.pitch_ids = [names.index(name) for name in pitch_names]
        self.yaw_ids = [names.index(name) for name in yaw_names]
        self.twist_ids = [names.index(name) for name in twist_names]

    def _angles(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        joint_pos = self._articulation.data.joint_pos
        pitch = joint_pos[:, self.pitch_ids]
        yaw = joint_pos[:, self.yaw_ids]
        twist = joint_pos[:, self.twist_ids] if self.compliant else None
        return pitch, yaw, twist

    def apply(self) -> None:
        """Write the twist targets and the coupling efforts for the current state."""
        if not (self.compliant and self.enabled):
            return
        pitch, yaw, twist = self._angles()
        self._articulation.set_joint_position_target(
            -ujoint_twist(pitch, yaw), joint_ids=self.twist_ids
        )
        pitch_effort, yaw_effort = coupling_efforts(pitch, yaw, twist, self.twist_stiffness)
        self._articulation.set_joint_effort_target(pitch_effort, joint_ids=self.pitch_ids)
        self._articulation.set_joint_effort_target(yaw_effort, joint_ids=self.yaw_ids)

    def diagnostics(self) -> dict[str, torch.Tensor]:
        """Return the torsional state of every environment.

        Returns:
            ``shaft_twist``: total twist ``sum m_i`` in radians (windup, or the Cardan error
            on a rigid chain); ``peak_node_twist``: ``max |m_i|`` in radians;
            ``twist_energy``: stored elastic energy in joules, zero on a rigid chain, whose
            Cardan error stores none.
        """
        pitch, yaw, twist = self._angles()
        per_node = node_twist(pitch, yaw, twist)
        energy = (
            0.5 * self.twist_stiffness * per_node.square().sum(dim=-1)
            if self.compliant
            else torch.zeros(per_node.shape[0], device=per_node.device, dtype=per_node.dtype)
        )
        return {
            "shaft_twist": per_node.sum(dim=-1),
            "peak_node_twist": per_node.abs().amax(dim=-1),
            "twist_energy": energy,
        }
