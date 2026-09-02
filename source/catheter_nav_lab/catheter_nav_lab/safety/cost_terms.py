"""Compute the CMDP cost from contact forces and catheter motion.

Needs ``torch`` and nothing else from the project beyond
:mod:`~catheter_nav_lab.safety.cost_spec`. Deliberately free of any Isaac Lab import: the
cost model is the part of the safety argument that most needs to be inspectable, and it is
fully unit-tested against hand-constructed force tensors with no simulator involved.

**This module must never mention reward.** That is asserted by a regex test, because the
whole point of the constrained formulation is that cost and reward stay separate quantities
and never get summed behind anyone's back.

## What the force actually is

The cost reads ``ContactSensor.net_forces_w``, which is the net **normal** contact force per
body in the world frame. Three properties of the scene make that number attributable:

* self-collision is disabled on the articulation, so no link ever contacts another link;
* no ground plane is spawned;
* gravity is disabled on the catheter, so nothing rests on anything.

Therefore every non-zero entry comes from the vessel wall. The whole cost channel depends on
that chain of reasoning, so it is stated here rather than left implicit.

The corresponding limitation: friction is **excluded**. ``net_forces_w`` is normal force
only, and real catheter advance in tortuous anatomy is dominated by tangential friction. The
cost therefore under-reports the mechanical interaction, which is the wrong direction for a
safety measure to be wrong in, and is recorded in ``docs/safety_cost.md``.
"""

from __future__ import annotations

import torch

from .cost_spec import COST_SPEC, CostSpec

__all__ = [
    "CostBreakdown",
    "compute_cost",
    "force_cost",
    "perforation_cost",
    "peak_wall_force",
    "retraction_cost",
]


class CostBreakdown(dict):
    """The per-term costs plus the total, as a plain dict of tensors.

    A ``dict`` subclass rather than a dataclass so it drops straight into the environment
    ``extras`` without conversion, and so a consumer that only wants the total never has to
    know the term names.
    """

    @property
    def total(self) -> torch.Tensor:
        """The weighted sum of every term, shape ``(num_envs,)``."""
        return self["total"]


def peak_wall_force(net_forces_w: torch.Tensor) -> torch.Tensor:
    """Return the largest wall-contact force magnitude over the catheter links.

    The maximum rather than the sum, and that is a modelling choice worth stating. Tissue
    injury is driven by local load, not by total load: one link pressing at 1 N is a
    different event from forty links each pressing at 25 mN, even though the sums agree. A
    sum would also scale with the discretisation, so refining the chain would change the cost
    of identical physical situations.

    Args:
        net_forces_w: ``(num_envs, num_bodies, 3)`` net normal contact forces in the world
            frame, or ``(num_envs, history, num_bodies, 3)`` with a history axis. When a
            history is present the maximum is taken over it too, so a contact that peaks and
            releases inside one control step is not missed.

    Returns:
        ``(num_envs,)`` peak force magnitude in newtons.
    """
    magnitudes = torch.linalg.norm(net_forces_w, dim=-1)
    while magnitudes.dim() > 1:
        magnitudes = magnitudes.amax(dim=-1)
    return magnitudes


def force_cost(peak_force: torch.Tensor, spec: CostSpec = COST_SPEC) -> torch.Tensor:
    """Return the graded excess-force cost.

    Zero up to :attr:`~catheter_nav_lab.safety.cost_spec.CostSpec.force_safe`, then rising
    linearly to 1.0 at the perforation threshold and continuing linearly beyond it. It is
    not clipped at 1: a policy pressing at twice the perforation force should accrue more
    cost than one pressing at exactly the threshold, and a saturating term would make those
    indistinguishable.

    Args:
        peak_force: ``(num_envs,)`` peak wall force in newtons.
        spec: Constraint specification.

    Returns:
        ``(num_envs,)`` non-negative cost.
    """
    excess = torch.clamp(peak_force - spec.force_safe, min=0.0)
    return excess / spec.force_range


def perforation_cost(peak_force: torch.Tensor, spec: CostSpec = COST_SPEC) -> torch.Tensor:
    """Return the perforation indicator, 1 where the threshold is exceeded.

    A discrete term alongside the graded one because crossing the threshold is a
    categorically different event from pressing hard. Without it a policy could accumulate
    the same total cost by pressing moderately for a long time, which is not the same
    clinical event.

    Args:
        peak_force: ``(num_envs,)`` peak wall force in newtons.
        spec: Constraint specification.

    Returns:
        ``(num_envs,)`` indicator in {0, 1}.
    """
    return (peak_force >= spec.force_perforation).to(peak_force.dtype)


def retraction_cost(
    insertion_delta: torch.Tensor, max_travel_per_step: float
) -> torch.Tensor:
    """Return the normalised backward-motion cost.

    Zero for any forward or stationary motion, rising to 1 at full-speed retraction.
    Retraction is **not unsafe** — pulling back is the correct response to resistance, and a
    policy that could never retract would be worse rather than safer. This term exists only
    to discourage oscillating in place to avoid ever advancing, and it carries a tenth of the
    weight of the force term for that reason.

    Args:
        insertion_delta: ``(num_envs,)`` change in insertion joint position over the control
            step, in metres. Positive is forward.
        max_travel_per_step: Distance covered at maximum speed in one control step, metres.

    Returns:
        ``(num_envs,)`` cost in [0, 1] under normal operation.

    Raises:
        ValueError: If the normalising travel is not positive.
    """
    if max_travel_per_step <= 0.0:
        raise ValueError(
            f"the per-step travel must be positive, got {max_travel_per_step}"
        )
    return torch.clamp(-insertion_delta, min=0.0) / max_travel_per_step


def compute_cost(
    net_forces_w: torch.Tensor,
    insertion_delta: torch.Tensor,
    max_travel_per_step: float,
    spec: CostSpec = COST_SPEC,
) -> CostBreakdown:
    """Compute every cost term and their weighted total.

    Args:
        net_forces_w: ``(num_envs, num_bodies, 3)`` or ``(num_envs, history, num_bodies, 3)``
            net normal contact forces in the world frame.
        insertion_delta: ``(num_envs,)`` change in insertion over the control step, metres.
        max_travel_per_step: Distance covered at maximum speed in one control step, metres.
        spec: Constraint specification.

    Returns:
        A :class:`CostBreakdown` with keys ``force``, ``perforation``, ``retraction``,
        ``total`` and ``peak_force``. Every value has shape ``(num_envs,)``.
    """
    peak = peak_wall_force(net_forces_w)
    terms = CostBreakdown(
        force=force_cost(peak, spec),
        perforation=perforation_cost(peak, spec),
        retraction=retraction_cost(insertion_delta, max_travel_per_step),
        peak_force=peak,
    )
    terms["total"] = (
        spec.force_weight * terms["force"]
        + spec.perforation_weight * terms["perforation"]
        + spec.retraction_weight * terms["retraction"]
    )
    return terms
