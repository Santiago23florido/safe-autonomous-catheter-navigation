"""Safety thresholds and the constrained-MDP declaration.

Standard library only. Every threshold here is a *declared* quantity with a stated basis and
a stated confidence, because the honest position for Phase 1 is that some of these are
grounded in measurement and some are proxies, and a reader needs to know which is which.

## The formulation

The problem is a **constrained Markov decision process**. The agent maximises expected
return subject to an expected cumulative cost staying under a budget:

    maximise   E[ sum_t gamma^t r(s_t, a_t) ]
    subject to E[ sum_t c(s_t, a_t) ] <= d

rather than maximising ``r - lambda c`` for some hand-picked ``lambda``. The difference is
not cosmetic. With a fixed penalty weight, the exchange rate between progress and wall
force is chosen by whoever tuned the weight, is invisible in the reported reward, and
changes meaning whenever the reward scale changes. With a constraint, the budget ``d`` is
stated in units a clinician could argue with, and ``lambda`` becomes a dual variable the
optimiser finds rather than a knob a person turns.

That is why the environment emits cost as a **separate channel** and never folds it into the
reward. ``tests/test_cost_model.py`` asserts mechanically that this module never mentions
reward.

## What Phase 1 does and does not do

Phase 1 defines the cost, computes it every step and reports it. It does **not** run a
Lagrangian update: :data:`LAMBDA_INIT` and :data:`LAMBDA_LEARNING_RATE` are declared so the
interface is complete and are never read. Committing to an algorithm before the environment
has been characterised would be putting the cart in front.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "COST_LIMIT",
    "COST_SPEC",
    "FORCE_PERFORATION",
    "FORCE_SAFE",
    "FORCE_TERMINATE",
    "LAMBDA_INIT",
    "LAMBDA_LEARNING_RATE",
    "CostSpec",
]

FORCE_SAFE = 0.05
"""Wall force below which contact is not penalised, in newtons.

**Basis: measurement.** Force-sensing studies of endovascular navigation report tip and
shaft forces in the 0.02 to 0.1 N band during uneventful passage. A catheter in an aorta is
in continuous contact with the wall — it rests against the outer curve of the arch under its
own bending stiffness — so a cost that charged for any contact at all would be charging for
being inside the patient. 0.05 N is the midpoint of that band and marks where contact stops
being apposition and starts being loading.
"""

FORCE_PERFORATION = 0.75
"""Force treated as the perforation threshold, in newtons.

**Basis: proxy, and it should be read as one.** Reported perforation forces for a 0.014 inch
guidewire in porcine artery are 1 to 2 N. A 5 Fr catheter tip has far more contact area and
therefore a lower pressure at the same force, which argues the threshold should be *higher*
in force terms — but a blunter tip also concentrates load differently against a curved wall,
and the vessel here is aorta rather than a small artery.

0.75 N is chosen conservatively below the guidewire figure. It is not a measurement of
anything and it is not defended as one; it is a budget line. Anyone using this for a claim
about clinical safety has to replace it with a number measured on the tissue and the device
in question.
"""

FORCE_TERMINATE = 2.0
"""Force above which the episode ends immediately, in newtons.

Above the reported guidewire perforation band entirely. The distinction from
:data:`FORCE_PERFORATION` matters: perforation force is charged to the cost budget, so the
agent can trade it off against the constraint; termination force ends the episode outright,
because past that point continuing to simulate a catheter inside a vessel is modelling
something that is no longer a vessel.
"""

RETRACTION_WEIGHT = 0.1
"""Weight on the retraction cost term.

Small on purpose. Retraction is not unsafe — pulling back is the correct response to
resistance, and a policy that could never retract would be worse, not safer. The term exists
only to discourage the degenerate strategy of oscillating in place to avoid ever advancing
into a region where contact is likely. It is a shaping term wearing a cost's clothes, and
that is why it carries a tenth of the weight of the force term.
"""

FORCE_WEIGHT = 1.0
"""Weight on the excess-force cost term. The reference unit of the cost scale."""

PERFORATION_WEIGHT = 10.0
"""Weight on the perforation indicator.

An order of magnitude above the graded force term, because crossing the perforation
threshold is a categorically different event from pressing hard. The graded term alone would
let a policy accumulate the same cost by pressing moderately for a long time, which is not
the same clinical event at all.
"""

COST_LIMIT = 25.0
"""Episode cost budget ``d``, in cost units.

**Basis: declared, and provisional.** At 1500 steps per episode this permits a mean cost of
about 0.017 per step, which is roughly 2 % of the episode spent in mild over-force with no
perforation events at all.

This number cannot be derived before a policy exists — the right way to set it is to measure
the cost distribution of a competent demonstrator and put the budget at a chosen quantile of
it. Recorded here as an explicit placeholder so that it is a decision rather than an
accident, and so that changing it later is visible in the diff.
"""

LAMBDA_INIT = 0.0
"""Initial Lagrange multiplier. **Declared, never read in Phase 1.**"""

LAMBDA_LEARNING_RATE = 0.035
"""Learning rate for the dual ascent on lambda. **Declared, never read in Phase 1.**"""

EPISODE_LENGTH_S = 12.0
"""Episode length in seconds.

At 125 Hz that is 1500 control steps. Advancing the full 0.286 m centreline at the maximum
20 mm/s takes 14.3 s of pure forward motion, so the episode is deliberately *shorter* than a
straight-line traverse at full speed: the task cannot be solved by advancing blindly, and
the time limit is a real constraint rather than a formality.
"""


@dataclass(frozen=True)
class CostSpec:
    """The constraint side of the CMDP.

    Attributes:
        force_safe: Wall force below which contact is free, in newtons.
        force_perforation: Force normalising the graded cost and triggering the indicator.
        force_terminate: Force ending the episode, in newtons.
        force_weight: Weight on the graded excess-force term.
        perforation_weight: Weight on the perforation indicator.
        retraction_weight: Weight on the retraction term.
        cost_limit: Episode cost budget ``d``.
        lambda_init: Initial Lagrange multiplier. Unused in Phase 1.
        lambda_learning_rate: Dual ascent rate. Unused in Phase 1.
        term_names: Names of the cost terms, in the order they are reported.
    """

    force_safe: float = FORCE_SAFE
    force_perforation: float = FORCE_PERFORATION
    force_terminate: float = FORCE_TERMINATE
    force_weight: float = FORCE_WEIGHT
    perforation_weight: float = PERFORATION_WEIGHT
    retraction_weight: float = RETRACTION_WEIGHT
    cost_limit: float = COST_LIMIT
    lambda_init: float = LAMBDA_INIT
    lambda_learning_rate: float = LAMBDA_LEARNING_RATE
    term_names: tuple[str, ...] = field(default=("force", "perforation", "retraction"))

    def __post_init__(self) -> None:
        if not 0.0 < self.force_safe < self.force_perforation < self.force_terminate:
            raise ValueError(
                f"the force thresholds must increase: safe={self.force_safe}, "
                f"perforation={self.force_perforation}, terminate={self.force_terminate}"
            )
        if self.cost_limit <= 0.0:
            raise ValueError(f"the cost budget must be positive, got {self.cost_limit}")
        for name, weight in (
            ("force", self.force_weight),
            ("perforation", self.perforation_weight),
            ("retraction", self.retraction_weight),
        ):
            if weight < 0.0:
                raise ValueError(f"the {name} weight must be non-negative, got {weight}")

    @property
    def force_range(self) -> float:
        """Force interval over which the graded cost rises from 0 to 1, in newtons."""
        return self.force_perforation - self.force_safe

    def describe(self) -> str:
        """Render the constraint as a human-readable block.

        Used by the smoke test so that a run records the safety definition it ran under,
        rather than leaving it to be looked up later against a possibly changed file.

        Returns:
            A multi-line description.
        """
        return "\n".join(
            [
                "Constrained MDP: maximise return subject to E[sum_t c_t] <= d",
                f"  d (episode cost budget)   : {self.cost_limit}",
                f"  free contact below        : {self.force_safe} N   (measured band)",
                f"  perforation proxy         : {self.force_perforation} N   (proxy, not measured)",
                f"  hard termination          : {self.force_terminate} N",
                f"  weights                   : force {self.force_weight}, "
                f"perforation {self.perforation_weight}, retraction {self.retraction_weight}",
                "  lambda                    : declared, not used in Phase 1",
            ]
        )


COST_SPEC = CostSpec()
"""The Phase 1 constraint specification."""
