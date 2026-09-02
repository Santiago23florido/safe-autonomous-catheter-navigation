"""The CMDP cost model, tested against hand-built force tensors.

No simulator anywhere. The cost is the part of the safety argument that most needs to be
inspectable, so it is exercised against tensors written by hand where the right answer is
known by construction rather than by running physics.

The last test in this file is structural rather than numerical: it asserts by regex that the
cost module never mentions reward. That is the constrained formulation expressed as a check
a person cannot forget to run.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.safety import cost_spec as cspec  # noqa: E402
from catheter_nav_lab.safety import cost_terms as cterms  # noqa: E402

SPEC = cspec.COST_SPEC
TRAVEL = 1.6e-4
"""Distance covered at maximum insertion speed in one control step, in metres.

``V_MAX * dt * decimation = 0.020 * 0.002 * 4``. Used to normalise the retraction term.
"""


def forces(*magnitudes: float, bodies: int = 40) -> torch.Tensor:
    """Build a ``(num_envs, bodies, 3)`` force tensor with one loaded body per environment.

    Args:
        magnitudes: Peak force magnitude for each environment, in newtons.
        bodies: Number of sensed bodies.

    Returns:
        The force tensor, with the load placed on body 0 along +Z.
    """
    tensor = torch.zeros(len(magnitudes), bodies, 3)
    for index, magnitude in enumerate(magnitudes):
        tensor[index, 0, 2] = magnitude
    return tensor


# --------------------------------------------------------------------------------------
# The specification
# --------------------------------------------------------------------------------------


def test_thresholds_are_ordered() -> None:
    """Safe < perforation < terminate, and all positive.

    Out of order, the graded force cost would have a negative range and the whole term would
    change sign, which is the kind of error that produces a policy that seeks contact.
    """
    assert 0.0 < SPEC.force_safe < SPEC.force_perforation < SPEC.force_terminate
    assert SPEC.force_range > 0.0


def test_spec_rejects_disordered_thresholds() -> None:
    """The constructor refuses an inverted threshold set rather than running with it."""
    with pytest.raises(ValueError, match="must increase"):
        cspec.CostSpec(force_safe=1.0, force_perforation=0.5, force_terminate=2.0)
    with pytest.raises(ValueError, match="must be positive"):
        cspec.CostSpec(cost_limit=0.0)
    with pytest.raises(ValueError, match="must be non-negative"):
        cspec.CostSpec(force_weight=-1.0)


def test_safe_force_sits_in_the_measured_navigation_band() -> None:
    """0.02 to 0.1 N is what force-sensing studies report for uneventful passage.

    Below this, contact is unavoidable wall apposition: a catheter rests against the outer
    curve of the arch under its own bending stiffness, and charging for that would be
    charging for being inside the patient.
    """
    assert 0.02 <= SPEC.force_safe <= 0.1


def test_perforation_proxy_is_conservative_against_the_guidewire_figure() -> None:
    """The proxy sits below the 1 to 2 N reported for a guidewire in porcine artery.

    It is a budget line, not a measurement, and the assertion pins the direction of the
    conservatism rather than the value.
    """
    assert SPEC.force_perforation < 1.0
    assert SPEC.force_terminate >= 2.0


def test_perforation_outweighs_graded_force() -> None:
    """Crossing the threshold is categorically worse than pressing hard.

    Without the gap, a policy could accumulate the same total cost by pressing moderately for
    a long time, which is not the same clinical event.
    """
    assert SPEC.perforation_weight >= 10.0 * SPEC.force_weight


def test_retraction_is_the_lightest_term() -> None:
    """Pulling back is the correct response to resistance and must stay cheap.

    A policy that could never retract would be less safe, not more, so this term is shaping
    rather than safety and is weighted accordingly.
    """
    assert SPEC.retraction_weight < SPEC.force_weight


def test_describe_names_the_formulation_and_flags_the_proxy() -> None:
    """The rendered description states the constraint and marks what is not measured."""
    text = SPEC.describe()
    assert "E[sum_t c_t] <= d" in text
    assert "proxy, not measured" in text
    assert "not used in Phase 1" in text


# --------------------------------------------------------------------------------------
# Peak force
# --------------------------------------------------------------------------------------


def test_peak_force_is_the_maximum_not_the_sum() -> None:
    """Forty links at 25 mN is not the same event as one link at 1 N.

    Tissue injury is driven by local load. A sum would also scale with the discretisation,
    so refining the chain would change the reported cost of identical physical situations.
    """
    spread = torch.zeros(1, 40, 3)
    spread[0, :, 2] = 0.025
    concentrated = forces(1.0)

    assert float(cterms.peak_wall_force(spread)) == pytest.approx(0.025)
    assert float(cterms.peak_wall_force(concentrated)) == pytest.approx(1.0)


def test_peak_force_uses_the_magnitude_not_a_component() -> None:
    """A force at 45 degrees counts by its length, not by its largest axis."""
    tensor = torch.zeros(1, 4, 3)
    tensor[0, 1] = torch.tensor([0.3, 0.4, 0.0])
    assert float(cterms.peak_wall_force(tensor)) == pytest.approx(0.5)


def test_peak_force_reduces_over_a_history_axis() -> None:
    """A contact that peaks and releases inside one control step is still seen.

    The sensor keeps three substeps of history precisely so that brief sharp contacts are not
    missed, which are the ones that matter most.
    """
    history = torch.zeros(2, 3, 40, 3)
    history[0, 1, 5, 2] = 0.9  # peaks in the middle substep, gone by the end
    history[1, 2, 7, 2] = 0.2
    peak = cterms.peak_wall_force(history)
    assert peak.shape == (2,)
    assert float(peak[0]) == pytest.approx(0.9)
    assert float(peak[1]) == pytest.approx(0.2)


# --------------------------------------------------------------------------------------
# Individual terms
# --------------------------------------------------------------------------------------


def test_no_contact_costs_nothing() -> None:
    """Zero force gives zero cost in every term."""
    breakdown = cterms.compute_cost(forces(0.0), torch.zeros(1), TRAVEL, SPEC)
    for name in ("force", "perforation", "retraction", "total"):
        assert float(breakdown[name]) == 0.0


def test_gentle_contact_is_free() -> None:
    """Force below the safe threshold accrues no cost at all."""
    breakdown = cterms.compute_cost(forces(SPEC.force_safe * 0.99), torch.zeros(1), TRAVEL, SPEC)
    assert float(breakdown["force"]) == 0.0
    assert float(breakdown["perforation"]) == 0.0


def test_force_cost_reaches_one_at_the_perforation_threshold() -> None:
    """The graded term is normalised so 1.0 means "at the perforation proxy"."""
    peak = torch.tensor([SPEC.force_perforation])
    assert float(cterms.force_cost(peak, SPEC)) == pytest.approx(1.0)


def test_force_cost_keeps_rising_past_the_threshold() -> None:
    """Not clipped at 1.

    A policy pressing at twice the perforation force should accrue more cost than one
    pressing at exactly the threshold; saturation would make those indistinguishable.
    """
    beyond = torch.tensor([2.0 * SPEC.force_perforation])
    assert float(cterms.force_cost(beyond, SPEC)) > 1.0


def test_force_cost_is_monotone_and_non_negative() -> None:
    """Never decreasing in force, never negative, over a wide sweep."""
    peak = torch.linspace(0.0, 3.0, 200)
    cost = cterms.force_cost(peak, SPEC)
    assert bool((cost >= 0.0).all())
    assert bool((cost[1:] >= cost[:-1]).all())


def test_perforation_is_an_indicator() -> None:
    """Exactly 0 or 1, switching at the threshold."""
    peak = torch.tensor([SPEC.force_perforation * 0.999, SPEC.force_perforation])
    indicator = cterms.perforation_cost(peak, SPEC)
    assert float(indicator[0]) == 0.0
    assert float(indicator[1]) == 1.0


def test_forward_motion_costs_nothing() -> None:
    """Advancing, or standing still, incurs no retraction cost."""
    delta = torch.tensor([TRAVEL, 0.0, TRAVEL * 0.5])
    assert bool((cterms.retraction_cost(delta, TRAVEL) == 0.0).all())


def test_full_speed_retraction_costs_one() -> None:
    """Normalised so 1.0 means pulling back as fast as the drive allows."""
    delta = torch.tensor([-TRAVEL])
    assert float(cterms.retraction_cost(delta, TRAVEL)) == pytest.approx(1.0)


def test_retraction_rejects_a_degenerate_normaliser() -> None:
    """A zero or negative per-step travel would divide by zero silently."""
    with pytest.raises(ValueError, match="must be positive"):
        cterms.retraction_cost(torch.zeros(1), 0.0)


# --------------------------------------------------------------------------------------
# The total
# --------------------------------------------------------------------------------------


def test_total_is_the_weighted_sum_of_the_terms() -> None:
    """The total is exactly what the weights say, with nothing extra folded in."""
    breakdown = cterms.compute_cost(forces(0.4), torch.tensor([-TRAVEL / 2.0]), TRAVEL, SPEC)
    expected = (
        SPEC.force_weight * float(breakdown["force"])
        + SPEC.perforation_weight * float(breakdown["perforation"])
        + SPEC.retraction_weight * float(breakdown["retraction"])
    )
    assert float(breakdown["total"]) == pytest.approx(expected)


def test_cost_is_non_negative_and_finite_on_random_input() -> None:
    """No input produces a negative or non-finite cost.

    A negative cost would be a reward in disguise and would let a policy earn budget by
    doing something, which is not what a constraint means.
    """
    generator = torch.Generator().manual_seed(20260901)
    net = torch.randn(64, 40, 3, generator=generator) * 0.5
    delta = torch.randn(64, generator=generator) * TRAVEL
    breakdown = cterms.compute_cost(net, delta, TRAVEL, SPEC)
    assert bool((breakdown["total"] >= 0.0).all())
    assert bool(torch.isfinite(breakdown["total"]).all())


@pytest.mark.parametrize("num_envs", [1, 7, 64])
def test_shapes_follow_the_environment_count(num_envs: int) -> None:
    """Every reported quantity is one scalar per environment."""
    net = torch.zeros(num_envs, 40, 3)
    delta = torch.zeros(num_envs)
    breakdown = cterms.compute_cost(net, delta, TRAVEL, SPEC)
    for name in ("force", "perforation", "retraction", "peak_force", "total"):
        assert breakdown[name].shape == (num_envs,)


def test_environments_do_not_leak_into_each_other() -> None:
    """A contact in one environment leaves the others at zero cost."""
    net = forces(0.0, 1.0, 0.0)
    breakdown = cterms.compute_cost(net, torch.zeros(3), TRAVEL, SPEC)
    assert float(breakdown["total"][0]) == 0.0
    assert float(breakdown["total"][2]) == 0.0
    assert float(breakdown["total"][1]) > 0.0


def test_the_declared_budget_is_reachable_but_not_trivially() -> None:
    """The episode budget corresponds to a small fraction of an episode in over-force.

    At 1500 control steps, spending the whole budget takes a mean cost of about 0.017 per
    step. A budget that a single perforation event could exhaust would make the constraint
    all-or-nothing; one that a whole episode of hard contact could not reach would make it
    vacuous. This pins it between those.
    """
    steps = int(cspec.EPISODE_LENGTH_S * 125)
    mean_allowed = SPEC.cost_limit / steps
    assert mean_allowed < 0.05
    assert SPEC.cost_limit > SPEC.perforation_weight


# --------------------------------------------------------------------------------------
# The structural guarantee
# --------------------------------------------------------------------------------------


def test_the_cost_module_never_mentions_reward() -> None:
    """The CMDP separation, enforced mechanically rather than by review.

    The entire point of the constrained formulation is that cost and reward stay distinct
    quantities and are never summed behind anyone's back. A person can forget that; this
    cannot.
    """
    for module in ("cost_spec.py", "cost_terms.py"):
        text = (EXTENSION_ROOT / "catheter_nav_lab" / "safety" / module).read_text(
            encoding="utf-8"
        )
        code = "\n".join(
            line for line in text.splitlines() if not line.strip().startswith("#")
        )
        # Strip docstrings: the module docstrings explain the CMDP and necessarily contrast
        # cost with reward. What must not appear is reward in the executable code.
        code = re.sub(r'"""(?:.|\n)*?"""', "", code)
        assert not re.search(r"\breward", code, flags=re.IGNORECASE), (
            f"{module} references reward in code; cost and reward must stay separate"
        )
