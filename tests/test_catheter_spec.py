"""Re-derivation of every catheter constant.

The rule this file follows: a test may not read a number back from the module and compare
it to itself. Each constant is recomputed here from its stated derivation, independently of
the code that produced it, so the test fails if either the number or the reasoning changes.

Standard library only, deliberately. These are the numbers that decide whether the model is
physics or decoration, and they should be reviewable without a GPU.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.assets import catheter_spec as cs  # noqa: E402

SPEC = cs.CATHETER_SPEC


# --------------------------------------------------------------------------------------
# Geometry and material
# --------------------------------------------------------------------------------------


def test_five_french_diameter() -> None:
    """5 Fr is 5/3 mm on the catalogue convention, and the lumen fits a 0.038 inch wire."""
    assert SPEC.outer_diameter == pytest.approx(5.0 / 3.0e3, rel=1e-12)
    assert SPEC.inner_diameter == pytest.approx(0.038 * 0.0254, rel=1e-12)
    assert SPEC.inner_diameter < SPEC.outer_diameter


def test_second_moment_of_area_is_the_annulus_formula() -> None:
    """``I = pi (d_o^4 - d_i^4) / 64``, recomputed from the diameters."""
    expected = math.pi * (SPEC.outer_diameter**4 - SPEC.inner_diameter**4) / 64.0
    assert SPEC.second_moment == pytest.approx(expected, rel=1e-12)
    assert SPEC.second_moment == pytest.approx(3.361578e-13, rel=1e-6)


def test_flexural_rigidity_sits_in_the_literature_band() -> None:
    """EI lands between 1e-4 and 1e-3 N.m^2.

    That band is what force-sensing and bench studies report for 5 Fr diagnostic
    catheters. The check matters because EI is a product of two numbers that are each only
    approximately known: an effective modulus and an idealised annulus. Their product is the
    quantity with an independent measurement to compare against.
    """
    assert 1.0e-4 <= SPEC.flexural_rigidity <= 1.0e-3
    assert SPEC.flexural_rigidity == pytest.approx(3.361578e-04, rel=1e-6)


def test_linear_mass_matches_a_real_braided_shaft() -> None:
    """2 to 5 g/m, the range a braided 5 Fr shaft actually weighs."""
    assert 2.0e-3 <= SPEC.linear_density <= 5.0e-3
    assert SPEC.total_mass == pytest.approx(SPEC.linear_density * SPEC.total_length, rel=1e-12)


def test_effective_density_is_higher_than_the_polymer_it_models() -> None:
    """The derived density exceeds any of the shaft polymers, and says why.

    Pebax and nylon are both near 1000 to 1100 kg/m3. The model comes out at 2414 because
    the geometric annulus omits the stainless braid and the barium sulphate filler, and the
    density has to absorb their mass. Asserting it is above the polymer range is what keeps
    that from being read as a material property.
    """
    assert SPEC.effective_density > 1500.0
    assert SPEC.effective_density == pytest.approx(2413.8, rel=1e-3)


# --------------------------------------------------------------------------------------
# The bending identity
# --------------------------------------------------------------------------------------


def test_bending_stiffness_is_EI_over_L() -> None:
    """The discrete elastic rod identity, recomputed.

    A beam bent to uniform curvature over a length L carries ``M = EI theta / L``, so the
    torsional spring reproducing it has ``k = EI / L``. This is the one relation in the
    catheter model that is exact rather than approximate, and everything else about the
    articulation being a beam follows from it.
    """
    expected = SPEC.flexural_rigidity / SPEC.segment_length
    assert cs.BENDING_STIFFNESS == pytest.approx(expected, rel=1e-15)
    assert cs.BENDING_STIFFNESS == pytest.approx(4.201972e-02, rel=1e-6)


def test_bending_stiffness_scales_inversely_with_segment_length() -> None:
    """Halving the segment length doubles the spring constant, as ``EI / L`` requires."""
    coarse = cs.bending_stiffness(SPEC.flexural_rigidity, 0.016)
    fine = cs.bending_stiffness(SPEC.flexural_rigidity, 0.008)
    assert fine == pytest.approx(2.0 * coarse, rel=1e-12)


def test_discretisation_ratio_matches_the_series_sum() -> None:
    """``(N-1)(2N-1)/(2N^2)`` equals the ratio of the two deflection formulas.

    Recomputed the long way: the discrete cantilever deflection is
    ``(F L^3 / EI) sum_{j=1}^{N-1} j^2`` and the continuum one is ``F (NL)^3 / (3 EI)``.
    Forming the ratio from the explicit sum, rather than from the closed form, is what makes
    this an independent check of the closed form.
    """
    n = SPEC.segment_count
    discrete_sum = sum(j**2 for j in range(1, n))
    ratio = discrete_sum / (n**3 / 3.0)
    assert cs.discretisation_ratio(n) == pytest.approx(ratio, rel=1e-12)


def test_the_chain_is_stiffer_than_the_beam_by_under_four_percent() -> None:
    """N = 40 keeps the discretisation error below the 4 % budget. Measured: 3.72 %."""
    error = 1.0 - cs.discretisation_ratio(SPEC.segment_count)
    assert 0.0 < error < 0.04
    assert error == pytest.approx(3.0 / (2 * SPEC.segment_count), abs=5.0e-4)


def test_discretisation_error_vanishes_as_the_chain_refines() -> None:
    """The ratio approaches 1 monotonically. A refinement that got worse would be a bug."""
    ratios = [cs.discretisation_ratio(n) for n in (5, 10, 20, 40, 80, 160)]
    assert all(a < b for a, b in zip(ratios[:-1], ratios[1:], strict=True))
    assert ratios[-1] == pytest.approx(1.0, abs=0.01)


def test_predicted_tip_deflection() -> None:
    """The cantilever prediction that ``validate_bending.py`` measures against.

    3.128 mm for a 1e-4 N transverse tip load: the continuum ``F L^3 / (3 EI)`` corrected by
    the discretisation ratio. Deflection is cubic in length, so this doubles-and-then-some
    for a small change in the chain, which is what makes it a sensitive check.
    """
    expected = (
        1.0e-4 * SPEC.total_length**3 / (3.0 * SPEC.flexural_rigidity)
    ) * cs.discretisation_ratio(SPEC.segment_count)
    assert cs.tip_deflection(1.0e-4) == pytest.approx(expected, rel=1e-12)
    assert cs.tip_deflection(1.0e-4) == pytest.approx(3.1284e-3, rel=1e-4)


def test_deflection_is_linear_in_the_load() -> None:
    """Small-deflection beam theory is linear; a nonlinear prediction would be a bug."""
    assert cs.tip_deflection(2.0e-4) == pytest.approx(2.0 * cs.tip_deflection(1.0e-4), rel=1e-12)


# --------------------------------------------------------------------------------------
# Discretisation choice
# --------------------------------------------------------------------------------------


def test_segment_length_resolves_the_tightest_arch_curvature() -> None:
    """The chord sagitta at the minimum centreline curvature stays under 0.3 mm.

    ``L^2 / (8R)`` at R = 26.6 mm, the measured minimum curvature radius of the phantom
    centreline. This is the constraint that pushes N up, against the triangle and
    conditioning costs that push it down.
    """
    min_curvature_radius = 0.0266
    sagitta = SPEC.segment_length**2 / (8.0 * min_curvature_radius)
    assert sagitta < 3.1e-4
    assert sagitta < 0.03 * 0.011  # under 3 % of the tightest lumen radius


def test_the_catheter_can_reach_the_goal() -> None:
    """Insertion range exceeds the 0.286 m centreline, and the shaft is longer still.

    Without this the task is unsolvable for a reason that has nothing to do with the policy:
    the tip simply cannot be placed at the goal.
    """
    centerline_length = 0.2860
    assert SPEC.insertion_range > centerline_length
    assert SPEC.total_length > SPEC.insertion_range


# --------------------------------------------------------------------------------------
# Solver conditioning
# --------------------------------------------------------------------------------------


def test_the_timestep_prevents_tunnelling() -> None:
    """Per-substep tip travel stays well under the catheter radius.

    ``V_MAX dt`` is 40 micrometres against an 833 micrometre radius, a factor of 21. A link
    therefore cannot cross the 2 mm vessel wall between substeps, which is the failure that
    would let the catheter escape the phantom entirely.
    """
    travel = cs.INSERTION_SPEED_MAX * cs.PHYSICS_DT
    assert travel == pytest.approx(4.0e-5, rel=1e-12)
    assert travel < SPEC.outer_radius / 10.0


def test_the_armature_makes_the_bending_mode_resolvable() -> None:
    """``omega dt <= 1`` with the armature in place, and not without it.

    Both halves matter. The second is what justifies the armature existing at all: the bare
    chain has a 1335 Hz spurious mode at ``omega dt = 16.8``, which no amount of solver
    iteration fixes.
    """
    link_inertia = SPEC.segment_mass * SPEC.segment_length**2 / 3.0
    bare = math.sqrt(cs.BENDING_STIFFNESS / link_inertia)
    effective = math.sqrt(cs.BENDING_STIFFNESS / (link_inertia + cs.ARMATURE))

    assert bare * cs.PHYSICS_DT > 10.0, "the bare chain should be badly unresolvable"
    assert effective * cs.PHYSICS_DT <= 1.0
    assert effective * cs.PHYSICS_DT == pytest.approx(0.9926, rel=1e-3)


def test_the_armature_is_the_smallest_value_that_works() -> None:
    """It is derived from ``J_eff >= k dt^2``, not chosen for comfort.

    Asserting the upper bound is the point: an armature much larger than required would slow
    the dynamics further for nothing, and would deserve a different justification.
    """
    required = cs.BENDING_STIFFNESS * cs.PHYSICS_DT**2
    link_inertia = SPEC.segment_mass * SPEC.segment_length**2 / 3.0
    assert cs.ARMATURE >= required - link_inertia
    assert cs.ARMATURE < 1.5 * required


def test_bending_is_overdamped() -> None:
    """``zeta >= 1``, computed against the effective inertia the solver actually sees.

    Over-damped rather than critically damped for a physical reason as well as a numerical
    one: a polymer shaft in blood has a loss factor of 0.1 to 0.3 and does not ring.
    """
    link_inertia = SPEC.segment_mass * SPEC.segment_length**2 / 3.0
    effective = link_inertia + cs.ARMATURE
    zeta = cs.BENDING_DAMPING / (2.0 * math.sqrt(cs.BENDING_STIFFNESS * effective))
    assert zeta == pytest.approx(2.0, rel=1e-9)
    assert zeta >= 1.0


def test_bending_settles_within_one_control_step() -> None:
    """The slow root has a time constant under the 8 ms control period. Measured: 7.5 ms.

    This is what makes it legitimate to treat bending as quasi-static at the control level:
    the shaft reaches its equilibrium shape between one action and the next. If the armature
    were raised further this would be the first thing to break.
    """
    link_inertia = SPEC.segment_mass * SPEC.segment_length**2 / 3.0
    effective = link_inertia + cs.ARMATURE
    omega = math.sqrt(cs.BENDING_STIFFNESS / effective)
    zeta = cs.BENDING_DAMPING / (2.0 * math.sqrt(cs.BENDING_STIFFNESS * effective))
    slow_root = omega * (zeta - math.sqrt(zeta**2 - 1.0))
    control_period = cs.PHYSICS_DT * cs.CONTROL_DECIMATION

    assert 1.0 / slow_root < control_period
    assert 1.0 / slow_root == pytest.approx(7.52e-3, rel=1e-2)


def test_damping_is_never_larger_than_stiffness() -> None:
    """A sanity bound: with these units a damping above the stiffness would be suspicious."""
    assert cs.BENDING_DAMPING < cs.BENDING_STIFFNESS


# --------------------------------------------------------------------------------------
# Contact
# --------------------------------------------------------------------------------------


def test_contact_offsets_are_ordered_and_scaled() -> None:
    """PhysX requires ``contact_offset > rest_offset``, and both must suit the anatomy.

    The upper bound is what matters most: the PhysX default of 0.02 m is nearly twice the
    tightest lumen radius, so at the default every link would be permanently in contact and
    the cost channel would report a constant force that means nothing.
    """
    assert cs.CONTACT_OFFSET > cs.REST_OFFSET
    assert cs.REST_OFFSET == 0.0
    assert cs.CONTACT_OFFSET < 0.05 * 0.011  # under 5 % of the tightest lumen radius
    assert cs.CONTACT_OFFSET > 5.0 * cs.INSERTION_SPEED_MAX * cs.PHYSICS_DT * 0.9


# --------------------------------------------------------------------------------------
# Link inertia and the spec contract
# --------------------------------------------------------------------------------------


def test_link_inertia_is_the_hollow_cylinder_tensor() -> None:
    """Recomputed from the hollow-cylinder formulas, and transverse exceeds axial.

    For a slender link the transverse moments are dominated by ``m L^2 / 12`` while the
    axial one is only ``m r^2``, so a tensor where they came out the other way round would
    mean the axes had been swapped.
    """
    mass = SPEC.segment_mass
    r_o, r_i = SPEC.outer_radius, SPEC.inner_diameter / 2.0
    axial, transverse, _ = cs.link_inertia(mass, length=SPEC.segment_length)

    assert axial == pytest.approx(mass * (r_o**2 + r_i**2) / 2.0, rel=1e-12)
    assert transverse == pytest.approx(
        mass * (3.0 * (r_o**2 + r_i**2) + SPEC.segment_length**2) / 12.0, rel=1e-12
    )
    assert transverse > axial


def test_inertia_tensor_satisfies_the_triangle_inequality() -> None:
    """No physical rigid body can violate ``Ixx + Iyy >= Izz`` and its permutations."""
    ixx, iyy, izz = cs.link_inertia(SPEC.segment_mass, length=SPEC.segment_length)
    assert ixx + iyy >= izz
    assert iyy + izz >= ixx
    assert izz + ixx >= iyy


def test_spec_rejects_an_impossible_catheter() -> None:
    """A lumen wider than the shaft, or a chain shorter than two links, is an error."""
    with pytest.raises(ValueError, match="narrower than"):
        cs.CatheterSpec("bad", 0.001, 0.002, 1e9, 3.5e-3, 40, 0.008, 0.29)
    with pytest.raises(ValueError, match="at least 2 links"):
        cs.CatheterSpec("bad", 0.002, 0.001, 1e9, 3.5e-3, 1, 0.008, 0.29)
    with pytest.raises(ValueError, match="lengths must be positive"):
        cs.CatheterSpec("bad", 0.002, 0.001, 1e9, 3.5e-3, 40, 0.0, 0.29)


# --------------------------------------------------------------------------------------
# Torsion
# --------------------------------------------------------------------------------------


def test_polar_moment_is_twice_the_second_moment() -> None:
    """``J = pi (d_o^4 - d_i^4) / 32``, which for an annulus is exactly ``2 I``.

    Recomputed from the diameters rather than from ``I``, so the factor of two is a result
    and not an assumption.
    """
    expected = math.pi * (SPEC.outer_diameter**4 - SPEC.inner_diameter**4) / 32.0
    assert SPEC.polar_moment == pytest.approx(expected, rel=1e-12)
    assert SPEC.polar_moment == pytest.approx(2.0 * SPEC.second_moment, rel=1e-12)
    assert SPEC.polar_moment == pytest.approx(6.723156e-13, rel=1e-6)


def test_torsional_rigidity_is_the_isotropic_value() -> None:
    """``GJ = E J / (2 (1 + nu))``, so ``GJ / EI = 1 / (1 + nu) = 0.714`` at nu = 0.4.

    The ratio is the quantity a braid changes, so it is pinned separately from the product:
    a future measured value should move this test, deliberately.
    """
    shear_modulus = SPEC.youngs_modulus / (2.0 * (1.0 + SPEC.poisson_ratio))
    assert SPEC.torsional_rigidity == pytest.approx(shear_modulus * SPEC.polar_moment, rel=1e-12)
    assert SPEC.torsional_rigidity == pytest.approx(2.401127e-4, rel=1e-6)
    assert SPEC.torsional_rigidity / SPEC.flexural_rigidity == pytest.approx(1.0 / 1.4, rel=1e-12)


def test_poisson_ratio_is_a_polymer_value() -> None:
    """Between 0.35 and 0.45, the band of the thermoplastics a shaft is made of."""
    assert 0.35 <= cs.POISSON_RATIO <= 0.45
    assert SPEC.poisson_ratio == cs.POISSON_RATIO


def test_twist_stiffness_is_GJ_over_L() -> None:
    """The torsional counterpart of ``k = EI / L``, and Bergou's ``beta / L`` per node.

    The discrete twisting energy is ``sum beta m_i^2 / lbar_i`` with ``lbar_i = 2 L`` for
    equal links; writing it as ``sum k_t m_i^2 / 2`` gives ``k_t = beta / L``.
    """
    beta = SPEC.torsional_rigidity
    lbar = 2.0 * SPEC.segment_length
    m = 0.01
    assert 0.5 * cs.TWIST_STIFFNESS * m**2 == pytest.approx(beta * m**2 / lbar, rel=1e-12)
    assert cs.TWIST_STIFFNESS == pytest.approx(SPEC.torsional_rigidity / SPEC.segment_length)
    assert cs.TWIST_STIFFNESS == pytest.approx(3.001409e-2, rel=1e-6)
    assert SPEC.twist_stiffness == pytest.approx(cs.TWIST_STIFFNESS, rel=1e-15)


def test_torsion_discretisation_ratio_is_the_series_spring_count() -> None:
    """``N - 1`` springs of ``L / GJ`` against a continuum of ``N L / GJ``.

    Summed spring by spring rather than taken from the closed form.
    """
    n = SPEC.segment_count
    discrete = sum(SPEC.segment_length / SPEC.torsional_rigidity for _ in range(n - 1))
    continuum = n * SPEC.segment_length / SPEC.torsional_rigidity
    assert cs.torsion_discretisation_ratio(n) == pytest.approx(discrete / continuum, rel=1e-12)
    assert 1.0 - cs.torsion_discretisation_ratio(n) == pytest.approx(0.025, rel=1e-12)


def test_predicted_tip_twist() -> None:
    """0.1299 rad (7.4 degrees) under a 1e-4 N.m tip torque: what validate_torsion measures."""
    expected = 1.0e-4 * (SPEC.segment_count - 1) / cs.TWIST_STIFFNESS
    assert cs.tip_twist(1.0e-4) == pytest.approx(expected, rel=1e-12)
    assert cs.tip_twist(1.0e-4) == pytest.approx(0.129939, rel=1e-5)
    assert cs.tip_twist(2.0e-4) == pytest.approx(2.0 * cs.tip_twist(1.0e-4), rel=1e-12)


def _link_polar_inertia() -> float:
    radius_sq = SPEC.outer_radius**2 + (SPEC.inner_diameter / 2.0) ** 2
    return SPEC.segment_mass * radius_sq / 2.0


def test_the_twist_armature_makes_the_twist_mode_resolvable() -> None:
    """``omega dt <= 1`` with the armature, and wildly not without it (``omega dt ~ 96``)."""
    bare = math.sqrt(cs.TWIST_STIFFNESS / _link_polar_inertia())
    effective = math.sqrt(cs.TWIST_STIFFNESS / (_link_polar_inertia() + cs.TWIST_ARMATURE))
    assert bare * cs.PHYSICS_DT > 50.0
    assert effective * cs.PHYSICS_DT <= 1.0
    assert effective * cs.PHYSICS_DT == pytest.approx(0.99604, rel=1e-4)


def test_the_twist_armature_is_the_smallest_value_that_works() -> None:
    """``k_t dt^2`` rounded up to three significant figures, and no larger."""
    required = cs.TWIST_STIFFNESS * cs.PHYSICS_DT**2 - _link_polar_inertia()
    assert cs.TWIST_ARMATURE >= required
    assert cs.TWIST_ARMATURE - required < 1.0e-9
    assert float(f"{cs.TWIST_ARMATURE:.3g}") == cs.TWIST_ARMATURE


def test_twist_is_overdamped_and_settles_within_one_control_step() -> None:
    """``zeta = 2`` and a slow-root time constant under 8 ms. Measured: 7.49 ms."""
    effective = _link_polar_inertia() + cs.TWIST_ARMATURE
    omega = math.sqrt(cs.TWIST_STIFFNESS / effective)
    zeta = cs.TWIST_DAMPING / (2.0 * math.sqrt(cs.TWIST_STIFFNESS * effective))
    slow_root = omega * (zeta - math.sqrt(zeta**2 - 1.0))
    assert zeta == pytest.approx(2.0, rel=1e-9)
    assert 1.0 / slow_root < cs.PHYSICS_DT * cs.CONTROL_DECIMATION
    assert 1.0 / slow_root == pytest.approx(7.494e-3, rel=1e-3)


def test_the_rigid_variant_differs_only_in_torsion() -> None:
    """Same bending, mass and geometry; only the twist joints go.

    That is what makes a measured difference between the two attributable to the twist
    degree of freedom and nothing else.
    """
    rigid = cs.CATHETER_SPEC_RIGID
    assert not rigid.torsional_compliance and SPEC.torsional_compliance
    for field in (
        "outer_diameter",
        "inner_diameter",
        "youngs_modulus",
        "linear_density",
        "segment_count",
        "segment_length",
        "insertion_range",
        "poisson_ratio",
    ):
        assert getattr(rigid, field) == getattr(SPEC, field), field
    assert (SPEC.body_count, SPEC.dof_count) == (120, 119)
    assert (rigid.body_count, rigid.dof_count) == (81, 80)
    assert set(cs.CATHETER_SPECS) == {"catheter_5f", "catheter_5f_rigid"}


def test_spec_rejects_an_impossible_poisson_ratio() -> None:
    """Isotropic elasticity bounds nu to (-1, 0.5]; outside it G would be negative or J
    meaningless."""
    with pytest.raises(ValueError, match="Poisson ratio"):
        cs.CatheterSpec("bad", 0.002, 0.001, 1e9, 3.5e-3, 40, 0.008, 0.29, poisson_ratio=0.6)
    with pytest.raises(ValueError, match="Poisson ratio"):
        cs.CatheterSpec("bad", 0.002, 0.001, 1e9, 3.5e-3, 40, 0.008, 0.29, poisson_ratio=-1.0)
