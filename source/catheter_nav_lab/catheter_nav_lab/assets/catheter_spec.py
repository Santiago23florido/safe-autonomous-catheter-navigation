"""Physical and numerical parameters of the 5 French catheter.

Standard library only. This module is the single source of truth for every number that
describes the catheter, and `tests/test_catheter_spec.py` re-derives each one independently
rather than reading it back. That is the point of keeping it dependency-free: the physics
can be reviewed and checked on a machine with no simulator.

The model is a **discrete elastic rod**: a chain of short rigid links joined by torsional
springs. It is not a Cosserat rod and does not pretend to be. What it does have is an exact
correspondence to Euler-Bernoulli bending in the static limit, which is derived below and
measured by ``scripts/validate_bending.py``, and — since the torsion revision — a twist
degree of freedom at every node whose spring acts on the discrete-elastic-rod twist of
Bergou et al. (2008), so the shaft stores torque and transmits roll through a bend without
the Cardan error a universal-joint chain otherwise has. See the *Torsion* section below and
``docs/torsion_model.md``.

Why an articulation rather than a finite-element deformable, given that NVIDIA's own
endoluminal work uses an XPBD Cosserat rod: Isaac Lab's ``DeformableObject`` is documented
as experimental, forces ``replicate_physics=False`` (so environments cannot be cloned
cheaply), and exposes no root pose — NVIDIA ships no working reward for one. A serial
articulation keeps scene cloning, gives joint positions as observations, works with the
contact sensor, and has a closed-form static solution to validate against. The fidelity gap
is real and is recorded in ``docs/catheter_model.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

__all__ = [
    "ARMATURE",
    "BENDING_DAMPING",
    "BENDING_STIFFNESS",
    "CATHETER_SPEC",
    "CATHETER_SPEC_RIGID",
    "CATHETER_SPECS",
    "CONTACT_OFFSET",
    "CONTROL_DECIMATION",
    "INSERTION_RANGE",
    "PHYSICS_DT",
    "POISSON_RATIO",
    "REST_OFFSET",
    "ROLL_RATE_MAX",
    "SEGMENT_COUNT",
    "SEGMENT_LENGTH",
    "TWIST_ARMATURE",
    "TWIST_DAMPING",
    "TWIST_STIFFNESS",
    "CatheterSpec",
    "bending_stiffness",
    "discretisation_ratio",
    "link_inertia",
    "polar_moment_of_area",
    "second_moment_of_area",
    "tip_deflection",
    "tip_twist",
    "torsion_discretisation_ratio",
    "torsional_rigidity",
    "twist_stiffness",
]

# --------------------------------------------------------------------------------------
# Geometry of a 5 French diagnostic catheter
# --------------------------------------------------------------------------------------

OUTER_DIAMETER = 5.0 / 3.0 * 1.0e-3
"""Outer diameter in metres.

The French scale is defined as circumference in millimetres, so diameter = French / pi ...
except that the catheter industry uses the rounded convention French / 3, which makes 5 Fr
exactly 5/3 mm = 1.6667 mm. The rounded convention is what catalogue dimensions follow, so
it is what is used here.
"""

INNER_DIAMETER = 0.038 * 0.0254
"""Lumen diameter in metres.

0.038 inch is the standard guidewire-compatible lumen for a 5 Fr diagnostic catheter,
quoted in inches because that is how guidewires are specified. 0.9652 mm.
"""

YOUNGS_MODULUS = 1.0e9
"""Effective flexural modulus of the shaft in pascals.

An *effective* value, not a material property. A real diagnostic catheter is a composite:
a Pebax or nylon outer, a stainless steel braid, a PTFE liner and a barium sulphate
radiopaque filler. Their combined bending behaviour is what 1 GPa represents. Bare Pebax
would be 0.3 to 0.7 GPa and bare nylon around 2 GPa, so the composite sitting between them
is the expected place. The check that matters is on the product EI, below.
"""

LINEAR_DENSITY = 3.5e-3
"""Mass per unit length in kilograms per metre.

Set from the measured mass of a real braided 5 Fr shaft (about 3.5 g/m) rather than from
the geometry, because the geometric model is a plain annulus and omits the steel braid and
the radiopaque filler that carry a large share of the mass. The effective density that
reproduces it, 2414 kg/m3, is therefore a derived quantity and not a material property; it
is reported by :attr:`CatheterSpec.effective_density` for the record.
"""

# --------------------------------------------------------------------------------------
# Discretisation
# --------------------------------------------------------------------------------------

SEGMENT_COUNT = 40
"""Number of rigid links in the chain.

Chosen from two independent constraints, both closed form.

*Statics.* For a chain of N links of length L with torsional springs k = EI/L at the N-1
interior nodes, clamped at the base and loaded by a transverse tip force F, the tip
deflection is ``(F L^3 / EI) * sum_{j=1}^{N-1} j^2``. Against the Euler-Bernoulli continuum
result ``F (NL)^3 / (3 EI)`` the ratio is ``(N-1)(2N-1) / (2 N^2) = 1 - 3/(2N) + 1/(2N^2)``,
so the stiffness error is about ``3/(2N)``. Holding it under 4 % requires N >= 38.

*Geometry.* A straight chord of length L across a centreline arc of radius R has sagitta
``L^2 / (8R)``. At the tightest arch curvature, R = 26.6 mm, and a 0.3 mm tolerance,
L <= 8.0 mm.

At N = 40 and L = 8 mm the discretisation error is 3.72 % and the sagitta is 0.30 mm, which
is 2.7 % of the tightest lumen radius. Both are measured rather than assumed, in
``tests/test_catheter_spec.py``.
"""

SEGMENT_LENGTH = 8.0e-3
"""Length of one rigid link in metres. See :data:`SEGMENT_COUNT`."""

TOTAL_LENGTH = SEGMENT_COUNT * SEGMENT_LENGTH
"""Total catheter length in metres. 0.320 m.

Sized against the phantom rather than against a real catheter, which would be roughly a
metre. The aortic centreline measures 0.286 m, so a 0.320 m chain anchored one full length
behind the vessel entrance can place its tip anywhere from the access point to the root
with 34 mm of shaft still proximal to the entry.
"""

INSERTION_RANGE = 0.29
"""Travel of the proximal insertion joint in metres.

Just over the 0.286 m centreline length, so the goal is reachable and the limit is not
what stops the catheter. A real catheter driver has far more travel; this is the range that
matters inside the phantom.
"""

# --------------------------------------------------------------------------------------
# Solver timing
# --------------------------------------------------------------------------------------

PHYSICS_DT = 1.0 / 500.0
"""Physics timestep in seconds.

Bounded from above by tunnelling: at ``V_MAX`` the tip travels ``0.020 * 0.002 = 40
micrometres`` per substep, which is 1/21 of the catheter radius, so a link cannot pass
through the 2 mm vessel wall between substeps. Bounded from below by cost; 500 Hz with 119
degrees of freedom per environment (80 before the torsion revision) is already the expensive
part of a step.
"""

CONTROL_DECIMATION = 4
"""Physics substeps per control step, giving a 125 Hz policy rate (8.0 ms).

The number is chosen together with :data:`ARMATURE`: the passive bending modes settle in
7.5 ms, just inside the 8 ms control period, so the shaft re-reaches its equilibrium shape
within one action. That is what makes it legitimate to treat bending as quasi-static at the
control level. :data:`TWIST_ARMATURE` is chosen by the same rule, so the twist modes settle
in 7.5 ms as well.
"""

# --------------------------------------------------------------------------------------
# Actuation limits
# --------------------------------------------------------------------------------------

INSERTION_SPEED_MAX = 0.020
"""Maximum insertion or retraction speed in metres per second.

20 mm/s is a brisk but plausible manual advance. Robotic drivers such as CorPath run in the
1 to 10 mm/s band during navigation, so this is the fast end of clinical practice rather
than an arbitrary bound.
"""

ROLL_RATE_MAX = 2.0 * math.pi
"""Maximum shaft roll rate in radians per second, one revolution per second.

Torque is applied at the proximal end and the shaft transmits it distally. Rotating the
shaft is how an operator points a shaped tip into a branch, so it is the second of the two
actuated degrees of freedom even though Phase 1 does not cannulate anything.
"""

ROLL_LIMIT = 10.0 * 2.0 * math.pi
"""Roll joint limit in radians, plus or minus ten turns.

Wide enough that the limit is never the binding constraint, and finite because an unbounded
revolute joint makes the joint position observation unbounded too. The observation reports
``(sin, cos)`` of the angle rather than the angle, so the wrap is invisible to the policy.
"""

# --------------------------------------------------------------------------------------
# Contact
# --------------------------------------------------------------------------------------

CONTACT_OFFSET = 2.0e-4
"""Shape contact offset for the catheter links, in metres.

The same value as the phantom, and for the same reasons: above 5x the 40 micrometre
per-substep tip travel, and well below the tightest lumen radius. Both bodies in a contact
pair contribute their offset, so leaving the catheter at the PhysX default of 0.02 m would
undo the phantom's careful value.
"""

REST_OFFSET = 0.0
"""Rest offset for the catheter links, in metres. Contact rests on the geometric surface."""


def second_moment_of_area(
    outer_diameter: float = OUTER_DIAMETER, inner_diameter: float = INNER_DIAMETER
) -> float:
    """Return the second moment of area of the annular shaft cross-section.

    ``I = pi (d_o^4 - d_i^4) / 64`` for a hollow circular section.

    Args:
        outer_diameter: Outer diameter in metres.
        inner_diameter: Lumen diameter in metres.

    Returns:
        The second moment of area in metres to the fourth.
    """
    return math.pi * (outer_diameter**4 - inner_diameter**4) / 64.0


def bending_stiffness(
    flexural_rigidity: float | None = None, segment_length: float = SEGMENT_LENGTH
) -> float:
    """Return the torsional spring constant that reproduces a beam's bending stiffness.

    **Derivation.** A Euler-Bernoulli beam of flexural rigidity ``EI`` bent to uniform
    curvature ``kappa`` over a length ``L`` carries moment ``M = EI kappa``, and the
    relative rotation across that length is ``theta = kappa L``. Eliminating ``kappa``:

        ``M = EI theta / L``   so   ``k = M / theta = EI / L``

    This is the discrete-elastic-rod result, and it is what makes the chain a beam rather
    than a chain of arbitrary springs. Everything else about the catheter model is an
    approximation; this identity is exact in the static limit.

    Args:
        flexural_rigidity: ``EI`` in newton metres squared. Defaults to the 5 Fr value.
        segment_length: Link length in metres.

    Returns:
        The torsional spring constant in newton metres per radian.
    """
    if flexural_rigidity is None:
        flexural_rigidity = YOUNGS_MODULUS * second_moment_of_area()
    return flexural_rigidity / segment_length


def discretisation_ratio(segment_count: int = SEGMENT_COUNT) -> float:
    """Return the ratio of discrete to continuum tip deflection.

    ``(N-1)(2N-1) / (2 N^2)``, which approaches 1 from below as ``1 - 3/(2N)``. At N = 40 it
    is 0.9628, so the chain is 3.72 % stiffer than the beam it approximates.

    Args:
        segment_count: Number of links.

    Returns:
        The dimensionless ratio, in (0, 1).
    """
    return (segment_count - 1) * (2 * segment_count - 1) / (2 * segment_count**2)


def tip_deflection(
    force: float,
    flexural_rigidity: float | None = None,
    total_length: float = TOTAL_LENGTH,
    segment_count: int = SEGMENT_COUNT,
) -> float:
    """Predict the static tip deflection of the discretised cantilever.

    The continuum result ``F L^3 / (3 EI)`` corrected by :func:`discretisation_ratio`. This
    is the prediction ``scripts/validate_bending.py`` measures against, and it is the one
    quantity in the whole model that is exactly invariant to :data:`ARMATURE`, because
    armature is a joint-space inertia and inertia does not appear in a static equilibrium.

    Args:
        force: Transverse point force at the tip, in newtons.
        flexural_rigidity: ``EI`` in newton metres squared. Defaults to the 5 Fr value.
        total_length: Catheter length in metres.
        segment_count: Number of links.

    Returns:
        The predicted tip deflection in metres.
    """
    if flexural_rigidity is None:
        flexural_rigidity = YOUNGS_MODULUS * second_moment_of_area()
    continuum = force * total_length**3 / (3.0 * flexural_rigidity)
    return continuum * discretisation_ratio(segment_count)


def link_inertia(
    mass: float, outer_diameter: float = OUTER_DIAMETER, inner_diameter: float = INNER_DIAMETER,
    length: float = SEGMENT_LENGTH,
) -> tuple[float, float, float]:
    """Return the principal inertia of one link about its centre of mass.

    Hollow cylinder, axis along X: ``Ixx = m (r_o^2 + r_i^2) / 2`` and
    ``Iyy = Izz = m (3 (r_o^2 + r_i^2) + L^2) / 12``.

    Args:
        mass: Link mass in kilograms.
        outer_diameter: Outer diameter in metres.
        inner_diameter: Lumen diameter in metres.
        length: Link length in metres.

    Returns:
        The ``(Ixx, Iyy, Izz)`` triple in kilogram metres squared.
    """
    r_o, r_i = outer_diameter / 2.0, inner_diameter / 2.0
    axial = mass * (r_o**2 + r_i**2) / 2.0
    transverse = mass * (3.0 * (r_o**2 + r_i**2) + length**2) / 12.0
    return axial, transverse, transverse


BENDING_STIFFNESS = bending_stiffness()
"""Torsional spring constant at each bending joint, 4.2020e-2 N.m/rad.

``EI / L`` with ``EI = 3.3616e-4 N.m^2`` and ``L = 0.008 m``. The bending joints are never
commanded: Isaac Lab initialises every joint position target to zero, so an implicit PD
with a zero target is exactly a torsional spring pulling the shaft towards straight.
"""

ARMATURE = 1.7e-7
"""Additional joint-space inertia at each bending joint, in kilogram metres squared.

This is the least physical number in the project, so it gets the longest justification.

A link weighs 28 mg and its inertia about the joint is ``m L^2 / 3 = 5.97e-10 kg.m^2``. With
``k = 4.20e-2`` that puts the bending mode at ``sqrt(k/J) = 8387 rad/s``, i.e. 1335 Hz, and
``omega dt = 16.8`` at 500 Hz. That mode is not physically meaningful — it is an artefact of
chopping a continuous rod into 40 pieces, and its frequency scales as ``L^-2``, so a finer
discretisation makes it worse rather than better.

Armature is chosen to bring it back into the resolvable band: requiring ``omega dt <= 1``
gives ``J_eff >= k dt^2 = 1.681e-7``, hence an armature of 1.7e-7, which is 285 times the
link's own inertia. The resulting ``omega dt`` is 0.993.

**A correction, recorded because the obvious argument for the armature is wrong.** The
tempting defence is that armature is a joint-space inertia and inertia does not appear in a
static equilibrium, so the deflected shape must be unaffected. That is true of exact statics
and false of this solver. Measured tip deflection under a 1e-4 N load, everything else held
fixed (``scripts/validate_bending.py``):

===================  ==================  ==========
armature (kg.m^2)    deflection (mm)     vs theory
===================  ==================  ==========
0                    161.6               +5167 %
1.7e-8               5.62                +83 %
1.7e-7               3.38                +10 %
1.7e-6               3.32                +8 %
===================  ==================  ==========

PhysX does not solve statics; it integrates dynamics towards them. When ``omega dt`` is far
above 1 the implicit joint drive is badly under-resolved and the chain reads as
catastrophically softer than its stiffness says. The armature is what makes the drive
resolvable, and the converged answer depends on it until it is large enough. Above about
1.7e-7 the result stops moving, leaving a residual 8 to 10 % excess compliance that is a
property of the solver rather than of the armature.

So the honest statement of why this value is acceptable is:

1. **The result converges, and the chosen value is past the knee.** Raising the armature
   tenfold changes the deflection by under 2 %, so the model is no longer sensitive to it.
2. **The slowed dynamics still resolve within one control step.** At ``zeta = 2`` the slow
   root is 133 rad/s, a 7.5 ms time constant, against the 8.0 ms control period, so the
   shaft reaches its equilibrium shape between actions and quasi-static bending stays a
   legitimate description at the control level.

The costs, both recorded rather than hidden: transient bending response is roughly 17 times
slower than physical, and the converged shaft is about 8 to 10 % more compliant than
Euler-Bernoulli predicts. Work on dynamic instrument response, or on absolute force accuracy,
has to revisit this. The way out is a smaller timestep, not a larger armature.
"""

_EFFECTIVE_INERTIA = LINEAR_DENSITY * SEGMENT_LENGTH * SEGMENT_LENGTH**2 / 3.0 + ARMATURE
"""Joint-space inertia the solver actually sees: the link's own plus the armature."""

BENDING_DAMPING = 2.0 * 2.0 * math.sqrt(BENDING_STIFFNESS * _EFFECTIVE_INERTIA)
"""Damping at each bending joint, 3.3867e-4 N.m.s/rad.

``2 zeta sqrt(k J_eff)`` at ``zeta = 2``, computed against the *effective* inertia because
that is the system that actually runs. Over-damped rather than critically damped for a
physical reason as well as a numerical one: a polymer shaft immersed in blood has a loss
factor in the 0.1 to 0.3 band and no meaningful ringing, so an oscillatory catheter would be
the less realistic choice.
"""

SEGMENT_MASS = LINEAR_DENSITY * SEGMENT_LENGTH
"""Mass of one link in kilograms, 2.80e-5 kg. Total catheter mass 1.12 g."""

# --------------------------------------------------------------------------------------
# Torsion
# --------------------------------------------------------------------------------------
#
# What was missing. Until this revision every interior node was a universal joint (pitch
# then yaw) and nothing else, so the shaft had no degree of freedom about its own axis.
# That has two consequences, and only the first was recorded at the time:
#
# 1. No torque storage. A real shaft winds up when friction resists rotation and releases
#    the stored energy as whip; the chain could do neither.
# 2. Roll was never transmitted 1:1. A universal joint is a Cardan joint: through a bend it
#    transmits rotation non-uniformly, ``tan(phi_out) = tan(phi_in) / cos(beta)``. Chained
#    along the arch the errors add, and the tip spin oscillates around the commanded roll
#    by up to 13 degrees over ten nodes at the tightest arch curvature. The exact identity,
#    proved in ``tests/test_torsion.py``, is that the tip spin error equals the sum of the
#    intrinsic twists ``tau(a, b)`` of the universal joints, defined in
#    :mod:`catheter_nav_lab.mechanics.torsion`.
#
# The model now follows Discrete Elastic Rods (Bergou, Wardetzky, Robinson, Audoly and
# Grinspun, ACM TOG 27(3):63, 2008, sections 4.2.2 and 5): the twist at node ``i`` is the
# angle ``m_i`` between the material frame of the child link and the parent's material
# frame parallel-transported onto it, and the twisting energy is
# ``sum_i beta m_i^2 / lbar_i`` with ``lbar_i = 2 L`` for equal links, i.e. a spring of
# stiffness ``beta / L`` per node with ``beta = GJ``. A third revolute joint about the child
# link's own axis carries ``m_i``; the correction that makes its spring act on ``m_i``
# rather than on the raw joint coordinate is applied by
# :class:`catheter_nav_lab.mechanics.torsion.TorsionCoupling`.

POISSON_RATIO = 0.4
"""Effective Poisson ratio of the shaft, used only to derive the torsional rigidity.

For an isotropic tube ``G = E / (2 (1 + nu))`` and the polar moment of the annulus is
exactly twice its second moment, ``J = 2 I``, so ``GJ / EI = 1 / (1 + nu)``. Thermoplastic
shaft polymers sit at roughly ``nu = 0.35 .. 0.45``; 0.4 gives ``GJ / EI = 0.714``.

**This is an isotropic estimate of a composite, and the weakest number in the torsion
model.** A braided shaft is not isotropic: Carey, Fahim and Munro (J Biomed Mater Res B
70B:73-81, 2004) design braided catheters against *separate* axial, flexural and torsional
rigidity targets, which is exactly the freedom a braid gives a designer, and Chen, Bretl and
Pham (arXiv:2310.00911) identify the twist-to-bend stiffness ratio of real cables as its own
parameter. No measured ``GJ`` for a 5 Fr braided diagnostic catheter could be obtained for
this revision — the two primary sources with commercial-catheter measurements were not
accessible — so the ratio is exposed as :attr:`CatheterSpec.poisson_ratio` rather than
buried, and every windup the model predicts scales as ``1 / GJ``.
"""


def polar_moment_of_area(
    outer_diameter: float = OUTER_DIAMETER, inner_diameter: float = INNER_DIAMETER
) -> float:
    """Return the polar moment of area of the annular cross-section.

    ``J = pi (d_o^4 - d_i^4) / 32``, exactly twice :func:`second_moment_of_area`. For a
    circular section the torsion constant equals the polar moment, so no warping
    correction is needed.

    Args:
        outer_diameter: Outer diameter in metres.
        inner_diameter: Lumen diameter in metres.

    Returns:
        The polar moment of area in metres to the fourth.
    """
    return math.pi * (outer_diameter**4 - inner_diameter**4) / 32.0


def torsional_rigidity(
    youngs_modulus: float = YOUNGS_MODULUS,
    poisson_ratio: float = POISSON_RATIO,
    outer_diameter: float = OUTER_DIAMETER,
    inner_diameter: float = INNER_DIAMETER,
) -> float:
    """Return ``GJ`` for an isotropic tube, in newton metres squared.

    ``G = E / (2 (1 + nu))`` and ``J`` from :func:`polar_moment_of_area`. At the default
    values ``GJ = EI / 1.4 = 2.4011e-4 N.m^2``.

    Args:
        youngs_modulus: Effective modulus in pascals.
        poisson_ratio: Effective Poisson ratio.
        outer_diameter: Outer diameter in metres.
        inner_diameter: Lumen diameter in metres.

    Returns:
        The torsional rigidity in newton metres squared.
    """
    shear_modulus = youngs_modulus / (2.0 * (1.0 + poisson_ratio))
    return shear_modulus * polar_moment_of_area(outer_diameter, inner_diameter)


def twist_stiffness(
    rigidity: float | None = None, segment_length: float = SEGMENT_LENGTH
) -> float:
    """Return the spring constant at each twist joint, in newton metres per radian.

    **Derivation.** A shaft of torsional rigidity ``GJ`` twisted uniformly at rate ``m'``
    carries torque ``T = GJ m'``. Over one segment the relative rotation is ``m = m' L``,
    so ``k_t = T / m = GJ / L`` — the same identity as :func:`bending_stiffness`, and the
    same per-node spring that the discrete twisting energy of Bergou et al. (2008),
    ``beta m_i^2 / lbar_i`` with ``lbar_i = 2 L``, reduces to.

    Args:
        rigidity: ``GJ`` in newton metres squared. Defaults to the 5 Fr value.
        segment_length: Link length in metres.

    Returns:
        The twist spring constant in newton metres per radian.
    """
    if rigidity is None:
        rigidity = torsional_rigidity()
    return rigidity / segment_length


def torsion_discretisation_ratio(segment_count: int = SEGMENT_COUNT) -> float:
    """Return the ratio of discrete to continuum twist under an end torque.

    ``N`` links carry ``N - 1`` twist springs in series, so the chain twists by
    ``T (N - 1) / k_t`` where the continuum twists by ``T N L / GJ``: the ratio is
    ``(N - 1) / N``, 0.975 at N = 40. The chain is 2.5 % stiff in torsion, against 3.72 %
    in bending, and for the same reason: the first and last half-links are rigid.

    Args:
        segment_count: Number of links.

    Returns:
        The dimensionless ratio, in (0, 1).
    """
    return (segment_count - 1) / segment_count


def tip_twist(
    torque: float,
    rigidity: float | None = None,
    total_length: float = TOTAL_LENGTH,
    segment_count: int = SEGMENT_COUNT,
) -> float:
    """Predict the static twist of the clamped chain under a pure torque at the tip.

    ``T L_total / GJ`` corrected by :func:`torsion_discretisation_ratio`. Unlike the bending
    prediction this one is independent of where on the distal link the torque acts, because
    a pure couple has no lever arm. It is what ``scripts/validate_torsion.py`` measures.

    Args:
        torque: Axial torque at the tip, in newton metres.
        rigidity: ``GJ`` in newton metres squared. Defaults to the 5 Fr value.
        total_length: Catheter length in metres.
        segment_count: Number of links.

    Returns:
        The predicted tip twist in radians, relative to the proximal link.
    """
    if rigidity is None:
        rigidity = torsional_rigidity()
    return torque * total_length / rigidity * torsion_discretisation_ratio(segment_count)


TWIST_STIFFNESS = twist_stiffness()
"""Spring constant at each twist joint, 3.0014e-2 N.m/rad.

``GJ / L`` with ``GJ = 2.4011e-4 N.m^2`` and ``L = 0.008 m``. Unlike the bending springs,
the twist springs do **not** hold a zero target: the target is rewritten every physics step
by :class:`catheter_nav_lab.mechanics.torsion.TorsionCoupling` so that the spring acts on
the discrete-elastic-rod twist ``m_i`` rather than on the joint coordinate. Holding zero
instead would turn the Cardan error of the two bending joints into a spurious cogging torque
of up to ``k_t * beta^2 / 4`` per node — 6.8e-4 N.m at the tightest arch node, ten times
the friction torque of one wall contact at the measured Phase 1 peak force
(``0.5 * 0.145 N * 0.83 mm = 6e-5 N.m``), which is exactly the signal the twist exists to
resolve.
"""

TWIST_ARMATURE = 1.21e-7
"""Additional joint-space inertia at each twist joint, in kilogram metres squared.

The same rule as :data:`ARMATURE`, for the same reason. A link's inertia about its own axis
is ``m (r_o^2 + r_i^2) / 2 = 1.3e-11 kg.m^2``, which puts the bare twist mode at
``sqrt(k_t / J) = 4.8e4 rad/s`` and ``omega dt = 96`` — far worse than bending, because a
thin shaft has almost no polar inertia. That mode is physical in kind (a torsional wave
crosses the real shaft in well under a millisecond) but irrelevant in effect: Bergou et al.
(2008, section 5) treat the material frame as quasi-static precisely because twist waves are
much faster than the bending dynamics that matter.

``omega dt <= 1`` requires ``J_eff >= k_t dt^2 = 1.2006e-7``; rounded up to three
significant figures, 1.21e-7, giving ``omega dt = 0.996``. It is 9300 times the link's polar
inertia, which is the price of treating twist quasi-statically with an explicit-time
articulation solver, and it is recorded rather than hidden: transient twist response is
artificially slow, and ``scripts/validate_torsion.py`` sweeps it to show the static twist has
stopped depending on it.
"""

_TWIST_EFFECTIVE_INERTIA = (
    SEGMENT_MASS * ((OUTER_DIAMETER / 2.0) ** 2 + (INNER_DIAMETER / 2.0) ** 2) / 2.0
    + TWIST_ARMATURE
)
"""Joint-space inertia a twist joint actually sees: the link's polar inertia plus the
armature."""

TWIST_DAMPING = 2.0 * 2.0 * math.sqrt(TWIST_STIFFNESS * _TWIST_EFFECTIVE_INERTIA)
"""Damping at each twist joint, 2.4107e-4 N.m.s/rad.

``2 zeta sqrt(k_t J_eff)`` at ``zeta = 2``, exactly as for bending. The slow root is
``omega (zeta - sqrt(zeta^2 - 1)) = 133 rad/s``, a 7.5 ms time constant, inside the 8 ms
control period: the twist distribution re-reaches equilibrium between actions, which is the
quasi-static material frame of Bergou et al. reproduced at the control level.
"""


@dataclass(frozen=True)
class CatheterSpec:
    """A complete catheter description.

    Attributes:
        name: Identifier, used as the generated filename stem.
        outer_diameter: Shaft outer diameter in metres.
        inner_diameter: Lumen diameter in metres.
        youngs_modulus: Effective flexural modulus in pascals.
        linear_density: Mass per unit length in kilograms per metre.
        segment_count: Number of rigid links.
        segment_length: Length of one link in metres.
        insertion_range: Travel of the proximal insertion joint in metres.
        poisson_ratio: Effective Poisson ratio, which sets ``GJ / EI = 1 / (1 + nu)``.
        torsional_compliance: ``True`` gives every node a twist joint (the current model);
            ``False`` reproduces the Phase 1 chain, torsionally rigid, for ablations.
    """

    name: str
    outer_diameter: float
    inner_diameter: float
    youngs_modulus: float
    linear_density: float
    segment_count: int
    segment_length: float
    insertion_range: float
    poisson_ratio: float = POISSON_RATIO
    torsional_compliance: bool = True

    def __post_init__(self) -> None:
        if self.inner_diameter >= self.outer_diameter:
            raise ValueError(
                f"{self.name}: the lumen ({self.inner_diameter} m) must be narrower than "
                f"the shaft ({self.outer_diameter} m)"
            )
        if self.segment_count < 2:
            raise ValueError(f"{self.name}: a chain needs at least 2 links")
        if self.segment_length <= 0.0 or self.insertion_range <= 0.0:
            raise ValueError(f"{self.name}: lengths must be positive")
        if not -1.0 < self.poisson_ratio <= 0.5:
            raise ValueError(
                f"{self.name}: a Poisson ratio must lie in (-1, 0.5], got {self.poisson_ratio}"
            )

    @property
    def total_length(self) -> float:
        """Total catheter length in metres."""
        return self.segment_count * self.segment_length

    @property
    def outer_radius(self) -> float:
        """Shaft outer radius in metres."""
        return self.outer_diameter / 2.0

    @property
    def cross_section_area(self) -> float:
        """Annular cross-section area in metres squared."""
        return math.pi * (self.outer_diameter**2 - self.inner_diameter**2) / 4.0

    @property
    def effective_density(self) -> float:
        """Density that reproduces :attr:`linear_density` over the annulus, in kg/m3.

        A derived bookkeeping quantity, not a material property: the geometric model omits
        the steel braid and the radiopaque filler, so the density has to absorb them.
        """
        return self.linear_density / self.cross_section_area

    @property
    def second_moment(self) -> float:
        """Second moment of area in metres to the fourth."""
        return second_moment_of_area(self.outer_diameter, self.inner_diameter)

    @property
    def flexural_rigidity(self) -> float:
        """``EI`` in newton metres squared."""
        return self.youngs_modulus * self.second_moment

    @property
    def segment_mass(self) -> float:
        """Mass of one link in kilograms."""
        return self.linear_density * self.segment_length

    @property
    def total_mass(self) -> float:
        """Total catheter mass in kilograms."""
        return self.linear_density * self.total_length

    @property
    def bending_stiffness(self) -> float:
        """Torsional spring constant at each bending joint, in N.m/rad."""
        return bending_stiffness(self.flexural_rigidity, self.segment_length)

    @property
    def polar_moment(self) -> float:
        """Polar moment of area in metres to the fourth, ``2 I`` for an annulus."""
        return polar_moment_of_area(self.outer_diameter, self.inner_diameter)

    @property
    def torsional_rigidity(self) -> float:
        """``GJ`` in newton metres squared, from the isotropic relation."""
        return torsional_rigidity(
            self.youngs_modulus, self.poisson_ratio, self.outer_diameter, self.inner_diameter
        )

    @property
    def twist_stiffness(self) -> float:
        """Spring constant at each twist joint, ``GJ / L``, in N.m/rad."""
        return twist_stiffness(self.torsional_rigidity, self.segment_length)

    @property
    def joints_per_node(self) -> int:
        """Revolute joints per interior node: 3 with torsional compliance, 2 without."""
        return 3 if self.torsional_compliance else 2

    @property
    def body_count(self) -> int:
        """Bodies in the generated articulation, base and carrier included.

        ``2 + N + (joints_per_node - 1)(N - 1)``: 120 with torsion, 81 without.
        """
        return 2 + self.segment_count + (self.joints_per_node - 1) * (self.segment_count - 1)

    @property
    def dof_count(self) -> int:
        """Degrees of freedom: insertion, roll, and the node joints. 119 or 80."""
        return 2 + self.joints_per_node * (self.segment_count - 1)


CATHETER_SPEC = CatheterSpec(
    name="catheter_5f",
    outer_diameter=OUTER_DIAMETER,
    inner_diameter=INNER_DIAMETER,
    youngs_modulus=YOUNGS_MODULUS,
    linear_density=LINEAR_DENSITY,
    segment_count=SEGMENT_COUNT,
    segment_length=SEGMENT_LENGTH,
    insertion_range=INSERTION_RANGE,
)
"""The current catheter: 5 French, 40 links of 8 mm, EI = 3.3616e-4 N.m^2,
GJ = 2.4011e-4 N.m^2, a bending pair and a twist joint at every node."""

CATHETER_SPEC_RIGID = replace(CATHETER_SPEC, name="catheter_5f_rigid", torsional_compliance=False)
"""The Phase 1 chain, torsionally rigid, kept buildable for ablations.

Identical to :data:`CATHETER_SPEC` in every bending and mass property, so any difference
measured between the two is attributable to the twist degree of freedom alone.
"""

CATHETER_SPECS = {spec.name: spec for spec in (CATHETER_SPEC, CATHETER_SPEC_RIGID)}
"""Every buildable catheter, by name. Configurations refer to a variant by this string
rather than by holding the dataclass, so they stay plain data."""
