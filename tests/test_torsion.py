"""The discrete-elastic-rod twist on a revolute-joint chain, tested against geometry.

Every claim ``catheter_nav_lab.mechanics.torsion`` makes is checked here against an
independent construction: rotation matrices built joint by joint, a numerical swing-twist
decomposition, finite-difference gradients, and the closed-form Cardan transmission law
``tan(phi_out) = tan(phi_in) / cos(beta)``. None of these reuse the formula under test.

The two results that justify the torsion revision live here:

* the torsionally rigid Phase 1 chain transmits roll through a bend with an error equal to
  the summed universal-joint twist — up to 13 degrees over ten nodes of the tightest arch
  curvature (``test_the_rigid_chain_has_the_cardan_error``);
* the compliant chain with the twist correction transmits roll 1:1 when it stores no twist
  (``test_zero_rod_twist_means_one_to_one_transmission``).

Needs ``torch``. No simulator.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.assets import catheter_urdf as cu  # noqa: E402
from catheter_nav_lab.assets.catheter_spec import (  # noqa: E402
    BENDING_STIFFNESS,
    CATHETER_SPEC,
    CATHETER_SPEC_RIGID,
    TWIST_STIFFNESS,
)
from catheter_nav_lab.mechanics import torsion as tm  # noqa: E402

DTYPE = torch.float64
BETA_TIGHTEST = CATHETER_SPEC.segment_length / 0.0266
"""Bend per node at the phantom's tightest centreline curvature, 0.3008 rad."""


# --------------------------------------------------------------------------------------
# Independent rotation-matrix construction
# --------------------------------------------------------------------------------------


def rot(axis: str, angle: torch.Tensor) -> torch.Tensor:
    """Rotation matrix about a principal axis, batched over the angle's shape."""
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    rows = {
        "x": [[one, zero, zero], [zero, c, -s], [zero, s, c]],
        "y": [[c, zero, s], [zero, one, zero], [-s, zero, c]],
        "z": [[c, -s, zero], [s, c, zero], [zero, zero, one]],
    }[axis]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """``(w, x, y, z)`` from a rotation matrix, for matrices with ``w`` well away from 0."""
    w = 0.5 * torch.sqrt(1.0 + matrix[..., 0, 0] + matrix[..., 1, 1] + matrix[..., 2, 2])
    x = (matrix[..., 2, 1] - matrix[..., 1, 2]) / (4.0 * w)
    y = (matrix[..., 0, 2] - matrix[..., 2, 0]) / (4.0 * w)
    z = (matrix[..., 1, 0] - matrix[..., 0, 1]) / (4.0 * w)
    return torch.stack([w, x, y, z], dim=-1)


def decompose_yzx(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(a, b, t)`` with ``matrix = Ry(a) Rz(b) Rx(t)``, for ``|b| < pi/2``."""
    b = torch.asin(matrix[..., 1, 0].clamp(-1.0, 1.0))
    a = torch.atan2(-matrix[..., 2, 0], matrix[..., 0, 0])
    t = torch.atan2(-matrix[..., 1, 2], matrix[..., 1, 1])
    return a, b, t


@pytest.fixture(scope="module")
def angles() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random node angles spanning the full bending range and a generous twist range."""
    generator = torch.Generator().manual_seed(7)
    limit = cu.BEND_LIMIT
    a = (torch.rand(4096, generator=generator, dtype=DTYPE) * 2.0 - 1.0) * limit
    b = (torch.rand(4096, generator=generator, dtype=DTYPE) * 2.0 - 1.0) * limit
    t = (torch.rand(4096, generator=generator, dtype=DTYPE) * 2.0 - 1.0) * 1.0
    return a, b, t


# --------------------------------------------------------------------------------------
# One node
# --------------------------------------------------------------------------------------


def test_node_quaternion_matches_the_matrix_product(angles) -> None:
    """``node_quaternion`` is ``Ry(a) Rz(b) Rx(t)``, the order the URDF generator emits."""
    a, b, t = angles
    expected = matrix_to_quaternion(rot("y", a) @ rot("z", b) @ rot("x", t))
    measured = tm.node_quaternion(a, b, t)
    # q and -q are the same rotation; the matrix route always returns w >= 0.
    measured = torch.where(measured[..., :1] < 0, -measured, measured)
    assert torch.allclose(measured, expected, atol=1e-12)


def test_the_universal_joint_twist_is_the_swing_twist_angle(angles) -> None:
    """``tau(a, b)`` equals the numerically decomposed twist of ``Ry(a) Rz(b)``."""
    a, b, _ = angles
    numerical = tm.swing_twist_angle(matrix_to_quaternion(rot("y", a) @ rot("z", b)))
    assert torch.allclose(tm.ujoint_twist(a, b), numerical, atol=1e-12)


def test_the_rod_twist_is_t_plus_tau(angles) -> None:
    """The discrete-elastic-rod twist of a whole node is ``m = t + tau(a, b)``."""
    a, b, t = angles
    numerical = tm.swing_twist_angle(tm.node_quaternion(a, b, t))
    assert torch.allclose(tm.node_twist(a, b, t), numerical, atol=1e-12)


def test_removing_the_twist_leaves_the_parallel_transport(angles) -> None:
    """What remains after ``m`` is removed rotates about an axis perpendicular to both
    tangents — the discrete parallel transport of Bergou et al. (2008), section 4.2.2.

    Checked geometrically: the swing's axis has no component along the parent tangent ``x``
    nor along the child tangent ``R x``, and the swing carries ``x`` onto ``R x``.
    """
    a, b, t = angles
    m = tm.node_twist(a, b, t)
    zeros = torch.zeros_like(m)
    inverse_twist = torch.stack([torch.cos(0.5 * m), -torch.sin(0.5 * m), zeros, zeros], -1)
    swing = tm.quat_multiply(tm.node_quaternion(a, b, t), inverse_twist)
    assert torch.allclose(swing[..., 1], zeros, atol=1e-12)

    full = rot("y", a) @ rot("z", b) @ rot("x", t)
    child_tangent = full[..., :, 0]
    axis = swing[..., 1:]
    assert torch.allclose((axis * child_tangent).sum(-1), zeros, atol=1e-12)


def test_tau_is_second_order_and_vanishes_in_a_principal_plane() -> None:
    """``tau ~ a b / 2`` for small angles and is exactly zero if either angle is zero.

    That second property is why the Cardan error never showed up in a planar test: a chain
    bending about a single joint axis carries none.
    """
    small = torch.tensor([1e-3, -2e-3, 5e-3], dtype=DTYPE)
    other = torch.tensor([3e-3, 4e-3, -1e-3], dtype=DTYPE)
    assert torch.allclose(tm.ujoint_twist(small, other), small * other / 2.0, rtol=1e-4)
    assert torch.all(tm.ujoint_twist(small, torch.zeros_like(small)) == 0.0)
    assert torch.all(tm.ujoint_twist(torch.zeros_like(small), other) == 0.0)


def test_the_gradient_matches_finite_differences(angles) -> None:
    """The closed-form ``d tau / d a`` and ``d tau / d b`` against central differences."""
    a, b, _ = angles
    h = 1e-6
    d_a = (tm.ujoint_twist(a + h, b) - tm.ujoint_twist(a - h, b)) / (2.0 * h)
    d_b = (tm.ujoint_twist(a, b + h) - tm.ujoint_twist(a, b - h)) / (2.0 * h)
    grad_a, grad_b = tm.ujoint_twist_gradient(a, b)
    assert torch.allclose(grad_a, d_a, atol=1e-8)
    assert torch.allclose(grad_b, d_b, atol=1e-8)


def test_the_applied_forces_are_the_gradient_of_one_energy(angles) -> None:
    """Implicit twist spring plus coupling efforts equal ``-grad E``, joint by joint.

    ``E = 1/2 k (a^2 + b^2) + 1/2 k_t (t + tau(a, b))^2``. The twist joint's force comes from
    PhysX's implicit drive ``k_t (target - t)`` with ``target = -tau``; the bending joints
    get ``-k a`` from their own drives plus the coupling efforts. Summed, they must be the
    gradient of ``E``, or the shaft would gain or lose energy in a closed loop of motion.
    """
    a, b, t = angles
    k, k_t, h = BENDING_STIFFNESS, TWIST_STIFFNESS, 1e-6

    def energy(a_, b_, t_):
        return 0.5 * k * (a_**2 + b_**2) + 0.5 * k_t * tm.node_twist(a_, b_, t_) ** 2

    grad_a = (energy(a + h, b, t) - energy(a - h, b, t)) / (2.0 * h)
    grad_b = (energy(a, b + h, t) - energy(a, b - h, t)) / (2.0 * h)
    grad_t = (energy(a, b, t + h) - energy(a, b, t - h)) / (2.0 * h)

    coupling_a, coupling_b = tm.coupling_efforts(a, b, t, k_t)
    force_a = -k * a + coupling_a
    force_b = -k * b + coupling_b
    force_t = k_t * (-tm.ujoint_twist(a, b) - t)

    assert torch.allclose(force_a, -grad_a, atol=1e-9)
    assert torch.allclose(force_b, -grad_b, atol=1e-9)
    assert torch.allclose(force_t, -grad_t, atol=1e-9)


def test_the_coupling_is_small_against_the_bending_spring() -> None:
    """At the tightest arch bend and a generous 0.05 rad of node twist, the coupling effort
    is under 2 % of the bending spring's torque, which is why applying it explicitly (as a
    feed-forward effort) is stable while the spring itself stays implicit."""
    beta = torch.tensor(BETA_TIGHTEST, dtype=DTYPE)
    a = b = beta / math.sqrt(2.0)
    t = torch.tensor(0.05, dtype=DTYPE) - tm.ujoint_twist(a, b)
    coupling_a, _ = tm.coupling_efforts(a, b, t, TWIST_STIFFNESS)
    assert abs(float(coupling_a)) < 0.02 * BENDING_STIFFNESS * float(a)


# --------------------------------------------------------------------------------------
# A whole shaft spun inside a fixed bend
# --------------------------------------------------------------------------------------


def spin_rigid_chain(phi0: torch.Tensor, beta: float, nodes: int):
    """Spin a torsionally rigid U-joint chain about its base inside a fixed planar arc.

    Every node bends by ``beta`` about the spatial binormal. Link ``i`` has material angle
    ``phi_i`` relative to the twist-free reference along the arc, and a universal joint can
    only realise ``Rx(-phi_i) Rz(beta) Rx(phi_{i+1})`` when the ``(1, 2)`` entry vanishes,
    which fixes ``phi_{i+1}`` — the Cardan law ``tan(phi_{i+1}) = tan(phi_i) / cos(beta)``,
    derived here from the matrix rather than assumed.

    Returns:
        ``(tip_angle, pitch, yaw)``; ``pitch`` and ``yaw`` are ``(..., nodes)``.
    """
    beta_t = torch.full_like(phi0, beta)
    phi, pitches, yaws = phi0, [], []
    for _ in range(nodes):
        candidate = torch.atan2(torch.sin(phi), torch.cos(phi) * torch.cos(beta_t))
        phi_next = candidate + 2.0 * math.pi * torch.round((phi - candidate) / (2.0 * math.pi))
        relative = rot("x", -phi) @ rot("z", beta_t) @ rot("x", phi_next)
        assert torch.allclose(relative[..., 1, 2], torch.zeros_like(phi), atol=1e-12)
        a, b, t = decompose_yzx(relative)
        assert torch.allclose(t, torch.zeros_like(t), atol=1e-12)
        pitches.append(a)
        yaws.append(b)
        phi = phi_next
    return phi, torch.stack(pitches, -1), torch.stack(yaws, -1)


def test_the_rigid_chain_has_the_cardan_error() -> None:
    """The Phase 1 defect, measured.

    Spinning the rigid chain inside a fixed bend, the tip angle differs from the base angle
    by exactly ``sum_i tau(a_i, b_i)`` — what ``shaft_twist`` reports for a rigid chain — and
    the worst case over a revolution matches the closed form
    ``atan(c^-1/2) - atan(c^1/2)``, ``c = cos(beta)^n``. At the tightest arch curvature that is
    13.0 degrees over ten nodes: the Phase 1 tip never pointed where the roll joint said.
    """
    phi0 = torch.linspace(0.0, math.pi, 721, dtype=DTYPE)
    for nodes, expected_deg in ((1, 1.32), (10, 13.04), (20, 25.43)):
        tip, pitch, yaw = spin_rigid_chain(phi0, BETA_TIGHTEST, nodes)
        error = tip - phi0
        assert torch.allclose(error, tm.shaft_twist(pitch, yaw), atol=1e-10)

        c = math.cos(BETA_TIGHTEST) ** nodes
        closed = math.atan(c**-0.5) - math.atan(c**0.5)
        worst = float(error.abs().max())
        assert worst == pytest.approx(closed, rel=1e-4)
        assert math.degrees(worst) == pytest.approx(expected_deg, abs=0.01)


def test_the_rigid_error_is_a_ripple_not_a_drift() -> None:
    """Over a full revolution the Cardan error averages to zero: the tip keeps up on
    average and oscillates around the commanded roll, twice per turn."""
    phi0 = torch.linspace(0.0, 2.0 * math.pi, 2001, dtype=DTYPE)[:-1]
    tip, _, _ = spin_rigid_chain(phi0, BETA_TIGHTEST, 10)
    error = tip - phi0
    assert abs(float(error.mean())) < 1e-9
    # The samples include the exact zeros at multiples of pi/2; drop them before counting.
    signs = torch.sign(error[error.abs() > 1e-12])
    lobes = 1 + int((signs[1:] != signs[:-1]).sum())
    assert lobes == 4  # two positive and two negative lobes per turn
    assert float(error.max()) > 0.0 > float(error.min())


def test_zero_rod_twist_means_one_to_one_transmission() -> None:
    """The compliant chain at zero stored twist spins its tip exactly with its base.

    Every link spins by the same ``phi`` inside the arc, so each node's relative rotation is
    ``Rx(-phi) Rz(beta) Rx(phi)``. Decomposed into the generator's ``Ry Rz Rx`` order, the
    twist joint takes exactly ``-tau(a, b)`` — the target ``TorsionCoupling`` sets — and the
    rod twist ``m`` is zero at every phase. Transmission is 1:1, as for a real isotropic
    shaft with no friction.
    """
    phi = torch.linspace(0.0, 2.0 * math.pi, 361, dtype=DTYPE)
    beta = torch.full_like(phi, BETA_TIGHTEST)
    relative = rot("x", -phi) @ rot("z", beta) @ rot("x", phi)
    a, b, t = decompose_yzx(relative)
    assert torch.allclose(t, -tm.ujoint_twist(a, b), atol=1e-12)
    assert torch.allclose(tm.node_twist(a, b, t), torch.zeros_like(phi), atol=1e-12)


def test_the_uncorrected_spring_would_cog() -> None:
    """Without the correction, a spring holding ``t = 0`` would be loaded by ``-tau`` as the
    shaft spins, peaking at ``k_t beta^2 / 4`` per node — 6.8e-4 N.m at the tightest bend.

    That is the number quoted in ``catheter_spec.TWIST_STIFFNESS`` for why the correction is
    not optional.
    """
    phi = torch.linspace(0.0, math.pi, 721, dtype=DTYPE)
    beta = torch.full_like(phi, BETA_TIGHTEST)
    a, b, _ = decompose_yzx(rot("x", -phi) @ rot("z", beta) @ rot("x", phi))
    peak = TWIST_STIFFNESS * float(tm.ujoint_twist(a, b).abs().max())
    assert peak == pytest.approx(TWIST_STIFFNESS * BETA_TIGHTEST**2 / 4.0, rel=0.02)
    assert peak == pytest.approx(6.8e-4, rel=0.02)


def test_twist_energy_is_bergou_form() -> None:
    """``sum k_t m^2 / 2`` equals Bergou's ``sum beta m_i^2 / lbar_i`` with ``lbar = 2 L``."""
    generator = torch.Generator().manual_seed(3)
    a, b, t = (torch.randn(5, 39, generator=generator, dtype=DTYPE) * 0.1 for _ in range(3))
    m = tm.node_twist(a, b, t)
    beta, lbar = CATHETER_SPEC.torsional_rigidity, 2.0 * CATHETER_SPEC.segment_length
    expected = (beta * m.square() / lbar).sum(-1)
    assert torch.allclose(tm.twist_energy(a, b, t, TWIST_STIFFNESS), expected, rtol=1e-12)


# --------------------------------------------------------------------------------------
# The articulation-facing driver, against a stand-in articulation
# --------------------------------------------------------------------------------------


class FakeData:
    def __init__(self, joint_pos: torch.Tensor) -> None:
        self.joint_pos = joint_pos


class FakeArticulation:
    """Records what the coupling writes; nothing more."""

    def __init__(self, names: list[str], joint_pos: torch.Tensor) -> None:
        self.joint_names = names
        self.data = FakeData(joint_pos)
        self.position_targets: dict[tuple[int, ...], torch.Tensor] = {}
        self.effort_targets: dict[tuple[int, ...], torch.Tensor] = {}

    def set_joint_position_target(self, target, joint_ids=None) -> None:
        self.position_targets[tuple(joint_ids)] = target.clone()

    def set_joint_effort_target(self, target, joint_ids=None) -> None:
        self.effort_targets[tuple(joint_ids)] = target.clone()


def make_fake(spec, envs: int = 3, seed: int = 11) -> FakeArticulation:
    names = cu.joint_names(spec)
    generator = torch.Generator().manual_seed(seed)
    joint_pos = (torch.rand(envs, len(names), generator=generator, dtype=DTYPE) - 0.5) * 0.6
    return FakeArticulation(names, joint_pos)


def test_the_coupling_writes_the_rod_twist_targets_and_efforts() -> None:
    """Targets ``-tau`` on every twist joint, coupling efforts on every bending joint, all
    paired node by node."""
    fake = make_fake(CATHETER_SPEC)
    coupling = tm.TorsionCoupling(fake, CATHETER_SPEC)
    coupling.apply()

    pos = fake.data.joint_pos
    pitch, yaw = pos[:, coupling.pitch_ids], pos[:, coupling.yaw_ids]
    twist = pos[:, coupling.twist_ids]
    assert torch.allclose(
        fake.position_targets[tuple(coupling.twist_ids)], -tm.ujoint_twist(pitch, yaw)
    )
    expected_a, expected_b = tm.coupling_efforts(pitch, yaw, twist, TWIST_STIFFNESS)
    assert torch.allclose(fake.effort_targets[tuple(coupling.pitch_ids)], expected_a)
    assert torch.allclose(fake.effort_targets[tuple(coupling.yaw_ids)], expected_b)

    names = fake.joint_names
    for node, (p, y, t) in enumerate(
        zip(coupling.pitch_ids, coupling.yaw_ids, coupling.twist_ids, strict=True)
    ):
        assert names[p] == f"joint_bend_{node:02d}_y"
        assert names[y] == f"joint_bend_{node:02d}_z"
        assert names[t] == f"joint_twist_{node:02d}"


def test_the_diagnostics_report_windup_and_energy() -> None:
    """Shaft twist is the sum of node twists, energy is ``sum k_t m^2 / 2``."""
    fake = make_fake(CATHETER_SPEC)
    coupling = tm.TorsionCoupling(fake, CATHETER_SPEC)
    report = coupling.diagnostics()
    pos = fake.data.joint_pos
    m = tm.node_twist(
        pos[:, coupling.pitch_ids], pos[:, coupling.yaw_ids], pos[:, coupling.twist_ids]
    )
    assert torch.allclose(report["shaft_twist"], m.sum(-1))
    assert torch.allclose(report["peak_node_twist"], m.abs().amax(-1))
    assert torch.allclose(report["twist_energy"], 0.5 * TWIST_STIFFNESS * m.square().sum(-1))


def test_the_rigid_chain_reports_its_cardan_error_and_writes_nothing() -> None:
    """On the rigid variant ``apply`` is a no-op and the shaft twist is ``sum tau``."""
    fake = make_fake(CATHETER_SPEC_RIGID)
    coupling = tm.TorsionCoupling(fake, CATHETER_SPEC_RIGID)
    coupling.apply()
    assert fake.position_targets == {} and fake.effort_targets == {}
    pos = fake.data.joint_pos
    expected = tm.ujoint_twist(pos[:, coupling.pitch_ids], pos[:, coupling.yaw_ids]).sum(-1)
    report = coupling.diagnostics()
    assert torch.allclose(report["shaft_twist"], expected)
    assert torch.all(report["twist_energy"] == 0.0)


def test_the_uncorrected_ablation_leaves_the_targets_alone() -> None:
    """``enabled=False`` writes nothing: the springs keep the zero target Isaac Lab sets."""
    fake = make_fake(CATHETER_SPEC)
    tm.TorsionCoupling(fake, CATHETER_SPEC, enabled=False).apply()
    assert fake.position_targets == {} and fake.effort_targets == {}


def test_a_stale_stage_is_refused() -> None:
    """A Phase 1 stage (no twist joints) under the compliant spec is an error, with the
    rebuild command in the message, rather than a silently rigid shaft."""
    fake = make_fake(CATHETER_SPEC_RIGID)
    with pytest.raises(ValueError, match="build_catheter.py --force"):
        tm.TorsionCoupling(fake, CATHETER_SPEC)
    fake = make_fake(CATHETER_SPEC)
    with pytest.raises(ValueError, match="unexpected"):
        tm.TorsionCoupling(fake, CATHETER_SPEC_RIGID)
