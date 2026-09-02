"""Centreline projection, tested against cases with a closed-form answer.

The projection turns a tip position into the three quantities the task is defined in:
progress along the vessel, lateral offset from the centreline, and clearance to the wall. All
three are used both in the observation and, indirectly, in the safety argument, so they are
tested against straight and circular centrelines where the right answer can be written down
rather than measured.

Needs ``torch`` and ``numpy``. No simulator.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.assets.catheter_spec import CATHETER_SPEC  # noqa: E402
from catheter_nav_lab.geometry.centerline import (  # noqa: E402
    Centerline,
    build_centerline,
    parallel_transport_frames,
)
from catheter_nav_lab.navigation.progress import (  # noqa: E402
    CenterlineTensors,
    lookahead_tangents,
    project_to_centerline,
)

CATHETER_RADIUS = CATHETER_SPEC.outer_radius
SPACING = 2.0e-3


def straight_centerline(length: float = 0.20, radius: float = 0.010) -> Centerline:
    """Build a straight centreline along +X with a constant lumen radius.

    Args:
        length: Centreline length in metres.
        radius: Constant lumen radius in metres.

    Returns:
        A centreline whose projection has a closed-form answer.
    """
    stations = int(round(length / SPACING)) + 1
    axis = np.linspace(0.0, length, stations)
    points = np.stack([axis, np.zeros(stations), np.zeros(stations)], axis=1)
    tangent, normal, binormal = parallel_transport_frames(points)
    return Centerline(
        points=points,
        tangent=tangent,
        normal=normal,
        binormal=binormal,
        radius=np.full(stations, radius),
        arclength=axis.copy(),
        wall_thickness=0.002,
        name="straight",
    )


def arc_centerline(sweep: float = np.pi / 2.0, curve_radius: float = 0.05) -> Centerline:
    """Build a circular-arc centreline in the X-Z plane.

    Args:
        sweep: Arc angle in radians.
        curve_radius: Radius of curvature in metres.

    Returns:
        A centreline whose arclength is exactly ``curve_radius * angle``.
    """
    stations = 200
    angle = np.linspace(0.0, sweep, stations)
    points = np.stack(
        [curve_radius * np.sin(angle), np.zeros(stations), curve_radius * (1 - np.cos(angle))],
        axis=1,
    )
    tangent, normal, binormal = parallel_transport_frames(points)
    return Centerline(
        points=points,
        tangent=tangent,
        normal=normal,
        binormal=binormal,
        radius=np.full(stations, 0.010),
        arclength=curve_radius * angle,
        wall_thickness=0.002,
        name="arc",
    )


@pytest.fixture(scope="module")
def straight() -> CenterlineTensors:
    """A straight centreline on the CPU."""
    return CenterlineTensors(straight_centerline(), device="cpu")


@pytest.fixture(scope="module")
def aorta() -> CenterlineTensors:
    """The real phantom centreline on the CPU."""
    return CenterlineTensors(build_centerline(), device="cpu")


# --------------------------------------------------------------------------------------
# Straight centreline: everything has a closed form
# --------------------------------------------------------------------------------------


def test_a_point_on_the_axis_projects_to_itself(straight) -> None:
    """On-axis, the lateral offset is zero and progress is the position over the length."""
    tip = torch.tensor([[0.10, 0.0, 0.0]])
    result = project_to_centerline(tip, straight, CATHETER_RADIUS)

    assert float(result["arclength"]) == pytest.approx(0.10, abs=SPACING / 2.0)
    assert float(result.progress) == pytest.approx(0.5, abs=0.01)
    assert float(result["lateral_distance"]) == pytest.approx(0.0, abs=1e-7)


def test_an_offset_point_reports_its_offset(straight) -> None:
    """A tip 2 mm off axis reports a 2 mm lateral distance and the matching clearance.

    Clearance is ``r_lumen - |lateral| - r_catheter``, so at a 10 mm lumen, a 2 mm offset and
    a 0.833 mm shaft radius it is 7.167 mm.
    """
    tip = torch.tensor([[0.10, 0.002, 0.0]])
    result = project_to_centerline(tip, straight, CATHETER_RADIUS)

    assert float(result["lateral_distance"]) == pytest.approx(0.002, abs=1e-7)
    assert float(result.clearance) == pytest.approx(0.010 - 0.002 - CATHETER_RADIUS, abs=1e-7)


def test_clearance_goes_negative_outside_the_wall(straight) -> None:
    """A tip beyond the lumen radius reports negative clearance rather than a clamped zero.

    Penetration is physically impossible but numerically reachable during a solver transient,
    so the sign carries information and must not be clamped away.
    """
    tip = torch.tensor([[0.10, 0.015, 0.0]])
    result = project_to_centerline(tip, straight, CATHETER_RADIUS)
    assert float(result.clearance) < 0.0


def test_the_lateral_frame_separates_the_two_directions(straight) -> None:
    """Offsets along the normal and the binormal land in different observation slots.

    Collapsing them to a single distance would lose which way the catheter is pressing, which
    is exactly what a policy needs to know to move off the wall.
    """
    tips = torch.tensor([[0.10, 0.003, 0.0], [0.10, 0.0, 0.003]])
    result = project_to_centerline(tips, straight, CATHETER_RADIUS)
    lateral = result["lateral"]

    assert float(lateral[0].abs().max()) == pytest.approx(0.003, abs=1e-7)
    assert float(lateral[1].abs().max()) == pytest.approx(0.003, abs=1e-7)
    # The two offsets are orthogonal, so they cannot occupy the same slot.
    assert float(torch.dot(lateral[0], lateral[1])) == pytest.approx(0.0, abs=1e-9)


def test_progress_runs_from_zero_to_one(straight) -> None:
    """The access point is 0 and the goal is 1."""
    tips = torch.tensor([[0.0, 0.0, 0.0], [0.20, 0.0, 0.0]])
    result = project_to_centerline(tips, straight, CATHETER_RADIUS)
    assert float(result.progress[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(result.progress[1]) == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------------------
# Curved centreline
# --------------------------------------------------------------------------------------


def test_arclength_on_an_arc_matches_radius_times_angle() -> None:
    """On a circular arc the projection recovers the analytic arclength.

    This is the property a Euclidean distance to the goal would not have, and it is why the
    task is defined in arclength: on the aortic arch a tip in the descending aorta can be
    closer to the goal in straight-line distance than one that has correctly rounded the
    apex.
    """
    curve_radius = 0.05
    tensors = CenterlineTensors(arc_centerline(curve_radius=curve_radius), device="cpu")

    for angle in (0.2, 0.7, 1.2):
        point = torch.tensor(
            [[curve_radius * np.sin(angle), 0.0, curve_radius * (1.0 - np.cos(angle))]],
            dtype=torch.float32,
        )
        result = project_to_centerline(point, tensors, CATHETER_RADIUS)
        assert float(result["arclength"]) == pytest.approx(curve_radius * angle, abs=1e-3)


# --------------------------------------------------------------------------------------
# Look-ahead
# --------------------------------------------------------------------------------------


def test_zero_lookahead_returns_the_local_tangent(straight) -> None:
    """A look-ahead of zero is the tangent at the tip's own station."""
    station = torch.tensor([20])
    ahead = lookahead_tangents(station, straight, (0.0,), SPACING)
    assert torch.allclose(ahead[0, 0], straight.tangent[20])


def test_lookahead_clamps_at_the_goal(straight) -> None:
    """Looking past the end repeats the final tangent instead of wrapping.

    Wrapping would hand the policy the vessel entrance tangent while the tip is at the goal,
    a discontinuity with no physical meaning.
    """
    last = straight.station_count - 1
    station = torch.tensor([last])
    ahead = lookahead_tangents(station, straight, (0.05,), SPACING)
    assert torch.allclose(ahead[0, 0], straight.tangent[last])


def test_lookahead_shape_follows_the_request(aorta) -> None:
    """One unit tangent per requested distance, per environment."""
    station = torch.tensor([10, 40, 90])
    distances = (0.005, 0.015, 0.030)
    ahead = lookahead_tangents(station, aorta, distances, SPACING)

    assert ahead.shape == (3, len(distances), 3)
    assert torch.allclose(torch.linalg.norm(ahead, dim=2), torch.ones(3, len(distances)), atol=1e-5)


def test_lookahead_turns_through_the_arch(aorta) -> None:
    """Looking 30 mm ahead near the apex gives a different tangent from the local one.

    If it did not, the look-ahead would be carrying no information exactly where the vessel
    turns most, which is where the policy most needs it.
    """
    apex = int(torch.argmax(aorta.points[:, 2]))
    station = torch.tensor([apex])
    ahead = lookahead_tangents(station, aorta, (0.030,), SPACING)
    alignment = float(torch.dot(ahead[0, 0], aorta.tangent[apex]))
    assert alignment < 0.95


# --------------------------------------------------------------------------------------
# Batching and the real phantom
# --------------------------------------------------------------------------------------


def test_batched_projection_matches_the_loop(aorta) -> None:
    """Projecting many tips at once agrees with projecting them one at a time."""
    generator = torch.Generator().manual_seed(20260903)
    tips = aorta.points[torch.randint(0, aorta.station_count, (16,), generator=generator)]
    tips = tips + 0.001 * torch.randn(16, 3, generator=generator)

    batched = project_to_centerline(tips, aorta, CATHETER_RADIUS)
    for index in range(16):
        single = project_to_centerline(tips[index : index + 1], aorta, CATHETER_RADIUS)
        assert int(single["station"]) == int(batched["station"][index])
        assert float(single.clearance) == pytest.approx(float(batched.clearance[index]), abs=1e-7)


def test_stations_on_the_phantom_project_to_themselves(aorta) -> None:
    """Every centreline station projects to itself with zero lateral offset.

    A frame or indexing error would show up here as a station that finds a different one as
    its nearest, which no amount of visual inspection would catch.
    """
    result = project_to_centerline(aorta.points, aorta, CATHETER_RADIUS)
    expected = torch.arange(aorta.station_count)
    assert bool((result["station"] == expected).all())
    assert float(result["lateral_distance"].abs().max()) < 1e-5


def test_a_centered_catheter_has_positive_clearance_everywhere(aorta) -> None:
    """A tip on the centreline never reports a wall collision.

    The tightest lumen is 11 mm and the shaft radius is 0.83 mm, so the minimum clearance
    should be about 10.2 mm. If this failed, the phantom would be too narrow for the
    catheter and the task unsolvable for a purely geometric reason.
    """
    result = project_to_centerline(aorta.points, aorta, CATHETER_RADIUS)
    assert float(result.clearance.min()) > 0.0
    assert float(result.clearance.min()) == pytest.approx(0.011 - CATHETER_RADIUS, abs=1e-4)


def test_the_goal_is_the_final_station(aorta) -> None:
    """The navigation target is the end of the centreline, at progress 1."""
    result = project_to_centerline(aorta.goal[None, :], aorta, CATHETER_RADIUS)
    assert float(result.progress) == pytest.approx(1.0, abs=1e-6)
