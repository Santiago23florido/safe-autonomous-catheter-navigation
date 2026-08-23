"""Properties of the aortic centreline and its frame.

Every assertion here is a property the downstream code silently assumes. The station
spacing has to be uniform or navigation progress stops being proportional to distance
travelled; the frame has to be orthonormal and untwisted or the swept mesh shears; the
curve has to avoid itself or the phantom is a solid lump with the lumen pinched shut.

None of these are visible in a render, which is exactly why they are asserted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.geometry import vessel_spec  # noqa: E402
from catheter_nav_lab.geometry.centerline import (  # noqa: E402
    build_centerline,
    catmull_rom,
    parallel_transport_frames,
    resample_uniform,
)

AORTA = vessel_spec.AORTIC_ARCH


@pytest.fixture(scope="module")
def centerline():
    """The Phase 1 aortic centreline, built once for the module."""
    return build_centerline(AORTA)


# --------------------------------------------------------------------------------------
# The specification itself
# --------------------------------------------------------------------------------------


def test_spec_rejects_a_mismatched_radius_profile() -> None:
    """A radius profile that does not line up with the control points is a hard error."""
    with pytest.raises(ValueError, match="control points but"):
        vessel_spec.VesselSpec(
            name="broken",
            control_points=((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)),
            control_radii=(0.01, 0.01),
            wall_thickness=0.002,
            branches=(),
        )


def test_spec_rejects_too_few_control_points() -> None:
    """Catmull-Rom needs four points; three is a silent shape bug without this check."""
    with pytest.raises(ValueError, match="at least 4 control points"):
        vessel_spec.VesselSpec(
            name="broken",
            control_points=((0, 0, 0), (1, 0, 0), (2, 0, 0)),
            control_radii=(0.01, 0.01, 0.01),
            wall_thickness=0.002,
            branches=(),
        )


def test_spec_rejects_a_branch_outside_the_centerline() -> None:
    """A branch origin fraction outside [0, 1] has no station to attach to."""
    with pytest.raises(ValueError, match="outside"):
        vessel_spec.VesselSpec(
            name="broken",
            control_points=((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)),
            control_radii=(0.01,) * 4,
            wall_thickness=0.002,
            branches=(
                vessel_spec.BranchSpec("bad", 1.4, (0.0, 0.0, 1.0), 0.02, 0.003),
            ),
        )


def test_lumen_radii_are_anatomically_plausible() -> None:
    """Every control radius sits inside the adult thoracic aorta range.

    9 to 18 mm brackets the reported population spread from a small descending thoracic
    aorta to a large aortic root. A value outside it is a typo, not anatomy.
    """
    for radius in AORTA.control_radii:
        assert 0.009 <= radius <= 0.018, f"{radius} m is outside the adult aortic range"


def test_the_aorta_tapers_distally() -> None:
    """Radius is non-increasing from the root towards the access point.

    This is the direction that matters for the task: the tightest clearance must be where
    the catheter starts, not where it finishes.
    """
    radii = AORTA.control_radii
    assert all(a <= b for a, b in zip(radii[:-1], radii[1:], strict=True))


# --------------------------------------------------------------------------------------
# Spline and resampling
# --------------------------------------------------------------------------------------


def test_catmull_rom_interpolates_its_control_points() -> None:
    """The spline passes through every control point rather than being pulled towards it.

    This is what makes the anatomy readable as anatomy: each control point is a landmark
    the centreline actually visits.
    """
    control = np.asarray(AORTA.control_points, dtype=np.float64)
    dense = catmull_rom(control, samples_per_segment=64)
    for point in control:
        distance = np.linalg.norm(dense - point, axis=1).min()
        assert distance < 1.0e-12, f"the spline misses control point {point} by {distance}"


def test_resample_uniform_rejects_degenerate_input() -> None:
    """A non-positive spacing or a zero-length polyline is an error, not an empty result."""
    points = np.zeros((5, 3))
    values = np.zeros(5)
    with pytest.raises(ValueError, match="must be positive"):
        resample_uniform(points, values, spacing=0.0)
    with pytest.raises(ValueError, match="zero length"):
        resample_uniform(points, values, spacing=0.002)


def test_station_spacing_is_uniform(centerline) -> None:
    """Consecutive stations are equally spaced in arclength to within 1 %.

    Navigation progress is reported as station index over station count, so a non-uniform
    spacing would make progress advance faster in some parts of the vessel than others for
    the same distance travelled.
    """
    spacing = np.diff(centerline.arclength)
    assert spacing.min() > 0.0
    assert (spacing.max() - spacing.min()) / spacing.mean() < 0.01


def test_total_length_is_plausible_for_an_arch_phantom(centerline) -> None:
    """The descending-to-root path measures between 25 and 40 cm.

    Measured: 0.2860 m. The band is wide because the phantom starts in the distal
    descending thoracic aorta rather than at the femoral puncture; a value outside it means
    a control point moved by an order of magnitude.
    """
    assert 0.25 <= centerline.total_length <= 0.40


def test_curvature_stays_navigable(centerline) -> None:
    """The tightest bend has a radius of at least 20 mm.

    Measured: 26.6 mm at the arch apex. This is the number that decides whether a
    discretised catheter can follow the vessel at all, so it is asserted rather than left
    to be discovered as a stuck policy.
    """
    dot = np.einsum("ij,ij->i", centerline.tangent[:-1], centerline.tangent[1:])
    turn = np.arccos(np.clip(dot, -1.0, 1.0))
    step = np.diff(centerline.arclength)
    curvature = turn / step
    moving = curvature > 1.0e-9
    assert curvature[moving].max() > 0.0
    assert 1.0 / curvature[moving].max() >= 0.020


def test_the_tangent_field_is_continuous(centerline) -> None:
    """No station turns by more than 5 degrees relative to its neighbour.

    A jump larger than that is a kink, and a kink in the centreline becomes a crease in
    the swept mesh that the catheter can catch on.
    """
    dot = np.einsum("ij,ij->i", centerline.tangent[:-1], centerline.tangent[1:])
    turn = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    assert turn.max() < 5.0


# --------------------------------------------------------------------------------------
# The rotation-minimising frame
# --------------------------------------------------------------------------------------


def test_frame_is_orthonormal(centerline) -> None:
    """T, N and B stay unit length and mutually perpendicular over the whole centreline.

    The frame is re-orthogonalised at every station precisely so that drift cannot
    accumulate; this asserts that it worked.
    """
    for vectors in (centerline.tangent, centerline.normal, centerline.binormal):
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1.0e-12)
    pairs = (
        (centerline.tangent, centerline.normal),
        (centerline.tangent, centerline.binormal),
        (centerline.normal, centerline.binormal),
    )
    for first, second in pairs:
        assert np.allclose(np.einsum("ij,ij->i", first, second), 0.0, atol=1.0e-12)


def test_frame_is_right_handed(centerline) -> None:
    """B equals T x N everywhere, which is what the mesh winding derivation assumes."""
    assert np.allclose(
        np.cross(centerline.tangent, centerline.normal), centerline.binormal, atol=1.0e-12
    )


def test_frame_does_not_twist(centerline) -> None:
    """The normal never jumps between stations.

    This is the property a Frenet frame does not have. The aortic centreline is locally
    straight along the descending limb, where the Frenet normal is undefined, and has an
    inflection where the arch hands over to the ascending aorta, where it flips by 180
    degrees. Either would tear the swept mesh; parallel transport has neither.
    """
    dot = np.einsum("ij,ij->i", centerline.normal[:-1], centerline.normal[1:])
    rotation = np.degrees(np.arccos(np.clip(dot, -1.0, 1.0)))
    assert rotation.max() < 5.0


def test_a_straight_line_gets_a_constant_frame() -> None:
    """On a straight polyline parallel transport carries the normal through unchanged.

    The degenerate-tangent branch exists for exactly this case, and this is the test that
    the branch is taken rather than dividing by a vanishing cross product.
    """
    points = np.stack([np.linspace(0.0, 1.0, 50), np.zeros(50), np.zeros(50)], axis=1)
    tangent, normal, binormal = parallel_transport_frames(points)
    assert np.allclose(tangent, np.array([1.0, 0.0, 0.0]), atol=1.0e-12)
    assert np.allclose(normal, normal[0], atol=1.0e-12)
    assert np.allclose(binormal, binormal[0], atol=1.0e-12)


# --------------------------------------------------------------------------------------
# Global shape
# --------------------------------------------------------------------------------------


def test_the_arch_apex_is_the_highest_point(centerline) -> None:
    """The maximum-Z station lies in the middle of the centreline, not at an end.

    This pins the orientation of the whole phantom. If a unit or axis convention slips
    somewhere in the pipeline, the arch stops being the high point and this fails
    immediately instead of producing a plausible-looking upside-down vessel.
    """
    apex = int(np.argmax(centerline.points[:, 2]))
    assert 0.3 < apex / (centerline.station_count - 1) < 0.7
    assert centerline.points[0, 2] < centerline.points[apex, 2]
    assert centerline.points[-1, 2] < centerline.points[apex, 2]


def test_the_access_point_is_the_lowest_point(centerline) -> None:
    """Station 0 is where the catheter enters, and it is at the bottom of the phantom."""
    assert int(np.argmin(centerline.points[:, 2])) == 0


def test_the_centerline_does_not_come_near_itself(centerline) -> None:
    """Non-local stations stay further apart than their two lumens plus two walls.

    The comparison skips pairs closer than twice the clearance limit in *arclength*,
    because neighbouring cross-sections of a 22 mm vessel spaced 2 mm apart are of course
    within a lumen radius of each other. Only a genuine fold-back is a defect.

    Measured worst non-local margin: 23.6 mm, between the descending and ascending limbs.
    """
    points = centerline.points
    radius = centerline.radius
    s = centerline.arclength
    thickness = centerline.wall_thickness

    worst = np.inf
    for i in range(len(points)):
        limit = radius[i] + radius + 2.0 * thickness
        non_local = np.abs(s - s[i]) >= 2.0 * limit
        if not np.any(non_local):
            continue
        distance = np.linalg.norm(points - points[i], axis=1)
        worst = min(worst, float((distance - limit)[non_local].min()))
    assert worst > 0.0, f"the centreline folds back onto itself, worst margin {worst} m"
