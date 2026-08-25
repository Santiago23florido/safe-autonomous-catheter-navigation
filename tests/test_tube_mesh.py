"""Properties of the swept vessel shell.

The shell is generated, never hand-authored, so the useful tests are the ones that would
catch a generator bug: a reversed winding, a missing cap, a welded wall, a cross-section
placed at the wrong radius. Each of those produces a mesh that still renders and still
loads, and then behaves wrongly in the simulator in a way that is very hard to attribute.

The volume check against the Pappus prediction is the strongest single assertion here,
because it is an independent closed-form derivation rather than a restatement of what the
generator did.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
trimesh = pytest.importorskip("trimesh")

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.geometry import vessel_spec  # noqa: E402
from catheter_nav_lab.geometry.centerline import build_centerline  # noqa: E402
from catheter_nav_lab.geometry.tube_mesh import (  # noqa: E402
    build_branch_meshes,
    build_vessel_shell,
    pappus_volume,
    sweep_shell,
)

MAX_TRIANGLES = 40_000
"""Triangle budget for the aortic shell.

PhysX cooks a static triangle mesh once at scene construction, and the cost scales with
triangle count while the per-step contact cost scales with the triangles actually near a
collider. 40 k leaves headroom over the 13.8 k the current parameters produce, and is far
below anything that would slow scene setup noticeably.
"""


@pytest.fixture(scope="module")
def centerline():
    """The Phase 1 aortic centreline."""
    return build_centerline(vessel_spec.AORTIC_ARCH)


@pytest.fixture(scope="module")
def shell(centerline):
    """The swept aortic shell."""
    return build_vessel_shell(centerline)


# --------------------------------------------------------------------------------------
# Topology
# --------------------------------------------------------------------------------------


def test_shell_is_watertight(shell) -> None:
    """Every edge is shared by exactly two faces.

    A leak means the mesh has no well-defined inside, so no volume check is meaningful and
    PhysX contact normals near the hole are undefined.
    """
    assert shell.is_watertight


def test_shell_winding_is_consistent(shell) -> None:
    """Adjacent faces agree on which side is out.

    Constructed rather than repaired: the winding is derived from the frame identities in
    ``_tube_faces``. If that derivation were wrong, trimesh would report an inconsistency
    here instead of the simulator reporting inside-out contact normals much later.
    """
    assert shell.is_winding_consistent


def test_shell_is_a_solid_torus(shell) -> None:
    """Euler characteristic 0, i.e. genus 1.

    This is the correct value, not a tolerated defect. A tube with an annular cap at each
    end is topologically a solid torus, and its boundary surface is a torus. A shell that
    came out with characteristic 2 would mean a cap had closed over the lumen.
    """
    assert shell.euler_number == 0


def test_shell_encloses_positive_volume(shell) -> None:
    """A positive signed volume proves the normals point out rather than in."""
    assert shell.volume > 0.0


def test_triangle_count_stays_in_budget(shell) -> None:
    """The shell fits the cooking budget. Measured: 13824 triangles."""
    assert len(shell.faces) <= MAX_TRIANGLES


# --------------------------------------------------------------------------------------
# Metric correctness
# --------------------------------------------------------------------------------------


def test_volume_matches_the_pappus_prediction(shell, centerline) -> None:
    """The swept volume agrees with an independent closed-form integral to within 2 %.

    By Pappus the material volume is the annular cross-section area integrated along the
    centreline. Measured: 5.0000e-5 m3 against a prediction of 5.0587e-5 m3, a difference
    of 1.16 %. The mesh comes out slightly *under* the prediction because Pappus ignores
    the compression of material on the inside of a bend, so the sign of the discrepancy is
    the expected one and not a missing cap.
    """
    predicted = pappus_volume(centerline)
    relative = abs(shell.volume - predicted) / predicted
    assert relative < 0.02, f"volume differs from Pappus by {relative:.1%}"


def test_inner_ring_vertices_sit_exactly_on_the_lumen_radius(shell, centerline) -> None:
    """Each inner vertex is its station radius away from that station.

    This is the assertion that the radius profile actually reached the geometry. A
    mis-indexed radius array would still produce a watertight tube of plausible volume.
    """
    segments = vessel_spec.CIRCUMFERENTIAL_SEGMENTS
    stations = centerline.station_count
    inner = shell.vertices[: stations * segments].reshape(stations, segments, 3)
    offsets = inner - centerline.points[:, None, :]
    measured = np.linalg.norm(offsets, axis=2)
    assert np.allclose(measured, centerline.radius[:, None], atol=1.0e-12)


def test_inner_ring_vertices_lie_in_the_cross_section_plane(shell, centerline) -> None:
    """Each ring is perpendicular to the local tangent.

    A ring tilted out of its cross-section plane is what a mismatched frame looks like, and
    it shows up as an elliptical rather than circular lumen.
    """
    segments = vessel_spec.CIRCUMFERENTIAL_SEGMENTS
    stations = centerline.station_count
    inner = shell.vertices[: stations * segments].reshape(stations, segments, 3)
    offsets = inner - centerline.points[:, None, :]
    along_tangent = np.einsum("skj,sj->sk", offsets, centerline.tangent)
    assert np.abs(along_tangent).max() < 1.0e-12


def test_wall_thickness_is_uniform(shell, centerline) -> None:
    """The outer ring sits exactly one wall thickness beyond the inner ring."""
    segments = vessel_spec.CIRCUMFERENTIAL_SEGMENTS
    stations = centerline.station_count
    inner = shell.vertices[: stations * segments].reshape(stations, segments, 3)
    outer = shell.vertices[stations * segments :].reshape(stations, segments, 3)
    measured = np.linalg.norm(outer - inner, axis=2)
    assert np.allclose(measured, centerline.wall_thickness, atol=1.0e-12)


def test_faceting_error_is_small_against_the_catheter(centerline) -> None:
    """The polygonal lumen deviates from a true circle by well under 0.15 mm.

    A regular M-gon inscribed in a circle of radius r has sagitta r (1 - cos(pi/M)). At
    M = 24 and the largest lumen radius of 15 mm that is 0.128 mm, roughly an order of
    magnitude below the catheter radius of 0.83 mm, so faceting is not what limits contact
    accuracy.
    """
    segments = vessel_spec.CIRCUMFERENTIAL_SEGMENTS
    sagitta = centerline.radius.max() * (1.0 - np.cos(np.pi / segments))
    assert sagitta < 1.5e-4


# --------------------------------------------------------------------------------------
# Export and branches
# --------------------------------------------------------------------------------------


def test_stl_round_trip_preserves_the_mesh(shell) -> None:
    """Exporting to binary STL and reloading changes nothing that matters.

    STL is the export format because ``MeshConverter`` documents a Z-up assumption for it,
    which matches Isaac Lab. It is also lossy about topology, storing loose triangles, so
    it is worth confirming that the reload still closes.
    """
    payload = shell.export(file_type="stl")
    reloaded = trimesh.load(trimesh.util.wrap_as_stream(payload), file_type="stl")
    assert reloaded.is_watertight
    assert abs(reloaded.volume - shell.volume) < 1.0e-9


def test_branch_meshes_are_watertight(centerline) -> None:
    """Each supra-aortic trunk is a closed shell in its own right.

    They are visual-only in Phase 1, but they are exported as separate files and may carry
    colliders in Phase 2, so they are held to the same standard now rather than later.
    """
    meshes = build_branch_meshes(centerline)
    assert set(meshes) == {branch.name for branch in vessel_spec.AORTIC_ARCH.branches}
    for name, mesh in meshes.items():
        assert mesh.is_watertight, f"{name} is not watertight"
        assert mesh.is_winding_consistent, f"{name} has inconsistent winding"
        assert mesh.volume > 0.0, f"{name} is inside out"


def test_branches_start_on_the_aortic_centerline(centerline) -> None:
    """Each branch is rooted inside the aortic wall rather than floating beside it.

    Starting on the centreline instead of on the wall is what makes the junction look
    continuous without a boolean union, which is unavailable here.
    """
    meshes = build_branch_meshes(centerline)
    for branch in vessel_spec.AORTIC_ARCH.branches:
        origin = centerline.point_at_fraction(branch.origin_fraction)
        distance = np.linalg.norm(meshes[branch.name].vertices - origin, axis=1).min()
        assert distance <= branch.radius + centerline.wall_thickness + 1.0e-9


# --------------------------------------------------------------------------------------
# Generator contract
# --------------------------------------------------------------------------------------


def test_sweep_rejects_degenerate_input(centerline) -> None:
    """A single station or a non-positive thickness is an error, not an empty mesh."""
    one = centerline.points[:1]
    with pytest.raises(ValueError, match="at least 2 stations"):
        sweep_shell(one, one, one, one, centerline.radius[:1], 0.002)
    two = centerline.points[:2]
    with pytest.raises(ValueError, match="thickness must be positive"):
        sweep_shell(
            two,
            centerline.tangent[:2],
            centerline.normal[:2],
            centerline.binormal[:2],
            centerline.radius[:2],
            0.0,
        )


def test_a_straight_tube_matches_the_analytic_annulus() -> None:
    """A straight sweep reproduces the exact annular-prism volume.

    Pappus is exact for a straight sweep, so on this case the only error left is the
    polygonal faceting, which under-fills a circle by cos-driven fraction
    (M / (2 pi)) sin(2 pi / M). At M = 24 that predicts a 1.14 % deficit, and the test
    asserts the measured deficit matches that prediction rather than merely being small.
    """
    segments = 24
    stations = 40
    length, radius, thickness = 0.20, 0.010, 0.002

    axis = np.linspace(0.0, length, stations)
    zeros = np.zeros(stations)
    points = np.stack([axis, zeros, zeros], axis=1)
    tangent = np.tile(np.array([1.0, 0.0, 0.0]), (stations, 1))
    normal = np.tile(np.array([0.0, 1.0, 0.0]), (stations, 1))
    binormal = np.tile(np.array([0.0, 0.0, 1.0]), (stations, 1))
    radii = np.full(stations, radius)

    mesh = sweep_shell(points, tangent, normal, binormal, radii, thickness, segments=segments)
    exact = np.pi * ((radius + thickness) ** 2 - radius**2) * length
    polygon_fraction = (segments / (2.0 * np.pi)) * np.sin(2.0 * np.pi / segments)

    assert mesh.is_watertight
    assert mesh.volume == pytest.approx(exact * polygon_fraction, rel=1.0e-9)
