"""Sweep a centreline into a watertight vessel shell.

Needs ``numpy`` and ``trimesh``.

**Why this is written by hand rather than with trimesh.** The obvious call is
``trimesh.creation.sweep_polygon``, which takes a ``shapely`` polygon and triangulates it.
Neither ``shapely`` nor ``mapbox_earcut`` nor ``triangle`` is installed in the target
environment, so that path raises ``ModuleNotFoundError`` on import. The same applies to
``trimesh.boolean``, which needs ``manifold3d``. Rather than add three optional
dependencies to a project whose whole test story is *runs anywhere*, the sweep is built
directly in numpy and handed to ``trimesh.Trimesh(..., process=False)`` only to be
validated and exported.

**Why a hollow shell rather than a single lumen surface.** The shell costs twice the
triangles, which at ~14 k is nothing, and buys a genuinely closed manifold. That means the
winding direction is unambiguous, the enclosed volume is a real number that can be checked
against the Pappus prediction, and the wall renders with its actual 2 mm thickness instead
of as an infinitely thin membrane. Those checks are what turn ``tests/test_tube_mesh`` from
smoke tests into proofs.

The result is topologically a solid torus, so its boundary surface has Euler characteristic
zero. That is not a defect; it is what a tube with two annular end caps has to be, and the
test asserts it rather than tolerating it.
"""

from __future__ import annotations

import numpy as np
import trimesh

from .centerline import Centerline, parallel_transport_frames
from .vessel_spec import AORTIC_ARCH, CIRCUMFERENTIAL_SEGMENTS, BranchSpec, VesselSpec

__all__ = [
    "build_branch_meshes",
    "build_vessel_shell",
    "pappus_volume",
    "ring_vertices",
    "sweep_shell",
]


def ring_vertices(
    center: np.ndarray,
    normal: np.ndarray,
    binormal: np.ndarray,
    radius: np.ndarray,
    segments: int,
) -> np.ndarray:
    """Place a ring of vertices around each station.

    Args:
        center: ``(S, 3)`` station positions.
        normal: ``(S, 3)`` unit normals.
        binormal: ``(S, 3)`` unit binormals.
        radius: ``(S,)`` ring radius at each station.
        segments: Number of vertices per ring.

    Returns:
        ``(S, segments, 3)`` vertex positions.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    radial = np.cos(theta)[None, :, None] * normal[:, None, :]
    radial += np.sin(theta)[None, :, None] * binormal[:, None, :]
    return center[:, None, :] + radius[:, None, None] * radial


def _tube_faces(segments: int, stations: int, inner_base: int, outer_base: int) -> np.ndarray:
    """Build the face list for a hollow tube with two annular end caps.

    The winding is derived rather than guessed. With a right-handed frame ``B = T x N`` and
    a radial direction ``R(theta) = cos(theta) N + sin(theta) B``, the identity
    ``dR/dtheta x T = R`` fixes the outward orientation of the outer surface; the inner
    surface is the same quads reversed, because the material lies outside it; and
    ``dR/dtheta x R = -T`` fixes the start cap to face backwards along the centreline.
    ``tests/test_tube_mesh`` re-checks the result with ``is_winding_consistent`` and a
    positive enclosed volume, so a sign error cannot survive.

    Args:
        segments: Vertices per ring.
        stations: Number of cross-sections.
        inner_base: Index offset of the first inner-ring vertex.
        outer_base: Index offset of the first outer-ring vertex.

    Returns:
        ``(F, 3)`` triangle indices.
    """
    faces: list[tuple[int, int, int]] = []
    k = np.arange(segments)
    k_next = (k + 1) % segments

    for i in range(stations - 1):
        i_a, i_b = inner_base + i * segments, inner_base + (i + 1) * segments
        o_a, o_b = outer_base + i * segments, outer_base + (i + 1) * segments
        for a, b in zip(k, k_next, strict=True):
            # Outer surface: normals point away from the centreline.
            faces.append((o_a + a, o_a + b, o_b + a))
            faces.append((o_a + b, o_b + b, o_b + a))
            # Inner surface: the material is outside it, so the winding is reversed.
            faces.append((i_a + a, i_b + a, i_a + b))
            faces.append((i_a + b, i_b + a, i_b + b))

    # Start cap, facing backwards along the centreline.
    i_0, o_0 = inner_base, outer_base
    for a, b in zip(k, k_next, strict=True):
        faces.append((i_0 + a, i_0 + b, o_0 + a))
        faces.append((i_0 + b, o_0 + b, o_0 + a))

    # End cap, facing forwards.
    i_n = inner_base + (stations - 1) * segments
    o_n = outer_base + (stations - 1) * segments
    for a, b in zip(k, k_next, strict=True):
        faces.append((i_n + a, o_n + a, i_n + b))
        faces.append((i_n + b, o_n + a, o_n + b))

    return np.asarray(faces, dtype=np.int64)


def sweep_shell(
    points: np.ndarray,
    tangent: np.ndarray,
    normal: np.ndarray,
    binormal: np.ndarray,
    radius: np.ndarray,
    thickness: float,
    segments: int = CIRCUMFERENTIAL_SEGMENTS,
) -> trimesh.Trimesh:
    """Sweep a hollow shell along a framed polyline.

    Args:
        points: ``(S, 3)`` station positions in metres.
        tangent: ``(S, 3)`` unit tangents. Accepted for interface symmetry and to document
            the frame the winding derivation assumes; the vertices themselves only need
            the normal and binormal.
        normal: ``(S, 3)`` unit normals.
        binormal: ``(S, 3)`` unit binormals.
        radius: ``(S,)`` inner (lumen) radius in metres.
        thickness: Radial wall thickness in metres.
        segments: Vertices per ring.

    Returns:
        The shell, unprocessed. ``process=False`` is deliberate: trimesh would otherwise
        merge vertices by proximity, and the inner and outer rings of a thin-walled tube
        are close enough that a default merge tolerance can weld them and quietly destroy
        the manifold.

    Raises:
        ValueError: If fewer than two stations are given or the thickness is not positive.
    """
    if points.shape[0] < 2:
        raise ValueError(f"a sweep needs at least 2 stations, got {points.shape[0]}")
    if thickness <= 0.0:
        raise ValueError(f"the wall thickness must be positive, got {thickness}")
    del tangent  # documented above: the winding derivation assumes it, the vertices do not

    stations = points.shape[0]
    inner = ring_vertices(points, normal, binormal, radius, segments)
    outer = ring_vertices(points, normal, binormal, radius + thickness, segments)

    vertices = np.concatenate(
        [inner.reshape(-1, 3), outer.reshape(-1, 3)], axis=0
    )
    faces = _tube_faces(
        segments=segments,
        stations=stations,
        inner_base=0,
        outer_base=stations * segments,
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def build_vessel_shell(
    centerline: Centerline, segments: int = CIRCUMFERENTIAL_SEGMENTS
) -> trimesh.Trimesh:
    """Sweep the aortic shell from a centreline.

    Args:
        centerline: Framed, arclength-resampled centreline.
        segments: Vertices per ring.

    Returns:
        The watertight aortic shell.
    """
    return sweep_shell(
        points=centerline.points,
        tangent=centerline.tangent,
        normal=centerline.normal,
        binormal=centerline.binormal,
        radius=centerline.radius,
        thickness=centerline.wall_thickness,
        segments=segments,
    )


def build_branch_meshes(
    centerline: Centerline,
    spec: VesselSpec = AORTIC_ARCH,
    segments: int = CIRCUMFERENTIAL_SEGMENTS,
    stations_per_branch: int = 24,
) -> dict[str, trimesh.Trimesh]:
    """Sweep the supra-aortic trunks as straight hollow tubes.

    Each branch starts on the aortic centreline and runs straight in its take-off
    direction. Starting *on* the centreline rather than on the aortic wall means the
    proximal end of the branch is buried inside the aortic wall, which is what makes the
    junction look continuous without a boolean union.

    Phase 1 renders these but gives them no collider, because their ostia are not cut into
    the aortic shell and a catheter therefore could not enter them anyway. Spawning them as
    visual-only prims keeps the anatomy honest to look at and leaves the Phase 2 hook in
    place.

    Args:
        centerline: The aortic centreline the branches leave from.
        spec: Vessel specification carrying the branch definitions.
        segments: Vertices per ring.
        stations_per_branch: Cross-sections along each branch.

    Returns:
        A mapping from branch name to its mesh.
    """
    meshes: dict[str, trimesh.Trimesh] = {}
    for branch in spec.branches:
        meshes[branch.name] = _build_branch_mesh(
            branch, centerline, segments=segments, stations=stations_per_branch
        )
    return meshes


def _build_branch_mesh(
    branch: BranchSpec,
    centerline: Centerline,
    segments: int,
    stations: int,
) -> trimesh.Trimesh:
    """Sweep one straight branch.

    Args:
        branch: Branch specification.
        centerline: The aortic centreline it leaves from.
        segments: Vertices per ring.
        stations: Cross-sections along the branch.

    Returns:
        The branch shell.
    """
    origin = centerline.point_at_fraction(branch.origin_fraction)
    direction = np.asarray(branch.direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)

    travel = np.linspace(0.0, branch.length, stations)
    points = origin[None, :] + travel[:, None] * direction[None, :]
    tangent, normal, binormal = parallel_transport_frames(points)
    radius = np.full(stations, branch.radius, dtype=np.float64)

    return sweep_shell(
        points=points,
        tangent=tangent,
        normal=normal,
        binormal=binormal,
        radius=radius,
        thickness=centerline.wall_thickness,
        segments=segments,
    )


def pappus_volume(centerline: Centerline) -> float:
    """Predict the shell material volume analytically.

    The wall cross-section at station ``s`` is an annulus of area
    ``pi * ((r + t)^2 - r^2) = pi * (2 r t + t^2)``, and by Pappus the swept volume is that
    area integrated along the centreline. This is exact for a straight sweep and slightly
    over-predicts on the inside of a bend, where the material is compressed; at the
    curvatures here the discrepancy is well under the 2 % tolerance the test uses.

    The point of having it is that a mesh whose volume matches an independent closed-form
    prediction is very unlikely to be inside out, self-overlapping or missing a cap.

    Args:
        centerline: The centreline the shell was swept along.

    Returns:
        The predicted material volume in cubic metres.
    """
    r = centerline.radius
    t = centerline.wall_thickness
    area = np.pi * (2.0 * r * t + t**2)
    # The trapezoid rule spelled out rather than called: numpy renamed ``trapz`` to
    # ``trapezoid`` in 2.0, and Isaac Lab pins ``numpy<2``. Three lines of arithmetic are
    # cheaper than a version shim that would break the day the pin is lifted.
    s = centerline.arclength
    return float(np.sum(0.5 * (area[1:] + area[:-1]) * np.diff(s)))
