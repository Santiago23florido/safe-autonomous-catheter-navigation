"""Centreline sampling and frame construction for the vessel phantom.

Needs ``numpy`` and nothing else. The output of :func:`build_centerline` is consumed by
:mod:`~catheter_nav_lab.geometry.tube_mesh` to sweep the vessel shell, and by
:mod:`~catheter_nav_lab.navigation.progress` to turn a catheter tip position into
arclength progress and wall clearance.

Two choices here are load-bearing and are worth stating up front.

**Uniform arclength resampling.** The raw Catmull-Rom parameterisation is not
arclength-uniform: segments between widely spaced control points get stretched. Sweeping a
tube on that parameterisation would produce cross-sections bunched in the arch and sparse
in the descending aorta, and would make ``progress`` a non-linear function of distance
travelled. Everything downstream assumes a constant station spacing, so it is enforced
here once.

**A rotation-minimising frame, not a Frenet frame.** The Frenet normal is defined by the
curvature vector, so it is undefined wherever the curve is locally straight and it flips
by 180 degrees through an inflection point. The aortic centreline has both: a nearly
straight descending limb and an inflection where the arch hands over to the ascending
aorta. A Frenet frame would tear the swept mesh at exactly those places. The
parallel-transport frame propagates the normal by the smallest rotation that carries one
tangent onto the next, so it is continuous everywhere a tangent is.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vessel_spec import AORTIC_ARCH, STATION_SPACING, VesselSpec

__all__ = [
    "Centerline",
    "arclength",
    "build_centerline",
    "catmull_rom",
    "parallel_transport_frames",
    "resample_uniform",
]

_SAMPLES_PER_SEGMENT = 64
"""Dense samples per Catmull-Rom segment before arclength resampling.

Only the resampling accuracy depends on this. With 8 control-point segments it gives 512
dense samples for a centreline of roughly 330 mm, so the chord error introduced by
measuring arclength on the dense polyline is well under 1 micrometre. It is not the
station count, which is set by ``STATION_SPACING``.
"""

_DEGENERATE_TANGENT = 1.0e-12
"""Below this squared cross-product magnitude two tangents count as parallel.

At that point the rotation carrying one onto the other is numerically meaningless, so the
normal is simply carried over unchanged. This is the branch that keeps the frame stable
along the straight descending limb.
"""


@dataclass(frozen=True)
class Centerline:
    """A resampled vessel centreline with a rotation-minimising frame.

    All arrays share a leading station axis of length ``S``, ordered from the catheter
    access point towards the goal.

    Attributes:
        points: ``(S, 3)`` station positions in metres, uniformly spaced in arclength.
        tangent: ``(S, 3)`` unit tangents.
        normal: ``(S, 3)`` unit normals from parallel transport.
        binormal: ``(S, 3)`` unit binormals, ``tangent x normal``.
        radius: ``(S,)`` lumen radius in metres at each station.
        arclength: ``(S,)`` cumulative arclength in metres, starting at 0.
        wall_thickness: Constant radial wall thickness in metres.
        name: Identifier inherited from the vessel specification.
    """

    points: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray
    binormal: np.ndarray
    radius: np.ndarray
    arclength: np.ndarray
    wall_thickness: float
    name: str

    @property
    def total_length(self) -> float:
        """Total centreline arclength in metres."""
        return float(self.arclength[-1])

    @property
    def station_count(self) -> int:
        """Number of cross-sections along the centreline."""
        return int(self.points.shape[0])

    def point_at_fraction(self, fraction: float) -> np.ndarray:
        """Return the station position closest to a fraction of total arclength.

        Args:
            fraction: Position along the centreline in [0, 1].

        Returns:
            A ``(3,)`` position in metres.
        """
        index = int(np.clip(round(fraction * (self.station_count - 1)), 0, self.station_count - 1))
        return self.points[index]

    def frame_at_fraction(self, fraction: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the frame at a fraction of total arclength.

        Args:
            fraction: Position along the centreline in [0, 1].

        Returns:
            The ``(tangent, normal, binormal)`` triple at the nearest station.
        """
        index = int(np.clip(round(fraction * (self.station_count - 1)), 0, self.station_count - 1))
        return self.tangent[index], self.normal[index], self.binormal[index]


def catmull_rom(
    control_points: np.ndarray, samples_per_segment: int = _SAMPLES_PER_SEGMENT
) -> np.ndarray:
    """Interpolate control points with a uniform Catmull-Rom spline.

    The curve passes through every control point, which is what makes the anatomy in
    :mod:`~catheter_nav_lab.geometry.vessel_spec` readable as anatomy: each control point
    is a landmark the centreline actually visits, not a pull towards which it merely
    leans. The first and last points are duplicated so the spline covers the full range
    rather than stopping one segment short at each end.

    Works on any trailing dimension, so it interpolates the ``(N, 3)`` positions and the
    ``(N,)`` radius profile with the same code and therefore the same parameterisation.

    Args:
        control_points: ``(N, ...)`` control values with ``N >= 4``.
        samples_per_segment: Dense samples generated per control-point interval.

    Returns:
        ``(M, ...)`` densely sampled values along the spline.

    Raises:
        ValueError: If fewer than four control points are given.
    """
    points = np.asarray(control_points, dtype=np.float64)
    if points.shape[0] < 4:
        raise ValueError(
            f"a Catmull-Rom spline needs at least 4 control points, got {points.shape[0]}"
        )

    padded = np.concatenate([points[:1], points, points[-1:]], axis=0)
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)
    # Broadcast the parameter against however many trailing axes the values carry.
    shape = (samples_per_segment,) + (1,) * (points.ndim - 1)
    t = t.reshape(shape)

    segments = []
    for i in range(len(padded) - 3):
        p0, p1, p2, p3 = padded[i], padded[i + 1], padded[i + 2], padded[i + 3]
        segments.append(
            0.5
            * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t**2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t**3
            )
        )
    segments.append(padded[-2][np.newaxis, ...])
    return np.concatenate(segments, axis=0)


def arclength(points: np.ndarray) -> np.ndarray:
    """Return the cumulative chord length along a polyline.

    Args:
        points: ``(N, 3)`` positions.

    Returns:
        ``(N,)`` cumulative arclength in metres, starting at 0.
    """
    deltas = np.diff(np.asarray(points, dtype=np.float64), axis=0)
    steps = np.linalg.norm(deltas, axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def resample_uniform(
    points: np.ndarray, values: np.ndarray, spacing: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample a polyline and an attached scalar to uniform arclength spacing.

    The station count is rounded so the last station lands exactly on the end of the
    curve, which means the realised spacing differs from the requested one by less than
    one part in the station count. That is deliberate: a centreline that stops short of
    the goal would make the navigation task quietly unsolvable.

    Args:
        points: ``(N, 3)`` densely sampled positions.
        values: ``(N,)`` scalar sampled at the same parameters, here the lumen radius.
        spacing: Target arclength between stations in metres.

    Returns:
        A ``(positions, values, arclength)`` triple with ``(S, 3)``, ``(S,)`` and ``(S,)``
        shapes.

    Raises:
        ValueError: If the spacing is not positive or the polyline has no length.
    """
    if spacing <= 0.0:
        raise ValueError(f"the station spacing must be positive, got {spacing}")
    points = np.asarray(points, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    s = arclength(points)
    total = float(s[-1])
    if total <= 0.0:
        raise ValueError("the polyline has zero length")

    station_count = max(int(round(total / spacing)) + 1, 2)
    targets = np.linspace(0.0, total, station_count)
    resampled = np.stack([np.interp(targets, s, points[:, axis]) for axis in range(3)], axis=1)
    resampled_values = np.interp(targets, s, values)
    return resampled, resampled_values, targets


def parallel_transport_frames(
    points: np.ndarray, seed_normal: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a rotation-minimising frame along a polyline.

    The normal is propagated station to station by Rodrigues rotation about the axis that
    carries one tangent onto the next, which is the smallest rotation that keeps the
    normal perpendicular to the tangent. Where consecutive tangents are parallel to within
    :data:`_DEGENERATE_TANGENT` the normal is carried over unchanged, so straight runs cost
    nothing and introduce no twist.

    The normal is re-orthogonalised against the tangent and renormalised at every station.
    Without that, floating-point drift accumulates over 165 stations and the frame slowly
    stops being orthonormal, which shows up much later as a tube whose cross-sections are
    subtly sheared.

    Args:
        points: ``(S, 3)`` station positions.
        seed_normal: Optional ``(3,)`` starting normal. Defaults to whichever world axis
            is least aligned with the first tangent, which is the standard way to avoid
            seeding a degenerate frame.

    Returns:
        A ``(tangent, normal, binormal)`` triple of ``(S, 3)`` unit vectors.
    """
    points = np.asarray(points, dtype=np.float64)
    count = points.shape[0]

    # Central differences inside, one-sided at the ends: a plain forward difference would
    # make the last tangent a copy of the previous one and bend the final cross-section.
    tangent = np.empty_like(points)
    tangent[1:-1] = points[2:] - points[:-2]
    tangent[0] = points[1] - points[0]
    tangent[-1] = points[-1] - points[-2]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)

    if seed_normal is None:
        axis = int(np.argmin(np.abs(tangent[0])))
        seed = np.zeros(3)
        seed[axis] = 1.0
    else:
        seed = np.asarray(seed_normal, dtype=np.float64)

    normal = np.empty_like(points)
    current = seed - np.dot(seed, tangent[0]) * tangent[0]
    normal[0] = current / np.linalg.norm(current)

    for i in range(1, count):
        previous_t, current_t = tangent[i - 1], tangent[i]
        axis_vector = np.cross(previous_t, current_t)
        axis_norm_sq = float(np.dot(axis_vector, axis_vector))
        carried = normal[i - 1]
        if axis_norm_sq > _DEGENERATE_TANGENT:
            axis_norm = np.sqrt(axis_norm_sq)
            unit_axis = axis_vector / axis_norm
            angle = np.arctan2(axis_norm, float(np.dot(previous_t, current_t)))
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            carried = (
                carried * cos_a
                + np.cross(unit_axis, carried) * sin_a
                + unit_axis * float(np.dot(unit_axis, carried)) * (1.0 - cos_a)
            )
        carried = carried - np.dot(carried, current_t) * current_t
        normal[i] = carried / np.linalg.norm(carried)

    binormal = np.cross(tangent, normal)
    binormal /= np.linalg.norm(binormal, axis=1, keepdims=True)
    return tangent, normal, binormal


def build_centerline(
    spec: VesselSpec = AORTIC_ARCH, spacing: float = STATION_SPACING
) -> Centerline:
    """Build the resampled centreline and frame for a vessel specification.

    Args:
        spec: Vessel anatomy. Defaults to
            :data:`~catheter_nav_lab.geometry.vessel_spec.AORTIC_ARCH`.
        spacing: Target arclength between stations in metres.

    Returns:
        The centreline, ready to sweep or to project a catheter tip onto.
    """
    control_points = np.asarray(spec.control_points, dtype=np.float64)
    control_radii = np.asarray(spec.control_radii, dtype=np.float64)

    dense_points = catmull_rom(control_points)
    dense_radii = catmull_rom(control_radii)

    points, radius, s = resample_uniform(dense_points, dense_radii, spacing)
    tangent, normal, binormal = parallel_transport_frames(points)

    return Centerline(
        points=points,
        tangent=tangent,
        normal=normal,
        binormal=binormal,
        radius=radius,
        arclength=s,
        wall_thickness=spec.wall_thickness,
        name=spec.name,
    )


def entry_pose(
    centerline: Centerline, standoff: float
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Return where to anchor a catheter so its tip starts at the vessel entrance.

    Without this the catheter is anchored at the environment origin pointing along +X, while
    the aortic centreline starts at ``(-0.030, 0.015, 0.000)`` and climbs in +Z. The shaft
    then advances through open space, never touches the wall, and the cost channel reports a
    flat zero for the whole episode — which looks like a well-behaved run rather than a
    misplaced asset.

    The base is placed one full catheter length back along the entry tangent, so that at zero
    insertion the tip sits exactly at the access point and every millimetre of insertion is a
    millimetre of travel into the vessel.

    Args:
        centerline: The vessel centreline.
        standoff: Distance to set the base back along the entry tangent, in metres. Pass the
            catheter's total length.

    Returns:
        A ``(position, quaternion)`` pair, the quaternion in ``(w, x, y, z)`` order, giving
        the pose that rotates the shaft's +X axis onto the entry tangent.
    """
    entry = centerline.points[0]
    tangent = centerline.tangent[0]
    position = entry - standoff * tangent

    # Shortest rotation carrying +X onto the entry tangent.
    axis = np.cross(np.array([1.0, 0.0, 0.0]), tangent)
    axis_norm = float(np.linalg.norm(axis))
    dot = float(np.clip(tangent[0], -1.0, 1.0))  # dot of +X with the tangent

    if axis_norm < 1.0e-12:
        # Parallel or antiparallel. Antiparallel needs a half turn about any perpendicular
        # axis; +Z is as good as any and avoids a degenerate cross product.
        quaternion = (1.0, 0.0, 0.0, 0.0) if dot > 0.0 else (0.0, 0.0, 0.0, 1.0)
    else:
        angle = np.arctan2(axis_norm, dot)
        unit_axis = axis / axis_norm
        half = angle / 2.0
        sin_half = np.sin(half)
        quaternion = (
            float(np.cos(half)),
            float(unit_axis[0] * sin_half),
            float(unit_axis[1] * sin_half),
            float(unit_axis[2] * sin_half),
        )

    return (float(position[0]), float(position[1]), float(position[2])), quaternion
