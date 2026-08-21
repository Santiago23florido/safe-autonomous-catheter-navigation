"""Parametric anatomy of the aortic arch phantom.

Standard library only, and deliberately so: this module is the single source of truth for
every anatomical dimension in the project, and it must be readable and testable without
numpy, without trimesh and without a simulator. The mesh generation that consumes it lives
in :mod:`~catheter_nav_lab.geometry.tube_mesh`.

The phantom is *idealised*, not patient-derived. Every dimension below sits inside the
adult population ranges reported in the cardiovascular imaging literature, and the point
of parameterising it this way is that swapping in a patient-specific centreline later
changes data, not code.

Coordinate frame (Isaac Lab convention, Z up):

===  =========================================
+X   anterior, towards the front of the body
+Y   towards the left side of the body
+Z   superior, towards the head
===  =========================================

The origin sits in the descending aorta at the level where the catheter enters, so the
frame of the phantom is also the frame of the task: arclength along the centreline runs
from 0 at the access point to 1 at the aortic root.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "AORTIC_ARCH",
    "CIRCUMFERENTIAL_SEGMENTS",
    "STATION_SPACING",
    "WALL_THICKNESS",
    "BranchSpec",
    "VesselSpec",
    "control_radii",
    "supra_aortic_branches",
]

WALL_THICKNESS = 2.0e-3
"""Aortic wall thickness in metres.

The healthy adult thoracic aorta measures 1.5-2.5 mm from intima to adventitia on CT and
histology; 2.0 mm is the midpoint. The wall is modelled as a constant-thickness offset of
the lumen rather than as three layers. Phase 1 treats it as a rigid obstacle, so its only
mechanical role is to be a surface the catheter cannot pass through, and a layered model
would add triangles without changing a single contact.
"""

CIRCUMFERENTIAL_SEGMENTS = 24
"""Number of vertices around each cross-section.

Chosen from the faceting error, not from taste. A regular M-gon inscribed in a circle of
radius r has sagitta r * (1 - cos(pi / M)). At the largest lumen radius here (15 mm) and
M = 24 that is 0.128 mm; at the smallest (11 mm) it is 0.094 mm. Both sit roughly an order
of magnitude below the catheter radius of 0.83 mm, so the polygonal approximation is not
what limits contact accuracy. Doubling M would quarter the error and double the triangle
count for no measurable gain.
"""

STATION_SPACING = 2.0e-3
"""Arclength between consecutive cross-sections, in metres.

2 mm gives roughly 165 stations over the centreline. The constraint is that the straight
chord between stations must not cut visibly inside the true curve: the sagitta of a chord
of length L on a circle of radius R is L^2 / (8R), which at the tightest arch curvature
(R around 25 mm) is 0.02 mm. Negligible. The real cost of a finer spacing is triangle
count, which is why this is not smaller.
"""


@dataclass(frozen=True)
class BranchSpec:
    """A supra-aortic trunk leaving the arch.

    Attributes:
        name: Anatomical name, also used as the mesh filename stem.
        origin_fraction: Where the branch leaves the aortic centreline, as a fraction of
            total arclength in [0, 1].
        direction: Direction the branch takes off in, in the phantom frame. Normalised on
            use, so it need not be exactly unit length here.
        length: Branch length in metres, measured from the aortic centreline.
        radius: Branch lumen radius in metres.
    """

    name: str
    origin_fraction: float
    direction: tuple[float, float, float]
    length: float
    radius: float


@dataclass(frozen=True)
class VesselSpec:
    """A vessel described by control points, a radius profile and a wall thickness.

    Attributes:
        name: Identifier for the vessel.
        control_points: Catmull-Rom control points in metres, in the phantom frame,
            ordered from the catheter access point towards the goal.
        control_radii: Lumen radius in metres at each control point, same length as
            ``control_points``.
        wall_thickness: Constant radial wall thickness in metres.
        branches: Supra-aortic trunks leaving this vessel.

    Raises:
        ValueError: If the radius profile does not match the control points, if there are
            too few control points for a Catmull-Rom spline, if any radius or the wall
            thickness is non-positive, or if a branch origin lies outside the centreline.
    """

    name: str
    control_points: tuple[tuple[float, float, float], ...]
    control_radii: tuple[float, ...]
    wall_thickness: float
    branches: tuple[BranchSpec, ...]

    def __post_init__(self) -> None:
        if len(self.control_points) != len(self.control_radii):
            raise ValueError(
                f"{self.name}: {len(self.control_points)} control points but "
                f"{len(self.control_radii)} radii"
            )
        if len(self.control_points) < 4:
            raise ValueError(
                f"{self.name}: a Catmull-Rom spline needs at least 4 control points, "
                f"got {len(self.control_points)}"
            )
        if any(radius <= 0.0 for radius in self.control_radii):
            raise ValueError(f"{self.name}: every lumen radius must be positive")
        if self.wall_thickness <= 0.0:
            raise ValueError(f"{self.name}: the wall thickness must be positive")
        for branch in self.branches:
            if not 0.0 <= branch.origin_fraction <= 1.0:
                raise ValueError(
                    f"{self.name}: branch {branch.name!r} has origin fraction "
                    f"{branch.origin_fraction}, which is outside [0, 1]"
                )
            if branch.radius <= 0.0 or branch.length <= 0.0:
                raise ValueError(
                    f"{self.name}: branch {branch.name!r} needs a positive radius and "
                    f"length"
                )


_ARCH_CONTROL_POINTS: tuple[tuple[float, float, float], ...] = (
    (-0.030, 0.015, 0.000),  # descending aorta, distal, catheter access point
    (-0.032, 0.012, 0.050),  # descending aorta, mid thoracic
    (-0.035, 0.008, 0.095),  # aortic isthmus, just distal to the subclavian
    (-0.022, 0.002, 0.128),  # distal arch
    (0.005, 0.000, 0.140),  # arch apex
    (0.032, 0.004, 0.128),  # proximal arch
    (0.043, 0.012, 0.098),  # ascending aorta, upper
    (0.040, 0.018, 0.062),  # ascending aorta, lower
    (0.034, 0.020, 0.040),  # sinotubular junction, the navigation goal
)
"""Aortic centreline control points, from femoral access towards the aortic root.

The path is the retrograde transfemoral route used in coronary angiography and in TAVR:
up the descending aorta, over the arch, down the ascending aorta to the root. The arch is
swept mainly in the X-Z plane with a small Y component, which is what gives a real arch
its slight three-dimensional twist, and what makes a rotation-minimising frame necessary
rather than optional.

An apex 140 mm above the access point and a 78 mm anterior span between the descending and
ascending limbs place the arch curvature inside the reported adult range. These are
geometric targets, not measurements from a specific subject; ``tests/test_vessel_geometry``
re-derives the resulting curvature and asserts it stays anatomically plausible.
"""

_ARCH_CONTROL_RADII: tuple[float, ...] = (
    0.0110,  # descending thoracic aorta, 22 mm diameter
    0.0110,
    0.0115,  # isthmus
    0.0130,  # distal arch
    0.0140,  # arch apex, 28 mm diameter
    0.0145,  # proximal arch
    0.0150,  # ascending aorta, 30 mm diameter
    0.0150,
    0.0150,  # sinotubular junction
)
"""Lumen radius at each control point, in metres.

The taper is the physiological one, and it matters for the task rather than only for
appearance: the aorta narrows distally, so the tightest clearance is at the access end and
the widest is at the goal. All three named diameters are midpoints of the adult ranges in
the imaging literature.
"""

_SUPRA_AORTIC_BRANCHES: tuple[BranchSpec, ...] = (
    BranchSpec(
        name="left_subclavian",
        origin_fraction=0.505,
        direction=(-0.10, 0.35, 0.93),
        length=0.045,
        radius=0.0045,
    ),
    BranchSpec(
        name="left_common_carotid",
        origin_fraction=0.560,
        direction=(0.10, 0.05, 0.99),
        length=0.050,
        radius=0.0040,
    ),
    BranchSpec(
        name="brachiocephalic",
        origin_fraction=0.615,
        direction=(0.30, -0.25, 0.92),
        length=0.045,
        radius=0.0060,
    ),
)
"""The three supra-aortic trunks, in the standard configuration.

Ordered as a catheter meets them travelling retrograde from the descending aorta, which is
the reverse of the usual anatomical listing: left subclavian, then left common carotid,
then the brachiocephalic trunk.

A Phase 1 limitation, recorded here rather than in a footnote because it constrains the
task: these branches are generated and rendered, but their ostia are **not** cut into the
aortic shell, so they are visual only and carry no collider. Cutting the openings needs
either a mesh boolean (``trimesh.boolean`` requires ``manifold3d``, which is not installed)
or analytic quad culling. The Phase 1 task is traversing the arch, which never enters a
branch, so this costs nothing yet. See ``docs/phantom_pipeline.md``.
"""

AORTIC_ARCH = VesselSpec(
    name="aortic_arch",
    control_points=_ARCH_CONTROL_POINTS,
    control_radii=_ARCH_CONTROL_RADII,
    wall_thickness=WALL_THICKNESS,
    branches=_SUPRA_AORTIC_BRANCHES,
)
"""The Phase 1 phantom: descending aorta to aortic root, with three visual-only trunks."""


def control_radii(spec: VesselSpec = AORTIC_ARCH) -> tuple[float, ...]:
    """Return the lumen radius at each control point.

    Args:
        spec: Vessel to query. Defaults to :data:`AORTIC_ARCH`.

    Returns:
        The per-control-point lumen radii in metres.
    """
    return spec.control_radii


def supra_aortic_branches(spec: VesselSpec = AORTIC_ARCH) -> tuple[BranchSpec, ...]:
    """Return the branches leaving a vessel.

    Args:
        spec: Vessel to query. Defaults to :data:`AORTIC_ARCH`.

    Returns:
        The branch specifications, ordered as a retrograde catheter meets them.
    """
    return spec.branches
