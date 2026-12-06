"""Generate the serial-link catheter description as URDF.

Standard library only, which is the whole reason this stage exists as a separate module
rather than authoring USD directly with ``pxr``. Every structural property of the catheter —
the link count, the joint types and axes, the tree connectivity, the mass budget, the
inertia tensors — becomes checkable by ``tests/test_catheter_urdf.py`` on a machine with no
simulator. Authoring USD would put the simulator in the path of those checks.

Topology, for ``N`` links::

    base                       fixed to the world by the importer
     |- joint_insertion        prismatic along +X, 0 .. INSERTION_RANGE
        carrier
         |- joint_roll         revolute about +X, +- 10 turns
            link_00            the proximal link
             |- joint_bend_00_y  revolute about +Y at the distal end of link_00
                aux_00
                 |- joint_bend_00_z  revolute about +Z, coincident with the previous
                    aux_00_t
                     |- joint_twist_00  revolute about +X, the child link's own axis
                        link_01
                        ...
                        link_39    the tip

Each interior node is a **spherical joint built from three coincident revolutes** — pitch,
yaw, then twist — with near-massless auxiliary bodies between them, because URDF has no
universal or spherical joint primitive. The pitch/yaw pair gives isotropic bending in three
dimensions; a single-axis chain with alternating axes would halve the body count, but it
bends anisotropically at the one-segment wavelength, and the arch turns in a plane that is
not aligned with either axis.

The twist joint comes **last** so that its axis is the child link's own centreline: its
coordinate is then the rotation of the child's material frame about its tangent, which is
what the discrete-elastic-rod twist measures once the Cardan offset of the bending pair is
removed (:mod:`catheter_nav_lab.mechanics.torsion`).

Bodies: ``3N`` = 120 (``2N + 1`` = 81 without torsion). Joints: ``3N - 1`` = 119 (``2N`` =
80). Actuated: 2.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

from .catheter_spec import (
    CATHETER_SPEC,
    CONTACT_OFFSET,
    INSERTION_SPEED_MAX,
    ROLL_LIMIT,
    ROLL_RATE_MAX,
    CatheterSpec,
    link_inertia,
)

__all__ = [
    "AUX_MASS_FRACTION",
    "BEND_LIMIT",
    "CARRIER_MASS",
    "TIP_LINK_NAME",
    "TWIST_LIMIT",
    "bend_joint_names",
    "body_names",
    "build_catheter_urdf",
    "joint_names",
    "twist_joint_names",
    "write_catheter_urdf",
]

BEND_LIMIT = math.pi / 3.0
"""Angular limit of each bending joint in radians, plus or minus 60 degrees.

Generous rather than tight. The tightest centreline curvature is 26.6 mm, which over an
8 mm segment needs only ``L / R = 0.30 rad`` = 17 degrees, so 60 degrees leaves room for
the buckling and prolapse that a real catheter does in an arch. The limit exists at all
because an unbounded revolute joint lets the chain fold through itself, and self-collision
is disabled.
"""

TWIST_LIMIT = math.pi / 2.0
"""Angular limit of each twist joint in radians, plus or minus a quarter turn.

A stop that should never bind. A quarter turn over one 8 mm segment is a surface shear
strain of ``r theta / L = 0.16``, more than an order of magnitude past the yield strain of a
stainless braid wire (under 1 %), so no physically valid state comes near it: the windup the
wall friction can actually build is of order 1e-2 rad per node (see
``docs/torsion_model.md``). It exists because the twist coordinate also absorbs the Cardan
offset of the bending pair, ``tau(a, b)``, which reaches 0.64 rad when both bending joints
sit at their 60 degree limits, and because a numerically diverging chain should hit a stop
rather than spin.
"""

AUX_MASS_FRACTION = 0.02
"""Share of a segment's mass carried by each auxiliary body.

PhysX rejects a zero-mass dynamic body, so the auxiliary bodies that host the second and
third axes of each node cannot be truly massless. 2 % is small enough not to perturb the
bending dynamics and large enough to be numerically well behaved.

The mass is **taken out of the links, not added on top**: with ``A`` auxiliary bodies per
node (2 with torsion, 1 without) each link carries ``m_seg (1 - A (N-1) f / N)``, so the
total over links and auxiliaries is exactly ``N m_seg``. Mass conservation is asserted in
``tests/test_catheter_urdf.py``, because a generator that quietly inflates the catheter's
mass would change its dynamics in a way nothing else would reveal.
"""

CARRIER_MASS = 1.0e-4
"""Mass of the proximal carrier body in kilograms.

The carrier is the drive stage, not part of the catheter: it is what the insertion joint
translates and what the roll joint spins. Its mass is bookkeeping and is excluded from the
catheter mass budget. 0.1 g keeps it light enough that the velocity-controlled insertion
drive is not fighting its inertia.
"""

BASE_MASS = 1.0e-3
"""Mass of the fixed base in kilograms. Irrelevant to the dynamics: the base is fixed to
the world, so PhysX never integrates it. Positive because the schema requires it."""

TIP_LINK_NAME = "link_{index:02d}"
"""Link naming template. The tip is the highest index, ``link_39`` at the default size."""


def body_names(spec: CatheterSpec = CATHETER_SPEC) -> list[str]:
    """Return every body name in the order the generator emits them.

    Args:
        spec: Catheter description.

    Returns:
        The body names: ``base``, ``carrier``, then the links and auxiliaries interleaved.
    """
    names = ["base", "carrier"]
    for index in range(spec.segment_count):
        names.append(f"link_{index:02d}")
        if index < spec.segment_count - 1:
            names.append(f"aux_{index:02d}")
            if spec.torsional_compliance:
                names.append(f"aux_{index:02d}_t")
    return names


def bend_joint_names(spec: CatheterSpec = CATHETER_SPEC) -> tuple[list[str], list[str]]:
    """Return the pitch and yaw joint names, node by node.

    Args:
        spec: Catheter description.

    Returns:
        A ``(pitch, yaw)`` pair of lists, both ordered from the proximal node to the distal
        one, so that ``pitch[i]``, ``yaw[i]`` and ``twist_joint_names(spec)[i]`` are the
        three joints of node ``i``.
    """
    nodes = range(spec.segment_count - 1)
    return (
        [f"joint_bend_{index:02d}_y" for index in nodes],
        [f"joint_bend_{index:02d}_z" for index in nodes],
    )


def twist_joint_names(spec: CatheterSpec = CATHETER_SPEC) -> list[str]:
    """Return the twist joint names, node by node, or an empty list without torsion.

    Args:
        spec: Catheter description.

    Returns:
        The twist joint names ordered from the proximal node to the distal one.
    """
    if not spec.torsional_compliance:
        return []
    return [f"joint_twist_{index:02d}" for index in range(spec.segment_count - 1)]


def joint_names(spec: CatheterSpec = CATHETER_SPEC) -> list[str]:
    """Return every joint name in the order the generator emits them.

    Args:
        spec: Catheter description.

    Returns:
        The joint names, starting with the two actuated ones.
    """
    names = ["joint_insertion", "joint_roll"]
    pitch, yaw = bend_joint_names(spec)
    twist = twist_joint_names(spec)
    for index in range(spec.segment_count - 1):
        names.append(pitch[index])
        names.append(yaw[index])
        if twist:
            names.append(twist[index])
    return names


def _vector(values: tuple[float, float, float]) -> str:
    """Format a three-vector for a URDF attribute."""
    return " ".join(f"{value:.9g}" for value in values)


def _add_origin(
    parent: ET.Element,
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Append an ``<origin>`` element."""
    ET.SubElement(parent, "origin", xyz=_vector(xyz), rpy=_vector(rpy))


def _add_inertial(
    link: ET.Element,
    mass: float,
    inertia: tuple[float, float, float],
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Append a fully specified ``<inertial>`` element.

    Every link gets one explicitly. The URDF importer is configured with
    ``link_density = 0.0``, which means a link *without* an inertial block becomes a
    zero-mass body rather than getting a computed default. That failure is silent until the
    articulation behaves as though part of it is not there.

    Args:
        link: The ``<link>`` element to extend.
        mass: Body mass in kilograms.
        inertia: Principal moments ``(Ixx, Iyy, Izz)`` about the centre of mass.
        xyz: Centre-of-mass offset from the link frame.
        rpy: Orientation of the inertia frame.
    """
    inertial = ET.SubElement(link, "inertial")
    _add_origin(inertial, xyz=xyz, rpy=rpy)
    ET.SubElement(inertial, "mass", value=f"{mass:.9g}")
    ixx, iyy, izz = inertia
    ET.SubElement(
        inertial,
        "inertia",
        ixx=f"{ixx:.9g}",
        ixy="0",
        ixz="0",
        iyy=f"{iyy:.9g}",
        iyz="0",
        izz=f"{izz:.9g}",
    )


def _add_shaft_link(link: ET.Element, spec: CatheterSpec, mass: float) -> None:
    """Add the visual, collision and inertial blocks of one shaft segment.

    The link frame sits at the *proximal* end of the segment and its axis runs along +X, so
    the child joint origin is simply ``(L, 0, 0)``. URDF cylinders are Z-aligned, hence the
    90 degree pitch that maps Z onto X and the half-length offset that centres the geometry
    on the segment.

    Args:
        link: The ``<link>`` element to fill in.
        spec: Catheter description.
        mass: Mass of this link in kilograms.
    """
    half = spec.segment_length / 2.0
    to_x = (0.0, math.pi / 2.0, 0.0)
    radius = f"{spec.outer_radius:.9g}"
    length = f"{spec.segment_length:.9g}"

    visual = ET.SubElement(link, "visual")
    _add_origin(visual, xyz=(half, 0.0, 0.0), rpy=to_x)
    ET.SubElement(ET.SubElement(visual, "geometry"), "cylinder", radius=radius, length=length)

    collision = ET.SubElement(link, "collision")
    _add_origin(collision, xyz=(half, 0.0, 0.0), rpy=to_x)
    ET.SubElement(
        ET.SubElement(collision, "geometry"), "cylinder", radius=radius, length=length
    )

    _add_inertial(link, mass, link_inertia(mass, length=spec.segment_length), xyz=(half, 0.0, 0.0))


def _add_aux_link(link: ET.Element, spec: CatheterSpec, mass: float) -> None:
    """Add the inertial block of an auxiliary body.

    No visual and no collision geometry: the auxiliary body exists only to host the second
    axis of a universal joint, and it is coincident with the joint it sits between. Giving
    it a collider would put an extra sphere at every node for nothing.

    Args:
        link: The ``<link>`` element to fill in.
        spec: Catheter description.
        mass: Mass of the auxiliary body in kilograms.
    """
    moment = 0.4 * mass * spec.outer_radius**2  # solid sphere, 2/5 m r^2
    _add_inertial(link, mass, (moment, moment, moment))


def _add_joint(
    robot: ET.Element,
    name: str,
    joint_type: str,
    parent: str,
    child: str,
    axis: tuple[float, float, float],
    lower: float,
    upper: float,
    effort: float,
    velocity: float,
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Append a fully specified joint.

    Args:
        robot: The ``<robot>`` element.
        name: Joint name.
        joint_type: ``"revolute"`` or ``"prismatic"``.
        parent: Parent link name.
        child: Child link name.
        axis: Joint axis in the parent frame.
        lower: Lower limit, radians or metres.
        upper: Upper limit, radians or metres.
        effort: Effort limit, newton metres or newtons.
        velocity: Velocity limit, radians or metres per second.
        xyz: Joint origin in the parent frame.
    """
    joint = ET.SubElement(robot, "joint", name=name, type=joint_type)
    _add_origin(joint, xyz=xyz)
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "axis", xyz=_vector(axis))
    ET.SubElement(
        joint,
        "limit",
        lower=f"{lower:.9g}",
        upper=f"{upper:.9g}",
        effort=f"{effort:.9g}",
        velocity=f"{velocity:.9g}",
    )


def build_catheter_urdf(spec: CatheterSpec = CATHETER_SPEC) -> str:
    """Build the catheter URDF as a string.

    Deterministic: the same specification always produces byte-identical output, which is
    asserted in the test suite so that a rebuild never silently changes the asset.

    No ``<mesh>`` element and no ``package://`` URI appears anywhere. Every shape is a
    primitive, so the description is self-contained and no mesh ever has to be fetched,
    resolved or licensed.

    Args:
        spec: Catheter description.

    Returns:
        The URDF document.
    """
    node_count = spec.segment_count - 1
    aux_per_node = spec.joints_per_node - 1
    aux_mass = AUX_MASS_FRACTION * spec.segment_mass
    # Take the auxiliary mass out of the links so the total is exactly N * m_seg.
    link_mass = spec.segment_mass * (
        1.0 - aux_per_node * node_count * AUX_MASS_FRACTION / spec.segment_count
    )

    # The spring torque at the joint limit sets the effort a passive bending joint must be
    # allowed to exert; clipping it would make the shaft go limp exactly where it is most
    # bent. Doubled for margin. The same rule for the twist springs.
    bend_effort = 2.0 * spec.bending_stiffness * BEND_LIMIT
    twist_effort = 2.0 * spec.twist_stiffness * TWIST_LIMIT

    robot = ET.Element("robot", name=spec.name)

    base = ET.SubElement(robot, "link", name="base")
    _add_inertial(base, BASE_MASS, (1.0e-8, 1.0e-8, 1.0e-8))

    carrier = ET.SubElement(robot, "link", name="carrier")
    _add_inertial(carrier, CARRIER_MASS, (1.0e-8, 1.0e-8, 1.0e-8))

    for index in range(spec.segment_count):
        link = ET.SubElement(robot, "link", name=f"link_{index:02d}")
        _add_shaft_link(link, spec, link_mass)
        if index < node_count:
            aux = ET.SubElement(robot, "link", name=f"aux_{index:02d}")
            _add_aux_link(aux, spec, aux_mass)
            if spec.torsional_compliance:
                aux_t = ET.SubElement(robot, "link", name=f"aux_{index:02d}_t")
                _add_aux_link(aux_t, spec, aux_mass)

    _add_joint(
        robot,
        name="joint_insertion",
        joint_type="prismatic",
        parent="base",
        child="carrier",
        axis=(1.0, 0.0, 0.0),
        lower=0.0,
        upper=spec.insertion_range,
        effort=5.0,
        velocity=INSERTION_SPEED_MAX,
    )
    _add_joint(
        robot,
        name="joint_roll",
        joint_type="revolute",
        parent="carrier",
        child="link_00",
        axis=(1.0, 0.0, 0.0),
        lower=-ROLL_LIMIT,
        upper=ROLL_LIMIT,
        effort=0.05,
        velocity=ROLL_RATE_MAX,
    )

    for index in range(node_count):
        # The pitch joint sits at the distal end of the parent link; the yaw and twist
        # joints are coincident with it, which is what makes the three a spherical joint
        # rather than separated hinges.
        yaw_child = f"aux_{index:02d}_t" if spec.torsional_compliance else f"link_{index + 1:02d}"
        _add_joint(
            robot,
            name=f"joint_bend_{index:02d}_y",
            joint_type="revolute",
            parent=f"link_{index:02d}",
            child=f"aux_{index:02d}",
            axis=(0.0, 1.0, 0.0),
            lower=-BEND_LIMIT,
            upper=BEND_LIMIT,
            effort=bend_effort,
            velocity=100.0,
            xyz=(spec.segment_length, 0.0, 0.0),
        )
        _add_joint(
            robot,
            name=f"joint_bend_{index:02d}_z",
            joint_type="revolute",
            parent=f"aux_{index:02d}",
            child=yaw_child,
            axis=(0.0, 0.0, 1.0),
            lower=-BEND_LIMIT,
            upper=BEND_LIMIT,
            effort=bend_effort,
            velocity=100.0,
        )
        if spec.torsional_compliance:
            # About +X of the post-bend frame, which is the child link's own axis: this
            # coordinate spins the child's material frame about its tangent.
            _add_joint(
                robot,
                name=f"joint_twist_{index:02d}",
                joint_type="revolute",
                parent=f"aux_{index:02d}_t",
                child=f"link_{index + 1:02d}",
                axis=(1.0, 0.0, 0.0),
                lower=-TWIST_LIMIT,
                upper=TWIST_LIMIT,
                effort=twist_effort,
                velocity=100.0,
            )

    torsion = (
        f"GJ = {spec.torsional_rigidity:.6e} N.m^2, twist joint at every node"
        if spec.torsional_compliance
        else "torsionally rigid (no twist joints)"
    )
    ET.indent(robot, space="  ")
    header = (
        "<?xml version='1.0' encoding='utf-8'?>\n"
        f"<!-- Generated by catheter_nav_lab.assets.catheter_urdf from CatheterSpec "
        f"'{spec.name}'.\n"
        f"     Do not edit: rebuild with scripts/build_catheter.py.\n"
        f"     {spec.segment_count} links of {spec.segment_length} m, "
        f"EI = {spec.flexural_rigidity:.6e} N.m^2,\n"
        f"     {torsion},\n"
        f"     contact offset {CONTACT_OFFSET} m. Node joints are passive springs. -->\n"
    )
    return header + ET.tostring(robot, encoding="unicode") + "\n"


def write_catheter_urdf(
    path: Path, spec: CatheterSpec = CATHETER_SPEC, force: bool = False
) -> Path:
    """Write the catheter URDF to disk.

    Args:
        path: Destination file.
        spec: Catheter description.
        force: Rewrite even when the file already exists and matches.

    Returns:
        The path written.
    """
    content = build_catheter_urdf(spec)
    if force or not path.is_file() or path.read_text(encoding="utf-8") != content:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return path
