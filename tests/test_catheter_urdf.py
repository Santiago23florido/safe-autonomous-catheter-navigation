"""Structural properties of the generated catheter description.

The URDF is machine-written, so the useful tests are the ones that catch a generator bug
rather than a typo: a broken tree, a zero-mass body, a joint axis parallel to the link it
is supposed to bend, a mass budget that drifts. Every one of those produces a URDF that
imports cleanly and then behaves wrongly.

Standard library only. Nothing here needs a simulator, which is exactly why the URDF is
generated in Python rather than authored as USD.
"""

from __future__ import annotations

import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

from catheter_nav_lab.assets import catheter_spec as cs  # noqa: E402
from catheter_nav_lab.assets import catheter_urdf as cu  # noqa: E402
from catheter_nav_lab.assets.catheter_spec import CATHETER_SPEC  # noqa: E402

SPEC = CATHETER_SPEC


@pytest.fixture(scope="module")
def document() -> str:
    """The generated URDF as text."""
    return cu.build_catheter_urdf(SPEC)


@pytest.fixture(scope="module")
def robot(document: str) -> ET.Element:
    """The parsed ``<robot>`` element."""
    return ET.fromstring(document.split("-->", 1)[1])


@pytest.fixture(scope="module")
def links(robot: ET.Element) -> dict[str, ET.Element]:
    """Every link, keyed by name."""
    return {link.get("name"): link for link in robot.findall("link")}


@pytest.fixture(scope="module")
def joints(robot: ET.Element) -> dict[str, ET.Element]:
    """Every joint, keyed by name."""
    return {joint.get("name"): joint for joint in robot.findall("joint")}


# --------------------------------------------------------------------------------------
# Document shape
# --------------------------------------------------------------------------------------


def test_document_parses_and_is_a_robot(robot: ET.Element) -> None:
    """The generator emits well-formed URDF with the expected root element."""
    assert robot.tag == "robot"
    assert robot.get("name") == SPEC.name


def test_generation_is_deterministic() -> None:
    """The same specification always produces byte-identical output.

    Without this a rebuild could silently change the asset, and the difference would surface
    as a physics change with no diff to point at.
    """
    assert cu.build_catheter_urdf(SPEC) == cu.build_catheter_urdf(SPEC)


def test_no_external_asset_is_referenced(document: str) -> None:
    """Primitive geometry only: no ``<mesh>`` and no ``package://``.

    This is what makes the catheter reproducible offline with no fetch step, no checksum to
    verify and no third-party licence to carry.
    """
    assert "<mesh" not in document
    assert "package://" not in document
    assert "filename=" not in document


def test_body_and_joint_counts(links: dict, joints: dict) -> None:
    """``3N`` bodies and ``3N - 1`` joints: pitch, yaw and twist at every node."""
    assert len(links) == 3 * SPEC.segment_count == SPEC.body_count == 120
    assert len(joints) == 3 * SPEC.segment_count - 1 == SPEC.dof_count == 119


def test_the_rigid_variant_is_the_phase_1_chain() -> None:
    """``2N + 1`` bodies and ``2N`` joints, no twist joint, no twist auxiliary body.

    The ablation is only meaningful if the rigid variant is exactly what Phase 1 measured.
    """
    rigid = cs.CATHETER_SPEC_RIGID
    root = ET.fromstring(cu.build_catheter_urdf(rigid).split("-->", 1)[1])
    link_names = {link.get("name") for link in root.findall("link")}
    joint_names = {joint.get("name") for joint in root.findall("joint")}
    assert len(link_names) == 2 * rigid.segment_count + 1 == 81
    assert len(joint_names) == 2 * rigid.segment_count == 80
    assert not any(name.startswith("joint_twist_") for name in joint_names)
    assert not any(name.endswith("_t") for name in link_names)
    assert link_names == set(cu.body_names(rigid))
    assert joint_names == set(cu.joint_names(rigid))
    assert cu.twist_joint_names(rigid) == []
    # The yaw joint feeds the next link directly, as in Phase 1.
    yaw = {j.get("name"): j for j in root.findall("joint")}["joint_bend_00_z"]
    assert yaw.find("child").get("link") == "link_01"


def test_names_match_the_declared_order(links: dict, joints: dict) -> None:
    """``body_names`` and ``joint_names`` describe what the generator actually emits.

    Downstream code resolves indices by name, so a mismatch here would put the tip sensor on
    the wrong link.
    """
    assert set(cu.body_names(SPEC)) == set(links)
    assert set(cu.joint_names(SPEC)) == set(joints)
    assert cu.body_names(SPEC)[-1] == f"link_{SPEC.segment_count - 1:02d}"


# --------------------------------------------------------------------------------------
# Kinematic tree
# --------------------------------------------------------------------------------------


def test_the_tree_has_exactly_one_root(links: dict, joints: dict) -> None:
    """Every body except ``base`` is some joint's child."""
    children = {joint.find("child").get("link") for joint in joints.values()}
    roots = set(links) - children
    assert roots == {"base"}


def test_the_tree_has_no_cycles(joints: dict) -> None:
    """Following parents from any body reaches ``base`` in finite steps.

    A cycle in a URDF is not caught by the parser and produces an articulation the physics
    engine cannot solve.
    """
    parent_of = {
        joint.find("child").get("link"): joint.find("parent").get("link")
        for joint in joints.values()
    }
    for start in parent_of:
        node, hops = start, 0
        while node in parent_of:
            node = parent_of[node]
            hops += 1
            assert hops <= len(parent_of), f"cycle reached from {start}"
        assert node == "base"


def test_each_body_has_exactly_one_parent(joints: dict) -> None:
    """No body is the child of two joints, which would make the tree a graph."""
    children = [joint.find("child").get("link") for joint in joints.values()]
    assert len(children) == len(set(children))


# --------------------------------------------------------------------------------------
# Joints
# --------------------------------------------------------------------------------------


def test_exactly_two_joints_are_actuated(joints: dict) -> None:
    """One prismatic insertion joint and one revolute roll joint.

    Everything else is a passive bending spring. Two actuated degrees of freedom is what a
    real catheter driver has: advance/retract, and rotate.
    """
    types = [joint.get("type") for joint in joints.values()]
    assert types.count("prismatic") == 1
    assert joints["joint_insertion"].get("type") == "prismatic"
    assert joints["joint_roll"].get("type") == "revolute"


def test_the_insertion_joint_covers_the_centerline(joints: dict) -> None:
    """Insertion travel starts at zero and reaches past the vessel length."""
    limit = joints["joint_insertion"].find("limit")
    assert float(limit.get("lower")) == 0.0
    assert float(limit.get("upper")) == pytest.approx(SPEC.insertion_range)
    assert float(limit.get("upper")) > 0.2860


def test_bending_axes_alternate_and_are_orthogonal_to_the_shaft(joints: dict) -> None:
    """Pitch about +Y then yaw about +Z, both perpendicular to the +X shaft axis.

    An axis with any X component would twist the shaft instead of bending it; twisting is
    the job of the third joint at each node, and only of that one.
    """
    shaft = (1.0, 0.0, 0.0)
    for index in range(SPEC.segment_count - 1):
        pitch = joints[f"joint_bend_{index:02d}_y"].find("axis").get("xyz").split()
        yaw = joints[f"joint_bend_{index:02d}_z"].find("axis").get("xyz").split()
        pitch = tuple(float(value) for value in pitch)
        yaw = tuple(float(value) for value in yaw)

        assert pitch == (0.0, 1.0, 0.0)
        assert yaw == (0.0, 0.0, 1.0)
        assert sum(a * b for a, b in zip(pitch, shaft, strict=True)) == 0.0
        assert sum(a * b for a, b in zip(yaw, shaft, strict=True)) == 0.0
        assert sum(a * b for a, b in zip(pitch, yaw, strict=True)) == 0.0


def test_the_three_joints_of_a_node_are_coincident(joints: dict) -> None:
    """The yaw and twist joints sit at the origins of their parent auxiliary bodies.

    That coincidence is what makes the three a spherical joint. Separating them would insert
    a phantom link length into the chain and make the catheter longer than 0.320 m.
    """
    for index in range(SPEC.segment_count - 1):
        pitch_origin = joints[f"joint_bend_{index:02d}_y"].find("origin").get("xyz").split()
        yaw_origin = joints[f"joint_bend_{index:02d}_z"].find("origin").get("xyz").split()
        twist_origin = joints[f"joint_twist_{index:02d}"].find("origin").get("xyz").split()
        assert [float(v) for v in pitch_origin] == [SPEC.segment_length, 0.0, 0.0]
        assert [float(v) for v in yaw_origin] == [0.0, 0.0, 0.0]
        assert [float(v) for v in twist_origin] == [0.0, 0.0, 0.0]


def test_each_node_is_pitch_then_yaw_then_twist(joints: dict) -> None:
    """The chain order is link -> pitch -> aux -> yaw -> aux_t -> twist -> next link.

    The order is load-bearing: ``mechanics.torsion`` decomposes ``Ry(a) Rz(b) Rx(t)``, and a
    generator that wired the joints in another order would make every twist target wrong
    while the articulation still imported and still looked like a catheter.
    """
    for index in range(SPEC.segment_count - 1):
        pitch = joints[f"joint_bend_{index:02d}_y"]
        yaw = joints[f"joint_bend_{index:02d}_z"]
        twist = joints[f"joint_twist_{index:02d}"]
        assert pitch.find("parent").get("link") == f"link_{index:02d}"
        assert pitch.find("child").get("link") == f"aux_{index:02d}"
        assert yaw.find("parent").get("link") == f"aux_{index:02d}"
        assert yaw.find("child").get("link") == f"aux_{index:02d}_t"
        assert twist.find("parent").get("link") == f"aux_{index:02d}_t"
        assert twist.find("child").get("link") == f"link_{index + 1:02d}"


def test_twist_axes_are_along_the_shaft(joints: dict) -> None:
    """Every twist joint turns about +X of the bent frame: the child link's own axis."""
    for index in range(SPEC.segment_count - 1):
        joint = joints[f"joint_twist_{index:02d}"]
        assert joint.get("type") == "revolute"
        axis = tuple(float(value) for value in joint.find("axis").get("xyz").split())
        assert axis == (1.0, 0.0, 0.0)


def test_twist_limits_and_efforts(joints: dict) -> None:
    """A quarter-turn stop that never binds, and an effort that never clips the spring.

    The limit must clear the Cardan offset ``tau`` the twist coordinate absorbs even with
    both bending joints at their stops, ``2 atan(tan^2(pi/6)) = 0.64 rad``.
    """
    cardan_at_the_stops = 2.0 * math.atan(math.tan(cu.BEND_LIMIT / 2.0) ** 2)
    assert cardan_at_the_stops == pytest.approx(0.6435, abs=1e-4)
    assert cu.TWIST_LIMIT > cardan_at_the_stops
    for index in range(SPEC.segment_count - 1):
        limit = joints[f"joint_twist_{index:02d}"].find("limit")
        assert float(limit.get("upper")) == pytest.approx(cu.TWIST_LIMIT)
        assert float(limit.get("lower")) == pytest.approx(-cu.TWIST_LIMIT)
        assert float(limit.get("effort")) >= SPEC.twist_stiffness * cu.TWIST_LIMIT


def test_node_joint_name_helpers_agree_with_the_document(joints: dict) -> None:
    """``bend_joint_names`` and ``twist_joint_names`` list node ``i`` at position ``i``.

    ``TorsionCoupling`` pairs the three lists element by element, so an ordering slip here
    would pair a node's twist with its neighbour's bend.
    """
    pitch, yaw = cu.bend_joint_names(SPEC)
    twist = cu.twist_joint_names(SPEC)
    assert len(pitch) == len(yaw) == len(twist) == SPEC.segment_count - 1
    for index, (p, y, t) in enumerate(zip(pitch, yaw, twist, strict=True)):
        assert p == f"joint_bend_{index:02d}_y" and p in joints
        assert y == f"joint_bend_{index:02d}_z" and y in joints
        assert t == f"joint_twist_{index:02d}" and t in joints


def test_the_chain_reaches_its_declared_length(joints: dict) -> None:
    """Summing the joint origins along the chain gives exactly the total length.

    This is the kinematic invariant the collider shape cannot affect: the capsule
    replacement changes geometry, not joint origins, so the tip stays at 0.320 m.
    """
    travel = sum(
        float(joints[f"joint_bend_{index:02d}_y"].find("origin").get("xyz").split()[0])
        for index in range(SPEC.segment_count - 1)
    )
    # N - 1 joint offsets plus the length of the final link.
    assert travel + SPEC.segment_length == pytest.approx(SPEC.total_length, rel=1e-12)
    assert travel + SPEC.segment_length == pytest.approx(0.320, rel=1e-12)


def test_bending_limits_exceed_the_curvature_the_anatomy_demands(joints: dict) -> None:
    """The joint limit leaves headroom over the bend the tightest arch requires.

    ``L / R`` at R = 26.6 mm is 0.30 rad = 17 degrees; the limit is 60 degrees. Headroom
    matters because a real catheter prolapses and buckles in an arch rather than tracking
    the centreline exactly.
    """
    required = SPEC.segment_length / 0.0266
    for index in range(SPEC.segment_count - 1):
        limit = joints[f"joint_bend_{index:02d}_y"].find("limit")
        assert float(limit.get("upper")) == pytest.approx(cu.BEND_LIMIT)
        assert float(limit.get("lower")) == pytest.approx(-cu.BEND_LIMIT)
        assert cu.BEND_LIMIT > 2.0 * required
    assert cu.BEND_LIMIT == pytest.approx(math.pi / 3.0)


def test_bending_effort_limits_do_not_clip_the_spring(joints: dict) -> None:
    """A passive joint must be allowed to exert its own spring torque at full deflection.

    Clipping it would make the shaft go limp exactly where it is most bent, which is exactly
    where a catheter model needs to be right.
    """
    peak_torque = SPEC.bending_stiffness * cu.BEND_LIMIT
    for index in range(SPEC.segment_count - 1):
        effort = float(joints[f"joint_bend_{index:02d}_y"].find("limit").get("effort"))
        assert effort >= peak_torque


def test_every_joint_declares_finite_limits(joints: dict) -> None:
    """No joint is left unbounded, and every limit is a real number.

    An unbounded revolute joint makes the joint position observation unbounded too, which
    silently breaks any policy that normalises its inputs.
    """
    for name, joint in joints.items():
        limit = joint.find("limit")
        assert limit is not None, f"{name} has no limit"
        for attribute in ("lower", "upper", "effort", "velocity"):
            value = float(limit.get(attribute))
            assert math.isfinite(value), f"{name}.{attribute} is not finite"
        assert float(limit.get("lower")) < float(limit.get("upper"))
        assert float(limit.get("effort")) > 0.0
        assert float(limit.get("velocity")) > 0.0


# --------------------------------------------------------------------------------------
# Mass and inertia
# --------------------------------------------------------------------------------------


def test_every_body_has_a_positive_mass(links: dict) -> None:
    """No zero-mass bodies anywhere.

    The importer runs with ``link_density = 0.0``, so a link without an explicit
    ``<inertial>`` becomes a zero-mass body rather than getting a computed default. PhysX
    accepts it and the articulation then behaves as though part of it is not there.
    """
    for name, link in links.items():
        inertial = link.find("inertial")
        assert inertial is not None, f"{name} has no inertial block"
        assert float(inertial.find("mass").get("value")) > 0.0, f"{name} has zero mass"


@pytest.mark.parametrize("variant", ["catheter_5f", "catheter_5f_rigid"])
def test_the_mass_budget_is_exact_for_every_variant(variant: str) -> None:
    """Two auxiliary bodies per node or one, the shaft still weighs exactly ``N m_seg``."""
    spec = cs.CATHETER_SPECS[variant]
    root = ET.fromstring(cu.build_catheter_urdf(spec).split("-->", 1)[1])
    total = sum(
        float(link.find("inertial/mass").get("value"))
        for link in root.findall("link")
        if link.get("name").startswith(("link_", "aux_"))
    )
    assert total == pytest.approx(spec.total_mass, rel=1e-12)


def test_the_catheter_mass_budget_is_exact(links: dict) -> None:
    """Links plus auxiliaries weigh exactly ``N * m_seg``.

    The auxiliary bodies exist to host the second axis of each universal joint and cannot be
    massless, so their mass is subtracted from the links rather than added on top. A
    generator that got this wrong would inflate the catheter's mass by a few per cent, which
    nothing else in the project would reveal.
    """
    total = sum(
        float(link.find("inertial/mass").get("value"))
        for name, link in links.items()
        if name.startswith(("link_", "aux_"))
    )
    assert total == pytest.approx(SPEC.total_mass, rel=1e-12)
    assert total == pytest.approx(1.12e-3, rel=1e-9)


def test_the_drive_bodies_are_excluded_from_the_catheter_mass(links: dict) -> None:
    """``base`` and ``carrier`` are the drive stage, not catheter shaft.

    The base is fixed to the world so PhysX never integrates it; the carrier is what the
    insertion joint translates. Both must be light enough not to dominate, and neither
    belongs in the shaft budget.
    """
    carrier = float(links["carrier"].find("inertial/mass").get("value"))
    assert carrier == pytest.approx(cu.CARRIER_MASS)
    assert carrier < SPEC.total_mass


def test_every_inertia_tensor_is_physical(links: dict) -> None:
    """Positive diagonal entries satisfying the triangle inequality.

    No real rigid body can violate ``Ixx + Iyy >= Izz``, and PhysX will happily accept a
    tensor that does before producing motion that conserves nothing.
    """
    for name, link in links.items():
        inertia = link.find("inertial/inertia")
        ixx = float(inertia.get("ixx"))
        iyy = float(inertia.get("iyy"))
        izz = float(inertia.get("izz"))
        assert min(ixx, iyy, izz) > 0.0, f"{name} has a non-positive moment"
        assert ixx + iyy >= izz, f"{name} violates the triangle inequality"
        assert iyy + izz >= ixx, f"{name} violates the triangle inequality"
        assert izz + ixx >= iyy, f"{name} violates the triangle inequality"


def test_shaft_links_carry_their_geometry_and_auxiliaries_do_not(links: dict) -> None:
    """Only the shaft links have visual and collision geometry.

    The auxiliary bodies are coincident with the joints they sit between, so a collider on
    one would add a sphere at every node for nothing, and would collide with its own
    neighbours the moment self-collision were ever enabled.
    """
    for index in range(SPEC.segment_count):
        link = links[f"link_{index:02d}"]
        assert link.find("visual") is not None
        assert link.find("collision") is not None
    for index in range(SPEC.segment_count - 1):
        for name in (f"aux_{index:02d}", f"aux_{index:02d}_t"):
            aux = links[name]
            assert aux.find("visual") is None
            assert aux.find("collision") is None


def test_shaft_geometry_matches_the_specification(links: dict) -> None:
    """Each link is a cylinder of the right radius and length, mapped onto the +X axis.

    URDF cylinders are Z-aligned, so the generator applies a 90 degree pitch and a
    half-length offset. Getting either wrong leaves a catheter whose links point sideways,
    which still imports and still articulates.
    """
    for index in range(SPEC.segment_count):
        collision = links[f"link_{index:02d}"].find("collision")
        cylinder = collision.find("geometry/cylinder")
        assert float(cylinder.get("radius")) == pytest.approx(SPEC.outer_radius)
        assert float(cylinder.get("length")) == pytest.approx(SPEC.segment_length)

        origin = collision.find("origin")
        xyz = [float(value) for value in origin.get("xyz").split()]
        rpy = [float(value) for value in origin.get("rpy").split()]
        assert xyz == pytest.approx([SPEC.segment_length / 2.0, 0.0, 0.0])
        assert rpy == pytest.approx([0.0, math.pi / 2.0, 0.0])


def test_writing_is_idempotent() -> None:
    """Writing twice leaves the same bytes and does not touch the file needlessly.

    Uses ``tempfile`` directly rather than pytest's ``tmp_path`` fixture. The fixture wants
    to create ``<temp>/pytest-of-<user>/``, and on this machine that directory already
    exists from an unrelated run and is not readable by the current user, so every test
    taking ``tmp_path`` errors during setup. Allocating our own directory sidesteps a
    machine-specific problem that has nothing to do with this project.
    """
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "catheter.urdf"
        cu.write_catheter_urdf(target, SPEC)
        first = target.read_bytes()
        mtime = target.stat().st_mtime_ns
        cu.write_catheter_urdf(target, SPEC)
        assert target.read_bytes() == first
        assert target.stat().st_mtime_ns == mtime
