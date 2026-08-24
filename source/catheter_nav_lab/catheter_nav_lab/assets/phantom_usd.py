"""Convert the generated vessel meshes into USD stages with colliders.

Isaac Lab is imported inside the functions rather than at module scope, so importing this
module costs nothing on a machine with no simulator. That is the tier-3 convention
described in :mod:`catheter_nav_lab`.

Three decisions here are load-bearing, and each one is a trap that produces a
plausible-looking result if you get it wrong.

**The collision approximation must be an exact triangle mesh, and it can only be set
here.** ``MeshConverterCfg.mesh_collision_props`` is the *only* place in Isaac Lab that
sets the mesh approximation; ``UsdFileCfg`` has ``collision_props`` but no
``mesh_collision_props``, so the approximation cannot be changed later from the spawner.
Getting it wrong is not a performance issue, it is a correctness one: a convex hull of a
hollow tube fills the lumen solid, and the catheter would collide with the inside of the
vessel at the instant it is spawned.

**STL, not OBJ.** ``MeshConverter`` documents that STL input is assumed Z-up, which is
also Isaac Lab's world convention. The OBJ path goes through ``omni.kit.asset_converter``
with different up-axis handling. ``scripts/build_phantom.py`` measures the resulting world
bounding box and asserts the arch apex is the maximum-Z point, so the assumption is
checked rather than trusted.

**The contact offset must be shrunk by two orders of magnitude.** PhysX defaults a shape's
contact offset to 0.02 m. That is larger than the entire 0.011 m lumen radius of the
descending aorta, so at the default *every* catheter link would generate a contact with
the wall at all times, the cost channel would read a constant non-zero force, and the
contact patch budget would be spent on contacts that mean nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..geometry.vessel_spec import AORTIC_ARCH, VesselSpec
from ..paths import (
    AORTA_MESH_PATH,
    AORTA_USD_PATH,
    BRANCH_MESH_PATHS,
    BRANCH_USD_PATHS,
    ensure_generated_dir,
)

if TYPE_CHECKING:  # pragma: no cover - import only needed for type checking
    import trimesh

__all__ = [
    "PHANTOM_CONTACT_OFFSET",
    "PHANTOM_REST_OFFSET",
    "convert_branch_meshes",
    "convert_vessel_mesh",
    "export_phantom_meshes",
]

PHANTOM_CONTACT_OFFSET = 2.0e-4
"""Shape contact offset for the vessel wall, in metres.

Derived from two bounds rather than tuned.

Lower bound, against missed contacts: the catheter tip advances at most
``V_MAX * dt = 0.020 m/s * 0.002 s = 40 micrometres`` per physics substep, so PhysX must
begin generating a contact at least that far out. 0.2 mm gives a factor of five.

Upper bound, against permanent spurious contact: the offset must be small compared with
the tightest lumen radius, which is 11 mm in the descending aorta. 0.2 mm is 1.8 % of it.

The PhysX default of 0.02 m violates the upper bound by a factor of nearly two against the
whole lumen radius, which is why this cannot be left alone.
"""

PHANTOM_REST_OFFSET = 0.0
"""Rest offset for the vessel wall, in metres.

Zero, so contact rests exactly on the geometric surface and the wall clearance reported in
the observation means what it says. PhysX requires ``contact_offset > rest_offset``, which
:mod:`catheter_nav_lab.assets.catheter_spec` asserts.
"""


def export_phantom_meshes(
    spec: VesselSpec = AORTIC_ARCH, force: bool = False
) -> dict[str, Path]:
    """Generate and export the phantom meshes as binary STL.

    One file per mesh, never several meshes in one file: ``MeshConverter`` sets
    ``merge_all_meshes = True`` on its converter context, so multiple meshes inside a
    single file collapse into one prim and the branches would lose their identity.

    Args:
        spec: Vessel anatomy to build.
        force: Re-export even when the files already exist.

    Returns:
        A mapping from mesh name to the written path. The aortic shell is keyed
        ``"aorta"``; each branch is keyed by its anatomical name.
    """
    from ..geometry.centerline import build_centerline
    from ..geometry.tube_mesh import build_branch_meshes, build_vessel_shell

    ensure_generated_dir()
    written: dict[str, Path] = {}

    centerline = build_centerline(spec)
    if force or not AORTA_MESH_PATH.is_file():
        _export(build_vessel_shell(centerline), AORTA_MESH_PATH)
    written["aorta"] = AORTA_MESH_PATH

    branches = build_branch_meshes(centerline, spec)
    for name, mesh in branches.items():
        path = BRANCH_MESH_PATHS[name]
        if force or not path.is_file():
            _export(mesh, path)
        written[name] = path

    return written


def _export(mesh: trimesh.Trimesh, path: Path) -> None:
    """Write a mesh to disk as binary STL.

    Args:
        mesh: The mesh to write.
        path: Destination file.

    Raises:
        ValueError: If the mesh is not watertight. A leaking phantom has no well-defined
            inside, so PhysX contact normals near the hole would be undefined and the
            catheter could pass through the wall. Better to fail at build time.
    """
    if not mesh.is_watertight:
        raise ValueError(f"refusing to export a non-watertight mesh to {path}")
    path.write_bytes(mesh.export(file_type="stl"))


def convert_vessel_mesh(
    stl_path: Path = AORTA_MESH_PATH,
    usd_path: Path = AORTA_USD_PATH,
    force: bool = False,
) -> Path:
    """Convert the aortic shell into a USD stage carrying an exact triangle collider.

    The stage is a kinematic rigid body rather than a static one. Kinematic bodies are
    allowed to carry exact triangle-mesh colliders (dynamic ones are not), they are never
    integrated so they cost nothing per step, and they leave the door open for a future
    phase to prescribe wall motion for cardiac or respiratory movement.

    Args:
        stl_path: Input mesh.
        usd_path: Output stage.
        force: Re-run the conversion even when the stage already exists.

    Returns:
        The path to the produced USD stage.

    Raises:
        FileNotFoundError: If the input mesh has not been generated yet.
    """
    from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
    from isaaclab.sim.schemas import schemas_cfg

    if not stl_path.is_file():
        raise FileNotFoundError(
            f"{stl_path} does not exist; run export_phantom_meshes() first"
        )

    # One output directory per asset. MeshConverter writes the instanceable geometry to
    # a fixed Props/instanceable_meshes.usd relative to usd_dir, so a shared directory has
    # each conversion overwrite the previous one's geometry and leaves the earlier stages
    # pointing at a prim path that is no longer in the file.
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = MeshConverterCfg(
        asset_path=str(stl_path),
        usd_dir=str(usd_path.parent),
        usd_file_name=usd_path.name,
        force_usd_conversion=force,
        make_instanceable=True,
        collision_props=schemas_cfg.CollisionPropertiesCfg(
            collision_enabled=True,
            contact_offset=PHANTOM_CONTACT_OFFSET,
            rest_offset=PHANTOM_REST_OFFSET,
        ),
        # "none" is PhysX's name for an exact triangle mesh. Every other option is wrong
        # here: convexHull fills the lumen solid, convexDecomposition shaves the arch
        # curvature and the branch ostia, and sdf at its default 256 resolution over a
        # 0.35 m bounding box gives a 1.4 mm cell, coarser than the catheter radius.
        mesh_collision_props=schemas_cfg.TriangleMeshPropertiesCfg(),
        rigid_props=schemas_cfg.RigidBodyPropertiesCfg(
            kinematic_enabled=True,
            disable_gravity=True,
        ),
        # Ignored by PhysX for a kinematic body, but the schema still has to be valid.
        mass_props=schemas_cfg.MassPropertiesCfg(mass=1.0),
    )
    converter = MeshConverter(cfg)
    return Path(converter.usd_path)


def convert_branch_meshes(force: bool = False) -> dict[str, Path]:
    """Convert the supra-aortic trunks into visual-only USD stages.

    No collider and no rigid body. In Phase 1 the ostia are not cut into the aortic shell,
    so a catheter cannot enter a branch however hard it tries; giving the branches
    colliders would only add contact geometry that can never be reached correctly, while
    creating a wall across the arch lumen where each branch stub passes through it.

    Args:
        force: Re-run the conversion even when the stages already exist.

    Returns:
        A mapping from branch name to its USD stage.
    """
    from isaaclab.sim.converters import MeshConverter, MeshConverterCfg

    stages: dict[str, Path] = {}
    for name, stl_path in BRANCH_MESH_PATHS.items():
        if not stl_path.is_file():
            raise FileNotFoundError(
                f"{stl_path} does not exist; run export_phantom_meshes() first"
            )
        usd_path = BRANCH_USD_PATHS[name]
        # One output directory per asset. See AORTA_USD_PATH for why.
        usd_path.parent.mkdir(parents=True, exist_ok=True)
        cfg = MeshConverterCfg(
            asset_path=str(stl_path),
            usd_dir=str(usd_path.parent),
            usd_file_name=usd_path.name,
            force_usd_conversion=force,
            make_instanceable=True,
        )
        stages[name] = Path(MeshConverter(cfg).usd_path)
    return stages
