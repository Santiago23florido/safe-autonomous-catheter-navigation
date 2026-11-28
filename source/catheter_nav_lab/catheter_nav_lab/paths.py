"""Filesystem locations for generated simulation artefacts.

Pure standard library on purpose: this module is imported by the asset-building scripts,
by the environment configuration, and by the tests, and each of those runs in a different
context. The build scripts run under Isaac Sim's Python, the tests run under a bare
interpreter with no simulator, and neither may pay for a heavyweight import to find out
where a file lives.

Nothing here creates directories as a side effect of import. :func:`ensure_generated_dir`
does that, and only the build scripts call it.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "ASSETS_DIR",
    "AORTA_MESH_PATH",
    "AORTA_USD_PATH",
    "BRANCH_MESH_PATHS",
    "BRANCH_USD_PATHS",
    "CATHETER_RIGID_URDF_PATH",
    "CATHETER_RIGID_USD_PATH",
    "CATHETER_URDF_PATH",
    "CATHETER_USD_PATH",
    "catheter_asset_paths",
    "GENERATED_DIR",
    "REPO_ROOT",
    "describe_missing_artifacts",
    "ensure_generated_dir",
    "missing_artifacts",
]

_ENV_OVERRIDE = "CATHETER_NAV_ASSET_ROOT"
"""Environment variable that relocates the asset tree.

Set it when the repository lives on a slow or synchronised drive and the generated USD
stages should sit elsewhere. Mirrors the ``NAO_ASSET_ROOT`` hatch used in the author's
previous Isaac Lab project, for the same reason: generated artefacts are large and are
not always wanted next to the source.
"""

REPO_ROOT = Path(__file__).resolve().parents[3]
"""Repository root.

``__file__`` is ``<repo>/source/catheter_nav_lab/catheter_nav_lab/paths.py``, so the root
is four levels up. Asserted in ``tests/test_structure.py`` against the presence of
``LICENSE``, because an off-by-one here fails silently and far away.
"""


def _asset_root() -> Path:
    """Return the asset tree root, honouring :data:`_ENV_OVERRIDE`."""
    override = os.environ.get(_ENV_OVERRIDE)
    if override:
        return Path(override).expanduser().resolve()
    return REPO_ROOT / "assets"


ASSETS_DIR = _asset_root()
"""Root of the asset tree. Tracked documentation lives here; generated output does not."""

GENERATED_DIR = ASSETS_DIR / "generated"
"""Everything the build scripts produce. Excluded from version control by ``.gitignore``.

The exclusion is deliberate. Every file below this directory is a pure function of the
tracked source plus a build script, so tracking it would add hundreds of megabytes of
undiffable binary in exchange for skipping a two-minute rebuild.
"""

AORTA_MESH_PATH = GENERATED_DIR / "aorta_shell.stl"
"""Watertight aortic shell, binary STL. Produced by ``scripts/build_phantom.py``."""

AORTA_USD_PATH = GENERATED_DIR / "aorta_shell" / "aorta_shell.usd"
"""Aortic shell as a USD stage with an exact triangle-mesh collider.

Note the extra directory level. Every asset gets its own ``usd_dir``, because
``MeshConverter`` with ``make_instanceable=True`` writes the geometry to a *fixed*
sub-path, ``Props/instanceable_meshes.usd``, relative to the output directory. Converting
several meshes into one directory therefore has each conversion silently overwrite the
previous one's geometry, leaving earlier stages referencing a prim path that no longer
exists in the file. It is a quiet failure: the stages still load, and the missing geometry
shows up only as an empty bounding box.
"""

BRANCH_MESH_PATHS = {
    "brachiocephalic": GENERATED_DIR / "branch_brachiocephalic.stl",
    "left_common_carotid": GENERATED_DIR / "branch_left_common_carotid.stl",
    "left_subclavian": GENERATED_DIR / "branch_left_subclavian.stl",
}
"""Supra-aortic trunks, one mesh each.

One file per branch because ``MeshConverter`` sets ``merge_all_meshes = True`` on its
converter context, so several meshes inside one file collapse into a single prim and lose
their identity.
"""

BRANCH_USD_PATHS = {
    name: GENERATED_DIR / stl_path.stem / f"{stl_path.stem}.usd"
    for name, stl_path in BRANCH_MESH_PATHS.items()
}
"""Supra-aortic trunk stages, each in its own directory.

Same reason as :data:`AORTA_USD_PATH`: a shared output directory would make the four
conversions overwrite each other's ``Props/instanceable_meshes.usd``.
"""


def catheter_asset_paths(name: str) -> tuple[Path, Path]:
    """Return the ``(urdf, usd)`` paths of a catheter variant, by its spec name.

    Each variant gets its own USD directory, for the same reason as :data:`AORTA_USD_PATH`.

    Args:
        name: :attr:`CatheterSpec.name`, e.g. ``"catheter_5f"``.

    Returns:
        The generated description and stage paths. Neither is created.
    """
    return GENERATED_DIR / f"{name}.urdf", GENERATED_DIR / name / f"{name}.usd"


CATHETER_URDF_PATH, CATHETER_USD_PATH = catheter_asset_paths("catheter_5f")
"""The current catheter's generated description and USD articulation.

The URDF is text, but still generated, so untracked. The stage is produced by the Isaac Lab
URDF importer, in its own directory for the same reason as :data:`AORTA_USD_PATH`.
"""

CATHETER_RIGID_URDF_PATH, CATHETER_RIGID_USD_PATH = catheter_asset_paths("catheter_5f_rigid")
"""The torsionally rigid Phase 1 chain, built only for ablations
(``scripts/build_catheter.py --variant rigid``). Not a required artefact."""

_REQUIRED_ARTIFACTS: tuple[tuple[str, Path, str], ...] = (
    ("aortic phantom mesh", AORTA_MESH_PATH, "python scripts/build_phantom.py"),
    ("aortic phantom stage", AORTA_USD_PATH, "python scripts/build_phantom.py"),
    ("catheter description", CATHETER_URDF_PATH, "python scripts/build_catheter.py"),
    ("catheter stage", CATHETER_USD_PATH, "python scripts/build_catheter.py"),
)


def ensure_generated_dir() -> Path:
    """Create :data:`GENERATED_DIR` if needed and return it.

    Returns:
        The generated-artefact directory, guaranteed to exist.
    """
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    return GENERATED_DIR


def missing_artifacts() -> list[tuple[str, Path, str]]:
    """Return the required artefacts that are not on disk.

    Returns:
        A list of ``(description, path, build command)`` triples, empty when the asset
        tree is complete.
    """
    return [entry for entry in _REQUIRED_ARTIFACTS if not entry[1].is_file()]


def describe_missing_artifacts() -> str:
    """Render a human-readable report of the missing artefacts.

    Scripts print this and exit with status 2 *before* launching Isaac Sim. Launching the
    simulator costs tens of seconds, and finding out afterwards that a mesh was never
    built is the single most common way to waste them.

    Returns:
        A multi-line report, or a one-line confirmation when nothing is missing.
    """
    missing = missing_artifacts()
    if not missing:
        return "All generated artefacts are present."
    lines = ["Missing generated artefacts:", ""]
    commands: list[str] = []
    for description, path, command in missing:
        lines.append(f"  - {description}: {path}")
        if command not in commands:
            commands.append(command)
    lines.append("")
    lines.append("Build them with:")
    lines.extend(f"  {command}" for command in commands)
    return "\n".join(lines)
