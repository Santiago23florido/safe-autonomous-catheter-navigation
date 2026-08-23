"""Repository layout and import-layering guarantees.

These tests assert structural properties rather than behaviour. They exist because the
properties they check are the ones that break silently: a moved directory, a stray
top-level import of Isaac Lab, or a script that skips the fail-fast preamble will all keep
working on the development machine and fail only somewhere else.

Standard library only. This file must pass on a machine with no simulator, no torch and
no numpy.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import tomllib

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = ROOT / "source" / "catheter_nav_lab"
if str(EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(EXTENSION_ROOT))

REQUIRED_PATHS = (
    "LICENSE",
    "README.md",
    "CHANGELOG.md",
    "pyproject.toml",
    "requirements-dev.txt",
    ".gitignore",
    "source/catheter_nav_lab/pyproject.toml",
    "source/catheter_nav_lab/setup.py",
    "source/catheter_nav_lab/config/extension.toml",
    "source/catheter_nav_lab/catheter_nav_lab/__init__.py",
    "source/catheter_nav_lab/catheter_nav_lab/paths.py",
    "tests",
)

SIMULATOR_MODULES = ("isaaclab", "isaacsim", "omni", "pxr")
"""Module prefixes that must never appear as a side effect of importing the package."""


@pytest.mark.parametrize("relative", REQUIRED_PATHS)
def test_required_path_exists(relative: str) -> None:
    """Every structural path the tooling and the docs refer to is present."""
    assert (ROOT / relative).exists(), f"missing: {relative}"


def test_repo_root_resolves_from_the_package() -> None:
    """``paths.REPO_ROOT`` walks up the right number of levels.

    An off-by-one in ``parents[3]`` would place the asset tree somewhere plausible-looking
    outside the repository, and every downstream path would be wrong in the same
    direction, which is exactly the kind of error that survives a casual read.
    """
    from catheter_nav_lab import paths

    assert paths.REPO_ROOT == ROOT
    assert (paths.REPO_ROOT / "LICENSE").is_file()


def test_generated_artifacts_live_under_the_ignored_directory() -> None:
    """Everything a build script writes is inside the directory ``.gitignore`` excludes."""
    from catheter_nav_lab import paths

    artefacts = [
        paths.AORTA_MESH_PATH,
        paths.AORTA_USD_PATH,
        paths.CATHETER_URDF_PATH,
        paths.CATHETER_USD_PATH,
        *paths.BRANCH_MESH_PATHS.values(),
    ]
    for artefact in artefacts:
        assert paths.GENERATED_DIR in artefact.parents, f"{artefact} escapes GENERATED_DIR"


def test_importing_the_package_does_not_pull_in_the_simulator() -> None:
    """The layering proof, expressed as an assertion.

    This is the single most important test in the file. The whole three-tier structure
    exists so that the physics constants, the URDF topology and the cost model can be
    reviewed and unit-tested without a GPU. The moment a top-level ``import isaaclab``
    appears anywhere on the package's import path, that property is gone and every other
    test in the suite becomes conditional on having a simulator installed.

    Run in a subprocess so the result does not depend on what an earlier test imported.
    """
    code = (
        f"import sys; sys.path.insert(0, r'{EXTENSION_ROOT}');"
        "import catheter_nav_lab, catheter_nav_lab.paths;"
        f"print(','.join(sorted(m for m in sys.modules "
        f"if m.split('.')[0] in {SIMULATOR_MODULES!r})))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    leaked = result.stdout.strip()
    assert leaked == "", f"importing the package pulled in the simulator: {leaked}"


def test_root_pyproject_declares_no_package() -> None:
    """The repository root is tooling configuration only; the package lives under source/.

    Keeping a ``[project]`` table out of the root is what stops ``pip install -e .`` from
    silently installing the repository instead of the extension.
    """
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "project" not in data
    assert set(data) == {"tool"}
    assert data["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
    assert data["tool"]["ruff"]["line-length"] == 100


def test_extension_declares_the_python_module() -> None:
    """``extension.toml`` names the module Isaac Lab would load, and it matches the tree."""
    data = tomllib.loads(
        (EXTENSION_ROOT / "config" / "extension.toml").read_text(encoding="utf-8")
    )
    assert data["python"]["module"][0]["name"] == "catheter_nav_lab"
    assert (EXTENSION_ROOT / "catheter_nav_lab" / "__init__.py").is_file()
    assert set(data["dependencies"]) >= {"isaaclab", "isaaclab_tasks"}


def _tracked_scripts() -> list[Path]:
    """Return the scripts currently tracked by git.

    Globbing rather than hard-coding a list, so the shape checks below automatically cover
    every script added later without this file needing an edit to stay honest.
    """
    scripts_dir = ROOT / "scripts"
    if not scripts_dir.is_dir():
        return []
    return sorted(scripts_dir.glob("*.py"))


@pytest.mark.parametrize("script", _tracked_scripts(), ids=lambda p: p.name)
def test_script_follows_the_launcher_preamble(script: Path) -> None:
    """Every simulator-facing script uses the same, deliberately ordered preamble.

    The order is not cosmetic. ``AppLauncher.add_app_launcher_args`` must come after the
    script's own arguments, the heavy imports must come after ``simulation_app`` exists,
    and the cheap precondition check must come before it — otherwise a missing mesh costs
    a full simulator launch to discover.
    """
    text = script.read_text(encoding="utf-8")
    if "AppLauncher" not in text:
        pytest.skip(f"{script.name} does not launch the simulator")
    assert "# ruff: noqa: E402, I001" in text, "the deliberate import order needs a waiver"
    assert "AppLauncher.add_app_launcher_args(parser)" in text
    assert "raise SystemExit(2)" in text, "missing the fail-fast precondition check"
    assert text.index("raise SystemExit(2)") < text.index("AppLauncher(args_cli)"), (
        "the precondition check must run before the simulator launch, not after"
    )


def test_no_generated_artifact_is_tracked() -> None:
    """``git ls-files`` proves the ignore rules actually hold.

    A ``.gitignore`` entry is a claim; this is the check. Binary stages committed by
    accident are painful to remove later, so the assertion is cheap insurance.
    """
    result = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    tracked = result.stdout.split()
    offenders = [
        name
        for name in tracked
        if name.startswith("assets/generated/")
        or name.endswith((".usd", ".usda", ".usdc", ".stl", ".obj", ".pt", ".pth", ".onnx"))
    ]
    assert offenders == [], f"generated artefacts are tracked: {offenders}"
