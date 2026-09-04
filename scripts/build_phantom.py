"""Generate the vessel phantom and convert it into USD stages with colliders.

The mesh generation is pure numpy and trimesh, so it runs *before* Isaac Sim is launched.
That ordering is the point of the script: a geometry error costs a second to discover
instead of a simulator startup, and if the export fails the script exits 2 without ever
paying for the app.

After conversion the script reopens the produced stage and measures its world bounding
box, because the up-axis convention of the mesh importer is documented but not guaranteed.
The arch apex must be the maximum-Z point and the catheter access point the minimum-Z
point; if the stage came in rotated, this is where it is caught.

Usage (Windows PowerShell)::

    & "$env:USERPROFILE\\miniconda3\\shell\\condabin\\conda-hook.ps1"
    conda activate env_isaaclab
    python .\\scripts\\build_phantom.py --headless --device cuda:0

Exits 0 on PASS and 1 on FAIL. Note that ``isaaclab.bat`` ends with an unconditional
``exit /b 0`` and discards the code, so run the script with the environment's own Python
if you need it. Either way the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

# Isaac Sim terminates the process from inside simulation_app.close(), which discards
# anything still sitting in a block-buffered stdout. When stdout is a pipe rather than a
# console that silently swallows every diagnostic below, so switch to line buffering
# before printing anything.
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, ValueError):  # pragma: no cover - non-standard streams
    pass

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXTENSION_ROOT = _REPO_ROOT / "source" / "catheter_nav_lab"
if str(_EXTENSION_ROOT) not in sys.path:
    sys.path.insert(0, str(_EXTENSION_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Build the aortic phantom meshes and stages.")
parser.add_argument(
    "--force",
    action="store_true",
    help="Regenerate meshes and stages even when they already exist.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# All of the geometry work happens here, before the simulator exists. If it fails, the
# stages cannot be built and there is nothing to launch an app for.
import numpy as np

from catheter_nav_lab.assets.phantom_usd import export_phantom_meshes
from catheter_nav_lab.geometry.centerline import build_centerline
from catheter_nav_lab.geometry.tube_mesh import build_vessel_shell, pappus_volume
from catheter_nav_lab.geometry.vessel_spec import AORTIC_ARCH

print("=" * 78)
print("Phantom geometry")
print("=" * 78)

_centerline = build_centerline(AORTIC_ARCH)
_shell = build_vessel_shell(_centerline)
_predicted = pappus_volume(_centerline)
_volume_error = abs(_shell.volume - _predicted) / _predicted

print(f"  stations            : {_centerline.station_count}")
print(f"  centreline length   : {_centerline.total_length:.4f} m")
print(f"  lumen radius        : {_centerline.radius.min():.4f} .. {_centerline.radius.max():.4f} m")
print(f"  wall thickness      : {_centerline.wall_thickness:.4f} m")
print(f"  triangles           : {len(_shell.faces)}")
print(f"  watertight          : {_shell.is_watertight}")
print(f"  winding consistent  : {_shell.is_winding_consistent}")
print(f"  euler characteristic: {_shell.euler_number}")
print(f"  volume              : {_shell.volume:.6e} m^3")
print(f"  Pappus prediction   : {_predicted:.6e} m^3  ({_volume_error:.2%} difference)")

if not _shell.is_watertight or _shell.euler_number != 0 or _volume_error > 0.02:
    print(
        "\nThe generated shell failed its geometric checks; refusing to convert.",
        file=sys.stderr,
    )
    raise SystemExit(2)

try:
    _written = export_phantom_meshes(AORTIC_ARCH, force=args_cli.force)
except (OSError, ValueError) as error:  # pragma: no cover - filesystem or mesh failure
    print(f"\nMesh export failed: {error}", file=sys.stderr)
    raise SystemExit(2) from error

print("\n  exported:")
for _name, _path in _written.items():
    print(f"    {_name:<22} {_path.name:<32} {_path.stat().st_size / 1024:8.1f} KiB")

# Only now is the simulator worth starting.
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from pxr import Usd, UsdGeom

from catheter_nav_lab.assets.phantom_usd import convert_branch_meshes, convert_vessel_mesh

EXPECTED_APEX_Z = 0.1559
"""World-space maximum Z of the shell, in metres.

The arch apex control point sits at z = 0.140, its lumen radius there is 0.014 and the
wall adds 0.002, so the outer surface reaches 0.156. Measured to four decimals so a
silent unit or axis change cannot pass.
"""

APEX_TOLERANCE = 2.0e-3
"""How far the measured apex may sit from the prediction before the build is rejected."""


def main() -> int:
    """Convert the meshes and verify the resulting stage orientation.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    print("\n" + "=" * 78)
    print("USD conversion")
    print("=" * 78)

    aorta_stage = convert_vessel_mesh(force=args_cli.force)
    print(f"  aorta stage         : {aorta_stage}")

    branch_stages = convert_branch_meshes(force=args_cli.force)
    for name, stage_path in branch_stages.items():
        print(f"  {name:<20}: {stage_path.name}")

    print("\n" + "=" * 78)
    print("Stage orientation")
    print("=" * 78)

    stage = Usd.Stage.Open(str(aorta_stage))
    up_axis = UsdGeom.GetStageUpAxis(stage)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    lower = np.array([bounds.GetMin()[i] for i in range(3)])
    upper = np.array([bounds.GetMax()[i] for i in range(3)])

    print(f"  stage up axis       : {up_axis}")
    print(f"  world bbox min      : [{lower[0]: .4f}, {lower[1]: .4f}, {lower[2]: .4f}] m")
    print(f"  world bbox max      : [{upper[0]: .4f}, {upper[1]: .4f}, {upper[2]: .4f}] m")
    print(f"  expected apex z     : {EXPECTED_APEX_Z:.4f} m")
    print(f"  measured apex z     : {upper[2]:.4f} m  (delta {upper[2] - EXPECTED_APEX_Z:+.4f} m)")

    checks = {
        "stage is Z-up": up_axis == UsdGeom.Tokens.z,
        "apex height matches the geometry": abs(upper[2] - EXPECTED_APEX_Z) < APEX_TOLERANCE,
        "phantom is taller than it is wide": (upper[2] - lower[2]) > (upper[1] - lower[1]),
    }

    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    ok = all(checks.values())
    print(f"\nVERDICT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    status = 1
    try:
        status = main()
    except Exception:  # noqa: BLE001 - a crash here must still print before exiting
        traceback.print_exc()
        status = 1

    # simulation_app.close() is deliberately NOT called. It hangs on this machine: the
    # default wait_for_replicator=True waits for work that never existed, and even with the
    # flag off the call did not return. The observed consequence was finished Isaac Sim
    # processes accumulating in the background, four of them at once holding 7 GB of RAM and
    # 4.6 GB of an 8 GB card, which then starved the next run until it died with no
    # traceback. os._exit terminates immediately and lets the OS reclaim everything, which is
    # all a script that is about to exit needs. Safe because stdout and stderr were switched
    # to line buffering at the top of the file, so there is nothing left to flush.
    os._exit(status)
