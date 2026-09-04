"""Generate the catheter URDF and convert it into a USD articulation.

The URDF generation is standard library only, so it runs before Isaac Sim is launched and
the whole topology is reported and checked first. If the description is wrong, the script
exits 2 without paying for a simulator startup.

Usage (Windows PowerShell)::

    & "$env:USERPROFILE\\miniconda3\\shell\\condabin\\conda-hook.ps1"
    conda activate env_isaaclab
    python .\\scripts\\build_catheter.py --headless --device cuda:0

Exits 0 on PASS and 1 on FAIL; the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import os
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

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

parser = argparse.ArgumentParser(description="Build the catheter URDF and USD articulation.")
parser.add_argument(
    "--force", action="store_true", help="Regenerate even when the artefacts exist."
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.assets.catheter_spec import CATHETER_SPEC, ARMATURE, BENDING_DAMPING
from catheter_nav_lab.assets.catheter_spec import BENDING_STIFFNESS, tip_deflection
from catheter_nav_lab.assets.catheter_urdf import write_catheter_urdf
from catheter_nav_lab.paths import CATHETER_URDF_PATH, ensure_generated_dir

print("=" * 78)
print("Catheter description")
print("=" * 78)

_spec = CATHETER_SPEC
print(f"  links               : {_spec.segment_count} x {_spec.segment_length * 1e3:.1f} mm")
print(f"  total length        : {_spec.total_length:.4f} m")
print(f"  outer diameter      : {_spec.outer_diameter * 1e3:.4f} mm  (5 French)")
print(f"  lumen diameter      : {_spec.inner_diameter * 1e3:.4f} mm  (0.038 inch)")
print(f"  second moment I     : {_spec.second_moment:.6e} m^4")
print(f"  flexural rigidity EI: {_spec.flexural_rigidity:.6e} N.m^2")
print(f"  bending stiffness k : {BENDING_STIFFNESS:.6e} N.m/rad  (EI / L)")
print(f"  bending damping     : {BENDING_DAMPING:.6e} N.m.s/rad")
print(f"  armature            : {ARMATURE:.6e} kg.m^2")
print(f"  segment mass        : {_spec.segment_mass:.6e} kg")
print(f"  total mass          : {_spec.total_mass * 1e3:.4f} g")
print(f"  predicted deflection: {tip_deflection(1.0e-4) * 1e3:.4f} mm at 1e-4 N tip load")

ensure_generated_dir()
try:
    _urdf_path = write_catheter_urdf(CATHETER_URDF_PATH, _spec, force=args_cli.force)
    _root = ET.fromstring(_urdf_path.read_text(encoding="utf-8").split("-->", 1)[1])
except (OSError, ET.ParseError) as error:  # pragma: no cover - filesystem or XML failure
    print(f"\nURDF generation failed: {error}", file=sys.stderr)
    raise SystemExit(2) from error

_links = _root.findall("link")
_joints = _root.findall("joint")
_expected_links = 2 * _spec.segment_count + 1
_expected_joints = 2 * _spec.segment_count

print(f"\n  urdf                : {_urdf_path.name}  ({_urdf_path.stat().st_size / 1024:.1f} KiB)")
print(f"  bodies              : {len(_links)}  (expected {_expected_links})")
print(f"  joints              : {len(_joints)}  (expected {_expected_joints})")

if len(_links) != _expected_links or len(_joints) != _expected_joints:
    print("\nThe generated URDF has the wrong topology; refusing to convert.", file=sys.stderr)
    raise SystemExit(2)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from catheter_nav_lab.assets.catheter_usd import convert_catheter_urdf


def main() -> int:
    """Convert the URDF and report what the importer produced.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    print("\n" + "=" * 78)
    print("USD conversion")
    print("=" * 78)

    usd_path = convert_catheter_urdf(force=args_cli.force)
    print(f"  catheter stage      : {usd_path}")
    print(f"  size                : {usd_path.stat().st_size / 1024:.1f} KiB")

    checks = {
        "the URDF was written": _urdf_path.is_file(),
        "the USD stage was produced": usd_path.is_file(),
        "the stage is not empty": usd_path.stat().st_size > 1024,
    }

    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    print(
        "\n  The articulation itself is validated by scripts/view_catheter.py, which needs\n"
        "  a physics scene to report body and DOF counts."
    )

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
