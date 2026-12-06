"""Generate the catheter URDF and convert it into a USD articulation.

The URDF generation is standard library only, so it runs before Isaac Sim is launched and
the whole topology is reported and checked first. If the description is wrong, the script
exits 2 without paying for a simulator startup.

Two variants exist. ``catheter_5f`` is the current catheter, with a twist joint at every
node; ``catheter_5f_rigid`` is the torsionally rigid Phase 1 chain, built only for
ablations. A stage generated before the torsion revision is rigid whatever its name says,
so rebuild with ``--force`` after pulling the revision.

Usage (Windows PowerShell)::

    & "$env:USERPROFILE\\miniconda3\\shell\\condabin\\conda-hook.ps1"
    conda activate env_isaaclab
    python .\\scripts\\build_catheter.py --headless --device cuda:0 --force
    python .\\scripts\\build_catheter.py --headless --device cuda:0 --variant all --force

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

from catheter_nav_lab.assets.catheter_spec import CATHETER_SPEC, CATHETER_SPECS

parser = argparse.ArgumentParser(description="Build the catheter URDF and USD articulation.")
parser.add_argument(
    "--force", action="store_true", help="Regenerate even when the artefacts exist."
)
parser.add_argument(
    "--variant",
    choices=[*sorted(CATHETER_SPECS), "all"],
    default=CATHETER_SPEC.name,
    help="Which catheter to build. 'all' builds the compliant and the rigid variants.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.assets.catheter_spec import (
    ARMATURE,
    BENDING_DAMPING,
    TWIST_ARMATURE,
    TWIST_DAMPING,
    tip_deflection,
    tip_twist,
)
from catheter_nav_lab.assets.catheter_urdf import write_catheter_urdf
from catheter_nav_lab.paths import catheter_asset_paths, ensure_generated_dir

_variants = (
    [CATHETER_SPECS[name] for name in sorted(CATHETER_SPECS)]
    if args_cli.variant == "all"
    else [CATHETER_SPECS[args_cli.variant]]
)

ensure_generated_dir()
_urdf_paths: dict[str, Path] = {}
for _spec in _variants:
    print("=" * 78)
    print(f"Catheter description: {_spec.name}")
    print("=" * 78)
    print(f"  links               : {_spec.segment_count} x {_spec.segment_length * 1e3:.1f} mm")
    print(f"  total length        : {_spec.total_length:.4f} m")
    print(f"  outer diameter      : {_spec.outer_diameter * 1e3:.4f} mm  (5 French)")
    print(f"  lumen diameter      : {_spec.inner_diameter * 1e3:.4f} mm  (0.038 inch)")
    print(f"  second moment I     : {_spec.second_moment:.6e} m^4")
    print(f"  flexural rigidity EI: {_spec.flexural_rigidity:.6e} N.m^2")
    print(f"  bending stiffness k : {_spec.bending_stiffness:.6e} N.m/rad  (EI / L)")
    print(f"  bending damping     : {BENDING_DAMPING:.6e} N.m.s/rad")
    print(f"  bending armature    : {ARMATURE:.6e} kg.m^2")
    if _spec.torsional_compliance:
        print(f"  polar moment J      : {_spec.polar_moment:.6e} m^4  (2 I)")
        print(
            f"  torsional rigid. GJ : {_spec.torsional_rigidity:.6e} N.m^2  "
            f"(GJ/EI = {_spec.torsional_rigidity / _spec.flexural_rigidity:.4f}, "
            f"nu = {_spec.poisson_ratio})"
        )
        print(f"  twist stiffness k_t : {_spec.twist_stiffness:.6e} N.m/rad  (GJ / L)")
        print(f"  twist damping       : {TWIST_DAMPING:.6e} N.m.s/rad")
        print(f"  twist armature      : {TWIST_ARMATURE:.6e} kg.m^2")
        print(f"  predicted twist     : {tip_twist(1.0e-4):.6f} rad at 1e-4 N.m tip torque")
    else:
        print("  torsion             : rigid (Phase 1 chain, ablation only)")
    print(f"  segment mass        : {_spec.segment_mass:.6e} kg")
    print(f"  total mass          : {_spec.total_mass * 1e3:.4f} g")
    print(f"  predicted deflection: {tip_deflection(1.0e-4) * 1e3:.4f} mm at 1e-4 N tip load")

    try:
        _urdf_path = write_catheter_urdf(
            catheter_asset_paths(_spec.name)[0], _spec, force=args_cli.force
        )
        _root = ET.fromstring(_urdf_path.read_text(encoding="utf-8").split("-->", 1)[1])
    except (OSError, ET.ParseError) as error:  # pragma: no cover - filesystem or XML failure
        print(f"\nURDF generation failed: {error}", file=sys.stderr)
        raise SystemExit(2) from error

    _links = _root.findall("link")
    _joints = _root.findall("joint")
    _twists = [j for j in _joints if j.get("name").startswith("joint_twist_")]
    print(
        f"\n  urdf                : {_urdf_path.name}  ({_urdf_path.stat().st_size / 1024:.1f} KiB)"
    )
    print(f"  bodies              : {len(_links)}  (expected {_spec.body_count})")
    print(f"  joints              : {len(_joints)}  (expected {_spec.dof_count})")
    print(f"  twist joints        : {len(_twists)}")

    if len(_links) != _spec.body_count or len(_joints) != _spec.dof_count:
        print("\nThe generated URDF has the wrong topology; refusing to convert.", file=sys.stderr)
        raise SystemExit(2)
    _urdf_paths[_spec.name] = _urdf_path

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from catheter_nav_lab.assets.catheter_usd import convert_catheter_urdf


def main() -> int:
    """Convert each URDF and report what the importer produced.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    checks: dict[str, bool] = {}
    for spec in _variants:
        print("\n" + "=" * 78)
        print(f"USD conversion: {spec.name}")
        print("=" * 78)

        urdf_path, target = catheter_asset_paths(spec.name)
        usd_path = convert_catheter_urdf(urdf_path, target, force=args_cli.force)
        print(f"  catheter stage      : {usd_path}")
        print(f"  size                : {usd_path.stat().st_size / 1024:.1f} KiB")

        checks[f"{spec.name}: the URDF was written"] = _urdf_paths[spec.name].is_file()
        checks[f"{spec.name}: the USD stage was produced"] = usd_path.is_file()
        checks[f"{spec.name}: the stage is not empty"] = usd_path.stat().st_size > 1024

    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    print(
        "\n  The articulation itself is validated by scripts/view_catheter.py, which needs\n"
        "  a physics scene to report body and DOF counts, and the twist by\n"
        "  scripts/validate_torsion.py."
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
