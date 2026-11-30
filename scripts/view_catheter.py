"""Spawn the catheter articulation and report what PhysX made of it.

This is where the generated URDF stops being XML and becomes an articulation, so it is the
first place the body count, the degree-of-freedom count, the joint ordering and the tip
position can be measured rather than assumed.

The tip check is the important one. The importer replaces cylinders with capsules, and it
is not documented whether the capsule preserves the cylinder's length or its total length
including the two hemispherical caps. If it were the latter, every link would be 1.7 mm
longer than intended and the catheter would be 0.387 m rather than 0.320 m. Joint origins
should make that impossible, but "should" is why the script measures it.

Usage (Windows PowerShell)::

    conda activate env_isaaclab
    python .\\scripts\\view_catheter.py --headless --device cuda:0

    # With a window. Both flags are required on this machine.
    python .\\scripts\\view_catheter.py --device cuda:0 --rendering_mode performance \\
        --kit_args=--/app/vulkan=false

Exits 0 on PASS and 1 on FAIL; the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import os
import sys
import traceback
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

parser = argparse.ArgumentParser(description="Inspect the catheter articulation.")
parser.add_argument("--steps", type=int, default=400, help="Physics steps to settle for.")
parser.add_argument(
    "--tip-tolerance",
    type=float,
    default=1.0e-3,
    help="Allowed error on the zero-pose tip position, in metres.",
)
parser.add_argument(
    "--variant",
    default="catheter_5f",
    help="Catheter variant to inspect: catheter_5f (twist joints) or catheter_5f_rigid.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Also write the measurements to this JSON file, stamped with the git commit.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.assets.catheter_spec import CATHETER_SPECS
from catheter_nav_lab.paths import catheter_asset_paths, describe_missing_artifacts

if args_cli.variant not in CATHETER_SPECS:
    print(f"unknown variant {args_cli.variant!r}; choose {sorted(CATHETER_SPECS)}", file=sys.stderr)
    raise SystemExit(2)
if not catheter_asset_paths(args_cli.variant)[1].is_file():
    print("\n" + describe_missing_artifacts() + "\n", file=sys.stderr)
    raise SystemExit(2)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim import SimulationCfg, SimulationContext

from catheter_nav_lab.assets.catheter import (
    TIP_BODY_NAME,
    get_catheter_cfg,
    tip_position_w,
)
from catheter_nav_lab.assets.catheter_spec import CONTROL_DECIMATION, PHYSICS_DT
from catheter_nav_lab.mechanics.torsion import TorsionCoupling
from catheter_nav_lab.provenance import write_record


def main() -> int:
    """Spawn the catheter, settle it, and report the articulation PhysX built.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    spec = CATHETER_SPECS[args_cli.variant]
    sim = SimulationContext(SimulationCfg(dt=PHYSICS_DT, device=args_cli.device))
    sim.set_camera_view(eye=(0.20, -0.35, 0.10), target=(0.16, 0.0, 0.0))

    sim_utils.DomeLightCfg(intensity=2500.0).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2500.0)
    )

    cfg = get_catheter_cfg(prim_path="/World/Catheter", spec=spec)
    catheter = Articulation(cfg)
    sim.reset()
    torsion = TorsionCoupling(catheter, spec)

    print("=" * 78)
    print("Catheter articulation")
    print("=" * 78)

    body_names = catheter.body_names
    joint_names = catheter.joint_names
    expected_bodies = spec.body_count
    expected_dofs = spec.dof_count

    print(f"  bodies              : {catheter.num_bodies}  (expected {expected_bodies})")
    print(f"  degrees of freedom  : {catheter.num_joints}  (expected {expected_dofs})")
    print(f"  fixed base          : {catheter.is_fixed_base}")
    print(f"  first bodies        : {body_names[:4]}")
    print(f"  tip body            : {TIP_BODY_NAME}")
    print(f"  first joints        : {joint_names[:3]}")

    total_mass = float(catheter.root_physx_view.get_masses().sum())
    shaft_ids, _ = catheter.find_bodies("link_.*|aux_.*")
    masses = catheter.root_physx_view.get_masses()[0]
    shaft_mass = float(masses[shaft_ids].sum())
    print(f"  total mass          : {total_mass * 1e3:.4f} g  (all bodies, one env)")
    print(
        f"  shaft mass          : {shaft_mass * 1e3:.4f} g  "
        f"(expected {spec.total_mass * 1e3:.4f} g)"
    )

    bend_ids, bend_names = catheter.find_joints("joint_bend_.*")
    stiffness = catheter.data.joint_stiffness[0, bend_ids]
    damping = catheter.data.joint_damping[0, bend_ids]
    armature = catheter.data.joint_armature[0, bend_ids]
    print(f"  bending joints      : {len(bend_names)}")
    print(f"  stiffness (as set)  : {float(stiffness.min()):.6e} .. {float(stiffness.max()):.6e}")
    print(f"  damping   (as set)  : {float(damping.min()):.6e} .. {float(damping.max()):.6e}")
    print(f"  armature  (as set)  : {float(armature.min()):.6e} .. {float(armature.max()):.6e}")

    twist_ids, twist_names = (
        catheter.find_joints("joint_twist_.*") if spec.torsional_compliance else ([], [])
    )
    twist_ok = True
    if twist_ids:
        t_stiffness = catheter.data.joint_stiffness[0, twist_ids]
        t_damping = catheter.data.joint_damping[0, twist_ids]
        t_armature = catheter.data.joint_armature[0, twist_ids]
        print(f"  twist joints        : {len(twist_names)}")
        print(
            f"  twist stiffness     : {float(t_stiffness.min()):.6e} .. "
            f"{float(t_stiffness.max()):.6e}  (expected {spec.twist_stiffness:.6e})"
        )
        print(
            f"  twist damping       : {float(t_damping.min()):.6e} .. "
            f"{float(t_damping.max()):.6e}"
        )
        print(
            f"  twist armature      : {float(t_armature.min()):.6e} .. "
            f"{float(t_armature.max()):.6e}"
        )
        twist_ok = bool(
            torch.allclose(
                t_stiffness, torch.full_like(t_stiffness, spec.twist_stiffness), rtol=1e-5
            )
        )
    else:
        print("  twist joints        : none (torsionally rigid variant)")

    # Settle with every joint at zero. The bending springs hold a zero target, so the shaft
    # should straighten and stay put.
    for _ in range(args_cli.steps):
        torsion.apply()
        catheter.write_data_to_sim()
        sim.step()
        catheter.update(PHYSICS_DT)

    tip_id = catheter.find_bodies(TIP_BODY_NAME)[0][0]
    root_pos = catheter.data.root_link_pos_w[0]
    frame_pos = catheter.data.body_link_pos_w[0, tip_id]
    tip_pos = tip_position_w(catheter, tip_id)[0]
    frame_reach = float(torch.linalg.norm(frame_pos - root_pos))
    reach = float(torch.linalg.norm(tip_pos - root_pos))
    joint_pos = catheter.data.joint_pos[0, bend_ids]
    joint_vel = catheter.data.joint_vel[0, bend_ids]

    print()
    print(f"  root position       : {[round(float(v), 5) for v in root_pos]}")
    print(f"  tip link frame      : {[round(float(v), 5) for v in frame_pos]}")
    print(
        f"  root to tip frame   : {frame_reach:.5f} m  "
        f"(expected {(spec.segment_count - 1) * spec.segment_length:.5f} m, "
        f"the frame sits at the link's proximal end)"
    )
    print(f"  physical tip        : {[round(float(v), 5) for v in tip_pos]}")
    print(f"  root to tip         : {reach:.5f} m  (expected {spec.total_length:.5f} m)")
    print(f"  max bend angle      : {float(joint_pos.abs().max()):.3e} rad")
    print(f"  max bend rate       : {float(joint_vel.abs().max()):.3e} rad/s")
    print(f"  settled for         : {args_cli.steps * PHYSICS_DT:.3f} s "
          f"({args_cli.steps / CONTROL_DECIMATION:.0f} control steps)")

    if sim.device.startswith("cuda"):
        print(f"  peak VRAM           : {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")

    checks = {
        "body count matches the URDF": catheter.num_bodies == expected_bodies,
        "degree-of-freedom count matches the URDF": catheter.num_joints == expected_dofs,
        "the base is fixed": bool(catheter.is_fixed_base),
        "the shaft mass survived conversion": abs(shaft_mass - spec.total_mass)
        < 1e-6 * spec.total_mass + 1e-9,
        "the tip link frame is at (N-1) segments": abs(
            frame_reach - (spec.segment_count - 1) * spec.segment_length
        )
        < args_cli.tip_tolerance,
        "the physical tip is one catheter length from the root": abs(
            reach - spec.total_length
        )
        < args_cli.tip_tolerance,
        "the shaft settled straight": float(joint_pos.abs().max()) < 1.0e-3,
        "the shaft came to rest": float(joint_vel.abs().max()) < 1.0e-2,
        "the twist stiffness arrived unchanged": twist_ok
        and len(twist_ids) == (spec.segment_count - 1 if spec.torsional_compliance else 0),
        "the shaft settled untwisted": float(torsion.diagnostics()["peak_node_twist"].max())
        < 1.0e-3,
    }

    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    if not checks["the physical tip is one catheter length from the root"]:
        print(
            "\n  The capsule replacement may have changed the effective link length.\n"
            "  Compare the joint origins in the generated URDF against the reach above.",
            file=sys.stderr,
        )

    ok = all(checks.values())
    if args_cli.output is not None:
        record = {
            "variant": spec.name,
            "bodies": int(catheter.num_bodies),
            "dof": int(catheter.num_joints),
            "shaft_mass_kg": shaft_mass,
            "bending_stiffness_range": [float(stiffness.min()), float(stiffness.max())],
            "bending_damping_range": [float(damping.min()), float(damping.max())],
            "bending_armature_range": [float(armature.min()), float(armature.max())],
            "twist_joints": len(twist_ids),
            "twist_stiffness_expected": spec.twist_stiffness if twist_ids else None,
            "twist_stiffness_range": (
                [float(t_stiffness.min()), float(t_stiffness.max())] if twist_ids else None
            ),
            "twist_damping_range": (
                [float(t_damping.min()), float(t_damping.max())] if twist_ids else None
            ),
            "twist_armature_range": (
                [float(t_armature.min()), float(t_armature.max())] if twist_ids else None
            ),
            "tip_frame_reach_m": frame_reach,
            "tip_reach_m": reach,
            "settled_max_bend_rad": float(joint_pos.abs().max()),
            "settled_peak_node_twist_rad": float(torsion.diagnostics()["peak_node_twist"].max()),
            "peak_vram_mib": (
                torch.cuda.max_memory_allocated() / 2**20 if sim.device.startswith("cuda") else None
            ),
            "checks": checks,
            "verdict": "PASS" if ok else "FAIL",
        }
        write_record(args_cli.output, "scripts/view_catheter.py", record)
        print(f"\n  results written to  : {args_cli.output}")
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
