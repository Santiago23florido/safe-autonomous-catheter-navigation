"""Measure the catheter's torsion against theory, in the simulator.

The torsional counterpart of ``validate_bending.py``, and two experiments rather than one,
because the twist model makes two claims that can each be wrong independently.

**A. The joint convention is what the mathematics assumes.** ``mechanics.torsion`` decomposes
every node as ``Ry(a) Rz(b) Rx(t)`` and computes the rod twist as ``t + tau(a, b)``. Both are
derived from the URDF, not from what PhysX built out of it. So the script writes a random
joint state, lets PhysX place the bodies, reads back every link's world orientation, and
checks the relative rotation of each pair of links against ``node_quaternion`` and the
rod twist against the swing-twist angle of that measured rotation. A sign flip or an axis
permutation anywhere in the importer would show up here and nowhere else.

**B. The static twist matches torsion theory.** Base fixed, gravity off, a pure axial torque
on the tip link, settle, measure. The prediction is

    ``theta = T L / GJ * (N - 1) / N``

— ``N - 1`` springs of ``GJ / L`` in series. At ``T = 1e-4 N.m`` that is 0.1299 rad. The
script sweeps the twist armature, as ``validate_bending.py`` sweeps the bending armature,
because in this solver the converged answer depends on it until it is large enough.

Results are printed and written to ``results/torsion/validate_torsion.json`` with the git
commit they were produced from.

Usage (Windows PowerShell)::

    conda activate env_isaaclab
    python .\\scripts\\validate_torsion.py --headless --device cuda:0

Exits 0 on PASS and 1 on FAIL; the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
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

parser = argparse.ArgumentParser(description="Validate the catheter's torsion model.")
group = parser.add_argument_group("experiments")
group.add_argument(
    "--tip-torque",
    type=float,
    default=1.0e-4,
    help=(
        "Axial tip torque in N.m. Keep it well below EI / L_total = 1e-3 N.m, the scale at "
        "which a twisted straight shaft starts to buckle into a helix."
    ),
)
group.add_argument(
    "--settle-steps", type=int, default=2000, help="Physics steps to reach equilibrium."
)
group.add_argument(
    "--tolerance",
    type=float,
    default=0.15,
    help="Allowed relative error of the static twist against the series prediction.",
)
group.add_argument(
    "--armature-sweep",
    type=float,
    nargs="*",
    default=[0.0, 1.21e-8, 1.21e-7, 1.21e-6],
    help="Twist-joint armatures to compare, in kg.m^2.",
)
group.add_argument(
    "--kinematics-amplitude",
    type=float,
    default=0.3,
    help="Half-range of the random bending angles in experiment A, in radians.",
)
group.add_argument(
    "--output",
    type=Path,
    default=_REPO_ROOT / "results" / "torsion" / "validate_torsion.json",
    help="Where to write the measured numbers.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.paths import CATHETER_USD_PATH, describe_missing_artifacts

if not CATHETER_USD_PATH.is_file():
    print("\n" + describe_missing_artifacts() + "\n", file=sys.stderr)
    raise SystemExit(2)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

from isaaclab.assets import Articulation
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext

from catheter_nav_lab.assets.catheter import TIP_BODY_NAME, _twist_damping, get_catheter_cfg
from catheter_nav_lab.assets.catheter_spec import (
    CATHETER_SPEC,
    PHYSICS_DT,
    TWIST_ARMATURE,
    tip_twist,
)
from catheter_nav_lab.mechanics.torsion import (
    TorsionCoupling,
    node_quaternion,
    node_twist,
    quat_multiply,
    swing_twist_angle,
)

LATERAL_SPACING = 0.05
"""Distance between the side-by-side cantilevers, in metres. Twist moves nothing sideways,
so this only has to keep the shafts from touching."""


def git_commit() -> str:
    """Return the commit the run is tied to, marked ``-dirty`` with uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover - no git
        return "unknown"


def quat_conjugate(quaternion: torch.Tensor) -> torch.Tensor:
    """Conjugate of ``(w, x, y, z)`` quaternions."""
    return quaternion * torch.tensor([1.0, -1.0, -1.0, -1.0], device=quaternion.device)


def build_sweep(sweep: list[float]) -> dict[float, Articulation]:
    """Spawn one compliant cantilever per twist armature, side by side, before reset."""
    catheters: dict[float, Articulation] = {}
    for index, armature in enumerate(sweep):
        cfg = get_catheter_cfg(
            prim_path=f"/World/Catheter_{index}",
            spawn_position=(0.0, index * LATERAL_SPACING, 0.0),
        )
        cfg.actuators["twist"].armature = armature
        # Keep zeta = 2 for every armature, so the sweep varies one thing.
        cfg.actuators["twist"].damping = _twist_damping(CATHETER_SPEC, armature)
        catheters[armature] = Articulation(cfg)
    return catheters


def link_ids(catheter: Articulation) -> list[int]:
    """Body indices of ``link_00`` .. ``link_39``, in chain order."""
    names = [f"link_{i:02d}" for i in range(CATHETER_SPEC.segment_count)]
    return catheter.find_bodies(names, preserve_order=True)[0]


def experiment_kinematics(sim: SimulationContext, catheter: Articulation) -> dict:
    """A: write a random joint state, read the PhysX body poses, compare with the maths."""
    torsion = TorsionCoupling(catheter, CATHETER_SPEC)
    generator = torch.Generator(device="cpu").manual_seed(2026)
    nodes = CATHETER_SPEC.segment_count - 1
    amplitude = args_cli.kinematics_amplitude
    a = (torch.rand(nodes, generator=generator) * 2 - 1) * amplitude
    b = (torch.rand(nodes, generator=generator) * 2 - 1) * amplitude
    t = (torch.rand(nodes, generator=generator) * 2 - 1) * 0.2

    joint_pos = torch.zeros_like(catheter.data.joint_pos)
    joint_pos[0, torsion.pitch_ids] = a.to(joint_pos.device)
    joint_pos[0, torsion.yaw_ids] = b.to(joint_pos.device)
    joint_pos[0, torsion.twist_ids] = t.to(joint_pos.device)
    catheter.write_joint_state_to_sim(joint_pos, torch.zeros_like(joint_pos))
    sim.forward()
    catheter.update(0.0)

    quats = catheter.data.body_link_quat_w[0, link_ids(catheter)].double().cpu()
    relative = quat_multiply(quat_conjugate(quats[:-1]), quats[1:])
    expected = node_quaternion(a.double(), b.double(), t.double())
    alignment = (relative * expected).sum(-1).abs()
    rotation_error = float((1.0 - alignment).max())

    measured_twist = swing_twist_angle(relative)
    predicted_twist = node_twist(a.double(), b.double(), t.double())
    twist_error = float((measured_twist - predicted_twist).abs().max())

    # Put the shaft back straight for the next experiment.
    zeros = torch.zeros_like(joint_pos)
    catheter.write_joint_state_to_sim(zeros, zeros)
    catheter.set_joint_position_target(zeros)
    sim.forward()
    catheter.update(0.0)

    print("\n" + "=" * 78)
    print("A. Joint convention against PhysX body poses")
    print("=" * 78)
    print(f"  nodes               : {nodes}, bend angles in +-{amplitude} rad, twist in +-0.2 rad")
    print(f"  max 1 - |<q_meas, q_pred>| : {rotation_error:.3e}")
    print(f"  max |m_meas - (t + tau)|   : {twist_error:.3e} rad")
    return {
        "nodes": nodes,
        "bend_amplitude_rad": amplitude,
        "max_quaternion_misalignment": rotation_error,
        "max_rod_twist_error_rad": twist_error,
    }


def experiment_static(sim: SimulationContext, catheters: dict[float, Articulation]) -> dict:
    """B: pure axial tip torque on every cantilever, settle, measure the twist."""
    torque = args_cli.tip_torque
    couplings = {key: TorsionCoupling(c, CATHETER_SPEC) for key, c in catheters.items()}
    tip_ids = {key: c.find_bodies(TIP_BODY_NAME)[0][0] for key, c in catheters.items()}
    roll_ids = {key: c.find_joints("joint_roll")[0][0] for key, c in catheters.items()}

    loads = {}
    for key, catheter in catheters.items():
        forces = torch.zeros(catheter.num_instances, 1, 3, device=sim.device)
        torques = torch.zeros_like(forces)
        torques[:, 0, 0] = torque  # about +X, the straight shaft's axis
        loads[key] = (forces, torques)

    for _ in range(args_cli.settle_steps):
        for key, catheter in catheters.items():
            forces, torques = loads[key]
            catheter.permanent_wrench_composer.set_forces_and_torques(
                forces=forces, torques=torques, body_ids=[tip_ids[key]], is_global=True
            )
            couplings[key].apply()
            catheter.write_data_to_sim()
        sim.step()
        for catheter in catheters.values():
            catheter.update(PHYSICS_DT)

    predicted = tip_twist(torque)
    per_node = torque / CATHETER_SPEC.twist_stiffness
    rows = {}
    for key, catheter in catheters.items():
        coupling = couplings[key]
        pos = catheter.data.joint_pos[0].double().cpu()
        m = node_twist(pos[coupling.pitch_ids], pos[coupling.yaw_ids], pos[coupling.twist_ids])
        quats = catheter.data.body_link_quat_w[0, link_ids(catheter)].double().cpu()
        end_to_end = quat_multiply(quat_conjugate(quats[0]), quats[-1])
        bend = torch.cat([pos[coupling.pitch_ids], pos[coupling.yaw_ids]]).abs().max()
        rows[key] = {
            "twist_joint_sum_rad": float(m.sum()),
            "twist_from_body_poses_rad": float(swing_twist_angle(end_to_end)),
            "node_twist_spread_rad": float(m.max() - m.min()),
            "max_bend_angle_rad": float(bend),
            "roll_creep_rad": float(catheter.data.joint_pos[0, roll_ids[key]]),
        }

    print("\n" + "=" * 78)
    print("B. Static torsion of the clamped shaft")
    print("=" * 78)
    print(f"  tip torque          : {torque:.3e} N.m about the shaft axis")
    print(f"  torsional rigidity  : {CATHETER_SPEC.torsional_rigidity:.6e} N.m^2")
    continuum = torque * CATHETER_SPEC.total_length / CATHETER_SPEC.torsional_rigidity
    print(f"  continuum T L / GJ  : {continuum:.6f} rad")
    print(f"  predicted (N-1)/N   : {predicted:.6f} rad  ({per_node:.6f} rad per node)")
    settle_s = args_cli.settle_steps * PHYSICS_DT
    print(f"  settling            : {args_cli.settle_steps} steps = {settle_s:.2f} s")
    print(
        f"\n  {'armature':>10}  {'sum m (rad)':>12}  {'poses (rad)':>12}  {'error':>8}  "
        f"{'spread':>9}  {'max bend':>9}"
    )
    for key in sorted(rows):
        row = rows[key]
        row["error_vs_prediction"] = (row["twist_joint_sum_rad"] - predicted) / predicted
        print(
            f"  {key:>10.2e}  {row['twist_joint_sum_rad']:>12.6f}  "
            f"{row['twist_from_body_poses_rad']:>12.6f}  {row['error_vs_prediction']:>+8.2%}  "
            f"{row['node_twist_spread_rad']:>9.2e}  {row['max_bend_angle_rad']:>9.2e}"
        )
    return {
        "tip_torque_Nm": torque,
        "predicted_twist_rad": predicted,
        "predicted_twist_per_node_rad": per_node,
        "settle_steps": args_cli.settle_steps,
        "by_armature": {f"{key:.3e}": rows[key] for key in sorted(rows)},
    }


def main() -> int:
    """Run both experiments and write the results.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    print("=" * 78)
    print("Torsion validation")
    print("=" * 78)
    print(f"  catheter            : {CATHETER_SPEC.name}, {CATHETER_SPEC.dof_count} DOF")
    ratio = CATHETER_SPEC.torsional_rigidity / CATHETER_SPEC.flexural_rigidity
    print(f"  GJ / EI             : {ratio:.4f}")
    print(f"  twist stiffness k_t : {CATHETER_SPEC.twist_stiffness:.6e} N.m/rad")

    sim = SimulationContext(
        SimulationCfg(
            dt=PHYSICS_DT,
            device=args_cli.device,
            physx=PhysxCfg(enable_external_forces_every_iteration=True),
        )
    )
    sweep = list(args_cli.armature_sweep)
    if TWIST_ARMATURE not in sweep:
        sweep.append(TWIST_ARMATURE)
    catheters = build_sweep(sweep)
    sim.reset()

    kinematics = experiment_kinematics(sim, catheters[TWIST_ARMATURE])
    static = experiment_static(sim, catheters)

    configured = static["by_armature"][f"{TWIST_ARMATURE:.3e}"]
    ordered = [static["by_armature"][f"{key:.3e}"]["twist_joint_sum_rad"] for key in sorted(sweep)]
    converged = abs(ordered[-1] - ordered[-2]) / abs(ordered[-1]) if len(ordered) > 1 else 0.0
    per_node = static["predicted_twist_per_node_rad"]

    verdicts = {
        "A: PhysX link orientations match Ry(a) Rz(b) Rx(t) at every node": (
            kinematics["max_quaternion_misalignment"] < 1.0e-5
        ),
        "A: the rod twist from body poses equals t + tau(a, b)": (
            kinematics["max_rod_twist_error_rad"] < 1.0e-3
        ),
        "B: the static twist is within tolerance of torsion theory": (
            abs(configured["error_vs_prediction"]) < args_cli.tolerance
        ),
        "B: joint-space and body-pose twists agree": abs(
            configured["twist_joint_sum_rad"] - configured["twist_from_body_poses_rad"]
        )
        < 1.0e-3,
        "B: the twist is uniform along the shaft, as an end torque requires": (
            configured["node_twist_spread_rad"] < 0.1 * per_node
        ),
        "B: a pure torque does not bend a straight shaft": (
            configured["max_bend_angle_rad"] < 1.0e-3
        ),
        "B: the result has stopped depending on the armature": converged < 0.05,
    }

    print()
    print(
        f"  configured armature : {TWIST_ARMATURE:.3e} kg.m^2, "
        f"error {configured['error_vs_prediction']:+.2%}"
    )
    print(f"  change over the last decade of armature : {converged:.2%}")
    print()
    for description, passed in verdicts.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    ok = all(verdicts.values())
    record = {
        "script": "scripts/validate_torsion.py",
        "git_commit": git_commit(),
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": args_cli.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "physics_dt_s": PHYSICS_DT,
        "torsional_rigidity_Nm2": CATHETER_SPEC.torsional_rigidity,
        "twist_stiffness_Nm_per_rad": CATHETER_SPEC.twist_stiffness,
        "configured_twist_armature": TWIST_ARMATURE,
        "kinematics": kinematics,
        "static_torsion": static,
        "armature_convergence_last_decade": converged,
        "verdicts": verdicts,
        "verdict": "PASS" if ok else "FAIL",
    }
    args_cli.output.parent.mkdir(parents=True, exist_ok=True)
    args_cli.output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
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

    # simulation_app.close() is deliberately NOT called; see validate_bending.py. It hangs on
    # this machine and finished processes then accumulate and starve the GPU. os._exit lets
    # the OS reclaim everything; stdout and stderr are line-buffered, so nothing is lost.
    os._exit(status)
