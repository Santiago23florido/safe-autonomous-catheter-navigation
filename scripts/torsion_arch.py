"""Roll the catheter inside the aortic arch and measure how the tip follows.

The experiment the torsion revision exists for. The catheter is advanced open-loop until its
distal half lies in the arch, or until it wedges there and stops advancing (the depth
reached and the reason are recorded), then the proximal end is rolled at a constant rate for
two turns and stopped.

The tip's spin is accumulated from the PhysX link poses, as the finite rotation of the tip
frame about its own axis between control steps, and split exactly into three parts:

    tip spin - proximal roll = elastic twist (sum m_i) + geometric phase

The elastic twist is what the twist springs store (windup). The geometric phase is how far
the base frame, parallel-transported along the centreline to the tip, turns because the
centreline itself moves while the shaft rolls. It is kinematics, present in a rigid chain
too, and it is measured rather than assumed to be zero. The checks compare the joint-space
twist and roll with the same quantities rebuilt from the link poses.

Integrating the tip's angular velocity, sampled once per 8 ms control step, is reported for
comparison only. It was the first method used and is not accurate enough: in the arch it
drifted 0.07 to 0.20 rad from the pose-based spin over three seconds.

Run it once per model, in separate processes (creating several environments in one Isaac
Sim process is fragile on this machine)::

    python .\\scripts\\torsion_arch.py --headless --variant catheter_5f
    python .\\scripts\\torsion_arch.py --headless --variant catheter_5f --no-twist-coupling
    python .\\scripts\\torsion_arch.py --headless --variant catheter_5f_rigid

What the three runs separate:

* ``catheter_5f_rigid`` (Phase 1): no windup is possible; the "twist" term is the Cardan
  error ``sum tau(a_i, b_i)`` of the bent universal joints.
* ``catheter_5f`` (current): the twist term is the elastic windup that wall friction builds
  and releases.
* ``--no-twist-coupling``: the twist springs act on the raw joint coordinate. Kept as an
  ablation, not as a model.

Results are written to ``results/torsion/arch_<variant>[_uncoupled].json``.

Exits 0 on PASS and 1 on FAIL; the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``. PASS
means the run completed cleanly and the measurements are self-consistent; the comparison
between models is read from the JSON files, not from the verdict.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import math
import os
import sys
import time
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

parser = argparse.ArgumentParser(description="Roll the catheter inside the arch.")
parser.add_argument("--variant", default="catheter_5f", help="catheter_5f or catheter_5f_rigid")
parser.add_argument(
    "--no-twist-coupling",
    action="store_true",
    help="Ablation: leave the twist springs on the raw joint coordinate.",
)
parser.add_argument("--num-envs", type=int, default=1, help="Identical environments.")
parser.add_argument(
    "--insertion-depth",
    type=float,
    default=0.24,
    help="Insertion before rolling, in metres. 0.24 m puts the distal half in the arch.",
)
parser.add_argument("--roll", type=float, default=1.0, help="Roll action in [-1, 1].")
parser.add_argument("--roll-turns", type=float, default=2.0, help="Proximal turns to apply.")
parser.add_argument("--hold-steps", type=int, default=125, help="Control steps after stopping.")
parser.add_argument(
    "--skip-steps",
    type=int,
    default=31,
    help="Control steps at the start of the roll excluded from the steady-state window.",
)
parser.add_argument("--output", type=Path, default=None, help="Result file override.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.paths import (
    catheter_asset_paths,
    describe_missing_artifacts,
    missing_artifacts,
)

if missing_artifacts():
    print("\n" + describe_missing_artifacts() + "\n", file=sys.stderr)
    raise SystemExit(2)
if not catheter_asset_paths(args_cli.variant)[1].is_file():
    print(
        f"\nThe {args_cli.variant} stage has not been built. Build it with:\n"
        f"  python scripts/build_catheter.py --headless --variant {args_cli.variant}\n",
        file=sys.stderr,
    )
    raise SystemExit(2)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from isaaclab.utils.math import quat_apply

import catheter_nav_lab.tasks  # noqa: F401  registers the task
from catheter_nav_lab.assets.catheter_spec import CATHETER_SPECS, INSERTION_SPEED_MAX
from catheter_nav_lab.provenance import write_record
from catheter_nav_lab.tasks.direct.catheter_nav import TASK_ID
from catheter_nav_lab.tasks.direct.catheter_nav.catheter_nav_env_cfg import CatheterNavEnvCfg

STALL_ADVANCE = 1.0e-3
"""Insertion is stalled when it advances less than this in one second, in metres: 5 % of the
20 mm the drive commands in that time."""

MIN_ROLL_DEPTH = 0.10
"""Shallowest insertion worth rolling from, in metres. The first 95 mm lie in the straight
descending aorta and touch nothing, so a shallower shaft carries no friction to wind up
against."""

DECOMPOSITION_TOLERANCE = 1.0e-3
"""Largest allowed gap, in radians, between the tip spin from poses and the same spin rebuilt
from the roll joint, the joint-space twist and the geometric phase. The pose bookkeeping
makes the split exact, so the gap measures how well the joints agree with the poses."""


def transport(vector: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    """Rotate ``vector`` by the minimal rotation that takes unit ``start`` onto unit ``end``.

    The discrete parallel transport of Bergou et al. (2008): a rotation about
    ``start x end``. All arguments are ``(..., 3)``; the tangents must not be opposite.
    """
    axis = torch.linalg.cross(start, end, dim=-1)
    cos = (start * end).sum(-1, keepdim=True)
    turned = torch.linalg.cross(axis, vector, dim=-1)
    return vector + turned + torch.linalg.cross(axis, turned, dim=-1) / (1.0 + cos)


def signed_angle(start: torch.Tensor, end: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Angle from ``start`` to ``end`` about ``axis``, in radians, for ``(..., 3)`` inputs."""
    sine = (torch.linalg.cross(start, end, dim=-1) * axis).sum(-1)
    return torch.atan2(sine, (start * end).sum(-1))


def main() -> int:
    """Insert, roll, hold, and report.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    spec = CATHETER_SPECS[args_cli.variant]
    coupled = spec.torsional_compliance and not args_cli.no_twist_coupling
    label = spec.name + ("_uncoupled" if args_cli.no_twist_coupling else "")

    cfg = CatheterNavEnvCfg()
    cfg.use_catheter_variant(spec.name)
    cfg.twist_coupling = not args_cli.no_twist_coupling
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device
    cfg.initial_insertion_range = (0.0, 0.0)  # every run starts identically
    cfg.episode_length_s = 120.0  # the experiment must never be truncated

    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    env.reset()
    control_dt = cfg.sim.dt * cfg.decimation
    tip_id = env._tip_body_id
    roll_id = env._roll_id
    insertion_id = env._insertion_id

    def step(insertion: float, roll: float):
        action = torch.zeros(env.num_envs, 2, device=env.device)
        action[:, 0] = insertion
        action[:, 1] = roll
        _, _, terminated, truncated, extras = env.step(action)
        if bool((terminated | truncated).any()):
            raise RuntimeError(
                "an environment terminated mid-experiment: "
                f"goal={extras.get('terminated_goal')}, force={extras.get('terminated_force')}, "
                f"escape={extras.get('terminated_escape')}"
            )
        return extras

    def tip_spin_rate() -> torch.Tensor:
        quat = env._catheter.data.body_link_quat_w[:, tip_id]
        unit_x = torch.tensor([1.0, 0.0, 0.0], device=env.device).expand(env.num_envs, 3)
        axis = quat_apply(quat, unit_x)
        omega = env._catheter.data.body_link_ang_vel_w[:, tip_id]
        return (omega * axis).sum(-1)

    link_names = [f"link_{i:02d}" for i in range(spec.segment_count)]
    link_ids = env._catheter.find_bodies(link_names, preserve_order=True)[0]

    def shaft_frames() -> dict[str, torch.Tensor]:
        """Tangents and material vectors at both ends, from the PhysX link poses.

        ``transported`` is the base material vector parallel-transported link by link to the
        tip. The angle from it to the tip's material vector is the rod's total twist
        ``sum m_i``, measured from poses instead of joints.
        """
        quats = env._catheter.data.body_link_quat_w[:, link_ids]  # (envs, links, 4)
        unit_x = torch.zeros(quats.shape[:-1] + (3,), device=env.device)
        unit_x[..., 0] = 1.0
        unit_y = torch.zeros_like(unit_x)
        unit_y[..., 1] = 1.0
        tangents = quat_apply(quats, unit_x)
        materials = quat_apply(quats, unit_y)
        transported = materials[:, 0]
        for index in range(tangents.shape[1] - 1):
            transported = transport(transported, tangents[:, index], tangents[:, index + 1])
        return {
            "base_axis": tangents[:, 0],
            "base_material": materials[:, 0],
            "tip_axis": tangents[:, -1],
            "tip_material": materials[:, -1],
            "transported": transported,
        }

    def spin(before: dict, after: dict, vector: str, axis: str) -> torch.Tensor:
        """How far a frame turned about its own axis between two samples."""
        carried = transport(before[vector], before[axis], after[axis])
        return signed_angle(carried, after[vector], after[axis])

    print("=" * 78)
    print(f"Roll transmission through the arch: {label}")
    print("=" * 78)
    print(f"  dof per catheter    : {env._catheter.num_joints}")
    print(f"  twist coupling      : {'on' if coupled else 'off'}")

    # ---- Insert -------------------------------------------------------------------
    # Advance at the full rate until the requested depth, or until the shaft stops
    # advancing. With the default wall friction the straight tip can wedge in the arch
    # short of the depth; a wedged, friction-loaded shaft is a legitimate state to roll
    # from, so it is recorded rather than treated as a crash.
    def depth() -> float:
        return float(env._catheter.data.joint_pos[:, insertion_id].min())

    start = time.perf_counter()
    insert_steps = 0
    peak_force_insert = 0.0
    window = int(round(1.0 / control_dt))  # one second of control steps
    budget = int(2 * args_cli.insertion_depth / (INSERTION_SPEED_MAX * control_dt))
    history = [depth()]
    stop_reason = "depth"
    while history[-1] < args_cli.insertion_depth:
        extras = step(1.0, 0.0)
        insert_steps += 1
        peak_force_insert = max(peak_force_insert, float(extras["peak_wall_force"].max()))
        history.append(depth())
        if insert_steps % window == 0:
            print(f"  inserting           : {history[-1]:.4f} m after {insert_steps} steps")
        if len(history) > window and history[-1] - history[-1 - window] < STALL_ADVANCE:
            stop_reason = "stalled"
            break
        if insert_steps >= budget:
            stop_reason = "budget"
            break
    if history[-1] < MIN_ROLL_DEPTH:
        raise RuntimeError(
            f"insertion stopped ({stop_reason}) at {history[-1]:.4f} m, short of the "
            f"{MIN_ROLL_DEPTH} m at which the shaft first touches the arch"
        )
    for _ in range(25):  # let the shaft settle at depth before rolling
        extras = step(0.0, 0.0)
    insert_time = time.perf_counter() - start
    twist_after_insertion = extras["torsion"]["shaft_twist"].clone()
    depth_at_roll = float(env._catheter.data.joint_pos[0, insertion_id])

    print(
        f"  insertion           : {float(env._catheter.data.joint_pos[0, insertion_id]):.4f} m "
        f"in {insert_steps} steps ({stop_reason}; requested {args_cli.insertion_depth} m)"
    )
    print(
        f"  shaft twist at depth: {float(twist_after_insertion[0]):+.4f} rad "
        f"({'windup' if spec.torsional_compliance else 'Cardan offset of the static shape'})"
    )

    # ---- Roll, then hold ------------------------------------------------------------
    roll_rate = args_cli.roll * cfg.roll_rate_max
    roll_steps = int(round(args_cli.roll_turns * 2.0 * math.pi / abs(roll_rate) / control_dt))
    roll0 = env._catheter.data.joint_pos[:, roll_id].clone()
    twist0 = twist_after_insertion
    tip_angle = torch.zeros(env.num_envs, device=env.device)
    # Spins about each frame's own axis, accumulated from the link poses. The difference
    # between the transported frame's spin and the base's is the geometric phase: how far
    # the parallel-transported frame turns because the shaft's centreline moves.
    frames = shaft_frames()
    twist_pose0 = signed_angle(frames["transported"], frames["tip_material"], frames["tip_axis"])
    base_spin = torch.zeros(env.num_envs, device=env.device)
    transported_spin = torch.zeros_like(base_spin)
    tip_spin = torch.zeros_like(base_spin)
    log = {
        "roll": [],
        "tip": [],
        "tip_from_angular_velocity": [],
        "rate_ratio": [],
        "shaft_twist": [],
        "shaft_twist_from_poses": [],
        "geometric": [],
        "base_spin_from_poses": [],
        "peak_node_twist": [],
        "twist_energy": [],
        "force": [],
        "cost": [],
    }

    roll_start = time.perf_counter()
    for index in range(roll_steps + args_cli.hold_steps):
        rolling = index < roll_steps
        extras = step(0.0, args_cli.roll if rolling else 0.0)
        rate = tip_spin_rate()
        tip_angle += rate * control_dt
        torsion = extras["torsion"]
        sample = shaft_frames()
        base_spin += spin(frames, sample, "base_material", "base_axis")
        transported_spin += spin(frames, sample, "transported", "tip_axis")
        tip_spin += spin(frames, sample, "tip_material", "tip_axis")
        frames = sample
        twist_pose = signed_angle(sample["transported"], sample["tip_material"], sample["tip_axis"])
        log["roll"].append((env._catheter.data.joint_pos[:, roll_id] - roll0).clone())
        log["tip"].append(tip_spin.clone())
        log["tip_from_angular_velocity"].append(tip_angle.clone())
        log["rate_ratio"].append(rate / roll_rate)
        log["shaft_twist"].append(torsion["shaft_twist"] - twist0)
        log["shaft_twist_from_poses"].append(twist_pose - twist_pose0)
        log["geometric"].append(transported_spin - base_spin)
        log["base_spin_from_poses"].append(base_spin.clone())
        log["peak_node_twist"].append(torsion["peak_node_twist"].clone())
        log["twist_energy"].append(torsion["twist_energy"].clone())
        log["force"].append(extras["peak_wall_force"].clone())
        log["cost"].append(extras["cost"].clone())
    roll_time = time.perf_counter() - roll_start

    series = {key: torch.stack(value, dim=0) for key, value in log.items()}  # (steps, envs)
    skip = args_cli.skip_steps
    steady = slice(skip, roll_steps)
    hold = slice(roll_steps, roll_steps + args_cli.hold_steps)
    end = roll_steps - 1

    lag = series["tip"] - series["roll"]  # tip spin relative to the proximal roll
    steady_lag = lag[steady]
    commanded = float(series["roll"][end].mean())
    transmitted = float(series["tip"][end].mean())
    ripple = float(((steady_lag.amax(0) - steady_lag.amin(0)) / 2.0).mean())
    tip_after_stop = float((series["tip"][hold][-1] - series["tip"][end]).mean())
    # tip - proximal = elastic twist + geometric phase. The first is what the twist springs
    # store; the second is kinematics, present in any rod whose centreline moves, rigid or
    # not. The left side is from poses; the right side uses the roll joint and the
    # joint-space twist, so the gap is how far the joints disagree with the poses.
    explained = series["shaft_twist"] + series["geometric"]
    angular_velocity_error = float(
        (series["tip_from_angular_velocity"] - series["tip"]).abs().amax()
    )
    decomposition_residual = float((lag - explained).abs().amax())
    twist_pose_mismatch = float(
        (series["shaft_twist"] - series["shaft_twist_from_poses"]).abs().amax()
    )
    base_spin_mismatch = float((series["roll"] - series["base_spin_from_poses"]).abs().amax())
    proximal_rate = commanded / (roll_steps * control_dt)

    record = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "variant": spec.name,
        "twist_coupling": coupled,
        "dof": int(env._catheter.num_joints),
        "num_envs": env.num_envs,
        "insertion_requested_m": args_cli.insertion_depth,
        "insertion_depth_m": depth_at_roll,
        "insertion_depth_after_hold_m": float(env._catheter.data.joint_pos[0, insertion_id]),
        "insertion_stop_reason": stop_reason,
        "insert_steps": insert_steps,
        "peak_wall_force_insertion_N": peak_force_insert,
        "shaft_twist_after_insertion_rad": float(twist_after_insertion.mean()),
        "roll_rate_rad_s": roll_rate,
        "roll_steps": roll_steps,
        "hold_steps": args_cli.hold_steps,
        "commanded_roll_rad": roll_rate * roll_steps * control_dt,
        "proximal_roll_rad": commanded,
        "proximal_mean_rate_rad_s": proximal_rate,
        "roll_drive_saturated": abs(proximal_rate) < 0.95 * abs(roll_rate),
        "transmitted_tip_spin_rad": transmitted,
        "tip_spin_from_angular_velocity_rad": float(
            series["tip_from_angular_velocity"][end].mean()
        ),
        "max_angular_velocity_integration_error_rad": angular_velocity_error,
        "transmission_ratio": transmitted / commanded if commanded else float("nan"),
        "steady_mean_lag_rad": float(steady_lag.mean()),
        "steady_lag_ripple_half_amplitude_rad": ripple,
        "steady_rate_ratio_min": float(series["rate_ratio"][steady].min()),
        "steady_rate_ratio_max": float(series["rate_ratio"][steady].max()),
        "steady_mean_shaft_twist_rad": float(series["shaft_twist"][steady].mean()),
        "steady_mean_geometric_phase_rad": float(series["geometric"][steady].mean()),
        "shaft_twist_at_stop_rad": float(series["shaft_twist"][end].mean()),
        "geometric_phase_at_stop_rad": float(series["geometric"][end].mean()),
        "peak_node_twist_rad": float(series["peak_node_twist"].max()),
        "peak_twist_energy_J": float(series["twist_energy"].max()),
        "tip_spin_after_stop_rad": tip_after_stop,
        "proximal_drift_after_stop_rad": float((series["roll"][-1] - series["roll"][end]).mean()),
        "lag_change_after_stop_rad": float((lag[-1] - lag[end]).mean()),
        "twist_released_after_stop_rad": float(
            (series["shaft_twist"][end] - series["shaft_twist"][-1]).mean()
        ),
        "geometric_change_after_stop_rad": float(
            (series["geometric"][-1] - series["geometric"][end]).mean()
        ),
        "residual_shaft_twist_rad": float(series["shaft_twist"][-1].mean()),
        "peak_wall_force_roll_N": float(series["force"][:roll_steps].max()),
        "mean_cost_per_step_roll": float(series["cost"][:roll_steps].mean()),
        "max_lag_vs_shaft_twist_mismatch_rad": float((lag - series["shaft_twist"]).abs().amax()),
        "max_decomposition_residual_rad": decomposition_residual,
        "max_twist_joint_vs_pose_mismatch_rad": twist_pose_mismatch,
        "max_base_spin_vs_roll_joint_mismatch_rad": base_spin_mismatch,
        "insert_wall_s": insert_time,
        "roll_wall_s": roll_time,
        "control_steps_per_s": (roll_steps + args_cli.hold_steps) / roll_time,
        "series_every_4th_step": {
            "roll_rad": series["roll"][::4, 0].tolist(),
            "tip_spin_rad": series["tip"][::4, 0].tolist(),
            "shaft_twist_rad": series["shaft_twist"][::4, 0].tolist(),
            "geometric_phase_rad": series["geometric"][::4, 0].tolist(),
            "wall_force_N": series["force"][::4, 0].tolist(),
        },
    }

    print(
        f"  roll                : {roll_steps} steps at {roll_rate:+.3f} rad/s, "
        f"then {args_cli.hold_steps} steps of hold"
    )
    print(
        f"  proximal roll       : {commanded:.4f} rad of {record['commanded_roll_rad']:.4f} "
        f"commanded, mean {proximal_rate:+.3f} rad/s"
        + (" (drive saturated)" if record["roll_drive_saturated"] else "")
    )
    print(
        f"  proximal / tip      : {commanded:.4f} / {transmitted:.4f} rad "
        f"(ratio {record['transmission_ratio']:.4f})"
    )
    print(
        f"  steady mean lag     : {record['steady_mean_lag_rad']:+.4f} rad "
        f"({math.degrees(record['steady_mean_lag_rad']):+.2f} deg)"
    )
    print(f"  steady lag ripple   : +-{ripple:.4f} rad (+-{math.degrees(ripple):.2f} deg)")
    print(
        f"  tip rate / command  : {record['steady_rate_ratio_min']:.3f} .. "
        f"{record['steady_rate_ratio_max']:.3f}"
    )
    print(f"  peak node twist     : {record['peak_node_twist_rad']:.4f} rad")
    print(f"  peak twist energy   : {record['peak_twist_energy_J']:.3e} J")
    print(
        f"  tip spin after stop : {tip_after_stop:+.4f} rad "
        f"({math.degrees(tip_after_stop):+.2f} deg)"
    )
    print(f"  peak wall force     : {record['peak_wall_force_roll_N']:.4f} N while rolling")
    print(
        f"  at stop: lag {float(lag[end].mean()):+.4f} = twist "
        f"{record['shaft_twist_at_stop_rad']:+.4f} + geometric "
        f"{record['geometric_phase_at_stop_rad']:+.4f} rad"
    )
    print(
        f"  after stop          : proximal {record['proximal_drift_after_stop_rad']:+.4f}, "
        f"lag {record['lag_change_after_stop_rad']:+.4f}, twist released "
        f"{record['twist_released_after_stop_rad']:+.4f} rad"
    )
    print(f"  decomposition       : max residual {decomposition_residual:.2e} rad")
    print(
        f"  omega integration   : off the pose-based spin by up to {angular_velocity_error:.4f} rad"
        " (reported, not used)"
    )
    print(
        f"  joints vs poses     : twist {twist_pose_mismatch:.2e} rad, "
        f"base spin {base_spin_mismatch:.2e} rad"
    )
    print(
        f"  throughput          : {record['control_steps_per_s']:.1f} control steps/s "
        f"({env.num_envs} env)"
    )

    finite = all(math.isfinite(value) for value in record.values() if isinstance(value, float))
    checks = {
        "the run completed without termination": True,
        "every measurement is finite": finite,
        "the proximal end turned at least one full turn": abs(commanded) > 2.0 * math.pi,
        "tip spin = proximal roll + elastic twist + geometric phase": (
            decomposition_residual < DECOMPOSITION_TOLERANCE
        ),
        "the joint-space twist matches the twist measured from link poses": (
            twist_pose_mismatch < 1.0e-3
        ),
        "the base spin from poses matches the roll joint": base_spin_mismatch < 1.0e-3,
    }
    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    output = args_cli.output or _REPO_ROOT / "results" / "torsion" / f"arch_{label}.json"
    record["checks"] = checks
    write_record(output, "scripts/torsion_arch.py", record)
    print(f"\n  results written to  : {output}")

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

    # simulation_app.close() is deliberately NOT called; see validate_bending.py.
    os._exit(status)
