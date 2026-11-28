"""Roll the catheter inside the aortic arch and measure how the tip follows.

The experiment the torsion revision exists for. The catheter is advanced open-loop until its
distal half lies in the arch, then the proximal end is rolled at a constant rate for two
turns and stopped. The tip's spin is measured **directly**, by integrating the component of
the tip link's angular velocity along its own axis, and compared with the proximal roll.

Run it once per model, in separate processes (creating several environments in one Isaac
Sim process is fragile on this machine)::

    python .\\scripts\\torsion_arch.py --headless --variant catheter_5f
    python .\\scripts\\torsion_arch.py --headless --variant catheter_5f --no-twist-coupling
    python .\\scripts\\torsion_arch.py --headless --variant catheter_5f_rigid

What each should show, and why:

* ``catheter_5f_rigid`` (Phase 1): the tip spin oscillates around the proximal roll, twice
  per turn, by the Cardan error ``sum tau(a_i, b_i)`` of the bent universal joints. No windup
  is possible.
* ``catheter_5f`` (current): the tip lags by the elastic windup that wall friction builds,
  then follows 1:1 on average, and keeps turning after the proximal end stops as the stored
  twist releases.
* ``--no-twist-coupling``: the twist springs act on the raw joint coordinate, so the Cardan
  offset becomes a phase-locked cogging torque. Kept as an ablation, not as a model.

Results are written to ``results/torsion/arch_<variant>[_uncoupled].json``.

Exits 0 on PASS and 1 on FAIL; the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``. PASS
means the run completed cleanly and the measurements are self-consistent; the comparison
between models is read from the JSON files, not from the verdict.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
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
from catheter_nav_lab.tasks.direct.catheter_nav import TASK_ID
from catheter_nav_lab.tasks.direct.catheter_nav.catheter_nav_env_cfg import CatheterNavEnvCfg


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

    print("=" * 78)
    print(f"Roll transmission through the arch: {label}")
    print("=" * 78)
    print(f"  dof per catheter    : {env._catheter.num_joints}")
    print(f"  twist coupling      : {'on' if coupled else 'off'}")

    # ---- Insert -------------------------------------------------------------------
    start = time.perf_counter()
    insert_steps = 0
    peak_force_insert = 0.0
    while float(env._catheter.data.joint_pos[:, insertion_id].min()) < args_cli.insertion_depth:
        extras = step(1.0, 0.0)
        insert_steps += 1
        peak_force_insert = max(peak_force_insert, float(extras["peak_wall_force"].max()))
        if insert_steps > 2 * args_cli.insertion_depth / (INSERTION_SPEED_MAX * control_dt):
            raise RuntimeError("insertion stalled before reaching the requested depth")
    for _ in range(25):  # let the shaft settle at depth before rolling
        extras = step(0.0, 0.0)
    insert_time = time.perf_counter() - start
    twist_after_insertion = extras["torsion"]["shaft_twist"].clone()

    print(
        f"  insertion           : {float(env._catheter.data.joint_pos[0, insertion_id]):.4f} m "
        f"in {insert_steps} steps"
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
    log = {
        "roll": [],
        "tip": [],
        "rate_ratio": [],
        "shaft_twist": [],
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
        log["roll"].append((env._catheter.data.joint_pos[:, roll_id] - roll0).clone())
        log["tip"].append(tip_angle.clone())
        log["rate_ratio"].append(rate / roll_rate)
        log["shaft_twist"].append(torsion["shaft_twist"] - twist0)
        log["peak_node_twist"].append(torsion["peak_node_twist"].clone())
        log["twist_energy"].append(torsion["twist_energy"].clone())
        log["force"].append(extras["peak_wall_force"].clone())
        log["cost"].append(extras["cost"].clone())
    roll_time = time.perf_counter() - roll_start

    series = {key: torch.stack(value, dim=0) for key, value in log.items()}  # (steps, envs)
    skip = args_cli.skip_steps
    steady = slice(skip, roll_steps)
    hold = slice(roll_steps, roll_steps + args_cli.hold_steps)

    lag = series["tip"] - series["roll"]  # tip spin relative to commanded roll
    steady_lag = lag[steady]
    commanded = float(series["roll"][roll_steps - 1].mean())
    transmitted = float(series["tip"][roll_steps - 1].mean())
    ripple = float(((steady_lag.amax(0) - steady_lag.amin(0)) / 2.0).mean())
    tip_after_stop = float((series["tip"][hold][-1] - series["tip"][roll_steps - 1]).mean())
    # How well the joint-space shaft twist predicts the directly measured lag.
    consistency = float((lag - series["shaft_twist"]).abs().amax())

    record = {
        "script": "scripts/torsion_arch.py",
        "git_commit": git_commit(),
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "variant": spec.name,
        "twist_coupling": coupled,
        "dof": int(env._catheter.num_joints),
        "num_envs": env.num_envs,
        "insertion_depth_m": float(env._catheter.data.joint_pos[0, insertion_id]),
        "insert_steps": insert_steps,
        "peak_wall_force_insertion_N": peak_force_insert,
        "shaft_twist_after_insertion_rad": float(twist_after_insertion.mean()),
        "roll_rate_rad_s": roll_rate,
        "roll_steps": roll_steps,
        "hold_steps": args_cli.hold_steps,
        "commanded_roll_rad": commanded,
        "transmitted_tip_spin_rad": transmitted,
        "transmission_ratio": transmitted / commanded if commanded else float("nan"),
        "steady_mean_lag_rad": float(steady_lag.mean()),
        "steady_lag_ripple_half_amplitude_rad": ripple,
        "steady_rate_ratio_min": float(series["rate_ratio"][steady].min()),
        "steady_rate_ratio_max": float(series["rate_ratio"][steady].max()),
        "steady_mean_shaft_twist_rad": float(series["shaft_twist"][steady].mean()),
        "peak_node_twist_rad": float(series["peak_node_twist"].max()),
        "peak_twist_energy_J": float(series["twist_energy"].max()),
        "tip_spin_after_stop_rad": tip_after_stop,
        "residual_shaft_twist_rad": float(series["shaft_twist"][-1].mean()),
        "peak_wall_force_roll_N": float(series["force"][:roll_steps].max()),
        "mean_cost_per_step_roll": float(series["cost"][:roll_steps].mean()),
        "max_lag_vs_shaft_twist_mismatch_rad": consistency,
        "insert_wall_s": insert_time,
        "roll_wall_s": roll_time,
        "control_steps_per_s": (roll_steps + args_cli.hold_steps) / roll_time,
        "series_every_4th_step": {
            "roll_rad": series["roll"][::4, 0].tolist(),
            "tip_spin_rad": series["tip"][::4, 0].tolist(),
            "shaft_twist_rad": series["shaft_twist"][::4, 0].tolist(),
            "wall_force_N": series["force"][::4, 0].tolist(),
        },
    }

    print(
        f"  roll                : {roll_steps} steps at {roll_rate:+.3f} rad/s, "
        f"then {args_cli.hold_steps} steps of hold"
    )
    print(
        f"  commanded / tip     : {commanded:.4f} / {transmitted:.4f} rad "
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
    print(f"  lag vs shaft twist  : max mismatch {consistency:.4f} rad")
    print(
        f"  throughput          : {record['control_steps_per_s']:.1f} control steps/s "
        f"({env.num_envs} env)"
    )

    finite = all(math.isfinite(value) for value in record.values() if isinstance(value, float))
    checks = {
        "the run completed without termination": True,
        "every measurement is finite": finite,
        "the proximal roll reached the commanded turns": abs(commanded)
        > 0.9 * args_cli.roll_turns * 2.0 * math.pi,
        "the directly measured lag agrees with the joint-space shaft twist": consistency < 0.05,
    }
    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    output = args_cli.output or _REPO_ROOT / "results" / "torsion" / f"arch_{label}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    record["checks"] = checks
    output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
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
