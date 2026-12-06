"""Construct the catheter navigation environment and step it.

The Phase 1 end-to-end check. It builds the environment through ``gym.make``, drives it with
a fixed forward action, and reports what the simulator actually produced: body and degree-of-
freedom counts, the contact sensor's tensor shape, the observation width against the declared
layout, the cost channel, throughput and peak VRAM.

Driving it open-loop at full insertion is deliberate. There is no policy in Phase 1, and a
catheter pushed straight into an arch is precisely the situation that generates wall contact,
so it exercises the cost channel rather than avoiding it.

Usage (Windows PowerShell)::

    conda activate env_isaaclab
    python .\\scripts\\smoke_env.py --headless --device cuda:0 --num-envs 4 --steps 300

Exits 0 on PASS and 1 on FAIL; the last line is ``VERDICT: PASS`` or ``VERDICT: FAIL``.
"""

# ruff: noqa: E402, I001

from __future__ import annotations

import argparse
import os
import sys
import traceback
import time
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

parser = argparse.ArgumentParser(description="Smoke test the catheter navigation environment.")
parser.add_argument("--num-envs", type=int, default=4, help="Environments to simulate.")
parser.add_argument("--steps", type=int, default=300, help="Control steps to run.")
parser.add_argument(
    "--insertion",
    type=float,
    default=1.0,
    help="Constant insertion action in [-1, 1]. 1.0 advances at the maximum rate.",
)
parser.add_argument(
    "--roll",
    type=float,
    default=0.0,
    help="Constant roll action in [-1, 1]. Non-zero exercises the shaft's torsion.",
)
parser.add_argument(
    "--variant",
    default="catheter_5f",
    help="Catheter variant: catheter_5f (twist joints) or catheter_5f_rigid (Phase 1).",
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Also write the measurements to this JSON file, stamped with the git commit.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.paths import describe_missing_artifacts, missing_artifacts

if missing_artifacts():
    print("\n" + describe_missing_artifacts() + "\n", file=sys.stderr)
    raise SystemExit(2)

from catheter_nav_lab.paths import catheter_asset_paths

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

import catheter_nav_lab.tasks  # noqa: F401  registers the task
from catheter_nav_lab.assets.catheter_spec import CATHETER_SPECS
from catheter_nav_lab.provenance import write_record
from catheter_nav_lab.safety.cost_spec import COST_SPEC
from catheter_nav_lab.tasks.direct.catheter_nav import TASK_ID
from catheter_nav_lab.tasks.direct.catheter_nav.catheter_nav_env_cfg import (
    OBSERVATION_DIM,
    OBSERVATION_LAYOUT,
    CatheterNavEnvCfg,
)


def main() -> int:
    """Build the environment, step it open-loop, and report the measurements.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    spec = CATHETER_SPECS[args_cli.variant]
    cfg = CatheterNavEnvCfg()
    cfg.use_catheter_variant(spec.name)
    cfg.scene.num_envs = args_cli.num_envs
    cfg.sim.device = args_cli.device

    env = gym.make(TASK_ID, cfg=cfg).unwrapped
    observation, _ = env.reset()

    print("=" * 78)
    print("Environment")
    print("=" * 78)
    print(f"  task                : {TASK_ID}")
    print(f"  environments        : {env.num_envs}")
    print(f"  device              : {env.device}")
    print(f"  physics dt          : {cfg.sim.dt:.4f} s")
    rate = 1.0 / (cfg.sim.dt * cfg.decimation)
    print(f"  decimation          : {cfg.decimation}  ({rate:.0f} Hz)")
    print(f"  episode length      : {cfg.episode_length_s:.1f} s "
          f"({env.max_episode_length} control steps)")
    print(f"  catheter variant    : {spec.name}")
    print(f"  bodies per catheter : {env._catheter.num_bodies}  (expected {spec.body_count})")
    print(f"  degrees of freedom  : {env._catheter.num_joints}  (expected {spec.dof_count})")
    print(f"  action space        : {env.cfg.action_space}")

    print("\n" + "=" * 78)
    print("Observation layout")
    print("=" * 78)
    offset = 0
    for name, width, description in OBSERVATION_LAYOUT:
        print(f"  [{offset:>2}:{offset + width:>2}] {name:<22} {description}")
        offset += width
    print(f"  total width         : {offset}  (declared {OBSERVATION_DIM})")
    print(f"  measured width      : {tuple(observation['policy'].shape)}")

    print("\n" + "=" * 78)
    print("Safety constraint")
    print("=" * 78)
    for line in COST_SPEC.describe().splitlines():
        print("  " + line)

    forces = env._contact_sensor.data.net_forces_w
    history = env._contact_sensor.data.net_forces_w_history
    print("\n" + "=" * 78)
    print("Contact sensor")
    print("=" * 78)
    print(f"  sensed bodies       : {len(env._contact_sensor.body_names)}")
    print(f"  net_forces_w        : {tuple(forces.shape)}")
    print(f"  history             : {tuple(history.shape)}")
    print(f"  tip body index      : {env._sensor_tip_id} "
          f"({env._contact_sensor.body_names[env._sensor_tip_id]})")

    action = torch.zeros(env.num_envs, 2, device=env.device)
    action[:, 0] = args_cli.insertion
    action[:, 1] = args_cli.roll

    peak_twist = 0.0
    peak_node_twist = 0.0
    peak_force = 0.0
    peak_cost = 0.0
    total_cost = torch.zeros(env.num_envs, device=env.device)
    finite = True

    start = time.perf_counter()
    for _ in range(args_cli.steps):
        observation, reward, terminated, truncated, extras = env.step(action)
        cost = extras["cost"]
        total_cost += cost
        peak_cost = max(peak_cost, float(cost.max()))
        peak_force = max(peak_force, float(extras["peak_wall_force"].max()))
        finite = finite and bool(torch.isfinite(cost).all()) and bool((cost >= 0.0).all())
        torsion = extras["torsion"]
        peak_twist = max(peak_twist, float(torsion["shaft_twist"].abs().max()))
        peak_node_twist = max(peak_node_twist, float(torsion["peak_node_twist"].max()))
        finite = finite and bool(torch.isfinite(torsion["shaft_twist"]).all())
    elapsed = time.perf_counter() - start

    print("\n" + "=" * 78)
    print("Open-loop run")
    print("=" * 78)
    print(f"  insertion action    : {args_cli.insertion:+.2f} "
          f"({args_cli.insertion * cfg.insertion_speed_max * 1e3:+.1f} mm/s)")
    print(f"  control steps       : {args_cli.steps}")
    print(f"  wall clock          : {elapsed:.2f} s")
    print(f"  throughput          : {args_cli.steps / elapsed:.1f} control steps/s, "
          f"{args_cli.steps * env.num_envs / elapsed:.0f} env-steps/s")
    print(f"  reward (all zero)   : {float(reward.abs().max()):.3e}")
    print(f"  cost terms          : {sorted(extras['cost_terms'])}")
    print(f"  peak wall force     : {peak_force:.4f} N")
    print(f"  peak step cost      : {peak_cost:.4f}")
    print(f"  mean episode cost   : {float(total_cost.mean()):.4f}  "
          f"(budget d = {COST_SPEC.cost_limit})")
    print(f"  terminated / truncated : {int(terminated.sum())} / {int(truncated.sum())}")
    roll_rate = args_cli.roll * cfg.roll_rate_max
    print(f"  roll action         : {args_cli.roll:+.2f} ({roll_rate:+.3f} rad/s)")
    label = "windup" if spec.torsional_compliance else "Cardan error"
    print(f"  peak shaft twist    : {peak_twist:.4f} rad  ({label}, sum of node twists)")
    print(f"  peak node twist     : {peak_node_twist:.4f} rad")

    tip_reach = float(
        torch.linalg.norm(
            env._catheter.data.body_link_pos_w[:, env._tip_body_id] - env.scene.env_origins,
            dim=1,
        ).max()
    )
    print(f"  furthest tip reach  : {tip_reach:.4f} m")
    insertion = env._catheter.data.joint_pos[:, env._insertion_id]
    insertion_range = (float(insertion.min()), float(insertion.max()))
    print(f"  insertion reached   : {insertion_range[0]:.4f} .. {insertion_range[1]:.4f} m")
    num_envs = env.num_envs
    bodies = int(env._catheter.num_bodies)
    dof = int(env._catheter.num_joints)

    if str(env.device).startswith("cuda"):
        print(f"  peak VRAM (torch)   : {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")

    checks = {
        "the observation width matches the declared layout": (
            observation["policy"].shape[1] == OBSERVATION_DIM
        ),
        "the articulation has the expected bodies": env._catheter.num_bodies == spec.body_count,
        "the articulation has the expected degrees of freedom": (
            env._catheter.num_joints == spec.dof_count
        ),
        "the contact sensor covers every shaft link": (
            len(env._contact_sensor.body_names) == spec.segment_count
        ),
        "the torsion diagnostics are present and finite": "torsion" in extras and finite,
        "the reward is identically zero (Phase 1 has no objective)": (
            float(reward.abs().max()) == 0.0
        ),
        "the cost channel is present and separate from the reward": (
            "cost" in extras and "cost_terms" in extras
        ),
        "the cost is finite and non-negative throughout": finite,
        "the catheter advanced": tip_reach > 0.05,
    }

    print()
    for description, passed in checks.items():
        label = "PASS" if passed else "FAIL"
        print(f"  [{label}] {description}")

    # Everything the record needs from the environment was read above: close() tears the
    # scene down, and env.num_envs reads through it.
    env.close()

    ok = all(checks.values())
    if args_cli.output is not None:
        record = {
            "variant": spec.name,
            "num_envs": num_envs,
            "bodies": bodies,
            "dof": dof,
            "control_steps": args_cli.steps,
            "insertion_action": args_cli.insertion,
            "roll_action": args_cli.roll,
            "insertion_reached_m": list(insertion_range),
            "wall_clock_s": elapsed,
            "control_steps_per_s": args_cli.steps / elapsed,
            "env_steps_per_s": args_cli.steps * num_envs / elapsed,
            "peak_wall_force_N": peak_force,
            "peak_step_cost": peak_cost,
            "mean_episode_cost": float(total_cost.mean()),
            "cost_limit": COST_SPEC.cost_limit,
            "peak_shaft_twist_rad": peak_twist,
            "peak_node_twist_rad": peak_node_twist,
            "furthest_tip_reach_m": tip_reach,
            "peak_vram_mib": (
                torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
            ),
            "checks": checks,
            "verdict": "PASS" if ok else "FAIL",
        }
        write_record(args_cli.output, "scripts/smoke_env.py", record)
        print(f"\n  results written to  : {args_cli.output}")
    label = "PASS" if ok else "FAIL"
    print(f"\nVERDICT: {label}")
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
