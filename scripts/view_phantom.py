"""Spawn the vessel phantom in Isaac Lab and report what the simulator made of it.

This is the first point at which the mesh stops being a trimesh object and becomes a PhysX
collider, so it is the first point at which the collision approximation can be checked. The
script reports the collider type PhysX ended up with, which is the single most important
fact about the phantom: an exact triangle mesh keeps the lumen open, and any convex
approximation fills it solid.

Usage (Windows PowerShell)::

    conda activate env_isaaclab
    python .\\scripts\\view_phantom.py --headless --device cuda:0

    # With a window. Both flags are required on this machine: the Vulkan path crashes at
    # startup on the RTX 4070 Laptop, and --kit_args needs the = form for a value that
    # itself starts with --.
    python .\\scripts\\view_phantom.py --device cuda:0 --rendering_mode performance \\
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

parser = argparse.ArgumentParser(description="View the aortic phantom in Isaac Sim.")
parser.add_argument("--steps", type=int, default=120, help="Physics steps to run.")
parser.add_argument(
    "--no-branches",
    action="store_true",
    help="Skip the visual-only supra-aortic trunks.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Fail fast, before paying for an Isaac Sim launch, if the stage has not been built.
from catheter_nav_lab.paths import AORTA_USD_PATH, describe_missing_artifacts

if not AORTA_USD_PATH.is_file():
    print("\n" + describe_missing_artifacts() + "\n", file=sys.stderr)
    raise SystemExit(2)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from pxr import PhysxSchema, Usd, UsdPhysics

from catheter_nav_lab.assets.phantom import branch_cfgs, get_phantom_cfg
from catheter_nav_lab.geometry.centerline import build_centerline


def describe_colliders(stage, root: str) -> list[tuple[str, str]]:
    """Report the mesh approximation PhysX assigned to each collider under a prim.

    The traversal predicate is the load-bearing detail. The phantom stage is built with
    ``make_instanceable=True``, so its geometry lives behind an instanced reference, and
    the default ``Stage.Traverse()`` predicate does not descend into instance proxies. It
    returns the phantom's own prim and stops, which reads exactly like a phantom that has
    no collider at all. ``Usd.TraverseInstanceProxies`` is what makes the geometry visible.

    Args:
        stage: The USD stage to inspect.
        root: Prim path to search beneath.

    Returns:
        A list of ``(prim path, approximation)`` pairs. The approximation is read from the
        USD physics mesh collision attribute and reads ``"none"`` for an exact triangle
        mesh.
    """
    found: list[tuple[str, str]] = []
    predicate = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    for prim in stage.Traverse(predicate):
        path = str(prim.GetPath())
        if not path.startswith(root):
            continue
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        approximation = "unset"
        mesh_api = UsdPhysics.MeshCollisionAPI(prim)
        if mesh_api:
            attribute = mesh_api.GetApproximationAttr()
            if attribute and attribute.HasAuthoredValue():
                approximation = str(attribute.Get())
        found.append((path, approximation))
    return found


def main() -> int:
    """Spawn the phantom, step physics and report the collider PhysX built.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    sim = SimulationContext(SimulationCfg(dt=1.0 / 500.0, device=args_cli.device))
    sim.set_camera_view(eye=(0.35, -0.30, 0.20), target=(0.0, 0.0, 0.08))

    sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.92, 0.95)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=2500.0)
    )

    phantom_cfg = get_phantom_cfg(prim_path="/World/Phantom")
    phantom_cfg.spawn.func("/World/Phantom", phantom_cfg.spawn, translation=(0.0, 0.0, 0.0))

    if not args_cli.no_branches:
        for name, cfg in branch_cfgs(prim_root="/World/Branches").items():
            path = f"/World/Branches/{name}"
            cfg.spawn.func(path, cfg.spawn, translation=(0.0, 0.0, 0.0))

    sim.reset()

    print("=" * 78)
    print("Phantom in the simulator")
    print("=" * 78)

    stage = sim.stage
    colliders = describe_colliders(stage, "/World/Phantom")
    for path, approximation in colliders:
        print(f"  collider {path}")
        print(f"           approximation = {approximation!r}")

    physx_scene = PhysxSchema.PhysxSceneAPI.Get(stage, "/physicsScene")
    if physx_scene:
        print(f"  gpu collision stack : {physx_scene.GetGpuCollisionStackSizeAttr().Get()}")

    centerline = build_centerline()
    print(f"  centreline stations : {centerline.station_count}")
    print(f"  centreline length   : {centerline.total_length:.4f} m")

    for _ in range(args_cli.steps):
        sim.step()

    checks = {
        "the phantom has at least one collider": len(colliders) > 0,
        "every collider is an exact triangle mesh": bool(colliders)
        and all(approximation == "none" for _, approximation in colliders),
        "simulation time advanced": sim.current_time > 0.0,
    }

    print()
    for description, passed in checks.items():
        print(f"  [{'PASS' if passed else 'FAIL'}] {description}")

    if not checks["every collider is an exact triangle mesh"]:
        print(
            "\n  A convex approximation fills the lumen solid. Rebuild with\n"
            "  python .\\scripts\\build_phantom.py --force",
            file=sys.stderr,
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
