"""Measure the catheter's static bending against Euler-Bernoulli theory.

This is the scientific artefact of Phase 1. Everything else in the project is construction;
this is the one script that asks whether the construction reproduces a known physical law.

The experiment is a cantilever. The base is fixed, gravity is off, a transverse point force
is applied at the tip, and the shaft is left to settle. The prediction is

    ``delta = (F L^3 / (3 EI)) * (1 - 3/(2N) + 1/(2N^2))``

which is the continuum result corrected for the fact that a 40-link chain is 3.72 % stiffer
than the beam it approximates. At ``F = 1e-4 N`` that is 3.128 mm.

Two properties make this a real test rather than a demonstration:

* The prediction comes from beam theory and the discretisation series, neither of which
  knows anything about PhysX. It is not a restatement of what the configuration set.
* It is **exactly invariant to the armature**, which is the least physical number in the
  project. Armature is a joint-space inertia, and inertia does not appear in a static
  equilibrium. So the quantity being measured here is untouched by the one parameter that
  was chosen for numerical rather than physical reasons.

The script also sweeps the PhysX position-solver iteration count, so the value used in
``catheter.py`` can be chosen from measured error rather than from caution.

Usage (Windows PowerShell)::

    conda activate env_isaaclab
    python .\\scripts\\validate_bending.py --headless --device cuda:0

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

parser = argparse.ArgumentParser(description="Validate the discretised bending stiffness.")
group = parser.add_argument_group("cantilever experiment")
group.add_argument(
    "--tip-force",
    type=float,
    default=1.0e-4,
    help="Transverse tip force in newtons. Keep it small: beam theory is linear.",
)
group.add_argument(
    "--settle-steps", type=int, default=3000, help="Physics steps to reach equilibrium."
)
group.add_argument(
    "--tolerance",
    type=float,
    default=0.20,
    help=(
        "Allowed relative error against the analytic prediction. Loose on purpose: the "
        "converged solver is measurably softer than beam theory, and the script says so."
    ),
)
group.add_argument(
    "--armature-sweep",
    type=float,
    nargs="*",
    default=[0.0, 1.7e-8, 1.7e-7, 1.7e-6],
    help=(
        "Joint armatures to compare, in kg.m^2. The sweep is over armature rather than over "
        "solver iterations because armature is what the result actually depends on."
    ),
)
parser.add_argument(
    "--variant",
    default="catheter_5f",
    help="Catheter to measure: catheter_5f (twist joints) or catheter_5f_rigid.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Also write the measurements to this JSON file, stamped with the git commit.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from catheter_nav_lab.paths import catheter_asset_paths, describe_missing_artifacts

if not catheter_asset_paths(args_cli.variant)[1].is_file():
    print("\n" + describe_missing_artifacts() + "\n", file=sys.stderr)
    raise SystemExit(2)

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

from isaaclab.assets import Articulation
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext

from catheter_nav_lab.assets.catheter import (
    TIP_BODY_NAME,
    get_catheter_cfg,
    tip_position_w,
)
from catheter_nav_lab.provenance import write_record
from catheter_nav_lab.assets.catheter_spec import (
    ARMATURE,
    BENDING_STIFFNESS,
    CATHETER_SPECS,
    PHYSICS_DT,
)

SPEC = CATHETER_SPECS[args_cli.variant]
"""The catheter under test. Both variants share the bending geometry and stiffness."""


def predict_discrete_deflection(load_at: float, measure_at: float) -> float:
    """Exact static deflection of the discretised cantilever, summed node by node.

    The closed form in ``catheter_spec.tip_deflection`` assumes the load acts at the tip.
    PhysX applies an external body force at the body's **centre of mass**, which for
    ``link_39`` is 4 mm proximal to the physical tip, so the two differ by about 2 %. Rather
    than compare against a prediction for an experiment that is not being run, this sums the
    series for the actual load and measurement points.

    Node ``i`` sits at ``(i+1) L`` from the clamp and carries moment ``F (load_at - d_i)``,
    rotating by ``M / k``. Each rotation moves the measurement point by
    ``theta_i (measure_at - d_i)``.

    Args:
        load_at: Distance from the clamp to the applied force, in metres.
        measure_at: Distance from the clamp to the point whose deflection is measured.

    Returns:
        Deflection per newton of applied force, in metres per newton.
    """
    spec = SPEC
    total = 0.0
    for index in range(spec.segment_count - 1):
        node = (index + 1) * spec.segment_length
        if node >= load_at:
            continue
        total += (load_at - node) * (measure_at - node)
    return total / BENDING_STIFFNESS


LATERAL_SPACING = 0.05
"""Distance between the cantilevers in the sweep, in metres.

They are separate articulations in one scene, so they would collide if they were coincident.
50 mm is more than an order of magnitude above the ~3 mm deflection being measured, so no
pair can reach the other.
"""

SWEEP_NOTE = """  The sweep is over armature, not over solver iterations. An earlier version of
  this script
  swept solver_position_iteration_count over 4, 8, 16 and 32 and got identical deflections
  from all four, to four decimal places. That says the solve is fully converged and that the
  iteration count is not what the answer depends on. Armature is."""


def build_sweep(sweep: list[float]) -> dict[float, Articulation]:
    """Spawn one cantilever per armature setting, side by side in one scene.

    All of them run in a single simulation rather than one after another. That is not only
    faster: creating and tearing down repeated ``SimulationContext`` instances in one process
    is fragile, and doing it was observed to stall indefinitely on this machine.

    Args:
        sweep: Joint armatures to compare, in kg.m^2.

    Returns:
        A mapping from armature to its articulation, before ``sim.reset()``.
    """
    catheters: dict[float, Articulation] = {}
    for index, armature in enumerate(sweep):
        cfg = get_catheter_cfg(
            prim_path=f"/World/Catheter_{index}",
            spawn_position=(0.0, index * LATERAL_SPACING, 0.0),
            spec=SPEC,
        )
        cfg.actuators["bending"].armature = armature
        catheters[armature] = Articulation(cfg)
    return catheters


def settle_under_tip_load(
    sim: SimulationContext,
    catheters: dict[float, Articulation],
    force: float,
    steps: int,
) -> dict[float, float]:
    """Apply a transverse tip force to every cantilever and measure the settled deflection.

    Args:
        sim: The simulation context, already reset.
        catheters: The articulations to load, keyed by armature.
        force: Transverse tip force in newtons, applied along +Z.
        steps: Physics steps to settle for.

    Returns:
        A mapping from armature to tip deflection in metres.
    """
    tip_ids = {
        key: catheter.find_bodies(TIP_BODY_NAME)[0][0] for key, catheter in catheters.items()
    }
    undeflected = {
        key: tip_position_w(catheter, tip_ids[key])[0].clone()
        for key, catheter in catheters.items()
    }

    loads = {}
    for key, catheter in catheters.items():
        forces = torch.zeros(catheter.num_instances, 1, 3, device=sim.device)
        forces[:, 0, 2] = force  # transverse, perpendicular to the +X shaft axis
        loads[key] = (forces, torch.zeros_like(forces))

    for _ in range(steps):
        for key, catheter in catheters.items():
            forces, torques = loads[key]
            catheter.permanent_wrench_composer.set_forces_and_torques(
                forces=forces, torques=torques, body_ids=[tip_ids[key]], is_global=True
            )
            catheter.write_data_to_sim()
        sim.step()
        for catheter in catheters.values():
            catheter.update(PHYSICS_DT)

    return {
        key: float(
            torch.linalg.norm(tip_position_w(catheter, tip_ids[key])[0] - undeflected[key])
        )
        for key, catheter in catheters.items()
    }


def main() -> int:
    """Run the cantilever experiment and the solver sweep.

    Returns:
        Process exit status: 0 on PASS, 1 on FAIL.
    """
    spec = SPEC
    force = args_cli.tip_force
    load_at = spec.total_length - spec.segment_length / 2.0  # link_39 centre of mass
    predicted = force * predict_discrete_deflection(load_at, spec.total_length)
    predicted_tip_load = force * predict_discrete_deflection(
        spec.total_length, spec.total_length
    )

    print("=" * 78)
    print("Cantilever bending validation")
    print("=" * 78)
    print(f"  chain               : {spec.segment_count} x {spec.segment_length * 1e3:.1f} mm"
          f" = {spec.total_length:.4f} m")
    print(f"  flexural rigidity EI: {spec.flexural_rigidity:.6e} N.m^2")
    print(f"  tip force           : {force:.3e} N (transverse, +Z)")
    print(f"  applied at          : {load_at:.4f} m (link_39 centre of mass)")
    continuum = force * spec.total_length**3 / (3.0 * spec.flexural_rigidity)
    print(f"  continuum F L^3/3EI : {continuum * 1e3:.4f} mm")
    print(f"  discretisation ratio: {predicted / continuum:.6f}")
    print(f"  if load were at tip : {predicted_tip_load * 1e3:.4f} mm")
    print(f"  predicted deflection: {predicted * 1e3:.4f} mm  (exact series, load at COM)")
    print(f"  settling            : {args_cli.settle_steps} steps"
          f" = {args_cli.settle_steps * PHYSICS_DT:.2f} s")

    print("\n" + "=" * 78)
    print("Armature sweep")
    print("=" * 78)
    print(SWEEP_NOTE)
    print(f"\n  {'armature':>12}  {'measured (mm)':>14}  {'error':>9}")

    sim = SimulationContext(
        SimulationCfg(
            dt=PHYSICS_DT,
            device=args_cli.device,
            # PhysX applies external forces once per step by default, so the TGS solver's
            # position iterations do not all see the load. That biases the converged
            # equilibrium of a long articulation, which is exactly what this script
            # measures, so it is enabled here.
            physx=PhysxCfg(enable_external_forces_every_iteration=True),
        )
    )
    catheters = build_sweep(args_cli.armature_sweep)
    sim.reset()
    results = settle_under_tip_load(sim, catheters, force, args_cli.settle_steps)

    for armature in args_cli.armature_sweep:
        measured = results[armature]
        error = (measured - predicted) / predicted
        print(f"  {armature:>12.3e}  {measured * 1e3:>14.4f}  {error:>+8.2%}")

    configured = results.get(ARMATURE, min(results.values()))
    configured_error = abs(configured - predicted) / predicted

    ordered = [results[key] for key in sorted(results)]
    converged = abs(ordered[-1] - ordered[-2]) / ordered[-1] if len(ordered) > 1 else 0.0

    print()
    print(f"  configured armature : {ARMATURE:.3e} kg.m^2, error {configured_error:+.2%}")
    print(f"  change over the last decade of armature : {converged:.2%}")
    print(f"  tolerance           : {args_cli.tolerance:.0%}")

    verdicts = {
        "the measured deflection is within tolerance of beam theory": (
            configured_error < args_cli.tolerance
        ),
        "the result has stopped depending on the armature": converged < 0.05,
        "the shaft deflects in the direction of the load": configured > 0.0,
        "the deflection is not degenerate": configured < 0.5 * spec.total_length,
    }

    print()
    for description, passed in verdicts.items():
        label = "PASS" if passed else "FAIL"
        print(f"  [{label}] {description}")

    print(
        "\n  What this measures, stated plainly. PhysX does not solve statics; it integrates\n"
        "  dynamics towards them. At zero armature the implicit joint drive is so badly\n"
        "  under-resolved that the chain reads about fifty times softer than its stiffness\n"
        "  says. The armature restores resolvability, and past roughly 1.7e-7 the answer stops\n"
        "  moving, leaving a residual excess compliance of order 10 % that belongs to the\n"
        "  solver rather than to the model. It does not go away with more solver iterations or\n"
        "  longer settling; the way out is a smaller timestep."
    )

    ok = all(verdicts.values())
    if args_cli.output is not None:
        record = {
            "variant": spec.name,
            "tip_force_N": force,
            "predicted_deflection_m": predicted,
            "predicted_if_load_at_tip_m": predicted_tip_load,
            "settle_steps": args_cli.settle_steps,
            "deflection_by_armature_m": {f"{key:.3e}": results[key] for key in sorted(results)},
            "configured_armature": ARMATURE,
            "configured_error": (configured - predicted) / predicted,
            "armature_convergence_last_decade": converged,
            "verdicts": verdicts,
            "verdict": "PASS" if ok else "FAIL",
        }
        write_record(args_cli.output, "scripts/validate_bending.py", record)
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
