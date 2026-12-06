# Architecture

How the project is put together, and the one structural rule everything else follows from.

## The rule: three import tiers

The whole test suite runs on a machine with **no simulator installed**. That is a design
constraint, not a convenience, and it is what makes the physics constants reviewable
independently of whether the simulation happens to be running.

| Tier | Modules | Dependencies | Reached how |
|---|---|---|---|
| **1** | `paths`, `provenance`, `geometry/vessel_spec`, `assets/catheter_spec`, `assets/catheter_urdf`, `safety/cost_spec`, `tasks/direct/catheter_nav/__init__` | standard library (+ `gymnasium` for the registration) | imported directly |
| **2** | `geometry/centerline`, `geometry/tube_mesh`, `safety/cost_terms`, `navigation/progress`, `mechanics/torsion` | `numpy`, `torch`, `trimesh` | tests use `pytest.importorskip` |
| **3** | `assets/catheter`, `assets/phantom`, `catheter_nav_env`, `catheter_nav_env_cfg` | Isaac Lab | module-level `__getattr__`, function-local imports, string gym entry points |

The property this buys is asserted, not assumed:
`tests/test_structure.py::test_importing_the_package_does_not_pull_in_the_simulator` runs a
subprocess that imports the package and reports any `isaaclab`, `isaacsim`, `omni` or `pxr`
module that appeared in `sys.modules`. It must be empty.

`tests/test_task_registration.py` extends the same check to `torch`: registering the gym task
imports nothing heavier than `gymnasium`, which is why `scripts/list_tasks.py` runs in a
fraction of a second.

Two mechanisms implement it:

```python
# package-level __getattr__ in assets/__init__.py
def __getattr__(name: str):
    if name in _LAZY_CATHETER:
        from . import catheter          # Isaac Lab enters only here
        return getattr(catheter, name)
    raise AttributeError(...)
```

```python
# function-local import in assets/phantom_usd.py
def convert_vessel_mesh(...):
    from isaaclab.sim.converters import MeshConverter, MeshConverterCfg
```

## Layout

```
safe-autonomous-catheter-navigation/
├── assets/                     README only; generated/ is ignored and rebuildable
├── configs/                    planning documents, not runtime config
│   ├── phantom/aortic_arch.yaml
│   ├── robots/catheter_5f.yaml
│   ├── sim/isaac_lab.yaml
│   └── tasks/catheter_nav.yaml
├── docs/                       one document per subsystem
├── results/                    measurement records: JSON stamped with the producing commit
├── scripts/                    nine executables, each ending in a VERDICT
└── source/catheter_nav_lab/catheter_nav_lab/
    ├── paths.py                where generated artefacts live
    ├── provenance.py           stamps every record with script, commit and time
    ├── geometry/               anatomy → centreline → watertight mesh
    ├── assets/                 spec → URDF → USD → Isaac Lab cfg, for both bodies
    ├── safety/                 thresholds and the cost model
    ├── navigation/             centreline projection
    ├── mechanics/              the discrete-elastic-rod twist (docs/torsion_model.md)
    └── tasks/direct/catheter_nav/
```

The YAMLs under `configs/` are **documentation**, not runtime configuration. Each opens with
a line saying so. They exist because a reviewer should be able to read the anatomy or the
task definition without opening Python, and because a future patient-specific loader has an
obvious format to target.

## Data flow

```
vessel_spec (9 control points)                catheter_spec (EI, GJ, N, L, dt, armatures)
        │                                              │
        ▼                                              ▼
   centerline  ──── 144 stations, RM frame        catheter_urdf  ──── 120 bodies, 119 joints
        │                                              │
        ▼                                              ▼
   tube_mesh  ───── watertight, genus 1           UrdfConverter + write_contact_offsets
        │                                              │
        ▼                                              ▼
   MeshConverter ── triangle collider "none"      catheter.py  ──── ArticulationCfg
        │                                              │
        └──────────────────┬───────────────────────────┘
                           ▼
                    CatheterNavEnv
                    ├─ _apply_action     ← mechanics/torsion (every physics substep)
                    ├─ observation (38)  ← navigation/progress
                    ├─ reward = 0        ← Phase 1 boundary
                    ├─ extras["cost"]    ← safety/cost_terms ← ContactSensor
                    └─ extras["torsion"] ← mechanics/torsion (diagnostic only)
```

## The scripts

Each one launches Isaac Sim only after doing everything it can without it, prints measured
numbers, ends with `VERDICT: PASS` or `VERDICT: FAIL`, and exits 0 or 1.

| Script | What it does | Needs the simulator |
|---|---|---|
| `list_tasks.py` | Lists registered gym tasks | no |
| `build_phantom.py` | Generates and converts the vessel; checks the stage orientation | for the conversion only |
| `view_phantom.py` | Spawns the phantom, reports the collider PhysX built | yes |
| `build_catheter.py` | Generates the URDF and converts it, per variant (`--variant`) | for the conversion only |
| `view_catheter.py` | Reports bodies, DOF, masses, bending and twist gains and tip position | yes |
| `validate_bending.py` | Cantilever against Euler-Bernoulli, armature sweep | yes |
| `validate_torsion.py` | Joint convention against PhysX body poses; static twist against `T L / GJ`, armature sweep | yes |
| `torsion_arch.py` | Rolls the shaft inside the arch and measures how the tip follows, per variant | yes |
| `smoke_env.py` | Builds the env through `gym.make` and steps it open-loop | yes |

The shared preamble is deliberate in its ordering: `# ruff: noqa: E402, I001` licenses the
import order, stdout is switched to line buffering before anything prints (Isaac Sim
terminates the process from inside `close()` and would discard a block-buffered buffer), the
extension root goes on `sys.path` so scripts work uninstalled, argparse comes **before**
`AppLauncher.add_app_launcher_args`, a cheap precondition check exits 2 **before** the
simulator launch, and the heavy imports come only after `simulation_app` exists.

`tests/test_structure.py` asserts that shape over every script found by globbing, so a
script added later is covered without editing the test.

Every script closes with `simulation_app.close(wait_for_replicator=False)` followed by
`os._exit(status)`. The default `wait_for_replicator=True` hangs — four finished Isaac Sim
processes were once found pinning 5.7 GB of an 8 GB card, which then starved the next run.

## What is measured rather than asserted

The habit throughout is that a number in a docstring is either derived from a stated formula
or measured and recorded. Where the two disagreed, the code changed:

- The **tip** was 8 mm short of the catheter length, because link frames sit at the proximal
  end of their segment. `tip_position_w()` now applies the offset.
- The **armature** was documented as statics-neutral. It is not, in this solver, and the
  measurement is now in the docstring in place of the claim.
- The **contact offsets** were set on the spawner and silently did nothing, because the URDF
  importer's prims are instanced. They are now written into the generated stage.
- The **phantom** was reported as having no collider, because `stage.Traverse()` does not
  descend into instance proxies by default.
- **Roll** was documented as transmitted rigidly from the proximal end to the tip. Through a
  bend, a chain of universal joints transmits it like a Cardan shaft, with a tip error of up
  to 13° over ten nodes of the arch. The chain now has a twist joint at every node, and its
  spring acts on the discrete-elastic-rod twist (`docs/torsion_model.md`).

None of these raised an exception. The first four were found by scripts that print
measurements and compare them against a prediction, which is the argument for writing scripts
that way. The fifth was found by composing rotation matrices joint by joint and comparing the
tip with a closed form, which is the same argument one level down.

## Where Phase 2 plugs in

Nothing in Phase 1 needs to be undone to start Phase 2:

- **Reward** — `_get_rewards` returns zeros; replace the body.
- **Algorithm** — `extras["cost"]` already survives both installed RL wrappers. skrl's
  `PPO.record_transition` receives `infos`, so a Lagrangian subclass has a legal hook and no
  monkey-patching is needed.
- **Branch cannulation** — the ostia are not cut; `docs/phantom_pipeline.md` specifies the
  analytic quad-culling fix.
- **Higher fidelity** — the `CatheterSpec` dataclass already parameterises everything a
  stiffness-graded or pre-shaped catheter would need.

See `docs/development_plan.md`.
