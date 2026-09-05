# Changelog

A lab notebook, not a release log. Newest first. Failed approaches, claims that turned out to
be wrong, and measurements that came out worse than predicted are recorded rather than
quietly dropped, because in a research repository the negative result is often the reusable
part.

## Unreleased

### Phase 1 — environment construction

#### What was built

- **Vascular phantom.** Parametric aortic arch anatomy (9 control points, a radius profile
  and a wall thickness) → Catmull-Rom centreline with a parallel-transport frame → numpy
  sweep into a watertight shell → STL → USD with an exact triangle-mesh collider.

  Measured: 144 stations at 2.000 mm, centreline 0.2860 m, minimum curvature radius 26.6 mm
  at the apex, minimum non-local self-clearance 23.6 mm, 13 824 triangles, watertight,
  Euler characteristic 0, enclosed volume 5.0000e-5 m³ against a Pappus prediction of
  5.0587e-5 m³ (1.16 % apart). In the simulator the stage comes back Z-up with its bounding
  box max at z = 0.1559 m — the apex control point at 0.140 plus its 0.014 lumen radius plus
  the 0.002 wall, exactly the prediction to four decimals.

- **Catheter.** A discrete elastic rod: 40 rigid links of 8 mm joined by universal joints
  whose torsional springs are `k = EI/L`. 81 bodies, 80 DOF, 2 actions.

  Measured in the simulator: shaft mass 1.1200 g against 1.1200 g expected, stiffness
  4.201972e-2, damping 3.386669e-4 and armature 1.7e-7 all arriving at PhysX exactly as set,
  the shaft settling to 0.000e+00 rad of bend, and the physical tip at 0.32000 m.

- **Safety.** A CMDP cost channel structurally separate from the reward, with thresholds
  carrying their provenance and their confidence.

- **Environment.** A `DirectRLEnv` with a 38-slot observation, 2 actions, three termination
  conditions and `extras["cost"]`. `_get_rewards` returns zeros by design.

- **Tests.** The whole suite runs with no simulator, proven by a subprocess check rather than
  assumed. 166 tests.

- **End-to-end.** `smoke_env.py` builds the environment through `gym.make` and drives it
  open-loop at full insertion. Measured over 1400 control steps with 4 environments:
  15.4 control steps/s, peak wall force 0.1448 N, peak step cost 0.1355, mean episode cost
  53.7163 against a declared budget of 25.0.

  The last number is the informative one. The crudest possible controller **violates the
  safety budget by 2.1x**, which is the first evidence that the constraint is neither
  vacuous nor unreachable: something is there to be learned, and the budget is in the right
  order of magnitude rather than off by a thousand.

  Also worth recording: the first 95 mm of insertion generate exactly zero contact, and
  that is correct. The descending aorta is straight, its lumen radius is 11 mm and the
  catheter's is 0.83 mm, so a straight shaft in a straight tube touches nothing. A 400-step
  run therefore reports zero cost truthfully, which is precisely how the misplaced catheter
  below went unnoticed until the run was made long enough to reach the arch.

#### Things that turned out to be wrong

Recorded because none of them raised an exception, and all four were found by scripts that
print a measurement next to a prediction.

- **The armature is not statics-neutral.** The docstrings claimed it could not affect the
  deflected shape, because inertia does not appear in a static force balance. True of exact
  statics, false of this solver. Measured, everything else held fixed:

  | armature (kg·m²) | tip deflection | vs theory |
  |---|---|---|
  | 0 | 161.6 mm | +5167 % |
  | 1.7e-8 | 5.62 mm | +83 % |
  | 1.7e-7 | 3.38 mm | +10 % |
  | 1.7e-6 | 3.32 mm | +8 % |

  PhysX integrates dynamics towards statics rather than solving them. At `ω·dt = 16.8` the
  implicit joint drive is so under-resolved that the chain reads about fifty times softer
  than its stiffness says. The armature restores resolvability; past 1.7e-7 the answer stops
  moving (a further decade changes it by 1.75 %), leaving a residual 10 % excess compliance
  that belongs to the solver. The claim in `catheter_spec.py` and `docs/catheter_model.md`
  was replaced with the measurements.

  Also found while investigating: sweeping `solver_position_iteration_count` over 4, 8, 16
  and 32 gives *identical* deflections to four decimal places. The solve is converged and
  iterations are not what the answer depends on, so `validate_bending.py` now sweeps armature
  instead.

- **The tip was 8 mm short.** `body_link_pos_w` for `link_39` reported 0.312 m, not 0.320 m,
  because link frames sit at the **proximal** end of their segment. Eight millimetres is
  comparable to the lumen radius, so reading it as the tip would have biased wall clearance
  and centreline progress in the same direction everywhere, by an amount small enough to look
  plausible. `tip_position_w()` applies the offset through the link rotation.

- **The contact offsets silently did nothing.** Set on the spawner's `collision_props`, they
  never reached PhysX: the URDF importer authors each link's geometry under an *instanced*
  `visuals`/`collisions` scope, and Isaac Lab's `modify_collision_properties` skips instanced
  prims with a warning buried among hundreds of startup lines. The catheter kept PhysX's
  default 0.02 m contact offset — larger than the entire 0.011 m lumen radius of the
  descending aorta, which would have made every link permanently in contact and the cost
  channel a constant meaningless number. `write_contact_offsets()` now authors them into the
  generated stage instead.

- **Four assets, one `Props/instanceable_meshes.usd`.** The first phantom build passed every
  mesh check and then reported a world bounding box of ±3.4e38, the float maximum, which is
  what USD returns for an empty range. `MeshConverter` with `make_instanceable=True` writes
  geometry to a path fixed relative to `usd_dir`, so all four conversions overwrote each
  other and the aorta ended up referencing a prim only the branches' file still had. The tell
  was the file sizes: `aorta_shell.usd` at 999 KB pointing at a 169 KB instanceable file, the
  size of a 2 304-triangle branch rather than the 13 824-triangle aorta. Every asset now gets
  its own `usd_dir`.

- **`stage.Traverse()` reported no collider at all**, because the default predicate does not
  descend into instance proxies and `make_instanceable=True` puts the geometry behind exactly
  that. With `Usd.TraverseInstanceProxies` the collider appears with
  `approximation = 'none'`, which is the one answer that keeps the lumen open.

- **Finished Isaac Sim processes never exited.** `simulation_app.close()` hangs — the default
  `wait_for_replicator=True` waits for work that never existed, and even with the flag off
  the call did not return. Four leftover processes were found holding 7 GB of RAM and 4.6 GB
  of an 8 GB card, which then starved the next run until it died with no traceback at all.
  The scripts now skip `close()` and terminate with `os._exit`, and print a traceback before
  doing so.

- **The environment was built on the manager-based pattern by mistake.** Assets were declared
  as fields of a custom `InteractiveSceneCfg` *and* constructed in `_setup_scene`, which would
  have spawned each of them twice; a bare `DomeLightCfg` in the scene cfg is not a valid asset
  and raised. Direct environments declare assets as top-level cfg fields with explicit prim
  paths — `{ENV_REGEX_NS}` is substituted by `InteractiveScene`, so it resolves to nothing
  outside it. `_setup_scene` was also missing `clone_environments`, without which every
  environment but the first is empty.

#### Decisions and their alternatives

- **Isaac Lab 2.3.2 / Isaac Sim 5.1.0 on Windows.** NVIDIA's Isaac for Healthcare endoluminal
  workflow is the closest prior art and requires Ubuntu 22.04/24.04, Isaac Sim 6.0.1 and a
  16 GB GPU (48 GB recommended). The development machine is Windows 11 with an 8 GB RTX 4070
  Laptop, so not a line of it is reusable. Reproducing its XPBD Cosserat rod in Warp is
  feasible in principle — Warp 1.14 is installed and does run on Windows — but a custom
  solver does not plug into `Articulation`, `ContactSensor` or scene cloning, so it would
  cost the whole Isaac Lab integration for a fidelity gain Phase 1 cannot yet measure.
  Deferred, not discarded.

- **A serial articulation rather than a FEM deformable.** Isaac Lab's `DeformableObject` is
  documented as experimental, forces `replicate_physics=False`, and exposes no root pose —
  Isaac Lab's own deformable task disables every reward and termination term that would need
  one. The articulation keeps cloning, gives joint positions as observations, works with the
  contact sensor, and has a closed-form static solution to validate against.

- **`trimesh.creation.sweep_polygon` is unusable here.** It needs a `shapely` polygon and a
  triangulator; `shapely`, `mapbox_earcut`, `triangle` and `manifold3d` are all absent from
  `env_isaaclab`. The sweep is hand-written in numpy instead. The knock-on cost is that
  `trimesh.boolean` is also unavailable, so the branch ostia cannot be cut into the aortic
  shell — recorded as a scope limitation in `docs/phantom_pipeline.md`, with analytic quad
  culling as the intended Phase 2 fix.

- **`mesh_approximation_name = "none"`.** `convexHull` would fill the lumen solid and trap
  the catheter at spawn; `convexDecomposition` shaves the arch curvature; `sdf` at its
  default 256 resolution over a 0.35 m box gives a 1.4 mm cell, coarser than the 0.83 mm
  catheter radius, and costs VRAM for a body that is kinematic anyway.

- **Contact offset 2.0e-4 m, bracketed rather than tuned.** Above 5× the 40 µm per-substep
  tip travel, below 2 % of the tightest lumen radius.

- **`N = 40`, `L = 8 mm`**, from two closed-form constraints pulling opposite ways:
  discretisation error `≈ 3/(2N)` under 4 % needs `N ≥ 38`; chord sagitta `L²/(8R)` under
  0.3 mm at the measured `R = 26.6 mm` needs `L ≤ 8 mm`. Realised: 3.72 % and 0.30 mm.

#### Known limitations carried into Phase 2

The branch ostia are not cut, so branch cannulation is impossible. There is no torsional
compliance, so roll transmits rigidly to the tip. Friction is excluded from the cost, which
under-reports the mechanical interaction — the wrong direction for a safety measure. The
perforation threshold is a proxy rather than a measurement. The wall is rigid and the anatomy
is one idealised arch. Self-collision is off, which is what makes every contact force
attributable to the wall. All are discussed in `docs/`.
