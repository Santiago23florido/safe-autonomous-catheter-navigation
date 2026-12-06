# Changelog

A lab notebook, not a release log. Newest first. Failed approaches, claims that turned out to
be wrong, and measurements that came out worse than predicted are recorded rather than
quietly dropped, because in a research repository the negative result is often the reusable
part.

## Unreleased

### Torsional compliance

#### What was built

- **A twist joint at every node.** Each interior node is now pitch, yaw and twist, three
  coincident revolute joints: 120 bodies and 119 DOF, against 81 and 80 before. The twist
  spring is `k_t = GJ / L = 3.0014e-2 N·m/rad`, with `GJ = EI / (1 + ν)` at `ν = 0.4`. The
  twist armature is 1.21e-7 kg·m², the smallest value that brings the bare 7.6 kHz twist mode
  to `ω·dt ≤ 1`, and the damping gives `ζ = 2`.
- **The discrete-elastic-rod twist, not the joint coordinate.** Following Bergou *et al.*
  (2008), the energy acts on `m = t + τ(a, b)`, the twist measured against the
  parallel-transported frame. `mechanics/torsion.py::TorsionCoupling` rewrites each twist
  joint's target to `−τ` every physics step, so the stiff part stays implicit, and applies
  the coupling `−k_t m ∂τ/∂a`, `−k_t m ∂τ/∂b` to the bending joints as feed-forward effort.
  `tests/test_torsion.py` checks that the applied forces are the gradient of a single energy.
- **A rigid variant for ablation.** `catheter_5f_rigid` is the old 81-body chain. The
  environment selects it with `catheter_variant`, and `twist_coupling = False` keeps the
  naive joint-coordinate spring for comparison.
- **Provenance.** Every script that publishes a number can write it to a JSON record stamped
  with the script, the commit and the time (`provenance.py`). A record is marked `-dirty` only
  when code under `source/`, `scripts/` or `configs/` was uncommitted.

#### Measured

All on 2026-12-06 from `ac10eca`, with the records under `results/torsion/`;
`docs/torsion_model.md` has the tables.

- **Joint convention.** PhysX's link poses match `Ry(a) Rz(b) Rx(t)` to 1.8e-7, and the rod
  twist `t + τ(a, b)` to 5.2e-7 rad.
- **Static torsion.** 0.13015 rad under 1e-4 N·m at the tip, against 0.12994 rad predicted:
  +0.16 %. Ten times the armature changes it by 0.17 %; with no armature the chain diverges.
- **Rolling at the arch entrance.** Two turns commanded at 1 rev/s: the compliant shaft
  winds up 0.034 rad and releases 0.030 rad of it within a second of the stop, while the
  rigid chain stores nothing. A geometric phase of about −0.02 rad appears in every
  variant, and tip spin = proximal roll + elastic twist + geometric phase closes to
  2e-5 rad.
- **Environment.** Both variants pass the smoke run. The twist joints cut throughput from
  10.2 to 4.6 control steps/s in four environments.
- **Bending, re-measured on both variants:** +4.65 % with the twist joints and +4.72 %
  without, against the discrete beam, so the twist joints do not change bending.

#### Things that turned out to be wrong

- **"Roll is transmitted rigidly to the tip" was false.** It was written as a limitation, but
  the rigid chain did not transmit roll 1:1 either. A pitch-yaw universal joint is a Cardan
  joint, and through a bend `β` it transmits rotation as `tan φ_out = tan φ_in / cos β`.
  Inside the arch's tightest bend (`β = 0.301 rad` per node), the worst tip-spin error over a
  turn is 1.32° for one node, 13.04° for ten and 25.43° for twenty. The error averages to zero
  over a turn, so the tip keeps up on average and oscillates twice per revolution, which a
  short open-loop run never showed. The exact identity behind it is also what fixed it: the
  tip error equals the sum of the universal joints' intrinsic twists `τ(a, b)`.
- **The first guess at the twist at both bend limits was 0.55 rad.** It is 0.6435 rad, now
  asserted in `tests/test_catheter_urdf.py`. The twist limit of ±π/2 clears it either way.
- **The bending residual is not the 8–10 % that Phase 1 recorded.** Re-measured on
  2026-12-06 with the same chain, gains and measurement, the shaft is +4.65 % compliant
  against the discrete beam (+3.65 % at ten times the armature), not +10 % (+8 %), and at
  zero armature it is 38× soft rather than 53×. What moved it is not established. Between
  the two measurements the NVIDIA driver was updated twice (installed files dated
  2026-10-28 and 2026-12-05), and since 2026-09-04 the generated stage carries explicit
  contact offsets. A solver residual is a property of the whole installation, so it has to
  be re-measured, not quoted.
- **Four defects in three scripts**, found on the first GPU runs, none of which produced a
  number that looked wrong:
  - `validate_torsion.py` placed its cantilevers 0.05 m apart. The zero-armature one
    diverged and struck its neighbour, which then read 0.02 rad of bend under a pure torque
    and failed the check. They are now 2.5 shaft lengths apart, and a diverged row is
    reported as diverged.
  - `torsion_arch.py` assumed the catheter reached 0.24 m and that the proximal end turned
    as commanded. The straight tip wedges at 0.162 m and the roll drive saturates at
    0.05 N·m. Both are now measured and recorded, and the run only has to make one full turn.
  - `torsion_arch.py` integrated the tip's angular velocity once per control step and read
    the whole tip lag as elastic twist. The integration drifted 0.07–0.20 rad, and a third
    of the lag was geometric. The spin is now read from link poses and the lag decomposed.
  - `smoke_env.py` read the articulation after `env.close()` and crashed after a passing
    run.

#### Decisions and their alternatives

- **No cluster.** Each validation takes minutes on the local 8 GB card. Running Isaac Sim on
  the shared cluster would need a container over 15 GB for no gain.
- **`GJ / EI` is an isotropic estimate.** The primary sources for measured catheter
  rigidities were not accessible, so the ratio is exposed as `CatheterSpec.poisson_ratio`
  and documented as the weakest number in `docs/torsion_model.md`.
- **A twist joint per node, not a Cosserat solver.** An XPBD rod in Warp would not plug into
  `Articulation`, `ContactSensor` or cloning. The joint chain with the DER energy is the
  approach Chen, Bretl & Pham (2023) take for MuJoCo.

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
compliance, so roll transmits rigidly to the tip (addressed, and corrected, under
*Torsional compliance* above). Friction is excluded from the cost, which
under-reports the mechanical interaction — the wrong direction for a safety measure. The
perforation threshold is a proxy rather than a measurement. The wall is rigid and the anatomy
is one idealised arch. Self-collision is off, which is what makes every contact force
attributable to the wall. All are discussed in `docs/`.
