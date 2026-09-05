# Development plan

What Phase 1 delivered, and what the phases after it need.

## Phase 1 — environment construction (done)

A vascular phantom, a flexible catheter, a `DirectRLEnv` that steps them, and a cost channel
kept structurally separate from the reward. No reinforcement learning of any kind, enforced
by `tests/test_phase_scope.py`.

The deliverables are listed in `README.md` with their measured properties. The four things
worth carrying forward are the ones the measurements *contradicted*:

1. The armature is not statics-neutral in this solver.
2. Link frames sit at the proximal end of their segment, so the tip is one segment beyond
   `body_link_pos_w`.
3. Contact offsets set on the spawner do nothing for an asset whose prims are instanced.
4. `simulation_app.close()` hangs, and finished processes accumulate until they starve the
   machine.

None of the four raised an exception. All four were found by scripts that print a
measurement next to a prediction.

## Phase 2 — a policy that satisfies the constraint

The next phase is the first one that trains anything. In dependency order:

**A reward.** `_get_rewards` returns zeros; it needs a body. The natural form is progress
along the centreline plus a terminal bonus, deliberately *without* any force term — force is
the constraint, and putting it in the reward would undo the whole formulation. The
observation already carries `progress`, so this is a small change.

**A Lagrangian optimiser.** `extras["cost"]` already survives both installed RL wrappers
unchanged: skrl assigns the info dict straight through, and rsl-rl returns `extras` verbatim.
skrl's `PPO.record_transition` receives `infos` in its signature, so a PPO-Lagrangian
subclass has a legal hook and needs no monkey-patching. `LAMBDA_INIT` and
`LAMBDA_LEARNING_RATE` are already declared.

**A cost budget derived from data.** `d = 25.0` is a placeholder and says so. The right way
to set it is to measure the cost distribution of a competent demonstrator — a scripted
centreline-following controller would do — and put the budget at a chosen quantile of it.
That controller is worth building anyway, as the baseline any policy has to beat.

**Throughput work.** The declared default is 16 environments, and `scripts/smoke_env.py`
measures what the machine actually sustains. 80 degrees of freedom and a 13 824-triangle
static collider per environment is not cheap on an 8 GB card, and the first thing to try if
it binds is a coarser chain (`SEGMENT_COUNT` is a single constant) against the 3/(2N)
discretisation cost.

## Phase 3 — the fidelity gaps that matter

Ranked by how much they would change a conclusion, not by effort:

**Branch cannulation, which needs the ostia cut.** Today the aortic shell has no opening
where the supra-aortic trunks meet it, so they are visual-only and cannot be entered. This is
the single largest scope limitation. The fix is *not* a mesh boolean — `trimesh.boolean`
needs `manifold3d`, which is absent, and adding a compiled optional dependency would break
the test suite's ability to run anywhere. The intended fix is analytic quad culling: drop the
aortic quads whose four corners lie inside a branch cylinder, then stitch the branch's
proximal ring to the resulting hole. Roughly fifteen lines of numpy, no new dependency. See
`docs/phantom_pipeline.md`.

**Torsional compliance.** The chain transmits roll rigidly from the proximal end to the tip.
A real catheter stores torque and releases it as whip, and that is exactly the behaviour that
makes branch cannulation hard. Without it, Phase 3 would make cannulation look easier than it
is. This is the strongest argument for eventually moving to a Cosserat rod.

**Friction.** `net_forces_w` is normal force only, so the cost excludes the tangential force
that dominates real advance in tortuous anatomy. `ContactSensorCfg.track_friction_forces` is
currently off; turning it on is the obvious next step, and it makes the cost *larger*, which
is the direction a safety measure should err in.

**A compliant wall.** The phantom is a kinematic rigid body — deliberately kinematic rather
than static, so prescribed wall motion for cardiac and respiratory movement can be added
without touching the collider.

**Patient-derived anatomy.** `vessel_spec.AORTIC_ARCH` is nine control points and a radius
profile. A patient-specific centreline changes that data and nothing else, which was the
point of parameterising it. Extracting a centreline from a segmented mesh is the work.

**Self-collision.** Off, and the cost channel depends on it being off: it is what makes every
reported force attributable to the wall. Turning it on means finding another way to
disambiguate, most likely `filter_prim_paths_expr` with one sensor per body — 40 sensors,
which the Isaac Lab docs describe as the only supported way to attribute contacts.

## Convergence with NVIDIA Isaac for Healthcare

NVIDIA's endoluminal workflow is the closest prior art and the natural long-term target. It
is not usable here: Ubuntu 22.04/24.04, Isaac Sim 6.0.1, 16 GB VRAM minimum and 48 GB
recommended, against Windows 11 and an 8 GB RTX 4070 Laptop.

Two routes exist, and they are not equally attractive:

**Port the project to Linux and adopt i4h.** Their XPBD Cosserat rod (`XPBDRodSolver`,
`XCathRodSolver`) solves the torsional compliance gap outright, and their fluoroscopy
renderer would open image-based observation. The cost is the hardware and the OS.

**Reimplement the rod in Warp.** Warp 1.14 is installed and runs on Windows, so this is
genuinely possible on the current machine. The catch is that a custom solver does not plug
into `Articulation`, `ContactSensor` or scene cloning, so it would cost the entire Isaac Lab
integration — the observation, the cost channel and the environment cloning would all need
reimplementing around it.

The honest recommendation is to defer both until Phase 2 has produced a policy and a baseline
worth comparing against. Higher fidelity with nothing to measure it against is not progress.

## What would make this publishable

Recorded plainly, because the gap is large and pretending otherwise helps nobody:

- The perforation threshold is a proxy, not a measurement. A clinical safety claim needs a
  number measured on the relevant tissue and device.
- The anatomy is one idealised arch. A generalisation claim needs a cohort.
- The solver is 8–10 % more compliant than beam theory, and force accuracy has not been
  validated against a bench measurement at all.
- There is no baseline, no policy and no evaluation protocol yet.

Phase 1 is the apparatus. Everything above is the experiment.
