# Safe Autonomous Catheter Navigation

An Isaac Lab research environment for **safe** autonomous endovascular navigation: a flexible
catheter advanced through a vascular phantom, where wall-contact force is treated as a
*constraint* rather than as another term in the reward.

The problem is posed as a **constrained Markov decision process**:

```
maximise    E[ Σ_t γ^t r(s_t, a_t) ]
subject to  E[ Σ_t c(s_t, a_t) ] ≤ d
```

not as maximising `r − λ·c` for a hand-picked `λ`. The difference is the point of the
project: with a penalty, the exchange rate between progress and wall force is chosen by
whoever tuned the weight and is invisible in the reported reward; with a constraint, the
budget `d` is stated in units a clinician can argue with and `λ` becomes a dual variable the
optimiser finds. The environment therefore emits cost on a **channel structurally separate
from the reward**, and a regex test enforces that the cost model never mentions reward.

## Phase 1 — environment construction (current)

Phase 1 builds the world and the measurement apparatus. It contains **no reinforcement
learning**: no reward shaping, no policy network, no optimiser, no Lagrange multiplier
update, no checkpoints. `_get_rewards()` returns zeros by construction, and
`tests/test_phase_scope.py` enforces that boundary mechanically rather than by review.

| Component | Status | Measured |
|---|---|---|
| Parametric aortic arch centreline | done | 144 stations at 2.000 mm, 0.2860 m long, minimum curvature radius 26.6 mm |
| Watertight vessel shell | done | 13 824 triangles, watertight, Euler characteristic 0, volume 5.0000e-5 m³ against a Pappus prediction of 5.0587e-5 m³ (1.16 % apart) |
| Exact triangle-mesh collider | done | `approximation = 'none'` read back off the stage; apex at z = 0.1559 m, exactly as predicted |
| Serial-link catheter articulation | done | 81 bodies, 80 DOF, 2 actions, shaft mass 1.1200 g against 1.1200 g expected, tip at 0.32000 m |
| Bending validated against beam theory | done | 3.38 mm measured against 3.07 mm predicted; see the caveat below |
| Contact sensing on all 40 links | done | `net_forces_w` of shape (envs, 40, 3), with 3 substeps of history |
| `DirectRLEnv` with a separate cost channel | done | `extras["cost"]`, `extras["cost_terms"]`, `extras["cost_limit"]` |
| End-to-end open-loop run | done | 1400 control steps, 4 envs, 15.4 steps/s; peak wall force 0.1448 N; mean episode cost 53.7 against a budget of 25.0 |
| Offline test suite | done | 166 tests, no simulator required |

### The caveat, stated up front

The simulated catheter is **8–10 % more compliant** than Euler-Bernoulli predicts, and that
residual belongs to the solver rather than to the model. It does not go away with more solver
iterations, more armature or longer settling. `docs/catheter_model.md` has the measurements
and the reasoning; `scripts/validate_bending.py` reproduces them.

Recording this is the point. Phase 1 is apparatus, and apparatus with an uncharacterised
error is not apparatus.

## Environment

Developed and verified against:

| Component | Version |
|---|---|
| Isaac Lab | 2.3.2 (`isaaclab` 0.54.4) |
| Isaac Sim | 5.1.0 (pip) |
| Python | 3.11.15 (conda env `env_isaaclab`) |
| PyTorch | 2.7.0+cu128 |
| Warp | 1.14.0 |
| Gymnasium | 1.2.1 |
| OS / GPU | Windows 11, RTX 4070 Laptop (8 GB) |

### A note on NVIDIA Isaac for Healthcare

NVIDIA ships an endoluminal navigation workflow in
[`isaac-for-healthcare/i4h-workflows`](https://github.com/isaac-for-healthcare/i4h-workflows),
built on an XPBD Cosserat-rod solver and a physics-accurate fluoroscopy renderer. It is the
reference this project is modelled on conceptually, and **none of its code is reused**: it
requires Ubuntu 22.04/24.04, Isaac Sim 6.0.1 and 16 GB of VRAM minimum (48 GB recommended).
This project targets the hardware above, so the catheter is a serial-link articulation in
stock Isaac Lab. `docs/development_plan.md` records what convergence would take.

## Setup

```powershell
& "$env:USERPROFILE\miniconda3\shell\condabin\conda-hook.ps1"
conda activate env_isaaclab
python -m pip install -e .\source\catheter_nav_lab
```

## The one command

```powershell
python .\scripts\build_phantom.py  --headless --device cuda:0
python .\scripts\build_catheter.py --headless --device cuda:0
python .\scripts\smoke_env.py      --headless --device cuda:0 --num-envs 4 --steps 1400
```

Every script prints measured numbers and ends with `VERDICT: PASS` or `VERDICT: FAIL`.
Nothing under `assets/generated/` is tracked; it is all rebuildable from the two build
scripts.

For a window, both flags are required on this machine — the RTX/Vulkan path crashes at
startup:

```powershell
python .\scripts\view_phantom.py --device cuda:0 --rendering_mode performance `
    --kit_args=--/app/vulkan=false
```

## Tests

The whole suite runs **without a simulator**. That is a design constraint, not a
convenience: it is what keeps the physics constants reviewable independently of whether the
simulation happens to be running.

```powershell
python -m pytest -q
python -m ruff check .
```

`tests/test_structure.py` proves the property rather than assuming it, by importing the
package in a subprocess and asserting that no `isaaclab`, `isaacsim`, `omni` or `pxr` module
appeared in `sys.modules`. See `docs/architecture.md` for the three-tier layering that makes
it possible.

## What the environment already tells you

Driving the catheter open-loop at full insertion — the crudest possible controller, and the
only one Phase 1 has — produces a result worth recording:

```
peak wall force     : 0.1448 N     (above F_safe = 0.05, below F_perf = 0.75)
mean episode cost   : 53.7163      (budget d = 25.0)
```

Pushing blindly into an arch **violates the safety budget by 2.1×**. That is the right
answer, and it is the first evidence that the constraint is neither vacuous nor unreachable:
a naive controller breaches it, so there is something for a policy to learn, and it breaches
it by a factor of two rather than a factor of a thousand, so the budget is in the right
range. It is also the beginning of the data needed to set `d` properly, which today is an
explicit placeholder.

Note that the first 95 mm of insertion generate **no contact at all**, and that is correct
rather than a bug: the descending aorta is straight, its lumen radius is 11 mm and the
catheter's is 0.83 mm. Contact starts at the arch. A short run therefore reports zero cost
truthfully — which is exactly how a misplaced catheter went unnoticed until the run was made
long enough (see `CHANGELOG.md`).

## Documentation

| Document | Contents |
|---|---|
| `docs/architecture.md` | Layering, layout, data flow, and what was measured rather than assumed |
| `docs/phantom_pipeline.md` | Anatomy to collider, and why `mesh_approximation_name = "none"` is the only correct answer |
| `docs/catheter_model.md` | The discrete elastic rod, the `k = EI/L` identity, and the armature at length |
| `docs/safety_cost.md` | The CMDP formulation, the thresholds and how much to trust each |
| `docs/development_plan.md` | What Phase 2 and Phase 3 need |
| `CHANGELOG.md` | A lab notebook, including the things that turned out to be wrong |

## Known limitations

Every one of these is discussed properly in the documents above.

- **The branch ostia are not cut.** The three supra-aortic trunks are rendered but cannot be
  entered, so the Phase 1 task is traversing the arch rather than cannulating a branch.
- **No torsional compliance.** Roll is transmitted rigidly from the proximal end to the tip;
  a real catheter stores torque and releases it as whip.
- **Friction is excluded from the cost.** `net_forces_w` is normal force only, so the cost
  under-reports the mechanical interaction — the wrong direction for a safety measure.
- **The perforation threshold is a proxy**, not a measurement on tissue.
- **The wall is rigid** and the anatomy is one idealised arch.
- **No self-collision**, which is what makes every contact force attributable to the wall.

## Licence

MIT. See `LICENSE`. No third-party asset is redistributed here — every asset is generated
from the parameters in `source/catheter_nav_lab/`.
