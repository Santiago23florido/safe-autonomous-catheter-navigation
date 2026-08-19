# Safe Autonomous Catheter Navigation

An Isaac Lab research environment for **safe** autonomous endovascular navigation: a
flexible catheter advanced through a vascular phantom, where wall-contact force is
treated as a *constraint* rather than as another term in the reward.

The problem framing is a **constrained Markov decision process (CMDP)**. The environment
emits a cost signal that is kept structurally separate from the reward, so that a
Lagrangian policy-optimisation method can enforce an explicit safety budget instead of
trading safety off against progress at a hand-tuned exchange rate.

## Phase 1 — environment construction (current)

Phase 1 builds the simulated world and the measurement apparatus. It deliberately
contains **no reinforcement learning**: no reward shaping, no policy network, no
optimiser, no Lagrange multiplier update, no checkpoints. `_get_rewards()` returns zeros
by construction, and `tests/test_phase_scope.py` enforces that boundary mechanically.

What Phase 1 delivers:

| Component | Status |
|---|---|
| Parametric aortic-arch centreline and vessel phantom | planned |
| Watertight swept vessel shell, exact triangle-mesh collider | planned |
| Serial-link catheter articulation with derived bending stiffness | planned |
| Contact sensing on every catheter link | planned |
| `DirectRLEnv` with a cost channel separate from the reward | planned |
| Offline test suite that runs with no simulator | planned |

This table is updated as each piece lands and is verified.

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
built on an XPBD Cosserat-rod solver and a fluoroscopy renderer. It is the reference this
project is modelled on conceptually, but **none of its code is reused here**: it requires
Ubuntu 22.04/24.04, Isaac Sim 6.0.1 and 16 GB of VRAM minimum. This project targets the
hardware in the table above, so the catheter is modelled as a serial-link articulation in
stock Isaac Lab. `docs/development_plan.md` records what it would take to converge.

## Setup

```powershell
& "$env:USERPROFILE\miniconda3\shell\condabin\conda-hook.ps1"
conda activate env_isaaclab
python -m pip install -e .\source\catheter_nav_lab
```

## Tests

The whole suite runs **without a simulator** — that is a design constraint, not a
convenience. See `docs/architecture.md` for the three-tier import layering that makes it
possible.

```powershell
python -m pytest -q
```

## Licence

MIT. See `LICENSE`.
