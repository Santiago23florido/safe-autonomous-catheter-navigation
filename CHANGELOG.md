# Changelog

This file is a lab notebook, not a release log. Newest first. Failed approaches and
measurements that came out worse than predicted are recorded rather than quietly dropped,
because in a research repository the negative result is often the reusable part.

## Unreleased

### Phase 1 — environment construction

- Scaffolded the repository: thin root `pyproject.toml` (pytest + ruff only), `scripts/`,
  `docs/`, `configs/`, `tests/`, and one installable extension package under
  `source/catheter_nav_lab/`.
- Fixed the target environment as Isaac Lab 2.3.2 / Isaac Sim 5.1.0 on Windows.

  Rejected alternative, and why: NVIDIA's Isaac for Healthcare endoluminal workflow is the
  closest thing to prior art, but it requires Ubuntu 22.04/24.04, Isaac Sim 6.0.1 and a
  16 GB GPU (48 GB recommended). The development machine is Windows 11 with an 8 GB
  RTX 4070 Laptop, so not a single line of it is reusable. Reproducing its XPBD Cosserat
  rod in Warp is feasible in principle — Warp 1.14 is installed and does run on Windows —
  but a custom solver does not plug into `Articulation`, `ContactSensor` or any of the
  scene-cloning machinery, so it would cost the whole Isaac Lab integration for a
  fidelity gain that Phase 1 cannot yet measure. Deferred, not discarded.
