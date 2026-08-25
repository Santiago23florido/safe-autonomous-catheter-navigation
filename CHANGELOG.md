# Changelog

This file is a lab notebook, not a release log. Newest first. Failed approaches and
measurements that came out worse than predicted are recorded rather than quietly dropped,
because in a research repository the negative result is often the reusable part.

## Unreleased

### Phase 1 — environment construction

- Built the vascular phantom end to end: parametric anatomy, Catmull-Rom centreline with
  a parallel-transport frame, numpy sweep into a watertight shell, STL export, and USD
  conversion with an exact triangle-mesh collider.

  Measured: 144 stations at 2.000 mm, centreline 0.2860 m, minimum curvature radius
  26.6 mm at the arch apex, 13 824 triangles, watertight, Euler characteristic 0, enclosed
  volume 5.0000e-5 m³ against a Pappus prediction of 5.0587e-5 m³ (1.16 % apart). In the
  simulator the stage comes back Z-up with its bounding box max at z = 0.1559 m, which is
  the arch apex control point at 0.140 plus its 0.014 lumen radius plus the 0.002 wall —
  exactly the prediction, to four decimals.

- **Bug found and fixed: four assets, one `Props/instanceable_meshes.usd`.** The first
  build passed every mesh check and then reported a world bounding box of ±3.4e38, the
  float maximum, which is what USD returns for an empty range.

  Cause: `MeshConverter` with `make_instanceable=True` writes the geometry to a path fixed
  relative to `usd_dir` — `Props/instanceable_meshes.usd`. All four conversions shared one
  output directory, so each overwrote the previous one's geometry, and the aorta's stage
  ended up referencing a prim path that only existed in a file the branches had since
  replaced. The tell was in the file sizes: `aorta_shell.usd` was 999 KB but the
  instanceable file it pointed at was 169 KB, the size of a 2 304-triangle branch rather
  than the 13 824-triangle aorta.

  This is worth recording because the failure is silent in every way that matters. The
  stages load, USD emits one warning among hundreds of startup lines, and the phantom is
  simply not there. Fix: every asset gets its own `usd_dir`. The bounding-box assertion in
  `build_phantom.py` exists because of this and stays.

- Second silent failure, same session: `stage.Traverse()` reported the phantom as having
  no collider at all. The default traversal predicate does not descend into instance
  proxies, and `make_instanceable=True` puts the geometry behind exactly that. With
  `Usd.TraverseInstanceProxies` the collider appears at `/World/Phantom/geometry/mesh`
  with `approximation = 'none'` — an exact triangle mesh, which is the one answer that
  keeps the lumen open. Both of the day's bugs came from instanceability; neither raised.

- `trimesh.creation.sweep_polygon` turned out to be unusable: it needs a `shapely` polygon
  and a triangulator, and `shapely`, `mapbox_earcut`, `triangle` and `manifold3d` are all
  absent from `env_isaaclab`. The sweep is hand-written in numpy instead. The knock-on cost
  is that `trimesh.boolean` is also unavailable, so the branch ostia cannot be cut into the
  aortic shell — recorded as a scope limitation in `docs/phantom_pipeline.md`, with
  analytic quad culling as the intended Phase 2 fix.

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
