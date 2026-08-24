# The vessel phantom pipeline

How an aortic arch gets from nine numbers in a Python file to a PhysX collider, what each
stage guarantees, and which parts are known to be wrong.

## The chain

```
vessel_spec.AORTIC_ARCH          9 control points, 9 radii, 1 wall thickness
        |  Catmull-Rom, arclength resample, parallel transport
        v
centerline.Centerline            144 stations, 2 mm apart, with an orthonormal frame
        |  numpy sweep, 24 vertices per ring, inner + outer + 2 annular caps
        v
trimesh.Trimesh                  13 824 triangles, watertight, genus 1
        |  export, binary STL
        v
assets/generated/aorta_shell.stl
        |  MeshConverter, TriangleMeshPropertiesCfg, kinematic rigid body
        v
assets/generated/aorta_shell.usd exact triangle collider, 0.2 mm contact offset
        |  UsdFileCfg inside an AssetBaseCfg, one per environment
        v
/World/envs/env_*/Phantom
```

Rebuild the whole chain with:

```powershell
python .\scripts\build_phantom.py --force --headless --device cuda:0
python .\scripts\view_phantom.py  --headless --device cuda:0
```

`build_phantom.py` does all the geometry *before* launching Isaac Sim, so a generator bug
costs a second rather than a simulator startup, and exits 2 without launching the app if
the shell fails its checks.

## Measured properties

Reproduced by `tests/test_vessel_geometry.py` and `tests/test_tube_mesh.py` on every run.

| Property | Value | Why it is checked |
|---|---|---|
| Stations | 144 | |
| Centreline length | 0.2860 m | Sets the insertion range the catheter needs |
| Station spacing | 2.000 mm, uniform to <1 % | Progress must be proportional to distance travelled |
| Lumen radius | 11.0 to 15.0 mm | Physiological taper, tightest at the access point |
| Wall thickness | 2.0 mm | |
| Minimum curvature radius | 26.6 mm, at the apex | Decides whether a discretised catheter can follow the vessel |
| Minimum non-local self-clearance | 23.6 mm | The descending and ascending limbs must not touch |
| Triangles | 13 824 | Cooking budget is 40 000 |
| Watertight | yes | A leak has no defined inside, so contact normals near it are undefined |
| Euler characteristic | 0 | Correct for a tube with two annular caps: a solid torus |
| Enclosed volume | 5.0000e-5 m³ | |
| Pappus prediction | 5.0587e-5 m³, 1.16 % apart | Independent closed-form cross-check |
| Faceting sagitta | 0.128 mm at r = 15 mm | An order of magnitude below the 0.83 mm catheter radius |

## Four decisions that are not obvious

### A hollow shell, not a lumen surface

Twice the triangles, which at 13 824 costs nothing, in exchange for a closed manifold. That
buys an unambiguous winding direction, an enclosed volume that can be checked against
Pappus, and a wall that renders with its real 2 mm thickness. Without closure, none of the
mesh tests would be proofs; they would be smoke tests.

### A rotation-minimising frame, not Frenet

The Frenet normal is defined by the curvature vector. It is undefined where the curve is
locally straight and flips by 180° through an inflection point. This centreline has both:
a nearly straight descending limb, and an inflection where the arch hands over to the
ascending aorta. A Frenet frame tears the swept mesh at exactly those two places. Parallel
transport propagates the normal by the smallest rotation carrying one tangent onto the
next, so it is continuous wherever a tangent is.

### `mesh_approximation_name = "none"`, and it can only be set at conversion time

`MeshConverterCfg.mesh_collision_props` is the only place in Isaac Lab that sets the mesh
approximation. `UsdFileCfg` carries `collision_props` but has no `mesh_collision_props`
field, so the choice cannot be revised later from the spawner — it is baked into the USD.

The alternatives and why each is wrong here:

| Approximation | Verdict |
|---|---|
| `convexHull` | **Catastrophic.** The convex hull of a hollow tube is a solid lump. The lumen disappears and the catheter is trapped at spawn. |
| `convexDecomposition` | VHACD can approximate a tube, but it shaves the inner arch curvature and rounds off the branch take-offs, and costs cooking time. |
| `sdf` | Exists so that *dynamic* bodies can have non-convex collision. The phantom is kinematic, so it buys nothing, and at the default resolution of 256 over a 0.35 m bounding box the cell is 1.4 mm — coarser than the 0.83 mm catheter radius. It would be strictly worse and cost VRAM. |
| `none` (exact triangle mesh) | Correct. Legal for static and kinematic actors, which is why the phantom is kinematic rather than static. |

`view_phantom.py` reads the approximation back off the stage and fails if it is anything
but `none`, because every wrong answer here still renders correctly.

### Contact offset 0.2 mm, not the PhysX default of 20 mm

PhysX defaults a shape's contact offset to 0.02 m. The descending aorta's lumen radius is
0.011 m. At the default, every catheter link is permanently inside the contact-generation
band of the wall, the cost channel reads a constant non-zero force that means nothing, and
the contact patch budget is spent on phantom contacts.

The chosen value is bracketed rather than tuned:

- **Lower bound.** The tip advances at most `V_MAX · dt = 0.020 · 0.002 = 40 µm` per
  physics substep, so contact generation must start at least that far out. 0.2 mm is 5×.
- **Upper bound.** It must be small against the tightest lumen radius. 0.2 mm is 1.8 % of
  11 mm.

`rest_offset` is 0, so contact rests exactly on the geometric surface and the wall
clearance reported in the observation vector means what it says. PhysX requires
`contact_offset > rest_offset`, which `tests/test_catheter_spec.py` asserts.

## Known limitations

**The branch ostia are not cut.** This is the biggest one. The three supra-aortic trunks
are generated, exported and spawned, but the aortic shell has no opening where they meet
it, so a catheter cannot enter a branch. They are spawned as visual-only prims with no
collider — giving them colliders would place a wall across the arch lumen where each stub
passes through it.

The consequence for Phase 1 is a scope decision, not a bug: **the task is traversing the
arch**, descending aorta to aortic root. That is where wall contact actually happens, so it
is already the safety-relevant part of the procedure. Branch cannulation is Phase 2.

The fix is not a mesh boolean. `trimesh.boolean` needs `manifold3d`, which is absent, and
adding it would put a compiled optional dependency in the path of a test suite whose whole
point is running anywhere. The intended fix is analytic quad culling: drop the aortic quads
whose four corners all fall inside a branch cylinder, then stitch the branch's proximal
ring to the resulting hole. That is roughly fifteen lines of numpy and needs no new
dependency.

**The phantom is rigid.** Real aorta is compliant and moves with the cardiac cycle. A rigid
wall over-reports contact force, so the cost signal is conservative rather than optimistic,
which is the right direction for a safety constraint to be wrong in. Prescribed wall motion
is possible without changing the collider — the body is kinematic precisely so that door
stays open.

**The anatomy is idealised.** Nine control points, a smooth radius taper, no calcification,
no tortuosity, no aneurysm, one arch configuration out of the several that occur. The
parameterisation is the mitigation: a patient-specific centreline changes
`vessel_spec.AORTIC_ARCH` and nothing else.

**No blood.** No flow, no drag, no buoyancy beyond the neutral-density assumption baked
into the catheter's disabled gravity.
