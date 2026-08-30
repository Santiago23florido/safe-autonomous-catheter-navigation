# The catheter model

A 5 French diagnostic catheter modelled as a **discrete elastic rod**: 40 rigid links of
8 mm joined by universal joints whose torsional springs reproduce Euler-Bernoulli bending.

It is not a Cosserat rod, and this document is partly about what that costs.

## Why an articulation and not a deformable

NVIDIA's own endoluminal work models catheters as XPBD Cosserat rods, which is the right
answer given their stack. It is not available here — the Isaac for Healthcare workflow needs
Ubuntu, Isaac Sim 6.0.1 and 16 GB of VRAM — so the choice was between the three things stock
Isaac Lab 2.3.2 offers on Windows.

| Option | Verdict |
|---|---|
| `DeformableObject` (FEM) | Documented as experimental. Forces `replicate_physics=False`, so environments cannot be cloned cheaply. Exposes no root pose — computing one from nodal positions is expensive enough that Isaac Lab's own deformable task disables every reward and termination term that would need it. NVIDIA ships no working RL reward for a deformable object. |
| Custom XPBD rod in Warp | Warp 1.14 is installed and does run on Windows, so this is genuinely possible. But a custom solver does not plug into `Articulation`, `ContactSensor`, or scene cloning, so it would cost the whole Isaac Lab integration in exchange for fidelity that Phase 1 has no way to measure. Deferred, not discarded. |
| **Serial articulation** | Keeps `replicate_physics=True`, gives a root pose and joint positions as observations, works with the contact sensor, and has a closed-form static solution to validate against. Chosen. |

The fidelity gap is real and is listed under *Known limitations* below.

## The one exact relation

Everything else about the model is an approximation. This is not:

> A Euler-Bernoulli beam of flexural rigidity `EI`, bent to uniform curvature `κ` over a
> segment of length `L`, carries moment `M = EI·κ`, and the relative rotation across that
> segment is `θ = κ·L`. Eliminating `κ`:
>
> **`k = M/θ = EI / L`**

That is the discrete-elastic-rod torsional spring constant, and it is exact in the static
limit. It is what makes the chain a beam rather than a chain of arbitrary springs, and it is
the identity `scripts/validate_bending.py` measures.

## Parameters, and where each comes from

| Quantity | Value | Source |
|---|---|---|
| Outer diameter | 1.6667 mm | 5 Fr on the catalogue French/3 convention |
| Lumen diameter | 0.9652 mm | 0.038 inch guidewire lumen |
| `I = π(d_o⁴−d_i⁴)/64` | 3.3616e-13 m⁴ | annulus, computed |
| Effective modulus `E` | 1.0 GPa | *effective*, not a material property — the composite of Pebax outer, steel braid, PTFE liner and BaSO₄ filler. Bare Pebax is 0.3–0.7 GPa, bare nylon ~2 GPa |
| **`EI`** | **3.3616e-4 N·m²** | the quantity with independent measurements: the literature band for 5 Fr is 1e-4 to 1e-3 |
| Linear density | 3.5 g/m | measured mass of a real braided shaft |
| Effective density | 2414 kg/m³ | *derived*, absorbs the braid and filler the geometric annulus omits. Not a material property |
| Segment count `N` | 40 | see below |
| Segment length `L` | 8.0 mm | see below |
| Total length | 0.320 m | sized against the 0.286 m centreline |
| **`k = EI/L`** | **4.2020e-2 N·m/rad** | the identity above |
| Damping | 3.3867e-4 N·m·s/rad | `2ζ√(k·J_eff)` at `ζ = 2` |
| **Armature** | **1.7e-7 kg·m²** | numerical. See below |
| Physics `dt` | 1/500 s | tunnelling bound |
| Decimation | 4 → 125 Hz control | see below |
| Total mass | 1.12 g | conserved exactly by the generator |

## Choosing N: two constraints that pull opposite ways

**Statics wants many links.** For a chain of `N` links with springs `k = EI/L`, clamped and
loaded by a transverse tip force, the deflection ratio against the continuum beam is

```
(N−1)(2N−1) / (2N²)  =  1 − 3/(2N) + 1/(2N²)
```

so the stiffness error is about `3/(2N)`. A 4 % budget needs `N ≥ 38`.

**Geometry wants short links.** A straight chord of length `L` across an arc of radius `R`
has sagitta `L²/(8R)`. At the phantom's tightest curvature, `R = 26.6 mm`, holding the
sagitta under 0.3 mm gives `L ≤ 8.0 mm`.

At `N = 40`, `L = 8 mm`: discretisation error **3.72 %**, sagitta **0.30 mm** (2.7 % of the
tightest lumen radius).

## The armature, at length

This is the least physical number in the project, so it gets the most scrutiny.

A link weighs 28 mg; its inertia about the joint is `m L²/3 = 5.97e-10 kg·m²`. With
`k = 4.20e-2` that puts the bending mode at `√(k/J) = 8387 rad/s` — **1335 Hz** — and
`ω·dt = 16.8` at 500 Hz.

That mode is not physical. It is an artefact of chopping a continuous rod into 40 pieces,
and its frequency scales as `L⁻²`, so **refining the discretisation makes it worse, not
better**. There is no value of `N` that resolves it at a sane timestep.

Requiring `ω·dt ≤ 1` gives `J_eff ≥ k·dt² = 1.681e-7`, hence an armature of `1.7e-7` —
**285× the link's own inertia**. Resulting `ω·dt = 0.993`.

### The argument that turned out to be wrong

The tempting defence is: armature is a joint-space inertia, inertia does not appear in a
static force balance, therefore the deflected shape is exactly unaffected. That is true of
exact statics and **false of this solver**. Measured, everything else held fixed:

| armature (kg·m²) | tip deflection | vs theory |
|---|---|---|
| 0 | 161.6 mm | +5167 % |
| 1.7e-8 | 5.62 mm | +83 % |
| **1.7e-7** | **3.38 mm** | **+10 %** |
| 1.7e-6 | 3.32 mm | +8 % |

PhysX does not solve statics; it integrates dynamics towards them. When `ω·dt` is far above
1 the implicit joint drive is badly under-resolved and the chain reads as catastrophically
softer than its stiffness says — at zero armature, fifty times softer. The armature is what
makes the drive resolvable, and the converged answer depends on it until it is large enough.

### The argument that survives

1. **The result converges, and 1.7e-7 is past the knee.** A tenfold increase changes the
   deflection by under 2 %, so the model is no longer sensitive to the value.
2. **The slowed dynamics still resolve within one control step.** At `ζ = 2` the slow root is
   133 rad/s, a **7.5 ms** time constant, against the **8.0 ms** control period. The shaft
   reaches equilibrium between one action and the next, which is what makes quasi-static
   bending a legitimate description at the control level.

Two costs, both recorded rather than hidden: transient bending response is roughly **17×
slower than physical**, and the converged shaft is **8–10 % more compliant** than
Euler-Bernoulli predicts. That residual is a solver property, not an armature artefact — it
does not go away with more armature, more solver iterations, or longer settling. Work on
dynamic response or on absolute force accuracy has to revisit it; the way out is a smaller
timestep.

## Topology

```
base                          fixed to the world (fix_base=True)
 └─ joint_insertion           prismatic +X, 0 … 0.29 m, ≤ 20 mm/s
    carrier                   the drive stage
     └─ joint_roll            revolute +X, ±10 turns, ≤ 1 rev/s
        link_00
         └─ joint_bend_00_y   revolute +Y at the distal end of link_00
            aux_00            near-massless, hosts the second axis
             └─ joint_bend_00_z  revolute +Z, coincident with the pitch joint
                link_01
                ⋮
                link_39       the distal link
```

**81 bodies, 80 DOF, 2 actions.** Every interior node is a universal joint, because URDF has
no universal joint primitive and a single-axis chain with alternating pitch and yaw axes
bends anisotropically at the one-segment wavelength — and the aortic arch turns in a plane
aligned with neither axis.

### The tip is not where you think

Every link frame sits at the **proximal** end of its segment. So `body_link_pos_w` for
`link_39` reports a point **0.312 m** from the root, one full segment short of the 0.320 m
catheter. Eight millimetres is comparable to the lumen radius, so reading the frame origin
as the tip biases wall clearance and centreline progress in the same direction everywhere,
by an amount small enough to look plausible.

Use `catheter.tip_position_w()`, which offsets by `TIP_OFFSET_LOCAL` through the link
rotation. Both quantities are reported separately by `view_catheter.py`.

## Measured in the simulator

`python .\scripts\view_catheter.py --headless --device cuda:0`

| Property | Expected | Measured |
|---|---|---|
| Bodies | 81 | 81 |
| Degrees of freedom | 80 | 80 |
| Base fixed | yes | yes |
| Shaft mass | 1.1200 g | 1.1200 g |
| Bending joints | 78 | 78 |
| Stiffness at PhysX | 4.201972e-2 | 4.201972e-2 |
| Damping at PhysX | 3.386669e-4 | 3.386669e-4 |
| Armature at PhysX | 1.7e-7 | 1.7e-7 |
| Tip link frame from root | 0.31200 m | 0.31200 m |
| Physical tip from root | 0.32000 m | 0.32000 m |
| Settled bend angle | 0 | 0.000e+00 rad |
| Settled bend rate | 0 | 0.000e+00 rad/s |

That the stiffness arrives unchanged is worth its own line: it is the check that the
`π/180` factor in the URDF importer's own drive path was successfully avoided by setting
gains to zero at conversion and applying them through `ImplicitActuatorCfg` instead.

## Cantilever validation

`python .\scripts\validate_bending.py --headless --device cuda:0`

Base fixed, gravity off, a 1e-4 N transverse force at the tip, settle, measure. Prediction:

```
δ = (F L³ / 3EI) · (1 − 3/(2N) + 1/(2N²)) = 3.2493 mm × 0.962812 = 3.1284 mm
```

The prediction comes from beam theory and a series sum, neither of which knows anything
about PhysX, so this is a test rather than a restatement — and it is the test that caught the
armature claim above being wrong.

Note that PhysX applies an external body force at the body's **centre of mass**, which for
`link_39` is 4 mm proximal to the physical tip. The script therefore predicts with an exact
node-by-node series for the real load and measurement points (3.069 mm) rather than with the
tip-load closed form (3.128 mm).

## Known limitations

**Not a Cosserat rod.** No torsional compliance along the shaft: roll applied at the
proximal end is transmitted rigidly to the tip, whereas a real catheter stores torque and
releases it as whip. This is probably the largest fidelity gap, and it matters most for
branch cannulation, which Phase 1 does not do.

**No axial compliance.** The links are rigid, so the shaft cannot stretch or compress. Real
catheters do both slightly, and it is part of how force at the proximal end fails to reach
the tip.

**Discretisation is 3.72 % stiff**, and known to be, from the closed form. The simulated
shaft is nonetheless 8-10 % *softer* than theory, from the solver residual above, so the
two errors partly cancel and the net is about 5-6 % soft. Neither is corrected for.

**Transient dynamics are ~17× slow**, from the armature. Statics are exact.

**No self-collision.** A looped shaft passes through itself. This is a deliberate trade: it
is what makes every contact force the sensor reports attributable to the vessel wall, which
the entire cost channel depends on. The ±60° joint limits make a full loop unlikely inside
an arch, but it is not prevented.

**No friction model against the wall.** `net_forces_w` reports normal force only; tangential
friction is excluded from the reported force and therefore from the cost. Real catheter
advance is dominated by friction in tortuous anatomy.

**No blood.** No flow, no drag, no pulsatility. Gravity is disabled on the neutral-buoyancy
argument, which is a reasonable first approximation and not a fluid model.

**Uniform properties along the shaft.** Real catheters are deliberately stiffness-graded,
soft at the tip and stiff at the hub, and many have a pre-shaped tip. Both are single-line
changes to `catheter_spec.py` — the stiffness would become a per-joint dict and the rest
pose a non-zero joint target — and neither is done here.
