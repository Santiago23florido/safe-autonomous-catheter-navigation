# The torsion model

How the catheter stores and transmits torque, what the Phase 1 chain got wrong about it, and
how the fix was chosen. Every number here comes from `catheter_spec.py`, from
`tests/test_torsion.py`, or from a JSON file under `results/torsion/` produced by a script
named next to it.

## What was missing

Until this revision every interior node of the chain was a **universal joint** — pitch about
+Y, then yaw about +Z — and nothing else. The shaft had no degree of freedom about its own
axis. That had two consequences. Only the first was recorded at the time.

**1. No torque storage.** A real catheter is a torsion spring a metre long. When wall
friction resists rotation, the proximal end turns and the tip does not; the shaft winds up,
and when the stored torque exceeds the friction it releases suddenly and the tip *whips*
past the intended orientation. That is the behaviour that makes cannulating a branch with a
shaped tip hard, and the chain could not do it at all.

**2. Roll was never transmitted 1:1.** The README said roll was "transmitted rigidly from the
proximal end to the tip". It was not. A universal joint is a Cardan joint, and through a bend
of angle `β` it transmits rotation non-uniformly:

```
tan(φ_out) = tan(φ_in) / cos(β)
```

Chained along the arch, the errors add. Spinning the rigid chain inside a fixed bend at the
phantom's tightest curvature (`β = 8 mm / 26.6 mm = 0.301 rad` per node):

| nodes in the bend | worst tip-spin error over a turn |
|---|---|
| 1 | 1.32° |
| 10 | 13.04° |
| 20 | 25.43° |

matching the closed form `atan(c^-1/2) − atan(c^1/2)` with `c = cos(β)^n`. The error averages
to zero over a turn — the tip keeps up on average and oscillates around the commanded roll
twice per revolution — so a short open-loop run never revealed it. It is measured in
`tests/test_torsion.py::test_the_rigid_chain_has_the_cardan_error`, against rotation matrices
built joint by joint. The simulator has not reproduced it yet: in
`scripts/torsion_arch.py` the straight tip wedges before the shaft reaches the tight part
of the arch (below).

The exact statement, which is also the key to the fix: the tip-spin error of the rigid chain
equals the sum over nodes of the **intrinsic twist of the universal joint**,

```
τ(a, b) = 2 atan2( sin(a/2) sin(b/2),  cos(a/2) cos(b/2) )   ≈ a b / 2
```

`Ry(a) Rz(b)` is not a pure bend. It is a bend *plus* a twist `τ` about the child's axis, and
`τ` vanishes only when one of the two joints is at zero — which is why a test that bends the
chain in a principal plane, like the cantilever validation, can never see it.

## How others simulate torsion

| Approach | Torsion is | Where |
|---|---|---|
| **Discrete Elastic Rods** — Bergou, Wardetzky, Robinson, Audoly & Grinspun, *ACM TOG* 27(3):63, 2008 | the angle `m_i` between an edge's material frame and the previous edge's material frame **parallel-transported** onto it; energy `Σ β m_i² / l̄_i`; the material frame treated **quasi-statically** because twist waves are much faster than bending (sec. 4.2.2, 5) | the reference formulation this model follows |
| Position/orientation-based Cosserat rods — Kugelstadt & Schömer, SCA 2016; Umetani, Schmidt & Stam, SCA 2014 | orientation constraints on quaternion frames, solved by (X)PBD with the bend-twist strain as the constraint | graphics, and the family NVIDIA's solver belongs to |
| XPBD Cosserat rods — NVIDIA Isaac for Healthcare endoluminal module | three of the six constraints per segment are bend and twist, solved globally along the instrument | the closest prior art; not usable here (Ubuntu, Isaac Sim 6, ≥ 16 GB) |
| Finite-element beams — Duriez, Cotin, Lenoir & Neumann 2006; SOFA `BeamAdapter` | a beam element's torsional degree of freedom, with geometric nonlinearity | interventional-radiology simulators |
| DER in generalised coordinates — Chen, Bretl & Pham, arXiv:2310.00911 | DER energies mapped onto a MuJoCo ball-joint chain by force-lever analysis; twist treated quasi-statically; **twist-to-bend stiffness ratio identified as its own parameter** | the direct analogue of what is done here, for ball joints |
| Rigid multibody chain with joint springs — e.g. a TU Delft guidewire model ([repository](https://repository.tudelft.nl/file/File_fa1dfb71-f335-45d9-a7ac-9373d41d22c8)) | a linear torsional spring and damper in each joint | the class the Phase 1 chain belonged to |

Two findings from this survey shaped the design. Chen *et al.* report that MuJoCo's native
cable — a joint chain whose springs act directly on joint coordinates — is inconsistent with
rod theory and shows unnatural twist-wave oscillations; the remedy is to compute the DER twist
and apply its energy. And the catheter-design literature (Carey, Fahim & Munro, *J Biomed
Mater Res B* 70B:73–81, 2004) designs braided shafts against **separate** axial, flexural and
torsional rigidity targets, so `GJ / EI` is a property of the braid, not of the polymer.

## The model

**Kinematics.** Every interior node is three coincident revolute joints, pitch `a`, yaw `b`,
then twist `t` about the child link's own axis (`catheter_urdf.py`):

```
R_node = Ry(a) Rz(b) Rx(t)
```

**The twist that carries energy is the DER twist, not the joint coordinate.** Decompose the
node rotation as swing × twist about the child axis. The swing is a rotation about an axis
perpendicular to both link tangents — exactly Bergou's discrete parallel transport — and what
remains is

```
m = t + τ(a, b)
```

`tests/test_torsion.py` verifies both halves geometrically, for 4096 random nodes across the
full ±60° bending range.

**Energy and forces.**

```
E = Σ_i [ ½ k (a_i² + b_i²)  +  ½ k_t m_i² ],     k = EI / L,   k_t = GJ / L
```

`½ k_t m²` per node is Bergou's `β m² / l̄` with `β = GJ` and `l̄ = 2L` for equal links. The
generalised forces are applied in two parts (`mechanics/torsion.py::TorsionCoupling`):

- the stiff part, `−k_t m` on each twist joint, **implicitly**: the twist joint's PD target is
  rewritten every physics step to `−τ(a, b)`, so PhysX's implicit drive `k_t (target − t)`
  equals `−k_t m` and stays unconditionally stable at `ω·dt ≈ 1`;
- the coupling, `−k_t m ∂τ/∂a` and `−k_t m ∂τ/∂b` on the bending joints, **explicitly**, as
  feed-forward efforts. It is under 2 % of the bending spring torque even at the tightest bend
  with a generous 0.05 rad of node twist, so explicit treatment is safe; without it the force
  field would not be conservative.

`test_the_applied_forces_are_the_gradient_of_one_energy` checks the sum against finite
differences of `E`.

**Why the correction is not optional.** A twist spring on the raw coordinate `t` — what a
joint chain gives you for free — would be loaded by `−τ` every time a bent shaft spins: a
cogging torque of up to `k_t β² / 4 = 6.8e-4 N·m` per node at the tightest bend, phase-locked
to the roll angle. That is ten times the friction torque of one wall contact at the measured
Phase 1 peak force (`0.5 × 0.145 N × 0.83 mm ≈ 6e-5 N·m`), i.e. larger than the signal the
twist exists to resolve. It is kept as an ablation (`twist_coupling = False`), not as a model.

## Parameters

| Quantity | Value | Source |
|---|---|---|
| Polar moment `J = π(d_o⁴ − d_i⁴)/32` | 6.7232e-13 m⁴ | annulus, exactly `2I` |
| Poisson ratio `ν` | 0.4 | thermoplastic shaft polymers, 0.35–0.45 |
| `GJ = E J / (2(1 + ν)) = EI / (1 + ν)` | **2.4011e-4 N·m²** | isotropic estimate; see below |
| `GJ / EI` | 0.714 | |
| Twist stiffness `k_t = GJ / L` | **3.0014e-2 N·m/rad** | DER, per node |
| Link polar inertia | 1.3e-11 kg·m² | bare twist mode at `ω·dt = 96` |
| Twist armature | **1.21e-7 kg·m²** | smallest with `ω·dt ≤ 1`: `ω·dt = 0.996` |
| Twist damping | 2.4107e-4 N·m·s/rad | `ζ = 2`; slow root 7.49 ms < 8 ms control period |
| Twist limit | ±π/2 per node | never binds; see `catheter_urdf.TWIST_LIMIT` |
| Discretisation | `(N − 1)/N = 0.975` | 2.5 % stiff under an end torque |
| Static tip twist at 1e-4 N·m | 0.1299 rad | `T L / GJ · (N − 1)/N` |
| Bodies / DOF | 120 / 119 | 81 / 80 for the rigid ablation |

**The weakest number is `GJ / EI`.** It is an isotropic estimate of a braided composite. No
measured `GJ` for a 5 Fr braided diagnostic catheter could be obtained for this revision: the
two primary sources that report the rigidities of commercial catheters (Carey's 2003 thesis
and the 2004 paper) were not accessible, and the bench data that were found report torsional
stiffness per degree without the sample length needed to convert it. The ratio is therefore
exposed as `CatheterSpec.poisson_ratio`, and every windup the model predicts scales as
`1 / GJ`. A measured ratio — Chen *et al.* identify it with a single twisting test — should
replace it before any claim depends on the absolute windup.

**The armature costs transient fidelity, not static fidelity.** Physically, a torsional wave
crosses the shaft in well under a millisecond, so the twist distribution is quasi-static at
the 8 ms control period — Bergou's postulate. The armature makes the solver reproduce that
quasi-static state within one control step rather than resolve a 7.6 kHz mode it could not
integrate. `scripts/validate_torsion.py` sweeps it to show the static answer no longer
depends on it.

## Validation

### Offline (no simulator)

`tests/test_torsion.py` and the torsion sections of `tests/test_catheter_spec.py` and
`tests/test_catheter_urdf.py` — run with `python -m pytest -q`.

### In the simulator

Run on 2026-12-06 from commit `ac10eca` on the RTX 4070 Laptop (8 GB), one script at a time.
Each record under `results/torsion/` carries the commit, the time and every number quoted
here.

**The asset** (`view_catheter.py`; `view_catheter_5f.json`, `view_catheter_5f_rigid.json`).
120 bodies and 119 DOF, against 81 and 80 for the rigid chain. All 39 twist joints arrive at
PhysX with stiffness 3.0014e-2 N·m/rad, damping 2.4107e-4 N·m·s/rad and armature
1.21e-7 kg·m², exactly as set, and the shaft settles straight and untwisted.

**A. The joint convention** (`validate_torsion.py`; `validate_torsion.json`). Every node is
set to a random bend within ±0.3 rad and a random twist within ±0.2 rad, then read back from
PhysX's link poses. The relative rotation of every pair of links matches `Ry(a) Rz(b) Rx(t)`
to `1 − |⟨q, q̂⟩| = 1.8e-7`, and the rod twist from the poses matches `t + τ(a, b)` to
5.2e-7 rad. The importer did not flip a sign or permute an axis.

**B. Static torsion** (same record). A 1e-4 N·m axial torque on the tip of the straight
shaft, 2000 physics steps (4 s) to settle, against `T L / GJ · (N − 1)/N = 0.12994 rad`:

| twist armature (kg·m²) | tip twist | vs theory | largest bend it caused |
|---|---|---|---|
| 0 | diverged (joint sum ≈ 3e11 rad) | — | — |
| 1.21e-8 | 0.13620 rad | +4.82 % | 2.3e-8 rad |
| **1.21e-7** | **0.13015 rad** | **+0.16 %** | 1.7e-9 rad |
| 1.21e-6 | 0.12993 rad | −0.005 % | 1.7e-9 rad |

The configured armature is past the knee: ten times more changes the answer by 0.17 %.
Without armature the twist mode is unresolvable (`ω·dt = 96`) and the chain blows up — the
same behaviour as bending, only more violent. At the configured value the twist read from
the joints and from the link poses agree to 8e-8 rad, the node twists are uniform to
1.0e-5 rad as an end torque requires, and the torque bends the straight shaft by 1.7e-9 rad,
i.e. not at all.

One observation is not understood yet. The roll joint is not locked in this experiment, and
the torque also turns the whole shaft against the proximal roll drive, by far more than the
drive's damping predicts and by an amount that falls as the twist armature grows (67.8, 7.96
and 0.82 rad over the settle, smallest armature to largest). The twist is measured between
the first and last links, so the creep does not enter it.

**C. Rolling in the arch** (`torsion_arch.py`; `arch_catheter_5f.json`,
`arch_catheter_5f_uncoupled.json`, `arch_catheter_5f_rigid.json`). Insert towards 0.24 m,
settle, command two turns of proximal roll at 1 rev/s (250 control steps), then hold for 1 s
(125 steps). The tip's spin about its own axis is measured from link poses, and the lag
between tip and proximal end is decomposed as

```
tip spin − proximal roll  =  Σ m  +  G
```

where `Σ m` is the elastic twist stored in the shaft and `G` is the geometric phase: how far
the base frame, parallel-transported to the tip, turns relative to the base itself because
the centreline moves while the shaft rolls. The identity is exact; in all three runs it
closes to 2e-5 rad, the twist from the joints matches the twist from the poses to
1.5e-5 rad, and the base's spin matches the roll joint to 7e-6 rad.

| | DER twist (the model) | spring on the raw coordinate | rigid chain |
|---|---|---|---|
| insertion reached | 0.162 m, stalled | 0.162 m, stalled | 0.162 m, stalled |
| proximal roll delivered (12.57 rad commanded) | 8.48 rad | 8.48 rad | 9.40 rad |
| tip spin | 8.43 rad | 8.44 rad | 9.38 rad |
| transmission (tip / proximal) | 0.9938 | 0.9942 | 0.9982 |
| lag while rolling, mean ± half ripple | −0.046 ± 0.016 rad | −0.043 ± 0.018 rad | −0.013 ± 0.009 rad |
| lag at the stop: elastic twist `Σ m` | −0.0338 rad | −0.0296 rad | +0.0032 rad |
| lag at the stop: geometric phase `G` | −0.0191 rad | −0.0193 rad | −0.0200 rad |
| twist released during the 1 s hold | 0.0297 rad | 0.0305 rad | 0.0011 rad |
| twist left after the hold | −0.0042 rad | +0.0009 rad | +0.0043 rad |
| peak stored twist energy | 6.0e-7 J | 6.9e-7 J | 0 |
| peak wall force while rolling | 0.093 N | 0.093 N | 0.093 N |

What this shows:

- **The shaft stores torque and gives it back.** Rolling against the wall winds the
  compliant shaft up by 0.034 rad (1.9°), and the hold releases 0.030 rad of it within a
  second. The rigid chain's `Σ m` is the kinematic twist `Σ τ(a, b)` of its universal
  joints, which no spring carries: it neither stores energy nor releases it.
- **Not all of the lag is twist.** A geometric phase of −0.019 to −0.020 rad appears in all
  three runs, the rigid one included, because the bent shape precesses as the shaft rolls
  against the wall. Reading the whole lag as windup would overstate the windup by about
  half.
- **The DER coupling barely matters here, and that is a limit of the test, not a result
  about the model.** The shaft is wedged at the entrance of the arch, so it is barely bent:
  the rigid chain's `Σ τ` reached about 3e-3 rad in total, where the tight part of the arch
  gives `β²/4 = 0.023 rad` at every node. The cogging the coupling removes and the Cardan
  error of the rigid chain both live in that tight bend, which this run never reached. Both
  rest on the offline tests for now.

Two limits of the apparatus showed up and are recorded rather than tuned away:

- *The straight tip wedges.* With `μ = 0.5`, insertion stalls at 0.162 m in all three runs
  (0.164 m in the four-environment smoke run), at the entrance of the arch. Getting deeper
  needs either a shaped tip or a controller that rolls while it advances.
- *The proximal roll drive saturates.* It is a velocity drive limited to 0.05 N·m, and
  against a wedged shaft it delivered 4.24 rad/s (4.70 rad/s for the rigid chain) of the
  6.28 rad/s commanded. After the stop the proximal end drifted back 0.27–0.28 rad in all
  three runs, the rigid one included, so the drift comes from the drive and the contact,
  not from stored twist; its cause has not been isolated.

One measurement method was found wanting and replaced. Integrating the tip's angular
velocity, sampled once per 8 ms control step, drifted 0.07–0.20 rad from the spin read off
the link poses over the run — as large as the effect being measured. The script still
reports it, for comparison only.

**D. The environment** (`smoke_env.py`; `smoke_catheter_5f.json`,
`smoke_catheter_5f_rigid.json`). 1400 control steps at full insertion in four environments,
every check passing on both variants: peak wall force 0.1449 N (0.1448 N rigid), mean
episode cost 53.24 against a budget of 25 (53.67 rigid). The twist diagnostics are present
and finite; the peak windup under pure insertion is 2.2e-3 rad. The twist joints cost
speed: 4.6 control steps/s against 10.2 for the rigid chain, and in the single-environment
arch runs 5.1 steps/s with the coupling, 8.9 without it and 10.5 for the rigid chain. These
are wall-clock times on a laptop, one run each, so the ratios are indicative only; they
point at the coupling, applied from Python at every physics step, as the larger share of
the cost.

## What this model does and does not capture

**Captured.** Torque storage and release; windup proportional to `L / GJ`; 1:1 mean
transmission with no ripple when no torque is stored; geometric bend-twist coupling, both
through the rigid-body mechanics of the chain (a twisting moment along one link is a bending
moment in its neighbour) and through the explicit `∂τ` terms.

**Not captured, deliberately.** Torsional wave dynamics — the material frame is
quasi-static by construction, as in DER.

**Not captured yet.**

- *A shaped tip.* The tip is straight and isotropic, so its roll is geometrically invisible:
  rotating it changes nothing about where it points. Torsion therefore matters today through
  friction, windup and whip, and will matter fully once a pre-shaped tip (a non-zero bending
  rest pose over the distal links) is added — which is also when the tip's roll must enter the
  observation. The observation layout is unchanged by this revision.
- *A measured `GJ / EI`*, above.
- *A calibrated friction coefficient.* The catheter-wall contact uses Isaac Lab's default
  material, `μ_s = μ_d = 0.5`. Wet hydrophilic coatings are far lower. Windup scales with `μ`,
  so the measured windup is an upper-range figure.
- *Length.* The shaft is 0.32 m, sized to the phantom. A real catheter is about a metre, and
  windup scales with the twisted length, so a real shaft winds up roughly three times more
  under the same friction.
