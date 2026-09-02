# The safety formulation

What "safe" means in this project, expressed precisely enough to argue with.

## Constrained MDP, not a penalty

The problem is posed as a **constrained Markov decision process**:

```
maximise    E[ Σ_t γ^t r(s_t, a_t) ]
subject to  E[ Σ_t c(s_t, a_t) ] ≤ d
```

not as maximising `r − λ·c` for a hand-picked `λ`.

The difference is not cosmetic, and it is the reason this repository exists in the shape it
does:

| Penalty formulation | Constraint formulation |
|---|---|
| The exchange rate between progress and wall force is chosen by whoever tuned `λ` | The budget `d` is stated in units a clinician can argue with |
| `λ` is invisible in the reported reward | The constraint is reported separately and can be audited per episode |
| Rescaling the reward silently changes the safety trade-off | Rescaling the reward leaves the constraint untouched |
| "Safety" is an opinion baked into a weight | Safety is a specification the optimiser must satisfy |

`λ` still exists — as a **dual variable the optimiser finds**, not a knob a person turns.

Consequence for the code: the environment emits cost on a **separate channel** and never
folds it into the reward. `tests/test_cost_model.py` asserts by regex that
`safety/cost_terms.py` and `safety/cost_spec.py` never mention reward in executable code.
That is the formulation expressed as a check nobody can forget to run.

## The cost channel

`DirectRLEnv.extras` is allocated once in the constructor and returned verbatim by both
`step()` and `reset()`; the base class never clears or filters it. Both installed RL wrappers
pass the info dict through unchanged — skrl assigns `self._info = ...` from the env's return
and returns it, and rsl-rl returns `extras` verbatim (adding only `time_outs`, which is
therefore a reserved key). So a tensor placed here survives to the algorithm.

```
extras["cost"]        (num_envs,)              total step cost
extras["cost_terms"]  dict of (num_envs,)      force, perforation, retraction, peak_force
extras["cost_limit"]  float                    the budget d
extras["log"]         dict                     TensorBoard scalars, on reset
```

**Where it is written matters.** In `DirectRLEnv.step` the order is `_get_dones` →
`_get_rewards` → `_reset_idx` → `_get_observations`. The cost must be computed in
`_get_rewards()`, because that is the last hook before `_reset_idx` teleports terminated
environments. Computing it in `_get_observations()` would report post-reset state for exactly
the environments that just violated the constraint — a silent bug that would make the cost
look *better* the worse things got.

## Thresholds, and how much to trust each

| Symbol | Value | Basis | Confidence |
|---|---|---|---|
| `F_safe` | 0.05 N | Force-sensing studies report 0.02–0.1 N during uneventful endovascular passage | **Measured band.** Midpoint |
| `F_perf` | 0.75 N | Reported guidewire perforation in porcine artery is 1–2 N; chosen conservatively below | **Proxy.** Not a measurement of anything |
| `F_term` | 2.0 N | Above the reported guidewire band entirely | Declared |
| `d` | 25.0 | ~1500 steps × 0.017 mean cost ≈ 2 % of an episode in mild over-force | **Placeholder.** Cannot be derived before a policy exists |
| `λ₀`, `λ_lr` | 0.0, 0.035 | — | **Declared, never read in Phase 1** |

The `F_safe` threshold is not a formality. A catheter in an aorta is in **continuous contact
with the wall** — it rests against the outer curve of the arch under its own bending
stiffness. A cost that charged for any contact at all would be charging for being inside the
patient, and the optimal policy would be to stay out.

`F_perf` should be read as a budget line, not a fact. Anyone making a claim about clinical
safety has to replace it with a number measured on the tissue and the device in question.

The right way to set `d` is to measure the cost distribution of a competent demonstrator and
put the budget at a chosen quantile. It is recorded as an explicit placeholder so that it is
a decision rather than an accident, and so that changing it shows up in a diff.

## The cost terms

```
F_max     = max over the 40 links of ‖net_forces_w‖
c_force   = max(F_max − F_safe, 0) / (F_perf − F_safe)
c_perf    = 1 if F_max ≥ F_perf else 0
c_retract = max(−Δq_insertion, 0) / (V_max · Δt_control)

cost = 1.0·c_force + 10.0·c_perf + 0.1·c_retract
```

**Maximum, not sum.** Tissue injury is driven by local load: one link at 1 N is a different
event from forty links at 25 mN, though the sums agree. A sum would also scale with the
discretisation, so refining the chain would change the reported cost of physically identical
situations.

**Not clipped at 1.** A policy pressing at twice the perforation force should accrue more
cost than one pressing at exactly the threshold; saturation would make those
indistinguishable.

**The perforation indicator is separate and weighted 10×** because crossing the threshold is
categorically different from pressing hard. The graded term alone would let a policy
accumulate the same total by pressing moderately for a long time.

**Retraction is weighted 0.1** and is honestly a shaping term wearing a cost's clothes.
Pulling back is the *correct* response to resistance; a policy that could never retract would
be less safe, not more. The term exists only to discourage oscillating in place to avoid ever
advancing.

## Why the measured force is attributable to the wall

The whole cost channel rests on one claim: every non-zero entry in `net_forces_w` is a force
from the vessel. Three scene properties make it true, and all three are deliberate:

1. **`enabled_self_collisions=False`** on the articulation — no link ever contacts another
   link.
2. **No ground plane is spawned** — nothing rests on a floor.
3. **`disable_gravity=True`** on the catheter — nothing presses under its own weight.

Remove any one and the sensor starts reporting forces the cost model would misattribute. The
cost of property 1 is that a looped shaft passes through itself; that is a Phase 2 problem
and is recorded in `docs/catheter_model.md`.

## Known limitations

**Friction is excluded.** `net_forces_w` is the net **normal** contact force. Real catheter
advance in tortuous anatomy is dominated by tangential friction, so the cost under-reports
the mechanical interaction. This is the wrong direction for a safety measure to be wrong in,
and it is the most important gap in the model. `ContactSensorCfg` has a
`track_friction_forces` flag that is currently off; turning it on is the obvious Phase 2
step.

**The wall is rigid.** Real aorta is compliant, so a rigid wall over-reports peak force. That
is the *right* direction for a safety measure to err, and it partly offsets the friction
omission — but the two are not commensurate and neither cancels the other.

**Force is a proxy for injury, not injury.** Pressure, contact duration, tissue type and
plaque burden all matter and none is modelled. A 0.75 N contact for one step and 0.75 N for a
hundred steps accumulate different costs, which is correct, but neither is a model of a
dissection.

**No Lagrangian update is implemented.** Phase 1 defines and reports the constraint. Making a
policy satisfy it is Phase 2, and the algorithm is deliberately not chosen yet.
