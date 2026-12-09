# Model notes, calibration sources and the limits of what this study can claim

## 1. What is physics and what is assumption

The simulator has two kinds of output and they do **not** carry the same
evidential weight.

**(a) Mass-balance quantities — ODE consequences.** Viable and non-viable cell
density, glucose, glutamine, lactate, ammonium, mAb titre, volumetric
productivity, permeate flux, transmembrane pressure, sieving coefficient and
filter life. These follow from conservation of mass and from rate laws of a form
used throughout the CHO modelling literature. Comparative statements about these
(controller A deviates less than controller B) are statements about the model's
dynamics and are the primary results of this study.

**(b) CQA surrogates — literature-informed correlations.** Galactosylation (%)
and high-molecular-weight species (% HMW). These are **not** mechanistic
glycosylation or aggregation models. They are smooth, bounded, monotone response
surfaces that map the simulated culture environment onto a quality attribute,
with sensitivities chosen so the nominal operating point sits inside the
specification window and documented faults can drive it out.

**This matters for interpretation.** The agent's reward includes the CQA
surrogates, so the agent is optimising correlations that were written into the
simulator. A claim of the form "the controller holds glycosylation within
±5 %" is therefore *model-conditional*: it says the controller can steer the
environmental drivers that the surrogate makes glycosylation depend on. It is
not evidence about glycans. No glycan, SEC, CE-SDS or any other analytical data
were generated or used. Section 4 of the report gives the sensitivity analysis
that tests how far the comparative conclusion survives changes to these
correlations.

## 2. Calibration targets (from the published ranges in the brief)

| Quantity | Target range | Simulated nominal |
|---|---|---|
| Viable cell density, steady state | 50–100 x 10^6 cells/mL | ~66 x 10^6 cells/mL |
| Volumetric productivity | 0.5–2.0 g/L/day | ~1.28 g/L/day |
| Run duration | 30–90+ days | 40 d (main), 90 d (extended) |
| Cell-specific perfusion rate | 0.02–0.05 nL/cell/day | ~0.035 nL/cell/day |
| Product sieving at day 40 | decays from ~1.0 | ~0.98 |
| Product sieving at day 90 | published decay to <=0.70 on narrow-pore membranes | ~0.86 |
| HMW species | 1–3 % | ~1.8 % |
| Galactosylation | +/-3–5 % consistency window | 34.0 % +/- 5 % rel. |

Specific consumption rates are expressed in pmol/cell/day, which is numerically
identical to mmol/(10^9 cells)/day, so that q x Xv is directly in mM/day when
Xv is in 10^6 cells/mL.

## 3. The fouling state, and why it is the point of the study

The cell-retention device carries its own state, a normalised cake resistance
`Rc`, driven by permeate flux and particulate load (non-viable cells plus a
debris term proportional to viable cells), relieved by a first-order
back-transport term that stands for the ATF backflush. Two things depend on it:

- **Sieving.** `S = S_max / (1 + (Rc/Rc50)^n)`. Product that does not pass the
  membrane stays in the reactor.
- **Transmembrane pressure.** `TMP = TMP0 + c * J * (1 + Rc)`.

The consequence that drives the whole study: total product removal rate is
`out = J*S + Db`, so the mean residence time of product in the reactor is
`1/out`. As sieving decays, residence time rises, and the aggregate fraction at
quasi-steady state goes as

    f_HMW ~ h0 + k_agg / out

So fouling raises HMW **without any direct fouling-to-aggregation assumption** —
it is a residence-time effect, which is why this particular CQA pathway is on
firmer ground than the glycosylation surrogate. `Rc` is never measured. It is
observable only indirectly, through the TMP trend and through the mismatch
between commanded permeate flux and measured harvest titre.

## 4. What the controllers can see

Both controllers receive the same measurement vector every 6 h, with noise:
VCD (capacitance, 6 % CV), glucose (4 % CV + offset), lactate (5 %),
ammonium (8 %), TMP (2 %), commanded perfusion and bleed, at-line titre
(8 % CV, refreshed every 12 h), permeate flux, elapsed time, feed glucose
setpoint and the TMP time derivative.

Neither controller measures glycosylation, HMW, sieving coefficient or cake
resistance. The CQAs are therefore controlled open-loop with respect to
measurement — which is the realistic case, and is why inferring the latent
device state matters.

The PID cascade sees only the most recent frame. The DRL agent sees a stacked
window of the last 6 frames (36 h) plus its own previous action, which is what
permits inference of the unmeasured fouling trajectory. The memoryless ablation
(window = 1) isolates how much of the agent's advantage comes from that.

## 5. Fault library

Thirteen conditions, one sampled per scenario, with a severity drawn in
[0.35, 1.0], on top of per-scenario domain randomisation of 13 biological and
device parameters:

`none`, `foul_accel` (1.5–5.5x fouling rate), `sieve_step` (step loss of
product transmission), `feed_dilute` (15–50 % dilute medium), `pump_drift`
(+/-10–30 % perfusion pump error), `bleed_fail` (partial to total bleed loss),
`glc_sensor` (glucose reading bias), `vcd_sensor` (capacitance probe reads
15–45 % low), `temp_exc` (+/-0.8–2.4 degC), `prod_decay` (15–45 % loss of
specific productivity), `lactate_shift`, `shear_fault` (elevated ATF shear),
`harvest_restrict` (permeate capacity cap).

`glc_sensor` and `vcd_sensor` are observation-only faults: the plant is healthy
and the controller is lied to. They are included because a controller that
trusts a drifting probe is a documented failure mode, and because they test
whether the agent's use of a history window makes it more or less fragile to
sensor faults than PID.

## 6. Known limitations

- Constant volume; level control is assumed ideal.
- pH, dissolved oxygen and osmolality are not modelled; their PID loops are
  assumed to hold, which is the usual plant situation but removes a real
  interaction with lactate and base addition.
- No downstream unit operations, so no claim about integrated process control.
- Single CHO clone behaviour; cell-line-to-cell-line variation is represented
  only as parameter randomisation, not as structural model differences.
- Glutamine feed is fixed rather than controlled.
- Aggregation is first-order in reactor product concentration; real aggregation
  is often higher order and pathway-dependent.
- The agent is trained and evaluated in the same simulator. This is a
  sim-to-sim study. It establishes no transfer to a physical bioreactor.
