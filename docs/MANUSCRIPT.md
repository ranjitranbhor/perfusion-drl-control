# PerfusionGym: a reinforcement-learning benchmark for continuous monoclonal antibody perfusion

**Ranjit Ranbhor**

Odin Pharmaceuticals LLC, Somerset, NJ, USA

ORCID: 0000-0001-5445-4073

Corresponding author: Ranjit Ranbhor, rranbor@odinpharm.com

---

## Abstract

Reinforcement-learning controllers for continuous monoclonal antibody (mAb) manufacture are each developed against a bespoke simulation, so published results cannot be compared with one another. PerfusionGym, an open benchmark for continuous Chinese hamster ovary (CHO) perfusion culture, is presented here. The plant carries ten states, among them a cake-resistance state for the cell-retention device that no controller measures, together with thirteen fault conditions, sensor noise and randomisation over fourteen parameters, calibrated to published ranges for viable cell density, volumetric productivity, cell-specific perfusion rate and sieving decay. Grid-tuned proportional-integral-derivative (PID) and model predictive control (MPC) baselines, two reward presets and a paired evaluation protocol are included. Every controller is tuned on the objective against which it is scored; in an earlier version of this work, tuning baselines on a different objective produced a ten-day filter-life advantage that did not survive correction. Over 1000 held-out 40-day fault scenarios, a proximal policy optimisation agent with a 36 h observation window exceeded tuned PID on productivity (+0.112 g/L/day), galactosylation compliance (+0.184), aggregate compliance (+0.017), deviation rate (-0.142) and right-first-time rate (0.211 to 0.482), with no yield-for-quality trade-off. The advantage is attributable to observation history rather than to policy class: an otherwise identical memoryless agent showed no significant deviation-rate improvement over PID. Supplying MPC an accurate fouling-state estimate degraded its performance. Over 90-day runs the learned controller reached membrane end-of-life more often than PID, a negative result. Quality-attribute values are conditional on the simulator's correlations; no analytical data were used.

**Keywords** Perfusion culture · Reinforcement learning · Process control · Membrane fouling

---

# 1 Introduction

Continuous perfusion culture is the intensification route of choice for mAb production, and regulatory frameworks — Quality by Design and ICH Q13, whose Annex 5 addresses the management of process disturbances — ask for a demonstrated state of control across runs lasting one to three months [13].

Reinforcement learning has been applied to this problem repeatedly: multi-actor proximal policy optimisation for mAb concentration through flowrate [1], model-based off-policy RL for nutrient feeding [2], domain-randomised RL for metabolic control [3], policy-gradient methods for batch bioprocess optimisation [11], and, recently, a behaviour-cloned RL controller deployed on a physical industrial photobioreactor [12]. A review surveys MPC and RL across unit operations [4], and a modular predictive filter has been demonstrated for glycosylation constraint satisfaction in continuous CHO biosimilar production [5].

Two gaps motivate this work.

**There is no common plant.** Each study above builds its own simulator, with its own states, disturbances and metrics. Benchmarks exist for chemical process control generally [14] and for other production systems, but none for perfusion mAb manufacture. The consequence is that no two of the papers cited above can be compared, and a new method cannot be placed against the classical controllers it claims to beat without re-implementing both.

**The cell-retention device is absent from the control problem.** Membrane fouling in alternating or tangential flow filtration is well characterised experimentally — sieving decaying to 70 % or below on narrow-pore membranes while staying above 85 % over 40 culture days on wide-surface-pore membranes [6], with documented dependence on flux, residence time and particle size [7, 8, 9] — but no prior work was identified that closes the loop from an inferred fouling state back into a control action.

The mechanism that makes the device matter is specific. Total product removal is `J·S + D_bleed`, where `J` is permeate flux and `S` the sieving coefficient; mean residence time is its reciprocal. As the cake builds and `S` decays, product that cannot pass the membrane stays in the reactor, residence time rises, and the aggregate fraction rises with it — at quasi-steady state roughly as `h₀ + k_agg/(J·S + D_bleed)`. Fouling therefore degrades an aggregation-type quality attribute through a residence-time pathway, with no direct fouling-to-aggregation assumption required.

This gives the benchmark a graded observability structure, because the latent device state can be withheld, estimated, or inferred:

- **PID** cannot see it at all.
- **PID+** sees a late, indirect symptom of it (transmembrane pressure).
- **MPC + observer** is handed an explicit estimate of it.
- **DRL with a 36 h window** must infer it from the measurement history.
- **DRL memoryless** has the same policy class but a single measurement frame.

The question the benchmark is built to answer is then sharp: *does access to the unmeasured device state help, and does it matter how the controller gets it?*

---

# 2 The benchmark

## 2.1 Plant model

Ten states: viable and non-viable cell density, glucose, glutamine, lactate, ammonium, total mAb, aggregated mAb, a galactosylation moment, and a normalised cake resistance. Growth follows a multiplicative Monod form with lactate and ammonium inhibition, a crowding term for oxygen-transfer limitation, and a temperature factor. Death rate rises with lactate, ammonium and hydrodynamic shear. Lactate switches from net production to net consumption as glucose falls. Full equations and parameters are in Online Resource 1, S1–S2.

The cell-retention device carries its own state. Cake resistance grows with permeate flux and particulate load and is relieved by a first-order back-transport term standing for the ATF backflush. Sieving follows `S = S_max/(1 + (Rc/Rc₅₀)ⁿ)` and transmembrane pressure `TMP = TMP₀ + c·J·(1 + Rc)`. Integration is explicit second-order Runge–Kutta at 30 min steps with controls held over a 6 h interval, vectorised across reactors.

## 2.2 Calibration

Each target is a range reported in the perfusion literature; the critical review of Bielser and co-workers [10] is the source for the operating envelope unless noted.

| Quantity | Published range used as target | Source | Simulated nominal |
|---|---|---|---|
| Viable cell density, steady state | 50–100 × 10⁶ cells/mL | [10, 15] | 66 × 10⁶ cells/mL |
| Volumetric productivity | 0.5–2.0 g/L/day | [10, 15] | 1.28 g/L/day |
| Cell-specific perfusion rate | 0.02–0.05 nL/cell/day | [10, 15] | 0.035 nL/cell/day |
| Sieving coefficient, day 40 / day 90 | decay from 1.0; ≤0.70 reported on narrow-pore, >0.85 on wide-surface-pore | [6] | 0.98 / 0.86 |
| HMW species | 1–3 % | [15] | 1.8 % |
| Galactosylation | ±3–5 % consistency window | [5, 15] | 34.0 % ± 5 % relative |
| Run duration | 30–90+ days | [10] | 40 d main, 90 d extended |

Two notes on the envelope. Volumetric productivities of 3–5 g/L/day have been reported at the high end of intensification, above the range used here; the target band reflects conventional mAb perfusion rather than the achievable maximum, and a user who wants the intensified regime should widen the cell-density band and retune the baselines. Second, the tuned PID baseline settles at a cell-density setpoint of 78 × 10⁶ cells/mL against an in-specification ceiling of 85 × 10⁶, i.e. it rides close to the constraint; this is the gain combination that maximised the constrained objective on the tuning set, and it is why PID's cell-density band occupancy is 0.908 rather than near unity.

## 2.3 Quality-attribute surrogates, and what they can support

Galactosylation is a smooth, bounded, monotone response surface centred on the nominal operating point, with explicit elasticities to ammonium, glucose limitation, lactate and temperature deviation. Aggregation is first-order in reactor product concentration with shear and temperature factors plus a nascent-aggregate term. Both are tracked as pool-mixing states, so harvest-weighted averages reflect residence time correctly.

These are correlations, not mechanistic models. The agent's reward contains them, so any statement of the form "the controller holds glycosylation within ±5 %" is **conditional on the model**. Section 3.6 reports what happens when the correlations are perturbed. No glycan, size-exclusion, capillary-electrophoresis or other analytical data were generated or used anywhere in this work.

## 2.4 What the controllers observe

Twelve signals each 6 h step, with noise: viable cell density (6 % CV), glucose (4 % CV plus a bias channel), lactate (5 %), ammonium (8 %), TMP (2 %), commanded perfusion and bleed, at-line titre (8 % CV, refreshed every 12 h), permeate flux, elapsed time, feed glucose setpoint, and the TMP time derivative. **No controller measures galactosylation, HMW, the sieving coefficient or the cake resistance** — inferring the device state is the benchmark's point.

PID, PID+ and MPC see the most recent frame. The DRL agent sees a stacked window of the last six frames (36 h) plus its previous action; the memoryless ablation sees one frame.

## 2.5 Fault library

Thirteen conditions, one sampled per episode at severity drawn in [0.35, 1.0] on top of parameter randomisation: no fault, accelerated fouling, a sieving step change, dilute feed medium, perfusion pump drift, bleed-valve failure, glucose sensor bias, cell-density probe bias, a temperature excursion, productivity decay, a lactate metabolic shift, elevated hydrodynamic shear, and harvest restriction. They span disturbance, actuator and sensor faults, so a controller cannot do well by specialising in one class.

## 2.6 Reward presets, and why like-for-like tuning matters

The reward is harvest rate minus penalties. Two presets ship with the benchmark. In the **constrained** preset a specification excursion carries a fixed per-step penalty that dominates the largest achievable per-step yield gain, with quadratic margin terms supplying gradient before the limit and barrier terms inside it; this encodes "maximise harvest subject to staying in specification" rather than a tradeable weighted sum. The **yield-weighted** preset is the tradeable sum, retained because it reproduces the reward-specification result of Section 3.2.

**Every controller in Section 3 — PID, PID+, both MPC variants and the DRL agents — was tuned or trained against the same preset it is scored on.** This is not a formality. In an earlier version of this study the PID gains were tuned on the yield-weighted objective while the agent was trained on the constrained one. That version showed the agent gaining 10.3 days of filter life over 90-day runs and giving up 12 % of productivity. Both effects were artefacts of the mismatch: the yield-tuned PID ran at higher cell density and fouled faster. Re-tuning PID on the constrained objective removed the filter-life advantage completely and reversed the sign of the productivity difference. Every number in that earlier draft reproduced exactly from its own code and passed a numerical verification pass; verification confirms that reported numbers match the code, not that the comparison they describe is fair. This is reported because the error is easy to make, invisible in the results, and flattering to the learned controller.

## 2.7 Evaluation protocol

1000 held-out scenarios, each a 40-day run with one sampled fault. Every controller sees identical plant parameters and identical measurement-noise seeds, so comparisons are paired. Metrics are scored over days 4–40, excluding start-up. Differences are paired means with 10 000-sample bootstrap percentile intervals and Wilcoxon signed-rank p-values. Extended 90-day runs (300 scenarios) and a CQA-surrogate sensitivity analysis (300 scenarios per perturbation, no retraining) follow the same paired protocol.

Filter life is **right-censored** at the run horizon, and Section 3.6 reports it accordingly. Tuning (seed 1000), validation (seed 777000), training (seeds 10000+), 40-day test (seed 2000) and 90-day test (seed 6000) scenario sets are disjoint by construction.

## 2.8 Interface and reference baselines

The plant advances N reactors in lockstep, which is what makes the benchmark fast: the reference agents trained on about 5.5 million simulated control steps in minutes on two CPU cores, with no GPU and no deep-learning framework. Two APIs are exposed — a standard single-reactor `gymnasium.Env` and a `VectorEnv` over the native vectorisation — under four registered ids covering the 40-day task, its memoryless variant, the 90-day task and the yield-weighted preset. Episodes are fixed-horizon; device end-of-life is recorded in `info` rather than terminating the episode, because a controller that destroys the membrane must still be scored on the rest of the run.

Tuned gains for the PID and PID+ baselines ship with the package and are loaded by default, so the numbers a new method must beat are reproducible without re-tuning. A conformance test suite checks Gymnasium API compliance and asserts that a baseline run through `gym.make` reproduces the paper's own evaluation harness to within 10⁻⁹ on every reported metric; a float64 variant of the environment is provided for that comparison, since float32 observations and actions perturb summary metrics by about 3 × 10⁻⁹.

## 2.9 Controllers evaluated

**PID cascade.** Perfusion from cell-specific perfusion rate × measured cell density; bleed from a PI loop on cell-density error; feed glucose from a PI loop on glucose error. 768 gain combinations searched on a 96-scenario tuning set disjoint from the test set.

**PID+.** The same cascade plus TMP-triggered perfusion and bleed compensation, tuned separately over 27 combinations.

**MPC with fouling observer.** A nonlinear observer estimates the unmeasured cake resistance: directly measured states are smoothed, reactor mAb is reconstructed from at-line titre and the sieving estimate, non-viable cells and glutamine are propagated model-only, and the cake resistance is predicted from the nominal fouling model and corrected against the TMP residual. The controller then optimises the same three actuators over a move-blocked horizon by two-stage grid search on the nominal model, applying only the first action. Horizon, terminal weight, observer gains and an optional online parameter correction were tuned over 48 combinations on the same tuning set. **MPC-blind** is identical but with the cake-resistance estimate pinned to zero, tuned separately.

**DRL.** Proximal policy optimisation [16], 64 × 64 tanh policy and separate value network, diagonal Gaussian actions, generalised advantage estimation [17], implemented directly in NumPy with hand-written backward passes. 360 iterations of 96 domain-randomised reactors. The returned policy is the checkpoint with the best return on a fixed 192-scenario validation set, disjoint from both the training stream and the test set. Agents: **DRL-c** (constrained objective, 36 h window), **DRL-mc** (constrained, memoryless — the matched ablation), and **DRL-y** (yield-weighted) with its memoryless counterpart **DRL-m**.

---

# 3 Reference results

## 3.1 The fouling-to-residence-time-to-aggregate pathway

Figure 1 shows the pathway the benchmark turns on: as the cake builds, sieving falls, residence time rises, and the aggregate fraction follows it across the limit. The constrained agent holds transmission above end-of-life longest and raises perfusion earliest; MPC, with an explicit estimate of the same state, is markedly more conservative throughout.

## 3.2 Reward specification decides what gets traded

The first agent trained in this study used the yield-weighted preset (Fig. 2). It learned, correctly for that objective, to accept quality excursions in exchange for yield: over training, HMW compliance fell from 0.84 to 0.43 while productivity rose from 1.40 to 1.81 g/L/day. That is not a defect of reinforcement learning; it is the objective being wrong for a regulated process. In the 1000-scenario test it reaches the highest productivity of any controller (1.773 g/L/day) and the worst deviation rate (0.620), because it holds the reactor above its cell-density band for half the run. With the constraint made near-lexicographic, the same algorithm and network converge to a different operating policy.

## 3.3 Main comparison over 1000 fault scenarios

Table 1 reports the means over all 1000 scenarios and Table 2 the paired differences against tuned PID; Fig. 3 shows the underlying distributions.

Exact p-values for every contrast are tabulated in Online Resource 1, S10. Those the text relies on: DRL-c against PID, productivity p = 6 × 10⁻⁹⁵, galactosylation p = 7 × 10⁻⁵⁶, HMW p = 8 × 10⁻¹⁴, deviation rate p = 3 × 10⁻³¹, right-first-time p = 3 × 10⁻⁴⁵; DRL-mc against PID on deviation rate p = 0.68.

The constrained agent **dominates** the tuned PID cascade. It is better on productivity, on galactosylation compliance, on HMW compliance, on deviation rate and on right-first-time simultaneously. The only metric on which it is worse is cell-density band occupancy, by one percentage point. There is no yield-for-quality trade-off to report, which is a stronger and simpler result than the one anticipated at the outset.

Neither MPC variant beats PID. MPC with the observer achieves the best HMW compliance of any controller (0.888) — the one place the explicit fouling estimate clearly pays — but at the cost of 15 % of productivity and more than half of PID's right-first-time rate. PID+ is, within noise, worth nothing on the metric it targets: acting on measured transmembrane pressure cannot restore transmission already lost.

## 3.4 The advantage is the observation window, not the policy class

The memoryless agent is the decisive comparison, because it shares the constrained objective, the network, the algorithm and the training budget with DRL-c, and differs only in seeing one measurement frame instead of six.

**Against PID, the memoryless agent shows no significant deviation-rate improvement at all**: −0.014 (CI −0.037 to 0.010, p = 0.68). The full agent achieves −0.142 (p = 3 × 10⁻³¹). The paired difference between the two agents is −0.128 (CI −0.149 to −0.107, p = 2 × 10⁻²⁷), so **the 36 h window accounts for about 90 % of the deviation-rate advantage over PID.** The same window is worth +0.088 in galactosylation compliance (p = 5 × 10⁻¹⁹) and +0.077 in HMW compliance (p = 3 × 10⁻²¹).

The decomposition is not uniform across metrics, and the exception is informative. Right-first-time rises by +0.232 for the memoryless agent and +0.271 for the full one, so only about 14 % of *that* gain comes from the window. Productivity gains are essentially identical for both agents. In other words, the nonlinear policy class is what finds the better operating point; the observation window is what keeps the process inside specification once it is there.

## 3.5 An accurate observer does not rescue MPC

The observer works. Across 120 scenarios spanning the full fault library, its estimate of the unmeasured cake resistance tracks the truth with Pearson r = 0.97 (median absolute error 0.10 in normalised resistance units, median relative error 32 %), despite the predictor carrying nominal parameters against a randomised plant.

Supplying that estimate to MPC nevertheless makes it worse. Against the identically structured blind MPC, the observer-equipped controller loses 0.235 g/L/day of productivity (CI −0.261 to −0.211, p = 1 × 10⁻⁷⁸) and 0.157 of right-first-time (CI −0.187 to −0.127, p = 1 × 10⁻²²), and 0.199 days of filter life (CI −0.354 to −0.048, p = 0.039). It gains 0.031 in HMW compliance (p = 7 × 10⁻¹⁷) and is indistinguishable on deviation rate (−0.018, CI −0.042 to 0.006, p = 0.68). It also destroys membranes more often than PID: end-of-life is reached in 19.6 % of 40-day runs against PID’s 15.3 %, 50 discordant pairs against 7 (exact McNemar p = 4 × 10⁻⁹; Online Resource 1, S12). The exchange is therefore narrow and expensive: one quality attribute bought with productivity, right-first-time and membrane life.

The reason is a timescale mismatch. Fouling evolves over tens of days; the horizon over which the nominal predictor stays accurate enough to optimise against is about four days, and longer horizons tuned worse, not better. Within four days an accurate cake-resistance estimate mostly tells the optimiser that harvest will be lower than it assumed, which makes it conservative, without enabling any action whose payoff falls inside the horizon. A learned value function has no such constraint: it can encode long-horizon consequences without requiring a model that stays accurate over that horizon.

This is a statement about this MPC — move-blocked, grid-searched, nominal-model, with optional online parameter correction — not about MPC in general. A formulation with a longer trustworthy horizon, economic terminal cost or explicit fouling-aware constraints might convert the estimate into an advantage, and the benchmark exists partly so that such a formulation can be tested against these numbers. What the result does establish is that **merely having the latent state is not sufficient**; it has to be used by something that can act on its timescale.

## 3.6 Faults, long runs and robustness

DRL-c improves on PID in 9 of the 13 fault conditions (Fig. 4). The largest gains are where PID's fixed structure is actively misled: dilute feed medium (deviation rate 0.692 → 0.209), lactate metabolic shift (0.450 → 0.115), perfusion pump drift (0.292 → 0.131), glucose sensor bias (0.242 → 0.106). It is worse on four: sieve-step faults (0.268 → 0.294), bleed failure (0.408 → 0.493), productivity decay (0.077 → 0.132) and elevated shear (0.306 → 0.317); the gain on accelerated fouling itself is modest (0.458 → 0.424). A temperature excursion defeats every controller: right-first-time is zero for PID and DRL-c alike, because the actuator set does not reach the fault. A biased cell-density probe is the single worst case for PID (0.929) and is substantially improved by the window (0.669) — the history lets the agent detect that the probe disagrees with the rest of the measurement set.

**Membrane life: a negative result, and the metric needs care.** Filter life is right-censored at the run horizon, so a mean difference is the wrong summary on its own. Over 40-day runs, 79.7 % of scenario pairs have neither controller reaching end-of-life; the fraction of runs that reach it is statistically indistinguishable between controllers (PID 0.153, DRL-c 0.167; exact McNemar p = 0.16), while among pairs where either does, DRL-c survives 1.9 days longer on average (the +0.393 d whole-sample mean, p = 0.0011). At 40 days, in other words, the agent changes *when* a membrane fails, not *whether* it fails.

Over 90-day runs the picture reverses and is unambiguous. **DRL-c reaches end-of-life in 68.0 % of runs against PID's 51.0 % — 72 discordant pairs against 21, exact McNemar p = 1 × 10⁻⁷.** The whole-sample mean difference of −1.52 days carries a bootstrap interval spanning zero (CI −3.31 to 0.36) only because three-quarters of pairs are uninformative under censoring; it should not be read as an absence of effect. DRL-c does hold its deviation-rate advantage over the longer horizon (−0.127, CI −0.169 to −0.087, p = 7 × 10⁻⁶) and delivers 8.3 g/L more cumulative harvest (p = 1 × 10⁻²⁶). The memoryless agent, which runs at a markedly lower flux, achieves the best membrane life of all (73.7 days, +2.02 against PID, p = 0.0002). Protecting the membrane and holding quality are in tension, and the constrained preset as written does not price membrane life at all — which is the single clearest target for a method evaluated against this benchmark.

Across eight perturbations of the CQA correlations, applied with no retraining, the DRL-c deviation-rate advantage stays between −0.029 and −0.143 with every confidence interval excluding zero, and the right-first-time advantage between +0.073 and +0.293, likewise all excluding zero. The comparative conclusion is therefore robust to the quality correlations being substantially wrong; the specific numerical compliance figures are not, and should be read as properties of this model.

---

# 4 Discussion

The benchmark's first use is to say where a learned controller's advantage actually comes from, and the answer is unexpectedly specific: the observation window.

A memoryless agent with the same objective, network and training budget captures the productivity gain and most of the right-first-time gain, but **none** of the deviation-rate gain. Adding six frames of measurement history — 36 hours, no new sensors, no new actuators — accounts for 90 % of the reduction in time spent out of specification. For a plant, that is an unusually cheap intervention: the information is already being logged.

The MPC result sharpens this rather than contradicting it. An observer that tracks the latent state at r = 0.97 made MPC worse, because a four-day optimisation horizon cannot act on a twenty-day phenomenon, and extending the horizon ran into compounding model error. Access to the latent state and the ability to act on it are different things.

Four consequences for practice.

- **The transmembrane-pressure alarm is not a fouling control.** It was tuned and bought essentially nothing on deviation rate (−0.009). Pressure is a late symptom of transmission already lost.
- **Reward specification is the safety-critical design decision, not the algorithm.** The same implementation produced a controller that improves every quality metric while degrading overall control — and that controller would pass a review that inspected CQA compliance alone.
- **Baseline tuning must match the objective.** The earlier result obtained in this study, with PID tuned on a different objective, produced a 10-day filter-life advantage that does not exist and a productivity cost of the wrong sign. In a field where simulation studies are common and baselines are often taken from a previous paper's settings, this failure mode deserves more attention than it gets. Numerical verification does not catch it, because the arithmetic is correct.
- **Censored outcomes need censored statistics.** Reported as a mean, membrane life looked like a null result; reported as the fraction of runs reaching end-of-life, it is a decisive adverse one. Horizon-limited process metrics — time to failure, time to a deviation, batches to a specification breach — are censored by construction.

## 4.1 Relation to prior work

Against the RL-for-bioprocess literature [1–3, 11, 12] the contribution is the shared plant, the matched memoryless ablation and the latent-state decomposition; none of those studies can presently be compared with one another, which is the gap the benchmark addresses. Against the process-control benchmark literature [14] the contribution is a biologics unit operation with an unobserved consumable state. Against the glycosylation-constraint literature [5], which uses a modular predictive filter rather than RL, the mechanism differs: that work constrains a quality attribute directly, this work reaches an aggregation-type attribute through residence time and the device. A predictive filter layered on the agent reported here is the obvious next step and would address the residual excursions. The behaviour-cloned deployment of Gil and co-workers [12] is the clearest existing route from a simulated policy to a physical bioreactor, and is the transfer path indicated for future work.

---

# 5 Limitations

This is a sim-to-sim study and establishes nothing about transfer to a physical bioreactor. The agent is trained and evaluated in the same simulator, so domain randomisation bounds robustness within the model's structure, not against the model being structurally wrong.

Galactosylation and HMW are correlations, not mechanistic models, and no analytical data were used. The sensitivity analysis varies coefficients within a fixed functional form; it cannot test a wrong functional form. The calibration targets are literature ranges, not a fit to any single dataset, and no attempt has been made to reproduce a specific plant.

The MPC result is a statement about one competent implementation, not about MPC as a method. pH, dissolved oxygen and osmolality are not modelled and their loops are assumed to hold. Volume is constant with ideal level control. Glutamine feed is fixed. Aggregation is first-order in product concentration. There is no downstream train. Cell-line variability is parameter randomisation, not structural difference.

The deviation-rate metric weights a cell-density band excursion the same as a quality excursion, and neither reward preset prices membrane life — which is why the 90-day membrane result comes out as it does. A plant would weight these differently, and several of the contrasts here are sensitive to exactly that weighting. A benchmark that fixes metrics also fixes what gets optimised, and the metric set is expected to need revision as the benchmark is used.

---

# 6 Conclusions

PerfusionGym provides a common plant for reinforcement-learning control of continuous mAb perfusion, with an unmeasured cell-retention-device state, a thirteen-condition fault library, tuned classical baselines and an objective-matched paired evaluation protocol. Applied to it, a learned controller dominates a tuned PID cascade on productivity and on every quality-compliance metric simultaneously. The advantage is carried by a 36 h observation window rather than by the policy class: a memoryless agent on the same objective recovers the productivity gain but none of the deviation-rate gain. An observer that tracks the latent fouling state accurately does not make model predictive control better, because the horizon over which the nominal model stays trustworthy is far shorter than the fouling timescale. Membrane life is a negative result, and neither reward preset prices it. Two methodological points generalise beyond this plant: baselines must be tuned on the objective against which they are scored, and horizon-censored outcomes such as time to membrane failure require censored statistics rather than mean differences.

# Declarations

**Funding** No funding was received for conducting this study.

**Competing interests** The author declares no competing interests.

**Ethics approval** Not applicable. This study is entirely computational and involved no human participants, animals or biological material.

**Consent to participate / Consent for publication** Not applicable.

**Author contributions** R.R. conceived the study, developed the simulator and controllers, performed all computational experiments and analyses, and wrote the manuscript.

**Data availability** All data supporting the findings of this study are generated by the simulation code and are reproducible from it. Result tables and figure data are deposited with the code repository.

**Code availability** The PerfusionGym package, driver scripts, tuned baseline gains, result tables and conformance test suite are openly available at https://github.com/ranjitranbhor/perfusion-drl-control under the MIT licence.

# References

1. Gupta N, Anand S, Joshi T, Kumar D, Ramteke M, Kodamana H (2023) Process control of mAb production using multi-actor proximal policy optimization. Digit Chem Eng 8:100108. https://doi.org/10.1016/j.dche.2023.100108

2. Monteiro M, Kontoravdi C (2024) Bioprocess control: a shift in methodology towards reinforcement learning. In: Proceedings of the 34th European Symposium on Computer Aided Process Engineering. Comput Aided Chem Eng, Elsevier, pp 2851-2856. https://doi.org/10.1016/B978-0-443-28824-1.50476-2

3. Espinel-Rios S, Walser R, Zhang D (2025) Reinforcement learning for robust dynamic metabolic control. Biotechnol Bioeng 123:79-91. https://doi.org/10.1002/bit.70077

4. Kim D, Park S, Lee C, Park C-H, Kim D, Lee D-Y, Hong MS (2026) Advancing process control toward intelligent continuous biopharmaceutical manufacturing: challenges, strategies, and future directions. Biotechnol Adv 92:108986. https://doi.org/10.1016/j.biotechadv.2026.108986

5. Wang Y, Chen X, Schwarz H, Chotteau V, Jacobsen EW (2026) A predictive modular approach to constraint satisfaction under uncertainty - with application to glycosylation in continuous monoclonal antibody biosimilar production. J Process Control 158:103632. https://doi.org/10.1016/j.jprocont.2026.103632

6. Pinto NDS, Brower M (2020) Wide-surface pore microfiltration membrane drastically improves sieving decay in TFF-based perfusion cell culture and streamline chromatography integration for continuous bioprocessing. Biotechnol Bioeng 117:3336-3344. https://doi.org/10.1002/bit.27504

7. Su Y, Wei Z, Miao Y, Sun L, Shen Y, Tang Z, Li L, Quan Y, Yu H, Wang W-C, Zhou W, Tian J (2021) Optimized process operations reduce product retention and column clogging in ATF-based perfusion cell cultures. Appl Microbiol Biotechnol 105:9125-9136. https://doi.org/10.1007/s00253-021-11662-8

8. Walther J, McLarty J, Johnson T (2019) The effects of alternating tangential flow (ATF) residence time, hydrodynamic stress, and filtration flux on high-density perfusion cell culture. Biotechnol Bioeng 116:320-332. https://doi.org/10.1002/bit.26811

9. Veje MH, Quiros M, Kristensen P, Jorgensen MK (2024) Investigation of fouling in perfusion cell culture processes using alternating tangential flow filtration. J Memb Sci 701:122764. https://doi.org/10.1016/j.memsci.2024.122764

10. Bielser J-M, Wolf M, Souquet J, Broly H, Morbidelli M (2018) Perfusion mammalian cell culture for recombinant protein manufacturing - a critical review. Biotechnol Adv 36:1328-1340. https://doi.org/10.1016/j.biotechadv.2018.04.011

11. Petsagkourakis P, Sandoval IO, Bradford E, Zhang D, del Rio-Chanona EA (2020) Reinforcement learning for batch bioprocess optimization. Comput Chem Eng 133:106649. https://doi.org/10.1016/j.compchemeng.2019.106649

12. Gil JD, del Rio Chanona EA, Guzman JL, Berenguel M (2026) Reinforcement learning meets bioprocess control through behavior cloning: real-world deployment in an industrial photobioreactor. Eng Appl Artif Intell 164:113326. https://doi.org/10.1016/j.engappai.2025.113326

13. International Council for Harmonisation (2022) ICH harmonised guideline Q13: continuous manufacturing of drug substances and drug products. Step 4 version, adopted 16 November 2022

14. Bloor M, Torraca J, Sandoval IO, Ahmed A, White M, Mercangoz M, Tsay C, del Rio Chanona EA, Mowbray M (2024) PC-Gym: benchmark environments for process control problems. arXiv:2410.22093

15. Leong J, Tang WQ, Chng J, Ler WX, Abdul Manan N, Sim LC, Zheng ZY, Zhang W, Walsh I, Zijlstra G, Pennings M, Ng SK (2024) Biomass specific perfusion rate as a control lever for the continuous manufacturing of biosimilar monoclonal antibodies from CHO cell cultures. Biotechnol J 19:2400092. https://doi.org/10.1002/biot.202400092

16. Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O (2017) Proximal policy optimization algorithms. arXiv:1707.06347

17. Schulman J, Moritz P, Levine S, Jordan M, Abbeel P (2015) High-dimensional continuous control using generalized advantage estimation. arXiv:1506.02438

# Figure captions

**Fig. 1** One reactor under 5× accelerated fouling, driven by three controllers on identical noise. (a) Sieving decays. (b) Mean product residence time, computed from the simulated flows; only MPC is given an estimate of it. (c) Aggregate fraction tracks residence time across the specification limit. (d) Commanded perfusion.*

**Fig. 2** (a) Validation return against PPO iteration, with the tuned PID's test-set mean as reference. (b, c) Training-batch galactosylation compliance and productivity.*

**Fig. 3** (a, b) Distributions of deviation rate and productivity; thick bar median, thin bar interquartile range. (c) Compliance fractions, mean with 95 % bootstrap interval. (d) Paired differences against tuned PID for MPC, the memoryless agent and the full agent.*

**Fig. 4** (a) Deviation rate by fault condition, ordered by PID difficulty. (b) Filter life over 90-day runs. (c) Sensitivity of the DRL-c advantage to the CQA correlations, no retraining.*

# Figures

![](fig1_mechanism.png)

**Fig. 1**

![](fig2_training.png)

**Fig. 2**

![](fig3_outcomes.png)

**Fig. 3**

![](fig4_faults_robustness.png)

**Fig. 4**

# Tables

**Table 1.** Means over 1000 held-out 40-day fault scenarios. All controllers tuned or trained on the constrained preset.

| Ctrl. | Prod. | Gal. ok | HMW ok | VCD ok | Dev. rate | RFT | Life (d) | TMP |
|---|---|---|---|---|---|---|---|---|
| PID | 1.410 | 0.745 | 0.838 | 0.908 | 0.421 | 0.211 | 37.06 | 0.419 |
| PID+ | 1.405 | 0.741 | 0.847 | 0.909 | 0.413 | 0.210 | 36.95 | 0.465 |
| MPC+obs | 1.200 | 0.746 | 0.888 | 0.878 | 0.412 | 0.089 | 36.66 | 0.504 |
| MPC-blind | 1.435 | 0.752 | 0.857 | 0.887 | 0.430 | 0.246 | 36.86 | 0.508 |
| DRL-y | 1.773 | 0.923 | 0.855 | 0.495 | 0.620 | 0.441 | 36.19 | 0.617 |
| **DRL-c** | **1.522** | **0.928** | **0.854** | **0.898** | **0.279** | **0.482** | **37.45** | **0.515** |
| DRL-mc | 1.528 | 0.840 | 0.777 | 0.867 | 0.407 | 0.443 | 37.57 | 0.348 |

*PID: tuned cascade. PID+: cascade plus the TMP fouling rule. MPC+obs / MPC-blind: model
predictive control with and without the cake-resistance observer. DRL-y: yield-weighted
preset. DRL-c: constrained preset, 36 h window. DRL-mc: constrained preset, memoryless.
Prod. = volumetric productivity (g/L/day); Gal. ok, HMW ok, VCD ok = fraction of the
production window in specification; RFT = right-first-time; Life = filter life (days);
TMP = peak transmembrane pressure (bar).*

**Table 2.** Paired differences against tuned PID (mean, 95 % bootstrap CI, Wilcoxon signed-rank p).

| Metric | MPC+obs | MPC-blind | DRL-mc | DRL-c |
|---|---|---|---|---|
| Productivity (g/L/d) | −0.210 [−0.232, −0.187] | +0.025 [0.013, 0.037] | +0.119 [0.104, 0.133] | **+0.112 [0.095, 0.129]** |
| Galactosylation in spec | +0.002 [−0.025, 0.028] | +0.007 [−0.016, 0.029] | +0.095 [0.074, 0.117] | **+0.184 [0.161, 0.206]** |
| HMW in spec | +0.050 [0.041, 0.060] | +0.019 [0.013, 0.026] | −0.061 [−0.074, −0.048] | **+0.017 [0.005, 0.028]** |
| VCD band in spec | −0.030 [−0.050, −0.010] | −0.022 [−0.028, −0.016] | −0.041 [−0.058, −0.026] | −0.010 [−0.016, −0.004] |
| Deviation rate | −0.009 [−0.035, 0.018] | +0.009 [−0.012, 0.031] | −0.014 [−0.037, 0.010] | **−0.142 [−0.165, −0.119]** |
| Right-first-time | −0.122 [−0.150, −0.094] | +0.035 [−0.002, 0.072] | +0.232 [0.200, 0.265] | **+0.271 [0.237, 0.305]** |
| Filter life (d) | −0.399 [−0.547, −0.265] | −0.199 [−0.307, −0.094] | +0.508 [0.362, 0.666] | +0.393 [0.205, 0.592] |
