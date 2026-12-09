# What a learned controller actually buys in continuous perfusion mAb manufacture: the observation window, not the algorithm

**A fully computational study benchmarking deep reinforcement learning against a tuned PID cascade and model predictive control with a fouling-state observer**

---

## Abstract

Perfusion processes for monoclonal antibody (mAb) manufacture are controlled by loops acting on what is measured — viable cell density, glucose, transmembrane pressure. The fouling state of the cell-retention device, which sets how much product leaves the reactor and therefore how long product dwells in it, is not measured. We built a vectorised ordinary-differential-equation simulator of a continuous CHO perfusion plant with an explicit cake-resistance state, a thirteen-condition fault library, sensor noise and feed fluctuation, calibrated to published operating ranges. Four controller families were compared on 1000 held-out fault scenarios with identical plant parameters and identical measurement-noise seeds: a grid-tuned PID cascade, PID with a transmembrane-pressure fouling rule, model predictive control (MPC) with and without an explicit observer for the cake resistance, and proximal-policy-optimisation agents with and without a 36 h observation window. **Every controller was tuned or trained against the same constrained objective and scored on it.**

Four findings. First, the constrained DRL agent **dominates** the tuned PID cascade: higher productivity (+0.112 g/L/day, 95 % CI 0.095 to 0.129), higher galactosylation compliance (+0.184, CI 0.161 to 0.206), higher HMW compliance (+0.017, CI 0.005 to 0.028), a 34 % lower deviation rate (−0.142, CI −0.165 to −0.119) and a 2.3-fold higher right-first-time rate (0.211 to 0.482). There is no yield-for-quality trade-off. Second, **the advantage is carried by the observation window, not the policy class.** An otherwise identical memoryless agent, trained on the same objective, shows no significant deviation-rate improvement over PID at all (−0.014, CI −0.037 to 0.010, p = 0.56); the 36 h window accounts for 90 % of the full agent's deviation-rate advantage. Third, **giving MPC an accurate estimate of the latent state does not help.** A nonlinear observer tracked the unmeasured cake resistance well (Pearson r = 0.97), yet MPC using it was worse than the same MPC run blind on right-first-time (−0.157, CI −0.187 to −0.127) and on productivity (−0.235 g/L/day), and no better on deviation rate. Fourth, a **negative result**: filter life is not improved. Over 40-day runs the gain is 0.39 days (p = 0.085) and over 90-day runs the constrained agent reaches end-of-life *more* often than PID (0.68 vs 0.51 of runs).

We also report a methodological finding that changed our own conclusions: when baseline controllers are tuned against a different objective from the learned one, apparent advantages appear that do not survive like-for-like tuning. An earlier version of this study, with PID tuned on a yield-weighted objective, showed a spurious +10-day filter-life advantage that vanished entirely once PID was re-tuned on the constrained objective.

Glycosylation and aggregate results are model-conditional: they are outputs of literature-informed correlations written into the simulator, not measurements, and no glycan or size-exclusion data were generated or used.

---

## 1. Introduction

Continuous perfusion culture is the intensification route of choice for mAb production, and regulatory frameworks — Quality by Design and ICH Q13 — ask for a demonstrated state of control across runs lasting one to three months. The control problem is multivariable: perfusion rate, bleed and feed composition jointly set cell density, nutrient sufficiency, metabolite accumulation and product residence time, and each feeds back into product quality.

Reinforcement learning has been applied here before: multi-actor proximal policy optimisation for mAb concentration through flowrate [1], model-based off-policy RL for nutrient feeding [2], domain-randomised RL for metabolic control [3]. A recent review surveys MPC and RL across unit operations [4], and a modular predictive filter has been demonstrated for glycosylation constraint satisfaction in continuous CHO biosimilar production [5]. What that literature does not address is the cell-retention device. Membrane fouling in alternating or tangential flow filtration is well characterised experimentally — sieving decaying to 70 % or below on narrow-pore membranes, staying above 85 % over 40 culture days on wide-surface-pore membranes [6], with documented dependence on flux, residence time and particle size [7,8] — but we found no work closing the loop from an inferred fouling state back into a control action.

The mechanism that makes this matter is specific. Total product removal is `J·S + D_bleed`, where `J` is permeate flux and `S` the sieving coefficient; mean residence time is its reciprocal. As the cake builds and `S` decays, product that cannot pass the membrane stays in the reactor, residence time rises, and the aggregate fraction rises with it — at quasi-steady state roughly as `h₀ + k_agg/(J·S + D_bleed)`. Fouling therefore degrades an aggregation-type quality attribute through a residence-time pathway, with no direct fouling-to-aggregation assumption required.

This gives a clean experimental design, because the latent state can be withheld, estimated, or inferred:

- **PID** cannot see it at all.
- **PID+** sees a late, indirect symptom of it (transmembrane pressure).
- **MPC + observer** is handed an explicit estimate of it.
- **DRL with a 36 h window** must infer it from the measurement history.
- **DRL memoryless** has the same policy class but only one measurement frame.

The question is then sharp: *does access to the unmeasured device state help, and does it matter how the controller gets it?*

---

## 2. Methods

### 2.1 Plant model

Ten states: viable and non-viable cell density, glucose, glutamine, lactate, ammonium, total mAb, aggregated mAb, a galactosylation moment, and a normalised cake resistance. Growth follows a multiplicative Monod form with lactate and ammonium inhibition, a crowding term for oxygen-transfer limitation, and a temperature factor. Death rate rises with lactate, ammonium and hydrodynamic shear. Lactate switches from net production to net consumption as glucose falls. Full equations and parameters are in Supporting Information S1–S2.

The cell-retention device carries its own state. Cake resistance grows with permeate flux and particulate load and is relieved by a first-order back-transport term standing for the ATF backflush. Sieving follows `S = S_max/(1 + (Rc/Rc₅₀)ⁿ)` and transmembrane pressure `TMP = TMP₀ + c·J·(1 + Rc)`. Integration is explicit second-order Runge–Kutta at 30 min steps with controls held over a 6 h interval, vectorised across reactors.

### 2.2 Calibration

| Quantity | Published range used as target | Simulated nominal |
|---|---|---|
| Viable cell density, steady state | 50–100 × 10⁶ cells/mL | 66 × 10⁶ cells/mL |
| Volumetric productivity | 0.5–2.0 g/L/day | 1.28 g/L/day |
| Cell-specific perfusion rate | 0.02–0.05 nL/cell/day | 0.035 nL/cell/day |
| Sieving coefficient, day 40 / day 90 | decay from 1.0; ≤0.70 reported on narrow-pore | 0.98 / 0.86 |
| HMW species | 1–3 % | 1.8 % |
| Galactosylation | ±3–5 % consistency window | 34.0 % ± 5 % relative |
| Run duration | 30–90+ days | 40 d main, 90 d extended |

### 2.3 Quality-attribute surrogates, and what they can support

Galactosylation is a smooth, bounded, monotone response surface centred on the nominal operating point, with explicit elasticities to ammonium, glucose limitation, lactate and temperature deviation. Aggregation is first-order in reactor product concentration with shear and temperature factors plus a nascent-aggregate term. Both are tracked as pool-mixing states, so harvest-weighted averages reflect residence time correctly.

These are correlations, not mechanistic models. The agent's reward contains them, so any statement of the form "the controller holds glycosylation within ±5 %" is **model-conditional**. Section 3.6 reports what happens when the correlations are perturbed. No glycan, size-exclusion, capillary-electrophoresis or other analytical data were generated or used anywhere in this work.

### 2.4 What the controllers observe

Twelve signals each 6 h step, with noise: viable cell density (6 % CV), glucose (4 % CV plus a bias channel), lactate (5 %), ammonium (8 %), TMP (2 %), commanded perfusion and bleed, at-line titre (8 % CV, refreshed every 12 h), permeate flux, elapsed time, feed glucose setpoint, and the TMP time derivative. No controller measures galactosylation, HMW, sieving coefficient or cake resistance.

PID, PID+ and MPC see the most recent frame. The DRL agent sees a stacked window of the last six frames (36 h) plus its previous action; the memoryless ablation sees one frame.

### 2.5 Controllers

**PID cascade.** Perfusion from cell-specific perfusion rate × measured cell density; bleed from a PI loop on cell-density error; feed glucose from a PI loop on glucose error. 768 gain combinations searched on a 96-scenario tuning set disjoint from the test set.

**PID+.** The same cascade plus TMP-triggered perfusion and bleed compensation, tuned separately over 27 combinations.

**MPC with fouling observer.** A nonlinear observer estimates the unmeasured cake resistance: directly measured states are smoothed, reactor mAb is reconstructed from at-line titre and the sieving estimate, non-viable cells and glutamine are propagated model-only, and the cake resistance is predicted from the nominal fouling model and corrected against the TMP residual. The controller then optimises the same three actuators over a move-blocked horizon by two-stage grid search on the nominal model, applying only the first action. Horizon, terminal weight, observer gains and an optional online parameter correction were tuned over 48 combinations on the same tuning set. **MPC-blind** is identical but with the cake-resistance estimate pinned to zero, tuned separately.

**DRL.** Proximal policy optimisation, 64 × 64 tanh policy and separate value network, diagonal Gaussian actions, generalised advantage estimation, implemented directly in NumPy with hand-written backward passes. 360 iterations of 96 domain-randomised reactors, about 5.5 million simulated control steps. The returned policy is the checkpoint with the best return on a fixed 192-scenario validation set, disjoint from both the training stream and the test set.

Agents: **DRL-c** (constrained objective, 36 h window), **DRL-mc** (constrained objective, memoryless — the matched ablation), and **DRL-y** (yield-weighted objective) with its memoryless counterpart **DRL-m**, retained to illustrate the reward-specification effect in Section 3.2.

### 2.6 Objective, and why like-for-like tuning matters

The reward is harvest rate minus penalties. In the constrained form a specification excursion carries a fixed per-step penalty that dominates the largest achievable per-step yield gain, with quadratic margin terms supplying gradient before the limit and barrier terms inside it. This encodes "maximise harvest subject to staying in specification" rather than a tradeable weighted sum.

**Every controller in Section 3 — PID, PID+, both MPC variants and the DRL agents — was tuned or trained against this same objective and is scored on it.** This is not a formality. In an earlier version of this study the PID gains were tuned on a yield-weighted objective while the agent was trained on the constrained one. That version showed the agent gaining 10.3 days of filter life over 90-day runs and giving up 12 % of productivity. Both effects were artefacts of the mismatch: the yield-tuned PID ran at higher cell density and fouled faster. Re-tuning PID on the constrained objective removed the filter-life advantage completely and reversed the sign of the productivity difference. We report this because the error is easy to make, invisible in the results, and flattering to the learned controller.

### 2.7 Evaluation

1000 held-out scenarios, each a 40-day run with one fault sampled from thirteen conditions at severity drawn in [0.35, 1.0] on top of parameter randomisation. Every controller sees identical plant parameters and identical measurement-noise seeds, so comparisons are paired. Metrics are scored over days 4–40, excluding start-up. Differences are paired means with 10 000-sample bootstrap percentile intervals and Wilcoxon signed-rank p-values. Extended 90-day runs (300 scenarios) and a CQA-surrogate sensitivity analysis (300 scenarios per perturbation, no retraining) follow the same paired protocol.

---

## 3. Results

### 3.1 The fouling-to-residence-time-to-aggregate pathway

![](fig1_mechanism.png)

*Figure 1. One reactor under 5× accelerated fouling, driven by three controllers on identical noise. (a) Sieving decays. (b) Mean product residence time, computed from the simulated flows; only MPC is given an estimate of it. (c) Aggregate fraction tracks residence time across the specification limit. (d) Commanded perfusion.*

Figure 1 shows the pathway the design turns on: as the cake builds, sieving falls, residence time rises, and the aggregate fraction follows it across the limit. The constrained agent holds transmission above end-of-life longest and raises perfusion earliest; MPC, with an explicit estimate of the same state, is markedly more conservative throughout.

### 3.2 Reward specification decides what gets traded

![](fig2_training.png)

*Figure 2. (a) Validation return against PPO iteration, with the tuned PID's test-set mean as reference. (b, c) Training-batch galactosylation compliance and productivity.*

The first agent we trained maximised a weighted sum of harvest and quality penalties. It learned, correctly for that objective, to accept quality excursions in exchange for yield: over training, HMW compliance fell from 0.84 to 0.43 while productivity rose from 1.40 to 1.81 g/L/day. That is not a defect of reinforcement learning; it is the objective being wrong for a regulated process. In the 1000-scenario test it reaches the highest productivity of any controller (1.773 g/L/day) and the worst deviation rate (0.620), because it holds the reactor above its cell-density band for half the run. With the constraint made near-lexicographic, the same algorithm and network converge to a different operating policy.

### 3.3 Main comparison over 1000 fault scenarios

![](fig3_outcomes.png)

*Figure 3. (a, b) Distributions of deviation rate and productivity; thick bar median, thin bar interquartile range. (c) Compliance fractions, mean with 95 % bootstrap interval. (d) Paired differences against tuned PID for MPC, the memoryless agent and the full agent.*

**Table 1.** Means over 1000 held-out 40-day fault scenarios. All controllers tuned or trained on the constrained objective.

| Controller | Prod. (g/L/d) | Galact. in spec | HMW in spec | VCD band in spec | Deviation rate | Right-first-time | Filter life (d) | Peak TMP (bar) |
|---|---|---|---|---|---|---|---|---|
| PID cascade | 1.410 | 0.745 | 0.838 | 0.908 | 0.421 | 0.211 | 37.06 | 0.419 |
| PID + fouling rule | 1.405 | 0.741 | 0.847 | 0.909 | 0.413 | 0.210 | 36.95 | 0.465 |
| MPC + observer | 1.200 | 0.746 | 0.888 | 0.879 | 0.412 | 0.089 | 36.66 | 0.504 |
| MPC blind | 1.435 | 0.752 | 0.857 | 0.887 | 0.430 | 0.246 | 36.86 | 0.508 |
| DRL-y (yield-weighted) | 1.773 | 0.923 | 0.855 | 0.495 | 0.620 | 0.441 | 36.19 | 0.617 |
| **DRL-c (constrained)** | **1.522** | **0.928** | **0.855** | **0.898** | **0.279** | **0.482** | **37.45** | **0.515** |
| DRL-mc (constrained, memoryless) | 1.528 | 0.840 | 0.777 | 0.867 | 0.407 | 0.443 | 37.57 | 0.348 |

**Table 2.** Paired differences against tuned PID (mean, 95 % bootstrap CI).

| Metric | MPC + observer | MPC blind | DRL-mc | DRL-c |
|---|---|---|---|---|
| Productivity (g/L/d) | −0.210 [−0.232, −0.187] | +0.025 [0.013, 0.037] | +0.119 [0.104, 0.133] | **+0.112 [0.095, 0.129]** |
| Galactosylation in spec | +0.002 [−0.025, 0.028] | +0.007 [−0.016, 0.029] | +0.095 [0.074, 0.117] | **+0.184 [0.161, 0.206]** |
| HMW in spec | +0.050 [0.041, 0.060] | +0.019 [0.013, 0.026] | −0.061 [−0.074, −0.048] | **+0.017 [0.005, 0.028]** |
| VCD band in spec | −0.030 [−0.050, −0.009] | −0.022 [−0.039, −0.004] | −0.041 [−0.058, −0.026] | −0.010 [−0.016, −0.004] |
| Deviation rate | −0.009 [−0.035, 0.018] | +0.009 [−0.012, 0.031] | −0.014 [−0.037, 0.010] | **−0.142 [−0.165, −0.119]** |
| Right-first-time | −0.122 [−0.150, −0.094] | +0.035 [−0.002, 0.072] | +0.232 [0.200, 0.265] | **+0.271 [0.237, 0.305]** |
| Filter life (d) | −0.399 [−0.547, −0.265] | −0.199 [−0.307, −0.094] | +0.508 [0.362, 0.666] | +0.393 [0.206, 0.592] |

The constrained agent **dominates** the tuned PID cascade. It is better on productivity, on galactosylation compliance, on HMW compliance, on deviation rate and on right-first-time simultaneously. The only metric on which it is worse is cell-density band occupancy, by one percentage point. There is no yield-for-quality trade-off to report, which is a stronger and simpler result than the one we expected.

Neither MPC variant beats PID. MPC with the observer achieves the best HMW compliance of any controller (0.888) — the one place the explicit fouling estimate clearly pays — but at the cost of 15 % of productivity and more than half of PID's right-first-time rate. PID+ is, within noise, worth nothing: acting on measured transmembrane pressure cannot restore transmission already lost.

### 3.4 The advantage is the observation window, not the policy class

The memoryless agent is the decisive comparison, because it shares the constrained objective, the network, the algorithm and the training budget with DRL-c, and differs only in seeing one measurement frame instead of six.

**Against PID, the memoryless agent shows no significant deviation-rate improvement at all**: −0.014 (CI −0.037 to 0.010, p = 0.56). The full agent achieves −0.142. The paired difference between the two agents is −0.128 (CI −0.149 to −0.107, p = 3 × 10⁻²⁴), so **the 36 h window accounts for about 90 % of the deviation-rate advantage over PID.** The same window is worth +0.088 in galactosylation compliance and +0.077 in HMW compliance.

The decomposition is not uniform across metrics, and the exception is informative. Right-first-time rises by +0.232 for the memoryless agent and +0.271 for the full one, so only about 14 % of *that* gain comes from the window. Productivity gains are essentially identical for both agents. In other words, the nonlinear policy class is what finds the better operating point; the observation window is what keeps the process inside specification once it is there.

### 3.5 An accurate observer does not rescue MPC

The observer works. Across 120 scenarios spanning the full fault library, its estimate of the unmeasured cake resistance tracks the truth with Pearson r = 0.97 (median absolute error 0.10 in normalised resistance units, median relative error 32 %), despite the predictor carrying nominal parameters against a randomised plant.

Supplying that estimate to MPC nevertheless makes it worse. Against the identically structured blind MPC, the observer-equipped controller loses 0.235 g/L/day of productivity (CI −0.261 to −0.211) and 0.157 of right-first-time (CI −0.187 to −0.127, p = 2 × 10⁻¹⁵), gains 0.031 in HMW compliance, and is statistically indistinguishable on deviation rate (−0.018, CI −0.042 to 0.006, p = 0.45) and filter life (−0.199, CI −0.354 to −0.048, p = 0.22).

The reason is a timescale mismatch. Fouling evolves over tens of days; the horizon over which the nominal predictor stays accurate enough to optimise against is about four days, and longer horizons tuned worse, not better. Within four days an accurate cake-resistance estimate mostly tells the optimiser that harvest will be lower than it assumed, which makes it conservative, without enabling any action whose payoff falls inside the horizon. A learned value function has no such constraint: it can encode long-horizon consequences without requiring a model that stays accurate over that horizon.

This is a statement about this MPC — move-blocked, grid-searched, nominal-model, with optional online parameter correction — not about MPC in general. A formulation with a longer trustworthy horizon, economic terminal cost or explicit fouling-aware constraints might convert the estimate into an advantage. What the result does establish is that **merely having the latent state is not sufficient**; it has to be used by something that can act on its timescale.

### 3.6 Faults, long runs and robustness

![](fig4_faults_robustness.png)

*Figure 4. (a) Deviation rate by fault condition, ordered by PID difficulty. (b) Filter life over 90-day runs. (c) Sensitivity of the DRL-c advantage to the CQA correlations, no retraining.*

DRL-c improves on PID in 9 of the 13 fault conditions. The largest gains are where PID's fixed structure is actively misled: dilute feed medium (deviation rate 0.692 → 0.209), lactate metabolic shift (0.450 → 0.115), perfusion pump drift (0.292 → 0.131), glucose sensor bias (0.242 → 0.106). It is worse on four: sieve-step faults (0.268 → 0.294), bleed failure (0.408 → 0.493), productivity decay (0.077 → 0.132) and elevated shear (0.306 → 0.317); the gain on accelerated fouling itself is modest (0.458 → 0.424). A temperature excursion defeats every controller: right-first-time is zero for PID and DRL-c alike, because the actuator set does not reach the fault. A biased cell-density probe is the single worst case for PID (0.929) and is substantially improved by the window (0.669) — the history lets the agent detect that the probe disagrees with the rest of the measurement set.

**Over 90-day runs, filter life is not improved, and this is a negative result we want stated plainly.** PID reaches 71.7 days to end-of-life; DRL-c reaches 70.2, a paired difference of −1.52 days (CI −3.31 to 0.36, p = 0.005), and reaches end-of-life in 68 % of runs against PID's 51 %. DRL-c does hold its deviation-rate advantage over the longer horizon (−0.127, CI −0.169 to −0.087) and delivers 8.3 g/L more cumulative harvest. The memoryless agent, which runs at a markedly lower flux, achieves the best filter life of all (73.7 days, +2.0 against PID). Protecting the membrane and holding quality are in tension, and the constrained objective as written does not price membrane life.

Across eight perturbations of the CQA correlations, applied with no retraining, the DRL-c deviation-rate advantage stays between −0.029 and −0.143 with every confidence interval excluding zero, and the right-first-time advantage between +0.073 and +0.293, likewise all excluding zero. The comparative conclusion is therefore robust to the quality correlations being substantially wrong; the specific numerical compliance figures are not, and should be read as properties of this model.

---

## 4. Discussion

The useful finding is not that reinforcement learning beats PID. It is **where** the advantage comes from, and the answer is unexpectedly specific: the observation window.

A memoryless agent with the same objective, network and training budget captures the productivity gain and most of the right-first-time gain, but **none** of the deviation-rate gain. Adding six frames of measurement history — 36 hours, no new sensors, no new actuators — accounts for 90 % of the reduction in time spent out of specification. For a plant, that is an unusually cheap intervention: the information is already being logged.

The MPC result sharpens this rather than contradicting it. An observer that tracks the latent state at r = 0.97 made MPC worse, because a four-day optimisation horizon cannot act on a twenty-day phenomenon, and extending the horizon ran into compounding model error. Access to the latent state and the ability to act on it are different things.

Three consequences for practice.

- **The transmembrane-pressure alarm is not a fouling control.** It was tuned and bought essentially nothing (−0.009 on deviation rate). Pressure is a late symptom of transmission already lost.
- **Reward specification is the safety-critical design decision, not the algorithm.** The same implementation produced a controller that improves every quality metric while degrading overall control — and that controller would pass a review that inspected CQA compliance alone.
- **Baseline tuning must match the objective.** Our own earlier result, with PID tuned on a different objective, produced a 10-day filter-life advantage that does not exist. In a field where simulation studies are common and baselines are often taken from a previous paper's settings, this failure mode deserves more attention than it gets.

### 4.1 Relation to prior work

Against the RL-for-bioprocess literature [1–3] the contribution is the latent-state decomposition and the matched memoryless ablation. Against the glycosylation-constraint literature [5], which uses a modular predictive filter rather than RL, the mechanism differs: that work constrains a quality attribute directly, this work reaches an aggregation-type attribute through residence time and the device. A predictive filter layered on the agent reported here is the obvious next step and would address the residual excursions.

---

## 5. Limitations

This is a sim-to-sim study and establishes nothing about transfer to a physical bioreactor. The agent is trained and evaluated in the same simulator, so domain randomisation bounds robustness within the model's structure, not against the model being structurally wrong.

Galactosylation and HMW are correlations, not mechanistic models, and no analytical data were used. The sensitivity analysis varies coefficients within a fixed functional form; it cannot test a wrong functional form.

The MPC result is a statement about one competent implementation, not about MPC as a method. pH, dissolved oxygen and osmolality are not modelled and their loops are assumed to hold. Volume is constant with ideal level control. Glutamine feed is fixed. Aggregation is first-order in product concentration. There is no downstream train. Cell-line variability is parameter randomisation, not structural difference.

The deviation-rate metric weights a cell-density band excursion the same as a quality excursion, and the objective does not price membrane life — which is why filter life comes out as it does. A plant would weight these differently, and several of the contrasts here are sensitive to exactly that weighting.

---

## 6. Data and code availability

All code, result tables and figure scripts are at https://github.com/ranjitranbhor/perfusion-drl-control under the MIT licence. The repository reproduces every number in this manuscript from five driver scripts in about 30 minutes on two CPU cores; no GPU or deep-learning framework is required. Tuning (seed 1000), validation (seed 777000), training (seeds 10000+), 40-day test (seed 2000) and 90-day test (seed 6000) scenario sets are disjoint by construction.

---

## References

*Reference metadata was captured from PubMed and publisher records during this study. Author lists should be verified against the publisher record before submission.*

[1] Gupta N, Anand S, Joshi T, Kumar D, Ramteke M, Kodamana H. Process control of mAb production using multi-actor proximal policy optimization. Digital Chemical Engineering. 2023;8:100108.

[2] Monteiro M, et al. Bioprocess control: a shift in methodology towards reinforcement learning. Proceedings of ESCAPE-34/PSE-2024. Elsevier; 2024.

[3] Espinel-Ríos S, et al. Reinforcement learning for robust dynamic metabolic control. arXiv:2504.00735.

[4] Advancing process control toward intelligent continuous biopharmaceutical manufacturing: challenges, strategies, and future directions. Biotechnology Advances. 2026;108986. doi:10.1016/j.biotechadv.2026.108986

[5] A predictive modular approach to constraint satisfaction under uncertainty — with application to glycosylation in continuous monoclonal antibody biosimilar production. Journal of Process Control. arXiv:2508.16803.

[6] Wide-surface pore microfiltration membrane drastically improves sieving decay in TFF-based perfusion cell culture and streamlines chromatography integration for continuous bioprocessing. Biotechnology and Bioengineering. 2020. PMCID:PMC7689868.

[7] Optimized process operations reduce product retention and column clogging in ATF-based perfusion cell cultures. Applied Microbiology and Biotechnology. 2021;105(24):9125–9136. doi:10.1007/s00253-021-11662-8

[8] Walther J, McLarty J, Johnson T. The effects of alternating tangential flow (ATF) residence time, hydrodynamic stress, and filtration flux on high-density perfusion cell culture. Biotechnology and Bioengineering. 2019.

[9] Veje MH, Quirós M, Kristensen P, Jørgensen MK. Investigation of fouling in perfusion cell culture processes using alternating tangential flow filtration. Journal of Membrane Science. 2024.

[10] Biomass specific perfusion rate as a control lever for the continuous manufacturing of biosimilar monoclonal antibodies from CHO cell cultures. Biotechnology Journal. 2024;19(7). doi:10.1002/biot.202400092

[11] Schulman J, Wolski F, Dhariwal P, Radford A, Klimov O. Proximal policy optimization algorithms. arXiv:1707.06347.

[12] Schulman J, Moritz P, Levine S, Jordan M, Abbeel P. High-dimensional continuous control using generalized advantage estimation. arXiv:1506.02438.

[13] ICH Q13: Continuous manufacturing of drug substances and drug products. International Council for Harmonisation; 2023.
