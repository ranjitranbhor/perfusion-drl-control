# Latent fouling state, not nutrient feedback, is what a reinforcement-learning controller buys you in continuous perfusion mAb manufacture

**A fully computational study on a calibrated CHO perfusion simulator**

---

## Abstract

Perfusion processes for monoclonal antibody (mAb) manufacture are controlled almost entirely by loops that act on what is measured — viable cell density, glucose, transmembrane pressure. The cell-retention device's fouling state, which governs how much product leaves the reactor and therefore how long product dwells in it, is not measured and is not in any of those loops. We built a vectorised ordinary-differential-equation simulator of a continuous CHO perfusion plant with an explicit cake-resistance state, a thirteen-condition fault library, sensor noise and feed fluctuation, calibrated to published operating ranges (viable cell density ~66 x 10^6 cells/mL, volumetric productivity ~1.28 g/L/day, sieving decay over 40–90 days). A proximal-policy-optimisation agent observing a 36 h window of routine plant measurements was compared against a grid-tuned PID cascade and against a PID augmented with a transmembrane-pressure fouling rule, on 1000 held-out fault scenarios with identical plant parameters and identical measurement-noise seeds.

Three findings. First, **reward specification, not algorithm, decides what the agent trades.** A yield-weighted agent raised productivity (+0.039 g/L/day, 95 % CI 0.023 to 0.054) and critical-quality-attribute compliance but ran the reactor outside its cell-density band for half the run, so its total deviation rate was *worse* than PID's (+0.114, CI 0.085 to 0.141). Re-specifying the objective as near-lexicographic — maximise harvest subject to staying in specification — reversed this: deviation rate fell 45 % against tuned PID (-0.228, CI -0.247 to -0.208) and right-first-time rose from 0.159 to 0.482 (+0.323, CI 0.290 to 0.355), at a 12 % productivity cost (-0.212 g/L/day, CI -0.230 to -0.196). Second, **the benefit is concentrated in the unmeasured state.** Filter life rose by 1.05 days over 40-day runs and by 10.33 days (CI 8.66 to 12.07) over 90-day runs, and a memoryless ablation that sees one measurement frame instead of a 36 h window recovers only a third of the quality-compliance gain. The PID fouling rule, which acts on measured transmembrane pressure, gave essentially nothing (deviation rate -0.009). Third, **the comparative conclusion survives the quality model being wrong**: across eight perturbations of the quality-attribute correlations, with no retraining, the deviation-rate advantage stayed between -0.119 and -0.250 with every confidence interval excluding zero.

Glycosylation and aggregate results are model-conditional. They are outputs of literature-informed correlations written into the simulator, not measurements, and no glycan or size-exclusion data were generated or used. The productivity, deviation, transmembrane-pressure and filter-life results are consequences of the mass balance and do not depend on those correlations.

---

## 1. Introduction

Continuous perfusion culture has become the intensification route of choice for mAb production, and regulatory frameworks — the Quality by Design paradigm and ICH Q13 — ask for a demonstrated state of control across runs that now last one to three months. The control problem is genuinely multivariable: perfusion rate, bleed and feed composition jointly determine cell density, nutrient sufficiency, metabolite accumulation and product residence time, and each of those feeds back into product quality.

Reinforcement learning (RL) has been applied to this family of problems before. Multi-actor proximal policy optimisation has been used to control mAb concentration through flowrate; model-based off-policy RL has been used for nutrient feeding in mammalian culture; domain randomisation has been used to make metabolic-control policies robust; and a 2026 review of control for continuous biomanufacturing surveys model predictive control and RL across unit operations. On the quality side, a predictive-filter approach has been demonstrated for glycosylation constraint satisfaction in continuous CHO biosimilar production. A straightforward "DRL beats PID on a CHO simulator" study is therefore not new.

What is not addressed in that literature is the cell-retention device. Membrane fouling in alternating or tangential flow filtration is extensively characterised experimentally — product sieving decaying to 70 % or below on narrow-pore membranes, remaining above 85 % over 40 culture days on wide-surface-pore membranes, with documented dependence on flux, residence time and particle size distribution — but we found no work that closes the loop from an *inferred* fouling state back into a control action. This matters because of a specific, mechanical consequence.

Total product removal from the reactor is `J*S + D_bleed`, where `J` is permeate flux and `S` the sieving coefficient. Mean product residence time is the reciprocal of that quantity. As the cake builds and `S` decays, product that cannot pass the membrane stays in the reactor, residence time rises, and the aggregate fraction rises with it — at quasi-steady state roughly as `h0 + k_agg/(J*S + D_bleed)`. Fouling therefore degrades an aggregation-type quality attribute through a residence-time pathway, with no direct fouling-to-aggregation assumption required. A PID loop on cell density and glucose cannot see any of this. A transmembrane-pressure alarm sees the symptom late and cannot restore transmission.

This study asks a narrow question: **when a controller is given a window of ordinary plant measurements rather than a single frame, how much of the perfusion control problem does inferring the unmeasured device state actually buy, and what does it cost?**

---

## 2. Methods

### 2.1 Plant model

A constant-volume perfusion bioreactor is represented by ten states: viable and non-viable cell density, glucose, glutamine, lactate, ammonium, total mAb, aggregated mAb, a galactosylation moment, and a normalised cake resistance. Growth follows a multiplicative Monod form with lactate and ammonium inhibition, a crowding term representing oxygen-transfer limitation at high density, and a temperature factor. Death rate rises with lactate, ammonium and hydrodynamic shear. Specific consumption rates are expressed in pmol/cell/day. Lactate switches from net production to net consumption as glucose falls, through an uptake term gated on glucose.

The cell-retention device carries its own state. Cake resistance grows with permeate flux and particulate load — non-viable cells plus a debris term proportional to viable cells — and is relieved by a first-order back-transport term standing for the alternating-tangential-flow backflush. Sieving follows `S = S_max/(1 + (Rc/Rc50)^n)` and transmembrane pressure `TMP = TMP0 + c*J*(1 + Rc)`.

Integration is explicit second-order Runge–Kutta at 30 min steps, with controls held over a 6 h control interval, vectorised across reactors so that hundreds of runs advance in lockstep.

### 2.2 Calibration

| Quantity | Published range used as target | Simulated nominal |
|---|---|---|
| Viable cell density, steady state | 50–100 x 10^6 cells/mL | 66 x 10^6 cells/mL |
| Volumetric productivity | 0.5–2.0 g/L/day | 1.28 g/L/day |
| Cell-specific perfusion rate | 0.02–0.05 nL/cell/day | 0.035 nL/cell/day |
| Sieving coefficient, day 40 | decay from 1.0 | 0.98 |
| Sieving coefficient, day 90 | decay to <= 0.70 reported on narrow-pore membranes | 0.86 |
| HMW species | 1–3 % | 1.8 % |
| Galactosylation | +/- 3–5 % consistency window | 34.0 % +/- 5 % relative |
| Run duration | 30–90+ days | 40 d main, 90 d extended |

### 2.3 Quality-attribute surrogates, and what they can and cannot support

Galactosylation is a smooth, bounded, monotone response surface centred on the nominal operating point, with explicit elasticities to ammonium, glucose limitation, lactate and temperature deviation; at the reference point it returns exactly 34.0 %, so sensitivities rather than offsets carry the behaviour. Aggregation is first-order in reactor product concentration with shear and temperature factors, plus a nascent-aggregate term proportional to production rate. Both are tracked as pool-mixing states, so harvest-weighted averages reflect residence time correctly.

These are correlations, not mechanistic glycosylation or aggregation models. The agent's reward contains them, so the agent is optimising relationships that were written into the simulator. Any statement of the form "the controller holds glycosylation within +/- 5 %" is therefore model-conditional: it says the controller can steer the environmental drivers that the surrogate makes glycosylation depend on. Section 3.5 reports what happens when those correlations are perturbed. No glycan, size-exclusion, capillary-electrophoresis or any other analytical data were generated or used anywhere in this work.

### 2.4 What the controllers observe

Every controller receives the same twelve signals each 6 h step, with noise: viable cell density (capacitance, 6 % CV), glucose (4 % CV plus a bias channel), lactate (5 %), ammonium (8 %), transmembrane pressure (2 %), commanded perfusion and bleed, at-line titre (8 % CV, refreshed every 12 h), permeate flux, elapsed time, feed glucose setpoint, and the transmembrane-pressure time derivative.

No controller measures galactosylation, HMW, sieving coefficient or cake resistance. Quality is controlled open-loop with respect to measurement, which is the realistic situation and the reason inferring the device state matters.

### 2.5 Controllers

**PID cascade (baseline).** Perfusion from cell-specific perfusion rate times measured cell density; bleed from a PI loop on cell-density error; feed glucose from a PI loop on glucose error. Gains were grid-searched in two stages over 768 then 27 combinations on a 96-scenario tuning set disjoint from the test set, scored on the same objective the agent maximises. The search was extended whenever an optimum landed on a grid edge.

**PID+ (fouling rule).** The same cascade plus a transmembrane-pressure-triggered perfusion and bleed compensation, tuned separately. This represents current rule-based best practice.

**DRL.** Proximal policy optimisation with a 64x64 tanh policy and separate value network, diagonal Gaussian actions, generalised advantage estimation, implemented directly in NumPy with hand-written backward passes. Observations are a stacked 36 h window (six frames) plus the previous action, running-normalised. Training uses a fresh domain-randomised scenario batch of 96 reactors each iteration — 13 biological and device parameters randomised per scenario plus one sampled fault — for 360 iterations, about 5.5 million simulated control steps. The returned policy is the checkpoint with the best return on a fixed 192-scenario validation set, disjoint from both the training stream and the test set.

Three agents were trained: **DRL-y** (yield-weighted reward), **DRL-c** (quality and cell-density band treated as near-lexicographic constraints), and **DRL-m** (memoryless ablation, one frame instead of six, otherwise identical).

### 2.6 Objective

The reward is harvest rate minus penalties. In the constrained form, a specification excursion carries a fixed per-step penalty that dominates the largest achievable per-step yield gain, with quadratic margin terms supplying gradient before the limit and barrier terms inside it. This encodes "maximise harvest subject to staying in specification" rather than a tradeable weighted sum. **Both the PID gains and the agents were optimised against whichever objective is being reported**, so the comparison is like-for-like.

### 2.7 Evaluation

1000 held-out scenarios, each a 40-day run with one fault sampled from thirteen conditions at a severity drawn in [0.35, 1.0] on top of parameter randomisation. Every controller sees identical plant parameters and identical measurement-noise seeds, so comparisons are paired. Metrics are scored over days 4–40, excluding start-up. Differences are reported as paired means with 4000–10000-sample bootstrap percentile intervals and Wilcoxon signed-rank p-values. Extended 90-day runs (300 scenarios) and a CQA-surrogate sensitivity analysis (300 scenarios per perturbation, no retraining) follow the same paired protocol.

---

## 3. Results

### 3.1 The fouling-to-residence-time-to-aggregate pathway

![Mechanism](fig1_mechanism.png)

*Figure 1. A single reactor under 5x accelerated fouling, nominal in every other respect, driven by three controllers on identical noise. (a) Sieving decays; the PID cascade crosses end-of-life first. (b) Mean product residence time, computed from simulated flows and never measured, rises as transmission falls. (c) The aggregate fraction tracks residence time across the specification limit. (d) Commanded perfusion.*

Figure 1 shows the pathway the study turns on. As the cake builds, sieving falls, residence time rises, and the aggregate fraction follows it across the limit. The constrained agent holds transmission above end-of-life roughly five days longer than PID and crosses the HMW limit later, by raising perfusion earlier and holding it steadier — the PID trace oscillates markedly in the second half of the run as its cell-density loop fights a plant whose product removal is quietly changing underneath it.

### 3.2 Reward specification decides what gets traded

![Training](fig2_training.png)

*Figure 2. (a) Validation return against PPO iteration for the three agents, with the tuned PID's test-set mean as reference. (b, c) Training-batch galactosylation compliance and productivity.*

The first agent we trained maximised a weighted sum of harvest and quality penalties. It learned, correctly for that objective, to accept quality excursions in exchange for yield: over training, HMW compliance fell from 0.84 to 0.43 while productivity rose from 1.40 to 1.81 g/L/day. That is not a defect of reinforcement learning; it is the objective being wrong for a regulated process, where an excursion is not tradeable against yield. We report it because it is the most likely way this class of study goes wrong unnoticed.

With the constraint made near-lexicographic, the same algorithm and the same network converge to a different operating policy (Figure 2). Both objective forms are carried through the results below, as **DRL-y** and **DRL-c**, because the contrast between them is itself a finding.

### 3.3 Main comparison over 1000 fault scenarios

![Outcomes](fig3_outcomes.png)

*Figure 3. (a, b) Distributions of deviation rate and productivity across the 1000 paired scenarios; thick bar median, thin bar interquartile range. (c) Compliance fractions, mean with bootstrap interval. (d) Paired differences against tuned PID.*

**Table 1.** Means over 1000 held-out 40-day fault scenarios.

| Controller | Productivity (g/L/d) | Galact. in spec | HMW in spec | VCD band in spec | Deviation rate | Right-first-time | Filter life (d) | Peak TMP (bar) |
|---|---|---|---|---|---|---|---|---|
| PID cascade | 1.734 | 0.784 | 0.795 | 0.815 | 0.506 | 0.159 | 36.40 | 0.490 |
| PID + fouling rule | 1.726 | 0.782 | 0.800 | 0.826 | 0.498 | 0.158 | 36.35 | 0.503 |
| DRL-y (yield-weighted) | 1.773 | 0.923 | 0.855 | 0.495 | 0.620 | 0.441 | 36.19 | 0.617 |
| **DRL-c (constrained)** | **1.522** | **0.928** | **0.854** | **0.898** | **0.279** | **0.482** | **37.45** | **0.515** |
| DRL-m (memoryless) | 1.719 | 0.828 | 0.793 | 0.594 | 0.605 | 0.404 | 37.41 | 0.372 |

**Table 2.** Paired differences against tuned PID (mean, 95 % bootstrap CI, Wilcoxon p).

| Metric | DRL-y | DRL-c | DRL-m |
|---|---|---|---|
| Productivity (g/L/d) | +0.039 [0.023, 0.054] | **-0.212 [-0.230, -0.196]** | -0.015 [-0.033, 0.002] |
| Galactosylation in spec | +0.139 [0.117, 0.162] | **+0.144 [0.122, 0.167]** | +0.044 [0.025, 0.064] |
| HMW in spec | +0.061 [0.049, 0.072] | **+0.060 [0.048, 0.071]** | -0.002 [-0.010, 0.007] |
| VCD band in spec | -0.320 [-0.337, -0.302] | **+0.084 [0.078, 0.090]** | -0.221 [-0.241, -0.201] |
| Deviation rate | +0.114 [0.085, 0.141] | **-0.228 [-0.247, -0.208]** | +0.098 [0.072, 0.124] |
| Right-first-time | +0.282 [0.250, 0.314] | **+0.323 [0.290, 0.355]** | +0.245 [0.214, 0.276] |
| Filter life (d) | -0.215 [-0.444, 0.025] | **+1.05 [0.86, 1.26]** | +1.00 [0.84, 1.18] |

All highlighted contrasts have p < 1e-10 by Wilcoxon signed-rank.

The yield-weighted agent is the cautionary case. It improves every quality measure and productivity, and is nonetheless *worse overall*, because it holds the reactor above its cell-density band for half the run and so accumulates more deviations than PID. The constrained agent gives up 12 % of productivity and buys a 45 % reduction in deviation rate, a tripling of right-first-time, and tighter compliance on every attribute at once. The PID fouling rule is, within noise, worth nothing: acting on measured transmembrane pressure cannot restore product transmission that has already been lost.

### 3.4 Where the benefit comes from: faults and long runs

![Faults and robustness](fig4_faults_robustness.png)

*Figure 4. (a) Deviation rate by fault condition, ordered by PID difficulty. (b) Filter life over 90-day runs. (c) Sensitivity of the DRL-c advantage to the quality-attribute correlations, with no retraining.*

The constrained agent improves on PID in every one of the thirteen fault conditions (Figure 4a). The largest gains are where PID's fixed structure is actively misled: dilute feed medium (deviation rate 0.967 to 0.209), metabolic lactate shift (0.461 to 0.115), perfusion pump drift (0.301 to 0.131). Two conditions remain hard for everything. A biased cell-density probe is the worst case for all controllers (PID 0.989, DRL-c 0.669), which is the expected result — every controller's cell-density action is anchored to that reading. A temperature excursion cannot be corrected with perfusion, bleed and feed glucose at all: right-first-time is zero for all three controllers, and no amount of learning changes that, because the actuator set does not reach the fault.

Over 90-day runs the device-state advantage grows sharply. Filter life rises from 59.8 days under PID to 70.2 days under DRL-c, a paired gain of **+10.33 days (CI 8.66 to 12.07, p = 5e-26)**, and the fraction of runs reaching end-of-life within 90 days falls from 0.833 to 0.680. Deviation rate falls by 0.212. Harvest falls 14 % (158.7 to 136.4 g/L cumulative). Under accelerated fouling specifically, filter life rises from 17.1 to 23.3 days, a 37 % extension. This is the result that scales with campaign length, and it is the one a manufacturer would actually value, because consumable changeover in a perfusion campaign is both a cost and a contamination risk.

### 3.5 Does the conclusion survive the quality model being wrong?

This is the question the study design makes unavoidable, since the quality attributes are correlations we wrote. We re-ran 300 scenarios under eight perturbations of the surrogate coefficients — halving and raising the aggregation rate constant, halving and raising the galactosylation elasticities, compressing and expanding the galactosylation response span, and doubling the nascent-aggregate fraction — **using the already-trained policies with no retraining**, which is the harder test.

**Table 3.** DRL-c minus PID under perturbed quality correlations (paired, n = 300 each).

| Perturbation | Deviation rate difference | Right-first-time difference |
|---|---|---|
| Baseline | -0.250 [-0.286, -0.214] | +0.327 [0.267, 0.387] |
| Aggregation rate x0.5 | -0.232 [-0.271, -0.194] | +0.100 [0.043, 0.160] |
| Aggregation rate x1.5 | -0.143 [-0.174, -0.113] | +0.120 [0.087, 0.157] |
| Galactosylation sensitivity x0.5 | -0.165 [-0.193, -0.138] | +0.447 [0.390, 0.503] |
| Galactosylation sensitivity x1.5 | -0.202 [-0.242, -0.162] | +0.200 [0.147, 0.253] |
| Galactosylation span x0.6 | -0.192 [-0.222, -0.162] | +0.437 [0.380, 0.493] |
| Galactosylation span x1.6 | -0.193 [-0.232, -0.154] | +0.160 [0.110, 0.210] |
| Nascent aggregate x2 | -0.119 [-0.149, -0.090] | +0.083 [0.053, 0.117] |

The direction and significance of the advantage survive every perturbation; the magnitude varies about two-fold. The conclusion "a controller that infers the device state deviates less than one that does not" is therefore robust to the quality correlations being substantially wrong. The specific numerical claim "galactosylation held within +/- 5 % for 93 % of the run" is not robust in that sense and should be read as a property of this model.

### 3.6 The memory ablation

The memoryless agent isolates how much comes from inferring the unmeasured state rather than from nonlinear control per se. Given one measurement frame instead of six, with everything else identical, galactosylation compliance falls from 0.928 to 0.828 and HMW compliance from 0.854 to 0.793 — the memoryless agent recovers only about a third of the galactosylation gain over PID (+0.044 against +0.144) and none of the HMW gain (-0.002 against +0.060). Its best validation return was -29.9 against +26.3 for the windowed agent.

The ablation is not uniformly worse, and the exception is informative: it achieves *longer* filter life (37.4 d against 37.5 d at 40 days, and 72.2 d against 70.2 d at 90 days) and much lower peak transmembrane pressure. Lacking the information to anticipate fouling, it settles into a conservative, low-flux operating point, which protects the membrane and costs quality compliance. The windowed agent instead runs harder and intervenes when its observations indicate the device is degrading. Both are coherent policies; only one is what a quality-constrained objective asks for.

---

## 4. Discussion

The headline is not that reinforcement learning beats PID. On the measured, fed-back variables, a well-tuned PID cascade is a strong baseline, and the yield-weighted agent's experience shows that an RL controller can be *worse overall* while improving every quality metric. The headline is narrower and, we think, more useful: **the part of the perfusion control problem that classical loops structurally cannot address is the unmeasured state of the cell-retention device, and that is where the learned controller's advantage is concentrated and where it grows with campaign length.**

Three consequences follow for practice.

The transmembrane-pressure alarm is not a fouling control. It fired, it was tuned, and it bought essentially nothing (deviation rate -0.009 against PID, right-first-time -0.001). Pressure is a late and indirect symptom of a transmission loss that has already occurred.

Reward specification is the safety-critical design decision, not the algorithm. The same PPO implementation, same network, same data produced a controller that improves quality while degrading overall control, and a controller that does the opposite of what a manufacturer wants would pass a review that only inspected quality-attribute compliance. For a regulated process the constraint has to be encoded as a constraint.

The trade is real and should be stated as a trade. Twelve per cent of productivity over 40 days, fourteen per cent over 90, for 45 % fewer deviations, triple the right-first-time rate and ten extra days of filter life. Whether that is worth it depends on the cost of a deviation investigation and a consumable changeover against the value of the titre, which is a plant-specific calculation this study does not make.

### Relation to prior work

Against the RL-for-bioprocess literature — multi-actor PPO for mAb concentration, model-based RL for nutrient feeding, domain-randomised RL for metabolic control — the contribution here is the fouling state as the control target and the ablation that attributes the benefit to inferring it. Against the glycosylation-constraint literature, which uses a modular predictive filter rather than RL, the difference is the mechanism: that work constrains a quality attribute directly, this work reaches an aggregation-type attribute through residence time and the device. The two are complementary; a predictive filter layered on the agent reported here is an obvious next step and would address the residual excursions.

---

## 5. Limitations

This is a sim-to-sim study and establishes nothing about transfer to a physical bioreactor. The agent was trained and evaluated in the same simulator, so the domain randomisation bounds robustness only within the model's structure, not against the model being structurally wrong.

Galactosylation and HMW are correlations, not mechanistic models, and no analytical data of any kind were used. The sensitivity analysis bounds how far the comparative conclusion depends on them, but it varies coefficients within a fixed functional form; it cannot test a wrong functional form.

pH, dissolved oxygen and osmolality are not modelled and their loops are assumed to hold, which removes a real interaction with lactate and base addition. Volume is constant with ideal level control. Glutamine feed is fixed rather than controlled. Aggregation is first-order in product concentration, whereas real aggregation is often higher-order and pathway-dependent. There is no downstream train, so nothing here speaks to integrated process control. Cell-line variability is represented as parameter randomisation, not as structural model differences.

The deviation-rate metric weights a cell-density band excursion the same as a quality excursion, which is a modelling choice; a plant would weight them differently, and the DRL-y versus DRL-c contrast is sensitive to exactly that weighting.

Finally, PID is a fixed-structure baseline. Model predictive control with a fouling state estimator would be the right comparator for the specific claim about latent-state inference, and is not included here.

---

## 6. Reproducibility

All code is included. `perfusion_env.py` holds the plant, fault library and reward; `agents.py` the PID cascade and the NumPy PPO implementation; `study.py` training, paired evaluation and checkpoint selection; `figures.py` the figure builders. Tuning, training, evaluation and sensitivity seeds are fixed in the driver cells. The tuning set (seed 1000), validation set (seed 777000), training stream (seeds 10000+) and test set (seed 2000) are disjoint by construction.

Reported tables are written to `table1_main_results.csv` through `table5_cqa_sensitivity.csv`. `MODEL_NOTES.md` records calibration targets and the physics/assumption split in full.
