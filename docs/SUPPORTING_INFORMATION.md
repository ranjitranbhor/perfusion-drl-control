# Online Resource 1

**Electronic Supplementary Material for:**

PerfusionGym: a reinforcement-learning benchmark for continuous monoclonal antibody perfusion

Ranjit Ranbhor

Odin Pharmaceuticals LLC, Somerset, NJ, USA — rranbor@odinpharm.com — ORCID 0000-0001-5445-4073

*What a learned controller actually buys in continuous perfusion mAb manufacture: the observation window, not the algorithm*

**Ranjit Ranbhor**

Contents: S1 model equations · S2 parameters · S3 fault library · S4 observation and noise model · S5 reward and like-for-like tuning · S6 PPO configuration · S7 MPC and the fouling observer · S8 controller tuning protocols · S9–S13 full result tables · S14 numerical verification · S15 software and reproduction.

---

## S1. Model equations

All quantities are per litre of a constant-volume bioreactor; time is in days. Xv and Xd are viable and non-viable cell density (10⁶ cells/mL ≡ 10⁹ cells/L), G glucose, Q glutamine, L lactate, N ammonium (all mM), Mp total mAb and Ma aggregated mAb (g/L), Mg the galactosylation moment, Rc a normalised cake resistance. Controls are Dp (perfusion rate, VVD), Db (bleed rate, VVD) and Gin (feed glucose, mM). Specific rates q are in pmol/cell/day ≡ mmol/(10⁹ cells)/day, so q·Xv is directly in mM/day.

**Growth, death and specific rates**

```
fT  = exp(-0.5 (dT/1.8)^2)
mu  = mu_max · G/(K_G+G) · Q/(K_Q+Q) · KI_L/(KI_L+L) · KI_N/(KI_N+N) · KX/(KX+Xv) · fT
shear = shear_mult · Dp
kd  = kd0 · (1 + (L/KdL)^2 + (N/KdN)^2) + shear_kd · shear
qG  = (mu/Y_XG + m_G) · G/(Km_G+G)
qQ  = (mu/Y_XQ + m_Q) · Q/(Km_Q+Q)
qL  = lac_shift · Y_LG · qG  -  qL_up · L/(KL_up+L) · KG_shift/(KG_shift+G)
qN  = Y_NQ · qQ  -  qN_up · N/(1+N)
qP  = qP0 · (1 - qP_decay) · (1 + prod_shift · (1 - mu/mu_max)) · fT
Rp  = qP · Xv · 1e-3                       [g/L/day produced]
```

**Cell-retention device**

```
J     = max(Dp - Db, 0)                    [permeate rate, VVD]
dRc   = kf · J · (Xd + 0.02·Xv) · (1 + foul_mult)  -  kb · Rc
S     = clip( S_max/(1 + (Rc/Rc50)^n_sv) - S_hit , 0.05, 1.0 )
TMP   = tmp0 + tmp_c · J · (1 + Rc)
out_p = J·S + Db                           [product removal rate, 1/day]
leak  = (1 - eta_ret) · J
```

**Mass balances**

```
dXv/dt = (mu - kd)·Xv - Db·Xv - leak·Xv
dXd/dt = kd·Xv - Db·Xd - leak·Xd - k_lys·Xd
dG/dt  = Dp·(Gin·feed_err) - Dp·G - qG·Xv
dQ/dt  = Dp·(Qin·feed_err - Q) - qQ·Xv
dL/dt  = qL·Xv - Dp·L
dN/dt  = qN·Xv - Dp·N
dMp/dt = Rp - out_p·Mp
```

**Quality-attribute surrogates (model-conditional)**

```
agg    = k_agg · Mp · (1 + beta_s·shear + beta_t·|dT|)
dMa/dt = h0·Rp + agg - out_p·Ma             ->  f_HMW = Ma/Mp
z      = gal_sN·(gal_Nref - N)/gal_Nref
       + gal_sG·(min(G,gal_Gref) - gal_Gref)/gal_Gref
       + gal_sL·(gal_Lref - L)/gal_Lref  -  gal_sT·|dT|
gal    = 34.0 + gal_span · tanh(z)
dMg/dt = gal·Rp - out_p·Mg                  ->  %Gal_pool = Mg/Mp
```

At quasi-steady state the aggregate fraction is approximately `h0 + k_agg/out_p`, so a fall in sieving raises HMW through residence time alone, with no direct fouling-to-aggregation term. Integration: explicit second-order Runge–Kutta (midpoint), step 1/48 day, 12 substeps per 6 h control interval.

## S2. Parameters

| Parameter | Nominal | Randomisation range | Meaning / unit |
|---|---|---|---|
| mu_max | 0.72 | U(0.60, 0.85) | maximum specific growth rate, 1/day |
| kd0 | 0.012 | U(0.008, 0.018) | basal death rate, 1/day |
| K_G, K_Q | 0.25, 0.08 | fixed | Monod constants, glucose and glutamine (mM) |
| KI_L, KI_N | 120, 9.0 | fixed | growth inhibition by lactate, ammonium (mM) |
| KdL, KdN | 55, 11 | fixed | death half-constants, lactate and ammonium (mM) |
| KX | 170 | fixed | crowding / oxygen-transfer limit (10⁶ cells/mL) |
| k_lys | 0.35 | fixed | lysis rate of non-viable cells, 1/day |
| eta_ret | 0.995 | fixed | cell retention efficiency |
| Y_XG | 0.583 | U(0.50, 0.68) | biomass yield on glucose (10⁹ cells/mmol) |
| m_G | 0.60 | U(0.45, 0.78) | glucose maintenance (pmol/cell/day) |
| Y_XQ, m_Q | 1.60, 0.15 | fixed | glutamine yield and maintenance |
| Y_LG | 0.50 | U(0.42, 0.60) | lactate per glucose (mol/mol) |
| qL_up, KL_up | 0.28, 12 | fixed | lactate uptake capacity and half-constant |
| Y_NQ | 0.45 | U(0.38, 0.54) | ammonium per glutamine |
| qP0 | 20.0 | U(14.0, 27.0) | specific productivity (pg/cell/day) |
| prod_shift | 0.45 | fixed | inverse growth association of productivity |
| Qin | 10.0 | fixed | feed glutamine (mM) |
| kf | 0.00233 | U(0.00185, 0.00290) | cake growth coefficient |
| kb | 0.0040 | fixed | back-transport (ATF backflush) relief, 1/day |
| Rc50, n_sv | 2.40, 2.5 | Rc50 U(2.0, 2.9) | sieving half-resistance and exponent |
| tmp0, tmp_c | 0.05, 0.090 | tmp_c U(0.075, 0.105) | TMP intercept (bar), flux coefficient |
| shear_kd | 0.010 | fixed | shear contribution to death rate |
| h0 | 0.008 | fixed | nascent aggregate fraction |
| k_agg | 0.0240 | U(0.0190, 0.0300) | aggregation rate constant, 1/day |
| beta_s, beta_t | 0.10, 0.35 | fixed | shear, temperature factors on aggregation |
| gal_span | 6.0 | fixed | galactosylation response amplitude (% points) |
| gal_sN | 1.20 | U(0.95, 1.50) | elasticity to ammonium |
| gal_sG | 1.00 | U(0.80, 1.25) | elasticity to glucose limitation |
| gal_sL, gal_sT | 0.55, 0.30 | fixed | elasticities to lactate, temperature deviation |
| gal_Nref / Gref / Lref | 3.60 / 5.00 / 20.0 | fixed | reference drivers (mM); all at reference → 34.0 % |

Action bounds: Dp ∈ [0.40, 3.00] VVD, Db ∈ [0.00, 0.80] VVD, Gin ∈ [20, 80] mM. Specification windows: galactosylation 34.0 % ± 5 % relative (32.3–35.7 %), HMW ≤ 3.0 %, viable cell density 40–85 × 10⁶ cells/mL, TMP ≤ 1.0 bar. Filter end-of-life is the first day sieving falls below 0.70. Metrics are scored over days 4–40 (or 4–90), excluding start-up.

## S3. Fault library

One condition is sampled per scenario with uniform probability at severity s ~ U(0.35, 1.0), on top of the parameter randomisation above. Sign-randomised faults draw direction with probability 0.5.

| Condition | Channel | Magnitude | Nature |
|---|---|---|---|
| none | — | — | healthy plant |
| foul_accel | foul_mult | 1.5 + 4.0 s | cake growth 2.5–5.5× nominal |
| sieve_step | S_hit | 0.10 + 0.25 s | step loss of product transmission |
| feed_dilute | feed_err | 1 − (0.15 + 0.35 s) | 15–50 % dilute medium |
| pump_drift | pump_drift | ±(0.10 + 0.20 s) | perfusion pump 10–30 % off command |
| bleed_fail | bleed_fail | 1 − s | partial to total loss of bleed |
| glc_sensor | glc_bias | ±0.6(0.25 + 0.55 s) | glucose reading biased; plant healthy |
| vcd_sensor | vcd_bias | 1 − (0.15 + 0.30 s) | capacitance probe reads 15–45 % low |
| temp_exc | dT | ±(0.8 + 1.6 s) | temperature excursion, °C |
| prod_decay | qP_decay | 0.15 + 0.30 s | 15–45 % loss of specific productivity |
| lactate_shift | lac_shift | 1 + 0.35 + 0.45 s | metabolic shift to higher lactate |
| shear_fault | shear_mult | 1 + 0.8 + 1.4 s | elevated ATF hydrodynamic shear |
| harvest_restrict | Dp_cap | 3.0 − (0.9 + 1.0 s) | permeate capacity capped |

`glc_sensor` and `vcd_sensor` are observation-only faults: the plant is healthy and the controller is lied to.

## S4. Observation and noise model

| # | Signal | Noise | Note |
|---|---|---|---|
| 1 | viable cell density | 6 % CV | capacitance; multiplied by vcd_bias |
| 2 | glucose | 4 % CV + 0.12 mM | multiplied by glc_bias |
| 3 | lactate | 5 % CV | |
| 4 | ammonium | 8 % CV | |
| 5 | transmembrane pressure | 2 % CV | |
| 6 | commanded perfusion rate | none | as applied, including pump fault |
| 7 | commanded bleed rate | none | |
| 8 | at-line titre | 8 % CV | refreshed every 12 h, held between |
| 9 | permeate flux | none | derived from applied flows |
| 10 | elapsed run fraction | none | |
| 11 | feed glucose setpoint | none | |
| 12 | TMP time derivative | derived | finite difference over one control step |

No controller measures galactosylation, HMW, sieving coefficient or cake resistance. PID, PID+ and both MPC variants use the most recent frame. DRL-c and DRL-y stack the last six frames (36 h) plus the previous action, running-normalised and clipped to ±10 (dimension 75). The memoryless agents use one frame plus the previous action (dimension 15). Feed and pump fluctuation are an Ornstein–Uhlenbeck process (coefficient 0.85) at 3 % on perfusion and 4 % on feed glucose.

## S5. Reward, and like-for-like tuning

Let e_gal and e_hmw be the amounts by which pooled galactosylation and HMW exceed specification, e_vcd the cell-density band excess scaled by 10, e_tmp the TMP excess over 1 bar, Δa the sum of absolute normalised action changes. Margin terms activate at 75 % and 80 % of the respective limits. prod_win is 1 after day 4 and 0 during start-up.

```
r = w_harv · harvest_rate · dt
  + prod_win · ( - w_gal_viol·1[e_gal>0] - w_hmw_viol·1[e_hmw>0]
                 - w_gal_q·e_gal^2       - w_hmw_q·e_hmw^2
                 - w_gal_marg·m_gal^2    - w_hmw_marg·m_hmw^2
                 - w_vcd_q·e_vcd^2       - w_vcd_viol·1[VCD out of band] )
  - w_tmp_q·e_tmp^2 - w_dact·Δa
```

| Weight | Yield-weighted (DRL-y, DRL-m) | Constrained (all others) | Role |
|---|---|---|---|
| w_harv | 2.0 | 2.0 | harvest rate |
| w_gal_viol, w_hmw_viol | 2.0, 2.0 | 2.0, 2.0 | fixed penalty per step out of specification |
| w_gal_q, w_hmw_q | 0.80, 900 | 0.80, 900 | quadratic excess beyond the limit |
| w_gal_marg, w_hmw_marg | 0.50, 0.50 | 0.50, 0.50 | barrier inside the window |
| w_vcd_q | 0.25 | 0.60 | quadratic cell-density band excess |
| w_vcd_viol | 0.0 | 2.0 | fixed penalty per step outside the band |
| w_tmp_q | 2.0 | 2.0 | TMP excursion |
| w_dact | 0.05 | 0.05 | actuator movement |

**Like-for-like tuning.** PID, PID+, MPC, MPC-blind, DRL-c and DRL-mc were all tuned or trained against the constrained objective and are scored on it. DRL-y and DRL-m are retained only to demonstrate the reward-specification effect and are explicitly labelled as such.

An earlier version of this study tuned the PID gains on the yield-weighted objective while training the agent on the constrained one. That mismatch produced two results that do not survive correction: an apparent +10.3-day filter-life advantage over 90-day runs, and an apparent 12 % productivity cost. The yield-tuned PID ran at higher cell density (setpoint 78 vs 62 × 10⁶ cells/mL) and fouled faster, which manufactured the filter-life gap; re-tuning PID on the constrained objective removed it entirely and reversed the sign of the productivity difference. Both figures appeared in a complete draft and survived an internal numerical check, because the check verified that the reported numbers matched the computation — not that the comparison was fair.

## S6. PPO configuration

| Setting | Value |
|---|---|
| Policy network | 64 × 64 tanh MLP, linear mean head (output scale 0.01) |
| Value network | separate 64 × 64 tanh MLP |
| Action distribution | diagonal Gaussian, state-independent log σ from −0.9, clipped to [−3.0, 0.5] |
| Action squashing | logistic, then affine to the action bounds |
| Discount γ, GAE λ | 0.99, 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.004 |
| Optimiser | Adam, lr 3 × 10⁻⁴, global gradient-norm clip 0.5 |
| Epochs / minibatch | 4 / 1024 |
| Batch per iteration | 96 reactors × 160 control steps = 15 360 transitions |
| Iterations | 360 (≈5.53 × 10⁶ simulated control steps) |
| Observation normalisation | running mean/variance, clipped to ±10 |
| Checkpoint selection | best return on a fixed 192-scenario validation set, every 20 iterations |
| Implementation | NumPy, hand-written forward and backward passes |

Selected checkpoints: DRL-y iteration 300 (validation return +26.3), DRL-c iteration 320 (+8.4), DRL-m iteration 180 (−29.9), DRL-mc iteration 160 (−70.9).

## S7. MPC and the fouling observer

**Observer.** Directly measured states (VCD, glucose, lactate, ammonium) are first-order smoothed with gain α. Reactor mAb is reconstructed from at-line titre divided by the sieving estimate. Non-viable cells, glutamine and aggregate are propagated model-only. The cake resistance is predicted from the nominal fouling model and corrected against the transmembrane-pressure residual, which is the only measurement carrying information about it:

```
Rc_meas = (TMP_meas - tmp0)/(tmp_c · J) - 1,  clipped to [0, 12]
Rc_hat  <- (1 - k_rc)·Rc_hat + k_rc·Rc_meas
```

The predictor carries **nominal** parameters while the plant is randomised, so tmp0 and tmp_c are systematically wrong in every scenario. An optional online correction adapts three multiplicative factors (growth, glucose demand, productivity) from one-step prediction residuals, with gain β.

**Observer accuracy**, measured over 120 scenarios spanning the full fault library, days 4–40: Pearson r = 0.971 between estimated and true cake resistance; median absolute error 0.101 in normalised resistance units; median relative error 31.6 %; mean true Rc 0.528 against mean estimate 0.502.

**Controller.** The action is held constant over the horizon (one move block) and chosen by a two-stage grid search — a coarse 5 × 3 × 3 grid over the normalised action box, then a 3 × 3 × 3 refinement at ±0.15 around the coarse optimum — scoring each candidate by rolling the nominal model forward and accumulating the same objective the other controllers are scored on, plus a terminal penalty w_rc on predicted cake resistance. Only the first action is applied. **MPC-blind** is identical with the cake-resistance estimate pinned to zero.

## S8. Controller tuning protocols

All searches use the same 96-scenario tuning set (seed 1000), disjoint from the test sets, and score on the constrained objective.

| Controller | Parameters searched | Combinations | Selected |
|---|---|---|---|
| PID | cspr {0.020, 0.026, 0.032, 0.038}; VCD setpoint {55, 62, 70, 78}; glucose setpoint {4.0, 5.5, 7.0}; kp_b {0.035, 0.06}; ki_b {0.01, 0.03}; kp_g {2.0, 3.5}; ki_g {0.8, 1.6} | 768 | 0.032 / 62 / 4.0 / 0.06 / 0.01 / 2.0 / 0.8 |
| PID+ | tmp_trig {0.25, 0.40, 0.55}; k_tmp {0.4, 0.9, 1.6}; k_tmp_bleed {0.05, 0.15, 0.30} | 27 | 0.25 / 0.9 / 0.30 |
| MPC + observer | w_rc {0, 1.5, 4.0}; horizon {8, 14} steps of 0.5 d; adaptation β {0, 0.35, 0.6}; observer gain k_rc {0.12, 0.30} | 36 (+12 earlier on step size and α) | w_rc 1.5, horizon 8, β 0, k_rc 0.12, α 0.7 |
| MPC blind | w_rc {0, 1.5}; horizon {8, 14}; β {0, 0.35, 0.6} | 12 | w_rc 0, horizon 8, β 0.35 |

Longer MPC horizons were tried and tuned worse, not better: at horizon 14 × 0.5 d the deviation rate rose from 0.41 to 0.47 on the tuning set, because compounding error in the nominal predictor outweighs the longer lookahead.

## S9. Main results, all controllers

| Controller | Prod. | Galact. | HMW | VCD | Dev. rate | RFT | Filter life (d) | Peak TMP | Harvest (g/L) |
|---|---|---|---|---|---|---|---|---|---|
| PID | 1.410 | 0.745 | 0.838 | 0.908 | 0.421 | 0.211 | 37.059 | 0.419 | 56.387 |
| PID+ | 1.405 | 0.741 | 0.847 | 0.909 | 0.413 | 0.210 | 36.951 | 0.465 | 56.205 |
| MPC + observer | 1.200 | 0.746 | 0.888 | 0.878 | 0.412 | 0.089 | 36.660 | 0.504 | 47.983 |
| MPC blind | 1.435 | 0.752 | 0.857 | 0.887 | 0.430 | 0.246 | 36.859 | 0.508 | 57.390 |
| DRL-y | 1.773 | 0.923 | 0.855 | 0.495 | 0.620 | 0.441 | 36.188 | 0.617 | 70.921 |
| DRL-c | 1.522 | 0.928 | 0.854 | 0.898 | 0.279 | 0.482 | 37.452 | 0.515 | 60.882 |
| DRL-m | 1.719 | 0.828 | 0.793 | 0.594 | 0.604 | 0.404 | 37.405 | 0.372 | 68.772 |
| DRL-mc | 1.528 | 0.840 | 0.777 | 0.867 | 0.407 | 0.443 | 37.567 | 0.348 | 61.131 |

*Table S1. Means over 1000 held-out 40-day fault scenarios.*

## S10. Full paired contrasts against tuned PID

Every controller against the tuned PID cascade on the 1000-scenario 40-day test
set, with exact Wilcoxon signed-rank p-values. All controllers were tuned or
trained on the constrained preset and are scored on it.

| Controller | Metric | Mean diff. | 95 % bootstrap CI | Wilcoxon p |
|---|---|---|---|---|
| PID+ | Productivity (g/L/d) | -0.0046 | [-0.0055, -0.0037] | 7x10^-124 |
| PID+ | Galactosylation in spec | -0.0033 | [-0.0095, +0.0026] | 0.05264 |
| PID+ | HMW in spec | +0.0095 | [+0.0075, +0.0117] | 2x10^-26 |
| PID+ | VCD band in spec | +0.0002 | [+0.0001, +0.0004] | 0.006726 |
| PID+ | Deviation rate | -0.0078 | [-0.0119, -0.0036] | 9x10^-12 |
| PID+ | Right-first-time | -0.0010 | [-0.0070, +0.0050] | 0.7389 |
| PID+ | Filter life (d) | -0.1075 | [-0.1305, -0.0855] | 5x10^-20 |
| MPC + observer | Productivity (g/L/d) | -0.2101 | [-0.2316, -0.1875] | 2x10^-81 |
| MPC + observer | Galactosylation in spec | +0.0016 | [-0.0248, +0.0275] | 0.0556 |
| MPC + observer | HMW in spec | +0.0504 | [+0.0415, +0.0596] | 4x10^-44 |
| MPC + observer | VCD band in spec | -0.0298 | [-0.0501, -0.0097] | 8x10^-9 |
| MPC + observer | Deviation rate | -0.0085 | [-0.0350, +0.0182] | 0.9607 |
| MPC + observer | Right-first-time | -0.1220 | [-0.1500, -0.0940] | 1x10^-16 |
| MPC + observer | Filter life (d) | -0.3985 | [-0.5470, -0.2645] | 4x10^-5 |
| MPC blind | Productivity (g/L/d) | +0.0251 | [+0.0132, +0.0374] | 0.1276 |
| MPC blind | Galactosylation in spec | +0.0071 | [-0.0158, +0.0292] | 0.9841 |
| MPC blind | HMW in spec | +0.0191 | [+0.0126, +0.0255] | 8x10^-28 |
| MPC blind | VCD band in spec | -0.0216 | [-0.0281, -0.0157] | 1x10^-14 |
| MPC blind | Deviation rate | +0.0093 | [-0.0116, +0.0305] | 0.4206 |
| MPC blind | Right-first-time | +0.0350 | [-0.0020, +0.0720] | 0.06397 |
| MPC blind | Filter life (d) | -0.1993 | [-0.3073, -0.0940] | 0.0003989 |
| DRL-y | Productivity (g/L/d) | +0.3633 | [+0.3464, +0.3793] | 9x10^-140 |
| DRL-y | Galactosylation in spec | +0.1784 | [+0.1559, +0.2005] | 2x10^-54 |
| DRL-y | HMW in spec | +0.0177 | [+0.0056, +0.0299] | 1x10^-6 |
| DRL-y | VCD band in spec | -0.4132 | [-0.4318, -0.3942] | 2x10^-147 |
| DRL-y | Deviation rate | +0.1993 | [+0.1701, +0.2280] | 7x10^-34 |
| DRL-y | Right-first-time | +0.2300 | [+0.1960, +0.2650] | 3x10^-33 |
| DRL-y | Filter life (d) | -0.8712 | [-1.1193, -0.6187] | 2x10^-19 |
| DRL-c | Productivity (g/L/d) | +0.1124 | [+0.0945, +0.1286] | 5x10^-95 |
| DRL-c | Galactosylation in spec | +0.1837 | [+0.1606, +0.2060] | 7x10^-56 |
| DRL-c | HMW in spec | +0.0167 | [+0.0051, +0.0284] | 8x10^-14 |
| DRL-c | VCD band in spec | -0.0100 | [-0.0164, -0.0036] | 3x10^-16 |
| DRL-c | Deviation rate | -0.1418 | [-0.1650, -0.1189] | 3x10^-31 |
| DRL-c | Right-first-time | +0.2710 | [+0.2370, +0.3050] | 3x10^-45 |
| DRL-c | Filter life (d) | +0.3930 | [+0.2055, +0.5920] | 0.001061 |
| DRL-mc | Productivity (g/L/d) | +0.1186 | [+0.1039, +0.1328] | 6x10^-64 |
| DRL-mc | Galactosylation in spec | +0.0954 | [+0.0741, +0.1166] | 4x10^-24 |
| DRL-mc | HMW in spec | -0.0607 | [-0.0739, -0.0479] | 1x10^-9 |
| DRL-mc | VCD band in spec | -0.0412 | [-0.0576, -0.0255] | 5x10^-23 |
| DRL-mc | Deviation rate | -0.0137 | [-0.0373, +0.0103] | 0.6788 |
| DRL-mc | Right-first-time | +0.2320 | [+0.2000, +0.2650] | 3x10^-38 |
| DRL-mc | Filter life (d) | +0.5082 | [+0.3620, +0.6663] | 6x10^-13 |

Table generated from the evaluation caches by `scripts/05_build_si.py`.

| Metric | Controller | Δ vs PID | CI | Wilcoxon p |
|---|---|---|---|---|
| productivity (g/L/d) | PID+ | -0.0046 | [-0.0055, -0.0037] | 8.4e-131 |
| productivity (g/L/d) | MPC + observer | -0.2101 | [-0.2316, -0.1875] | 2.5e-81 |
| productivity (g/L/d) | MPC blind | +0.0251 | [+0.0132, +0.0374] | 0.128 |
| productivity (g/L/d) | DRL-y | +0.3633 | [+0.3464, +0.3793] | 9.4e-140 |
| productivity (g/L/d) | DRL-c | +0.1124 | [+0.0945, +0.1286] | 5.5e-95 |
| productivity (g/L/d) | DRL-m | +0.3096 | [+0.2941, +0.3245] | 5.4e-132 |
| productivity (g/L/d) | DRL-mc | +0.1186 | [+0.1039, +0.1328] | 5.7e-64 |
| galactosylation in-spec | PID+ | -0.0033 | [-0.0095, +0.0026] | 0.00674 |
| galactosylation in-spec | MPC + observer | +0.0016 | [-0.0248, +0.0275] | 0.0154 |
| galactosylation in-spec | MPC blind | +0.0071 | [-0.0158, +0.0292] | 0.695 |
| galactosylation in-spec | DRL-y | +0.1784 | [+0.1559, +0.2005] | 4.2e-50 |
| galactosylation in-spec | DRL-c | +0.1837 | [+0.1606, +0.2060] | 2.6e-54 |
| galactosylation in-spec | DRL-m | +0.0834 | [+0.0633, +0.1033] | 1.2e-20 |
| galactosylation in-spec | DRL-mc | +0.0954 | [+0.0741, +0.1166] | 1.0e-27 |
| HMW in-spec | PID+ | +0.0095 | [+0.0075, +0.0117] | 5.4e-16 |
| HMW in-spec | MPC + observer | +0.0504 | [+0.0415, +0.0596] | 2.4e-53 |
| HMW in-spec | MPC blind | +0.0191 | [+0.0126, +0.0255] | 1.2e-36 |
| HMW in-spec | DRL-y | +0.0177 | [+0.0056, +0.0299] | 7.3e-12 |
| HMW in-spec | DRL-c | +0.0167 | [+0.0051, +0.0284] | 4.3e-23 |
| HMW in-spec | DRL-m | -0.0444 | [-0.0543, -0.0349] | 0.0038 |
| HMW in-spec | DRL-mc | -0.0607 | [-0.0739, -0.0479] | 0.0387 |
| VCD band in-spec | PID+ | +0.0002 | [+0.0001, +0.0004] | 0.533 |
| VCD band in-spec | MPC + observer | -0.0298 | [-0.0501, -0.0097] | 6.4e-11 |
| VCD band in-spec | MPC blind | -0.0216 | [-0.0281, -0.0157] | 8.7e-4 |
| VCD band in-spec | DRL-y | -0.4132 | [-0.4318, -0.3942] | 4.7e-151 |
| VCD band in-spec | DRL-c | -0.0100 | [-0.0164, -0.0036] | 7.9e-23 |
| VCD band in-spec | DRL-m | -0.3142 | [-0.3353, -0.2929] | 2.8e-121 |
| VCD band in-spec | DRL-mc | -0.0412 | [-0.0576, -0.0255] | 8.1e-33 |
| deviation rate | PID+ | -0.0078 | [-0.0119, -0.0036] | 7.6e-13 |
| deviation rate | MPC + observer | -0.0085 | [-0.0350, +0.0182] | 0.811 |
| deviation rate | MPC blind | +0.0093 | [-0.0116, +0.0305] | 0.335 |
| deviation rate | DRL-y | +0.1993 | [+0.1701, +0.2280] | 1.1e-33 |
| deviation rate | DRL-c | -0.1418 | [-0.1650, -0.1189] | 2.8e-31 |
| deviation rate | DRL-m | +0.1838 | [+0.1572, +0.2106] | 7.1e-42 |
| deviation rate | DRL-mc | -0.0137 | [-0.0373, +0.0103] | 0.557 |
| right-first-time | PID+ | -0.0010 | [-0.0070, +0.0050] | 0.95 |
| right-first-time | MPC + observer | -0.1220 | [-0.1500, -0.0940] | 2.1e-10 |
| right-first-time | MPC blind | +0.0350 | [-0.0020, +0.0720] | 0.101 |
| right-first-time | DRL-y | +0.2300 | [+0.1960, +0.2650] | 9.7e-27 |
| right-first-time | DRL-c | +0.2710 | [+0.2370, +0.3050] | 2.5e-36 |
| right-first-time | DRL-m | +0.1930 | [+0.1610, +0.2250] | 6.6e-21 |
| right-first-time | DRL-mc | +0.2320 | [+0.2000, +0.2650] | 7.1e-29 |
| filter life (d) | PID+ | -0.1075 | [-0.1305, -0.0855] | 2.6e-10 |
| filter life (d) | MPC + observer | -0.3985 | [-0.5470, -0.2645] | 0.101 |
| filter life (d) | MPC blind | -0.1992 | [-0.3073, -0.0940] | 0.026 |
| filter life (d) | DRL-y | -0.8712 | [-1.1192, -0.6187] | 1.3e-23 |
| filter life (d) | DRL-c | +0.3930 | [+0.2055, +0.5920] | 0.0854 |
| filter life (d) | DRL-m | +0.3462 | [+0.1932, +0.5095] | 0.00534 |
| filter life (d) | DRL-mc | +0.5082 | [+0.3620, +0.6663] | 5.9e-7 |
| peak TMP (bar) | PID+ | +0.0460 | [+0.0398, +0.0525] | 1.8e-158 |
| peak TMP (bar) | MPC + observer | +0.0848 | [+0.0767, +0.0931] | 9.4e-115 |
| peak TMP (bar) | MPC blind | +0.0885 | [+0.0810, +0.0958] | 3.0e-138 |
| peak TMP (bar) | DRL-y | +0.1979 | [+0.1793, +0.2156] | 2.1e-112 |
| peak TMP (bar) | DRL-c | +0.0953 | [+0.0786, +0.1106] | 1.5e-98 |
| peak TMP (bar) | DRL-m | -0.0469 | [-0.0595, -0.0356] | 0.00215 |
| peak TMP (bar) | DRL-mc | -0.0712 | [-0.0832, -0.0605] | 3.8e-91 |

*Table S2. Paired differences over 1000 scenarios; 10 000-sample bootstrap percentile intervals and Wilcoxon signed-rank p-values. Pairing is on plant parameters and measurement-noise seeds.*

## S11. Full results by fault condition

| fault | n | PID dev | MPC dev | DRL-c dev | PID RFT | MPC RFT | DRL-c RFT | PID life | DRL-c life |
|---|---|---|---|---|---|---|---|---|---|
| none | 65 | 0.065 | 0.204 | 0.045 | 0.508 | 0.154 | 0.738 | 40.000 | 40.000 |
| foul accel | 72 | 0.458 | 0.505 | 0.424 | 0.042 | 0.000 | 0.014 | 20.330 | 23.340 |
| sieve step | 68 | 0.268 | 0.207 | 0.294 | 0.250 | 0.118 | 0.441 | 24.350 | 22.450 |
| feed dilute | 73 | 0.692 | 0.407 | 0.209 | 0.014 | 0.014 | 0.233 | 40.000 | 40.000 |
| pump drift | 87 | 0.292 | 0.398 | 0.131 | 0.276 | 0.057 | 0.632 | 40.000 | 40.000 |
| bleed fail | 88 | 0.408 | 0.911 | 0.493 | 0.307 | 0.261 | 0.568 | 35.010 | 40.000 |
| glc sensor | 70 | 0.242 | 0.248 | 0.106 | 0.343 | 0.129 | 0.671 | 40.000 | 40.000 |
| vcd sensor | 65 | 0.929 | 0.257 | 0.669 | 0.015 | 0.077 | 0.738 | 39.950 | 39.870 |
| temp exc | 82 | 0.876 | 0.732 | 0.390 | 0.000 | 0.024 | 0.000 | 40.000 | 39.950 |
| prod decay | 82 | 0.077 | 0.258 | 0.132 | 0.512 | 0.110 | 0.671 | 40.000 | 40.000 |
| lactate shift | 71 | 0.450 | 0.196 | 0.115 | 0.113 | 0.127 | 0.746 | 40.000 | 39.930 |
| shear fault | 92 | 0.306 | 0.392 | 0.317 | 0.196 | 0.043 | 0.337 | 39.800 | 38.500 |
| harvest restrict | 85 | 0.446 | 0.455 | 0.285 | 0.153 | 0.047 | 0.553 | 40.000 | 40.000 |

*Table S3. Deviation rate, right-first-time (RFT) and filter life by fault condition. Filter life is censored at 40 days.*

## S12. Extended 90-day runs, and the censoring of membrane life

Filter life is right-censored at the run horizon: a run in which the sieving
coefficient never falls below the end-of-life threshold is recorded at the
horizon, not at a failure time. A large share of scenario pairs therefore
carries no information about the difference between two controllers, and a
whole-sample mean difference understates the effect while a Wilcoxon test over
non-tied pairs overstates its precision. Both are reported below, together with
the quantity that is not censored: the *fraction of runs that reach end of
life*, compared by an exact McNemar test on discordant pairs.

| Horizon | Controller | Runs reaching EOL | Pairs uninformative (neither) | Discordant (this / PID) | Exact McNemar p | Whole-sample mean diff. (d) | 95 % CI |
|---|---|---|---|---|---|---|---|
| 40 d (n=1000) | PID (reference) | 0.153 | — | — | — | — | — |
| 40 d (n=1000) | DRL-c | 0.167 | 0.797 | 50 / 36 | 0.1606 | +0.393 | [+0.205, +0.592] |
| 40 d (n=1000) | DRL-mc | 0.131 | 0.839 | 8 / 30 | 0.000472 | +0.508 | [+0.362, +0.666] |
| 40 d (n=1000) | MPC + observer | 0.196 | 0.797 | 50 / 7 | 4x10^-9 | -0.399 | [-0.547, -0.265] |
| 90 d (n=300) | PID (reference) | 0.510 | — | — | — | — | — |
| 90 d (n=300) | DRL-c | 0.680 | 0.250 | 72 / 21 | 1x10^-7 | -1.520 | [-3.308, +0.357] |
| 90 d (n=300) | DRL-mc | 0.507 | 0.410 | 24 / 25 | 1 | +2.019 | [+0.914, +3.087] |
| 90 d (n=300) | MPC + observer | 0.477 | 0.427 | 19 / 29 | 0.1934 | -0.136 | [-1.776, +1.392] |

Reading the table. At 40 days almost four-fifths of pairs are uninformative and
the fraction of runs reaching end of life does not differ between PID and DRL-c
(p = 0.16); the agent changes when a membrane fails, not whether it fails. At 90
days a quarter of pairs are uninformative and the comparison is decisive in the
adverse direction: DRL-c reaches end of life in 68.0 % of runs against PID's
51.0 % (72 discordant pairs against 21, p = 1x10^-7). The mean difference of
-1.52 days, whose bootstrap interval spans zero, should not be read as an
absence of effect. MPC with the observer is also significantly worse than PID on
end-of-life incidence at 40 days (0.196 against 0.153, p = 4x10^-9), while the
memoryless agent, which runs at a markedly lower flux, is significantly better
(0.131, p = 0.0005).

| Controller | Prod. | Galact. | HMW | VCD | Dev. rate | RFT | Filter life (d) | Reached EOL | Harvest (g/L) |
|---|---|---|---|---|---|---|---|---|---|
| PID | 1.424 | 0.743 | 0.722 | 0.890 | 0.527 | 0.157 | 71.680 | 0.510 | 128.189 |
| PID+ | 1.400 | 0.732 | 0.741 | 0.877 | 0.508 | 0.160 | 69.528 | 0.597 | 126.037 |
| MPC + observer | 1.188 | 0.742 | 0.784 | 0.888 | 0.458 | 0.047 | 71.544 | 0.477 | 106.938 |
| MPC blind | 1.511 | 0.748 | 0.693 | 0.865 | 0.546 | 0.123 | 64.969 | 0.660 | 135.962 |
| DRL-y | 1.711 | 0.922 | 0.652 | 0.619 | 0.613 | 0.140 | 61.375 | 0.797 | 154.002 |
| DRL-c | 1.516 | 0.940 | 0.707 | 0.890 | 0.400 | 0.230 | 70.160 | 0.680 | 136.449 |
| DRL-m | 1.642 | 0.843 | 0.608 | 0.772 | 0.574 | 0.137 | 72.165 | 0.573 | 147.818 |
| DRL-mc | 1.521 | 0.856 | 0.637 | 0.897 | 0.476 | 0.213 | 73.699 | 0.507 | 136.860 |

*Table S4. 300 paired 90-day scenarios. "Reached EOL" is the fraction of runs in which sieving fell below 0.70 before day 90.*

Paired contrasts against PID over 90 days: MPC + observer, filter life −0.14 d (CI −1.78 to 1.39) and deviation rate −0.069 (CI −0.118 to −0.019); DRL-c, filter life −1.52 d (CI −3.31 to 0.36, p = 0.005), deviation rate −0.127 (CI −0.169 to −0.087) and cumulative harvest +8.3 g/L; DRL-mc, filter life +2.02 d (CI 0.91 to 3.09).

## S13. CQA-surrogate sensitivity, in full

| Perturbation | PID dev | MPC dev | DRL-c dev | Δ dev | lo | hi | PID RFT | DRL-c RFT | Δ RFT |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.449 | 0.432 | 0.308 | -0.141 | -0.185 | -0.098 | 0.180 | 0.467 | 0.287 |
| k_agg x0.5 | 0.334 | 0.384 | 0.193 | -0.141 | -0.183 | -0.099 | 0.343 | 0.637 | 0.293 |
| k_agg x1.5 | 0.806 | 0.692 | 0.719 | -0.088 | -0.125 | -0.051 | 0.013 | 0.120 | 0.107 |
| gal sens x0.5 | 0.310 | 0.221 | 0.281 | -0.029 | -0.054 | -0.005 | 0.387 | 0.650 | 0.263 |
| gal sens x1.5 | 0.584 | 0.579 | 0.449 | -0.135 | -0.188 | -0.082 | 0.063 | 0.287 | 0.223 |
| gal span x0.6 | 0.301 | 0.241 | 0.243 | -0.058 | -0.086 | -0.030 | 0.360 | 0.637 | 0.277 |
| gal span x1.6 | 0.629 | 0.620 | 0.485 | -0.143 | -0.195 | -0.090 | 0.040 | 0.247 | 0.207 |
| h0 x2 | 0.852 | 0.740 | 0.775 | -0.076 | -0.110 | -0.043 | 0.010 | 0.083 | 0.073 |

*Table S5. Sensitivity of the DRL-c advantage to the quality-attribute correlations, 300 paired scenarios per row, with already-trained policies and no retraining. Every deviation-rate and right-first-time interval excludes zero.*

## S14. Numerical verification

Every numerical claim in the manuscript was checked programmatically against the stored evaluation arrays: all entries of Tables 1 and 2, all bootstrap interval endpoints, the window-decomposition percentages, the MPC-versus-blind contrasts, the 90-day claims, the by-fault figures quoted in the text, and the sensitivity ranges. Approximately 150 assertions were evaluated with tolerances of 0.0015 on fractions and rates, 0.012 on interval endpoints and 0.02–0.05 on day-valued quantities. All passed. One narrative claim failed the check on first pass — the manuscript stated that DRL-c improved on PID in 10 of 13 fault conditions where the computed figure is 9 — and was corrected.

This verification confirms that reported numbers match the computation. It does **not** confirm that a comparison is fair; see S5 for a case where it was not.

## S15. Software and reproduction

Python 3.13 with NumPy 2.5, SciPy 1.18, pandas 3.0, Matplotlib 3.11. No GPU and no deep-learning framework: PPO is implemented directly in NumPy with hand-written forward and backward passes. Total runtime about 30 minutes on two CPU cores.

Code, result tables and figure scripts: https://github.com/ranjitranbhor/perfusion-drl-control (MIT licence).

| Script | Produces | Runtime |
|---|---|---|
| 01_tune_pid.py | PID and PID+ gains | ≈5 min |
| 02_train_agents.py | four trained policies | ≈12 min |
| 03_evaluate.py | tables 1–5 | ≈5 min |
| 04_make_figures.py | figures 1–4 | ≈15 s |
| 05_build_si.py | this document's tables | ≈1 s |

Scenario sets are disjoint by construction: tuning seed 1000, validation seed 777000, training stream seeds 10000+, 40-day test seed 2000, 90-day test seed 6000.
