# What a learned controller actually buys in continuous perfusion mAb manufacture

A fully computational study. A vectorised ODE simulator of a continuous CHO
perfusion plant, carrying an **explicit cell-retention-device fouling state**, is
used to benchmark four controller families over 1000 paired fault scenarios:
a tuned PID cascade, PID with a transmembrane-pressure fouling rule, model
predictive control with and without an observer for the latent fouling state,
and PPO agents with and without a 36 h observation window.

The design lets the latent state be withheld, estimated, or inferred:

| Controller | Access to the unmeasured cake resistance |
|---|---|
| PID | none |
| PID+ | a late, indirect symptom (transmembrane pressure) |
| MPC + observer | an explicit estimate (Pearson r = 0.97 against truth) |
| DRL-c | must infer it from a 36 h measurement window |
| DRL-mc | same policy class, one measurement frame only |

## Headline results

Over 1000 held-out 40-day fault scenarios, paired on plant parameters and
measurement-noise seeds, **with every controller tuned or trained on the same
constrained objective**:

| | PID | MPC + obs | DRL-mc | DRL-c |
|---|---|---|---|---|
| Productivity (g/L/day) | 1.410 | 1.200 | 1.528 | **1.522** |
| Galactosylation in spec | 0.745 | 0.746 | 0.840 | **0.928** |
| HMW in spec | 0.838 | 0.888 | 0.777 | **0.855** |
| Deviation rate | 0.421 | 0.412 | 0.407 | **0.279** |
| Right-first-time | 0.211 | 0.089 | 0.443 | **0.482** |
| Filter life (days) | 37.06 | 36.66 | 37.57 | 37.45 |

1. **DRL-c dominates PID.** Better on productivity (+0.112, CI 0.095–0.129),
   galactosylation (+0.184), HMW (+0.017), deviation rate (−0.142) and
   right-first-time (0.211 → 0.482) simultaneously. No yield-for-quality
   trade-off.
2. **The advantage is the observation window, not the policy class.** The
   memoryless agent shows *no significant* deviation-rate improvement over PID
   (−0.014, CI −0.037 to 0.010, p = 0.56). The 36 h window accounts for **90 %**
   of the full agent's deviation-rate advantage.
3. **An accurate observer does not rescue MPC.** The observer tracks the latent
   cake resistance at r = 0.97, yet MPC using it is worse than the same MPC run
   blind on right-first-time (−0.157) and productivity (−0.235 g/L/day). A
   four-day optimisation horizon cannot act on a twenty-day phenomenon, and
   longer horizons tuned worse because of compounding model error.
4. **Negative result: filter life is not improved.** Over 90-day runs DRL-c
   reaches end-of-life *more* often than PID (0.68 vs 0.51 of runs).

## A methodological warning

An earlier version of this study tuned PID on a *yield-weighted* objective while
training the agent on the *constrained* one. That mismatch produced an apparent
+10.3-day filter-life advantage and an apparent 12 % productivity cost. **Both
were artefacts.** The yield-tuned PID ran at higher cell density and fouled
faster. Re-tuning PID on the constrained objective removed the filter-life gap
entirely and reversed the sign of the productivity difference.

The numbers in that draft were all verified against the computation and all
passed. Verification confirms that reported numbers match the code; it does not
confirm that a comparison is fair. `scripts/01_tune_pid.py` now tunes every
classical baseline on the same objective the agents are trained against.

## What is physics and what is assumption

See [`docs/MODEL_NOTES.md`](docs/MODEL_NOTES.md).

- **Mass-balance quantities** — cell density, nutrients, metabolites, titre,
  productivity, flux, transmembrane pressure, sieving, filter life. These follow
  from conservation of mass and carry the comparative results.
- **CQA surrogates** — galactosylation and HMW are literature-informed
  correlations, not mechanistic models. The agent's reward contains them, so
  quality claims are **model-conditional**. No glycan, SEC or any other
  analytical data were generated or used.

## Repository layout

```
src/        perfusion_env.py   plant, fault library, reward
            agents.py          PID cascade, MPC + fouling observer, NumPy PPO
            study.py           training, paired evaluation, checkpoint selection
scripts/    01_tune_pid.py     tune PID, PID+, MPC, MPC-blind   (~8 min)
            02_train_agents.py train four PPO policies          (~12 min)
            03_evaluate.py     1000 scenarios, 90 d, sensitivity (~5 min)
            04_make_figures.py regenerate figures 1-4            (~15 s)
            05_build_si.py     build SI tables from the CSVs     (~1 s)
results/    tables/*.csv, figures/*.png
docs/       MANUSCRIPT.md/.docx, SUPPORTING_INFORMATION.md/.docx, MODEL_NOTES.md
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd scripts && python 01_tune_pid.py && python 02_train_agents.py \
  && python 03_evaluate.py && python 04_make_figures.py
```

CPU only; no GPU and no deep-learning framework. PPO is implemented directly in
NumPy with hand-written forward and backward passes, which is why
`requirements.txt` has four entries. About 30 minutes on two cores.

Scenario sets are disjoint by construction: tuning seed 1000, validation seed
777000, training stream seeds 10000+, 40-day test seed 2000, 90-day test seed
6000.

## Limitations

Sim-to-sim; no transfer to a physical bioreactor is established. The MPC result
is a statement about one competent implementation, not about MPC as a method.
pH, dissolved oxygen and osmolality are not modelled. Aggregation is first-order
in reactor product concentration. The objective does not price membrane life,
which is why filter life comes out as it does. See the manuscript's Limitations.

## Licence

MIT. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
