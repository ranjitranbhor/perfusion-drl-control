# Fouling-aware deep reinforcement learning control of a simulated CHO perfusion plant

A fully computational study. A vectorised ODE simulator of a continuous CHO
perfusion plant producing a monoclonal antibody, carrying an **explicit
cell-retention-device fouling state**, is used to benchmark a PPO controller
against a grid-tuned PID cascade over 1000 paired fault scenarios.

The question is narrow: *when a controller sees a window of ordinary plant
measurements rather than a single frame, how much of the perfusion control
problem does inferring the unmeasured device state buy, and what does it cost?*

## Headline results

Over 1000 held-out 40-day fault scenarios, paired on plant parameters and
measurement-noise seeds (`results/tables/table2_paired_contrasts.csv`):

| | tuned PID | DRL-c (constrained) | paired difference, 95 % CI |
|---|---|---|---|
| Deviation rate | 0.506 | **0.279** | -0.228 [-0.247, -0.208] |
| Right-first-time | 0.159 | **0.482** | +0.323 [0.290, 0.355] |
| Galactosylation in spec | 0.784 | **0.928** | +0.144 [0.122, 0.167] |
| HMW in spec | 0.795 | **0.854** | +0.060 [0.048, 0.071] |
| Filter life (d, 40-day runs) | 36.40 | **37.45** | +1.05 [0.86, 1.26] |
| Productivity (g/L/day) | **1.734** | 1.522 | -0.212 [-0.230, -0.196] |

Over 90-day runs the filter-life gain grows to **+10.33 days [8.66, 12.07]**.

Three findings:

1. **Reward specification, not algorithm, decides what the agent trades.** A
   yield-weighted agent improves every quality metric *and* productivity, yet
   has a **worse** overall deviation rate than PID (+0.114) because it runs the
   reactor outside its cell-density band. Making the constraint
   near-lexicographic reverses this.
2. **The benefit is concentrated in the unmeasured state.** A memoryless
   ablation (one measurement frame instead of a 36 h window) recovers only about
   a third of the galactosylation gain and none of the HMW gain. A PID augmented
   with a transmembrane-pressure fouling rule gains essentially nothing
   (-0.009): pressure is a late symptom of transmission already lost.
3. **The comparison survives the quality model being wrong.** Across eight
   perturbations of the CQA correlations, with no retraining, the deviation-rate
   advantage stays between -0.119 and -0.250, every CI excluding zero.

## What is physics and what is assumption

This matters for how the results should be read, and is set out in full in
[`docs/MODEL_NOTES.md`](docs/MODEL_NOTES.md).

- **Mass-balance quantities** — cell density, nutrients, metabolites, titre,
  productivity, permeate flux, transmembrane pressure, sieving, filter life.
  These follow from conservation of mass. The comparative results rest on these.
- **CQA surrogates** — galactosylation and HMW are literature-informed
  correlations written into the simulator, not mechanistic models. The agent's
  reward contains them, so quality claims are **model-conditional**. No glycan,
  SEC, CE-SDS or any other analytical data were generated or used anywhere.

## Repository layout

```
src/        perfusion_env.py   plant, fault library, reward
            agents.py          PID cascade + NumPy PPO (hand-written backprop)
            study.py           training, paired evaluation, checkpoint selection
            figures.py         figure helpers
scripts/    01_tune_pid.py     grid-tune PID and the PID+ fouling rule  (~4 min)
            02_train_agents.py train DRL, DRL-c and the ablation        (~10 min)
            03_evaluate.py     1000 scenarios, 90-day runs, sensitivity (~1 min)
            04_make_figures.py regenerate figures 1-4                   (~10 s)
results/    tables/*.csv, figures/*.png
docs/       MANUSCRIPT.md, MODEL_NOTES.md
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd scripts
python 01_tune_pid.py        # writes results/tables/pid_gains.json
python 02_train_agents.py    # writes .cache/agents.pkl
python 03_evaluate.py        # writes results/tables/table1..5
python 04_make_figures.py    # writes results/figures/fig1..4
```

Runs on CPU; no GPU and no deep-learning framework are required. PPO is
implemented directly in NumPy with hand-written forward and backward passes
(`agents.py`), which is why `requirements.txt` has four entries. Total runtime
is about 15 minutes on two cores.

The tuning set (seed 1000), validation set (seed 777000), training stream
(seeds 10000+) and test set (seed 2000) are disjoint by construction. Both the
PID gains and the agents are optimised against whichever objective is being
reported, so the comparison is like-for-like.

## Limitations

Sim-to-sim; no transfer to a physical bioreactor is established. pH, dissolved
oxygen and osmolality are not modelled. No downstream train. Aggregation is
first-order in reactor product concentration. Model predictive control with a
fouling-state observer would be the right comparator for the latent-state claim
specifically and is not included. See the Limitations section of the manuscript.

## Licence

MIT. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
