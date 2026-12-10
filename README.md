# PerfusionGym

A reinforcement-learning benchmark for continuous monoclonal antibody perfusion
under membrane fouling — with tuned classical baselines, an objective-matched
evaluation protocol, and reference results.

Reinforcement-learning controllers for continuous mAb manufacture are each
developed against a bespoke plant, so published results cannot be compared.
PerfusionGym is a common plant: a continuous CHO perfusion process whose
cell-retention device carries its own fouling state, which **no controller can
measure**. Inferring it is the point.

## Install

```bash
pip install -e .            # simulator, NumPy only
pip install -e '.[gym]'     # + registered Gymnasium environment ids
pip install -e '.[all]'     # + the study pipeline (scipy, pandas, matplotlib)
```

## Use

```python
import gymnasium as gym
import perfusiongym                       # registers the ids
from perfusiongym.baselines import make_baseline

env  = gym.make("PerfusionGym-v0")        # 40 d, 36 h window, constrained reward
ctrl = make_baseline("pid")               # the paper's tuned PID cascade

obs, info = env.reset(seed=2000)          # info["fault"] names the sampled fault
ctrl.reset(1)
done = False
while not done:
    obs, reward, terminated, done, info = env.step(
        ctrl.act_single(obs, dtype=env.action_space.dtype))

print(info["episode_metrics"])            # productivity, compliance, deviation
print(info["reached_eol"])                # did the membrane reach end of life
```

For training, use the vectorised path — the plant advances N reactors in
lockstep, which is why the reference agents trained in minutes on two CPU cores
with no GPU:

```python
from perfusiongym import PerfusionVectorEnv
venv = PerfusionVectorEnv(num_envs=96)
```

### Environment ids

| id | Horizon | Observation | Reward preset |
|---|---|---|---|
| `PerfusionGym-v0` | 40 d | 36 h window (6 frames) | constrained |
| `PerfusionGym-Memoryless-v0` | 40 d | 1 frame | constrained |
| `PerfusionGym-Long-v0` | 90 d | 36 h window | constrained |
| `PerfusionGym-Yield-v0` | 40 d | 36 h window | yield-weighted |
| `PerfusionGym-Float64-v0` | 40 d | 36 h window | constrained, float64 spaces |

`-Float64-v0` reproduces the published per-scenario numbers to within 1e-9;
float32 observations and actions perturb summary metrics by about 3e-9.

## Two rules for using this benchmark

**1. Tune your baseline on whatever objective you score it on.** This is not
boilerplate. An earlier version of our own study tuned PID on the yield-weighted
objective while training the agent on the constrained one. It produced a
10-day filter-life advantage that does not exist and a 12 % productivity cost
whose sign reversed on correction. Every number in that draft reproduced exactly
from its own code and passed a numerical verification pass. Verification
confirms that reported numbers match the code — not that the comparison they
describe is fair.

**2. Membrane life is right-censored; use censored statistics.** Runs that never
reach end of life are recorded at the horizon. At 40 days 79.7 % of scenario
pairs carry no information, so a mean difference understates the effect and a
Wilcoxon test over non-tied pairs overstates its precision. Compare the
*fraction of runs reaching end of life* with an exact McNemar test. Reported as
a mean, our membrane-life result looked null; reported properly, it is a
decisive adverse finding.

## Reference results

1000 held-out 40-day fault scenarios, every controller tuned or trained on the
constrained preset and scored on it.

| Controller | Prod. (g/L/d) | Galact. in spec | HMW in spec | VCD band | Deviation rate | Right-first-time |
|---|---|---|---|---|---|---|
| PID cascade | 1.410 | 0.745 | 0.838 | 0.908 | 0.421 | 0.211 |
| PID + fouling rule | 1.405 | 0.741 | 0.847 | 0.909 | 0.413 | 0.210 |
| MPC + observer | 1.200 | 0.746 | 0.888 | 0.878 | 0.412 | 0.089 |
| MPC blind | 1.435 | 0.752 | 0.857 | 0.887 | 0.430 | 0.246 |
| DRL-y (yield-weighted) | 1.773 | 0.923 | 0.855 | 0.495 | 0.620 | 0.441 |
| **DRL-c (constrained)** | **1.522** | **0.928** | **0.854** | **0.898** | **0.279** | **0.482** |
| DRL-mc (constrained, memoryless) | 1.528 | 0.840 | 0.777 | 0.867 | 0.407 | 0.443 |

Three findings worth knowing before you use the benchmark:

- **The observation window, not the policy class, carries the advantage.** A
  memoryless agent on the same objective shows *no* significant deviation-rate
  improvement over PID (p = 0.68); 36 h of history accounts for 90 % of the
  gain. No new sensors, no new actuators.
- **An accurate observer does not rescue MPC.** The fouling observer tracks the
  latent state at Pearson r = 0.97, and MPC using it is worse than the same MPC
  run blind — a four-day trustworthy horizon cannot act on a twenty-day
  phenomenon.
- **Membrane life is a negative result.** Over 90 days the constrained agent
  reaches end of life in 68 % of runs against PID's 51 % (McNemar p = 1e-7).
  Neither reward preset prices membrane life. That is the clearest open target.

## Reproducing

```bash
python scripts/01_tune_pid.py      # grid-tune PID, PID+, MPC, MPC-blind
python scripts/02_train_agents.py  # train DRL, DRL-c, DRL-m, DRL-mc
python scripts/03_evaluate.py      # paired evaluation, tables 1-5
python scripts/04_make_figures.py  # figures 1-4
python scripts/05_build_si.py      # fill the SI tables
```

Intermediate results are cached under `.cache/` (gitignored). Two CPU cores are
enough; no GPU and no deep-learning framework are used anywhere.

## Tests

```bash
pip install pytest && python -m pytest tests/ -q
```

The suite checks Gymnasium API conformance (including `check_env`), determinism,
reward-preset behaviour, the vectorised path, and that a baseline driven through
`gym.make` reproduces the paper's own evaluation harness on every reported
metric.

## Manuscript

`docs/MANUSCRIPT.md` and `docs/SUPPORTING_INFORMATION.md`, with Word versions
generated from them by pandoc so text and numbers cannot drift apart.

## Licence

MIT.
