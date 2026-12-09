"""Stage 1: grid-tune the PID cascade and the PID+ fouling rule.

Both are scored on the same objective the DRL agent maximises, on a 96-scenario
tuning set disjoint from the 1000-scenario test set. Writes pid_gains.json.
Runtime: ~4 min on 2 CPU cores.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import itertools, json, time
import pandas as pd
from _common import pe, ag, st, TABLES, TUNE_SEED, TUNE_NOISE

pt, _, _ = pe.sample_scenarios(96, seed=TUNE_SEED, run_days=40.0)

grid = dict(cspr=[0.020, 0.026, 0.032, 0.038], vcd_sp=[55., 62., 70., 78.],
            glc_sp=[4.0, 5.5, 7.0], kp_b=[0.035, 0.06], ki_b=[0.01, 0.03],
            kp_g=[2.0, 3.5], ki_g=[0.8, 1.6])
keys = list(grid)
rows, t0 = [], time.time()
for combo in itertools.product(*[grid[k] for k in keys]):
    g = dict(zip(keys, combo))
    R, s = st.rollout_pid(ag.PIDCascade(st.K_WIN, gains=g), pt, seed=TUNE_NOISE)
    rows.append(dict(**g, ret=R.mean(), prod=s['mean_prod'].mean(),
                     gal=s['frac_gal_ok'].mean(), hmw=s['frac_hmw_ok'].mean(),
                     dev=s['dev_rate'].mean(), rfr=s['rfr'].mean()))
d = pd.DataFrame(rows).sort_values('ret', ascending=False)
print(f"PID grid: {len(rows)} combinations in {time.time()-t0:.0f}s")
print(d.head(8).round(3).to_string(index=False))
PID_BEST = {k: float(d.iloc[0][k]) for k in keys}

rows = []
for tt, kt, kb in itertools.product([0.25, 0.40, 0.55], [0.4, 0.9, 1.6],
                                    [0.05, 0.15, 0.30]):
    g = dict(PID_BEST); g.update(tmp_trig=tt, k_tmp=kt, k_tmp_bleed=kb)
    R, s = st.rollout_pid(ag.PIDCascade(st.K_WIN, gains=g, fouling_rule=True),
                          pt, seed=TUNE_NOISE)
    rows.append(dict(tmp_trig=tt, k_tmp=kt, k_tmp_bleed=kb, ret=R.mean(),
                     dev=s['dev_rate'].mean(), rfr=s['rfr'].mean()))
d3 = pd.DataFrame(rows).sort_values('ret', ascending=False)
print("\nPID+ fouling rule:"); print(d3.head(5).round(3).to_string(index=False))
PIDP_BEST = dict(PID_BEST)
PIDP_BEST.update({k: float(d3.iloc[0][k]) for k in ['tmp_trig', 'k_tmp', 'k_tmp_bleed']})

json.dump({'pid': PID_BEST, 'pidp': PIDP_BEST},
          open(TABLES / "pid_gains.json", 'w'), indent=1)
print("\nwrote", TABLES / "pid_gains.json")
