"""Stage 1: tune every classical baseline on the CONSTRAINED objective.

PID, PID+, MPC with the fouling observer, and blind MPC are all searched on the
same 96-scenario tuning set (seed 1000), disjoint from the test sets, and scored
on the same objective the DRL agents are trained against. Tuning a baseline on a
different objective from the learned controller manufactures advantages that do
not survive correction; see Supporting Information S5.
Runtime: ~8 min on 2 CPU cores.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import itertools, json, time
import pandas as pd
from _common import pe, ag, st, TABLES, TUNE_SEED, TUNE_NOISE, W_CONSTRAINED

pt, _, _ = pe.sample_scenarios(96, seed=TUNE_SEED, run_days=40.0)
def score(ctrl):
    R, s = st.rollout_pid(ctrl, pt, seed=TUNE_NOISE, reward_w=W_CONSTRAINED)
    return R.mean(), s

t0 = time.time(); rows = []
grid = dict(cspr=[0.020, 0.026, 0.032, 0.038], vcd_sp=[55., 62., 70., 78.],
            glc_sp=[4.0, 5.5, 7.0], kp_b=[0.035, 0.06], ki_b=[0.01, 0.03],
            kp_g=[2.0, 3.5], ki_g=[0.8, 1.6])
keys = list(grid)
for combo in itertools.product(*[grid[k] for k in keys]):
    g = dict(zip(keys, combo)); r, s = score(ag.PIDCascade(6, gains=g))
    rows.append(dict(**g, ret=r, prod=s['mean_prod'].mean(), dev=s['dev_rate'].mean(),
                     rfr=s['rfr'].mean(), life=s['filter_life'].mean()))
d = pd.DataFrame(rows).sort_values('ret', ascending=False)
print(f"PID: {len(rows)} combinations in {time.time()-t0:.0f}s")
print(d.head(5).round(3).to_string(index=False))
PID = {k: float(d.iloc[0][k]) for k in keys}

rows = []
for tt, kt, kb in itertools.product([0.25, 0.40, 0.55], [0.4, 0.9, 1.6], [0.05, 0.15, 0.30]):
    g = dict(PID); g.update(tmp_trig=tt, k_tmp=kt, k_tmp_bleed=kb)
    r, s = score(ag.PIDCascade(6, gains=g, fouling_rule=True))
    rows.append(dict(tmp_trig=tt, k_tmp=kt, k_tmp_bleed=kb, ret=r))
d3 = pd.DataFrame(rows).sort_values('ret', ascending=False)
PIDP = dict(PID); PIDP.update({k: float(d3.iloc[0][k]) for k in ['tmp_trig','k_tmp','k_tmp_bleed']})

rows = []
for w_rc, H, beta, kr in itertools.product([0.0, 1.5, 4.0], [8, 14], [0.0, 0.35, 0.6], [0.12, 0.30]):
    g = dict(w_rc=w_rc, horizon=H, step=0.5, k_rc=kr, alpha=0.7, beta=beta)
    r, s = score(ag.MPCController(6, gains=g, observer=True))
    rows.append(dict(w_rc=w_rc, H=H, beta=beta, k_rc=kr, ret=r, prod=s['mean_prod'].mean(),
                     dev=s['dev_rate'].mean(), rfr=s['rfr'].mean()))
dm = pd.DataFrame(rows).sort_values('ret', ascending=False)
print("\nMPC + observer:"); print(dm.head(5).round(3).to_string(index=False))
b = dm.iloc[0]
MPC = dict(w_rc=float(b['w_rc']), horizon=int(b['H']), step=0.5,
           k_rc=float(b['k_rc']), alpha=0.7, beta=float(b['beta']))

rows = []
for w_rc, H, beta in itertools.product([0.0, 1.5], [8, 14], [0.0, 0.35, 0.6]):
    g = dict(MPC); g.update(w_rc=w_rc, horizon=H, beta=beta)
    r, s = score(ag.MPCController(6, gains=g, observer=False))
    rows.append(dict(w_rc=w_rc, H=H, beta=beta, ret=r))
db = pd.DataFrame(rows).sort_values('ret', ascending=False); bb = db.iloc[0]
MPCB = dict(MPC); MPCB.update(w_rc=float(bb['w_rc']), horizon=int(bb['H']), beta=float(bb['beta']))

json.dump({'pid': PID, 'pidp': PIDP, 'mpc': MPC, 'mpc_blind': MPCB},
          open(TABLES / "pid_gains.json", 'w'), indent=1)
print("\nwrote", TABLES / "pid_gains.json", "in %.0f s" % (time.time()-t0))
