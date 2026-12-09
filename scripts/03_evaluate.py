"""Stage 3: paired evaluation and the result tables.

Eight controllers on 1000 held-out 40-day fault scenarios, 300 extended 90-day
scenarios, and a CQA-surrogate sensitivity analysis run with already-trained
policies. Every controller sees identical plant parameters and identical
measurement-noise seeds, and every one is scored on the constrained objective.
Runtime: ~5 min on 2 CPU cores.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import pickle
import numpy as np, pandas as pd
from _common import (pe, ag, st, TABLES, CACHE, eval_paired, paired_stats,
                     load_gains, TEST_SEED, LONG_SEED)

A = pickle.load(open(CACHE / "agents.pkl", 'rb'))
G = load_gains()
def controllers():
    return {
        'PID':     dict(kind='pid', K=6, obj=ag.PIDCascade(6, gains=G['pid'])),
        'PIDplus': dict(kind='pid', K=6, obj=ag.PIDCascade(6, gains=G['pidp'], fouling_rule=True)),
        'MPC':     dict(kind='pid', K=6, obj=ag.MPCController(6, gains=G['mpc'], observer=True)),
        'MPCb':    dict(kind='pid', K=6, obj=ag.MPCController(6, gains=G['mpc_blind'], observer=False)),
        'DRL':     dict(kind='rl', K=6, obj=A['DRL']),
        'DRLc':    dict(kind='rl', K=6, obj=A['DRLc']),
        'DRLm':    dict(kind='rl', K=1, obj=A['DRLm']),
        'DRLmc':   dict(kind='rl', K=1, obj=A['DRLmc']),
    }

RES, FAULT, SEV = eval_paired(controllers(), n_scen=1000, chunk=250, days=40.0, seed=TEST_SEED)
pickle.dump(dict(RES=RES, FAULT=FAULT, SEV=SEV), open(CACHE / "eval40.pkl", 'wb'))

pd.DataFrame([dict(controller=n, ret=d['ret'].mean(), prod=d['mean_prod'].mean(),
                   gal_ok=d['frac_gal_ok'].mean(), hmw_ok=d['frac_hmw_ok'].mean(),
                   vcd_ok=d['frac_vcd_ok'].mean(), dev_rate=d['dev_rate'].mean(),
                   rfr=d['rfr'].mean(), life=d['filter_life'].mean(),
                   tmp_max=d['tmp_max'].mean(), harvest=d['harvest'].mean(),
                   hmw_h=100*d['hmw_harvest'].mean(), gal_h=d['gal_harvest'].mean())
              for n, d in RES.items()]).set_index('controller').to_csv(
                  TABLES / "table1_main_results.csv")

rows = []
for metric, lab in [('mean_prod','productivity (g/L/d)'), ('frac_gal_ok','galactosylation in-spec'),
                    ('frac_hmw_ok','HMW in-spec'), ('frac_vcd_ok','VCD band in-spec'),
                    ('dev_rate','deviation rate'), ('rfr','right-first-time'),
                    ('filter_life','filter life (d)'), ('tmp_max','peak TMP (bar)')]:
    for n in ['PIDplus','MPC','MPCb','DRL','DRLc','DRLm','DRLmc']:
        m, lo, hi, p = paired_stats(RES[n][metric], RES['PID'][metric])
        rows.append(dict(metric=lab, controller=n, delta=round(m,4),
                         ci_lo=round(lo,4), ci_hi=round(hi,4), p=p))
pd.DataFrame(rows).to_csv(TABLES / "table2_paired_contrasts.csv", index=False)

rows = []
for f in pe.FAULTS:
    m = FAULT == f; r = dict(fault=f, n=int(m.sum()))
    for n in ['PID','MPC','DRL','DRLc']:
        r[f'{n}_dev']  = round(RES[n]['dev_rate'][m].mean(), 3)
        r[f'{n}_rfr']  = round(RES[n]['rfr'][m].mean(), 3)
        r[f'{n}_prod'] = round(RES[n]['mean_prod'][m].mean(), 3)
        r[f'{n}_life'] = round(RES[n]['filter_life'][m].mean(), 2)
    rows.append(r)
pd.DataFrame(rows).to_csv(TABLES / "table3_by_fault.csv", index=False)

R90, _, _ = eval_paired(controllers(), n_scen=300, chunk=150, days=90.0, seed=LONG_SEED)
pd.DataFrame([dict(controller=n, prod=d['mean_prod'].mean(), gal_ok=d['frac_gal_ok'].mean(),
                   hmw_ok=d['frac_hmw_ok'].mean(), vcd_ok=d['frac_vcd_ok'].mean(),
                   dev_rate=d['dev_rate'].mean(), rfr=d['rfr'].mean(),
                   life=d['filter_life'].mean(), eol_frac=(d['filter_life'] < 89.9).mean(),
                   tmp_max=d['tmp_max'].mean(), harvest=d['harvest'].mean())
              for n, d in R90.items()]).set_index('controller').to_csv(TABLES / "table4_90day.csv")
pickle.dump(dict(R90=R90), open(CACHE / "extra.pkl", 'wb'))

def scale(sc):
    def f(p):
        p = dict(p)
        for k, v in sc.items():
            p[k] = p[k] * v
        return p
    return f
SENS = {'baseline': {}, 'k_agg x0.5': {'k_agg':0.5}, 'k_agg x1.5': {'k_agg':1.5},
        'gal sens x0.5': {'gal_sN':0.5,'gal_sG':0.5,'gal_sL':0.5},
        'gal sens x1.5': {'gal_sN':1.5,'gal_sG':1.5,'gal_sL':1.5},
        'gal span x0.6': {'gal_span':0.6}, 'gal span x1.6': {'gal_span':1.6},
        'h0 x2': {'h0':2.0}}
sub = {k: controllers()[k] for k in ['PID','MPC','DRLc']}
rows = []
for lab, sc in SENS.items():
    Rs, _, _ = eval_paired(sub, n_scen=300, chunk=150, days=40.0,
                           seed=TEST_SEED, pmod=scale(sc))
    dd, lo, hi, _ = paired_stats(Rs['DRLc']['dev_rate'], Rs['PID']['dev_rate'])
    dr, lo2, hi2, _ = paired_stats(Rs['DRLc']['rfr'], Rs['PID']['rfr'])
    rows.append(dict(perturbation=lab, PID_dev=round(Rs['PID']['dev_rate'].mean(), 3),
                     MPC_dev=round(Rs['MPC']['dev_rate'].mean(), 3),
                     DRLc_dev=round(Rs['DRLc']['dev_rate'].mean(), 3),
                     d_dev=round(dd,4), d_dev_lo=round(lo,4), d_dev_hi=round(hi,4),
                     PID_rfr=round(Rs['PID']['rfr'].mean(), 3),
                     DRLc_rfr=round(Rs['DRLc']['rfr'].mean(), 3),
                     d_rfr=round(dr,4), d_rfr_lo=round(lo2,4), d_rfr_hi=round(hi2,4)))
pd.DataFrame(rows).to_csv(TABLES / "table5_cqa_sensitivity.csv", index=False)
print("wrote tables 1-5 to", TABLES)
