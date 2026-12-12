"""Stage 3: paired evaluation of every controller against the tuned baselines.

Eight controllers on 1000 held-out 40-day fault scenarios, 300 extended 90-day
scenarios, and a CQA-surrogate sensitivity analysis run with already-trained
policies. Every controller sees identical plant parameters and identical
measurement-noise seeds, and every one is scored on the constrained objective.

Results are printed. Raw per-scenario arrays are cached under .cache/ so a
re-run is cheap and so you can load them for your own analysis:

    import pickle
    RES = pickle.load(open(".cache/eval40.pkl", "rb"))["RES"]

Runtime: ~5 min on 2 CPU cores.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import pickle
import numpy as np
from _common import (pe, ag, st, CACHE, eval_paired, paired_stats,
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


def heading(text):
    print("\n" + "=" * 78 + f"\n{text}\n" + "=" * 78)


def grid(headers, rows, widths=None, align=None):
    """Print a plain fixed-width table."""
    widths = widths or [max(len(str(h)), 10) for h in headers]
    align = align or ["<"] + [">"] * (len(headers) - 1)
    line = "  ".join(f"{str(h):{a}{w}}" for h, a, w in zip(headers, align, widths))
    print(line)
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(f"{str(c):{a}{w}}" for c, a, w in zip(r, align, widths)))


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.3g}" if p >= 1e-4 else f"{p:.1e}"


# ----------------------------------------------------------------- 40-day set
RES, FAULT, SEV = eval_paired(controllers(), n_scen=1000, chunk=250,
                              days=40.0, seed=TEST_SEED)
pickle.dump(dict(RES=RES, FAULT=FAULT, SEV=SEV), open(CACHE / "eval40.pkl", 'wb'))

heading("Table 1  Means over 1000 held-out 40-day fault scenarios")
grid(["controller", "prod", "gal_ok", "hmw_ok", "vcd_ok", "dev_rate",
      "rfr", "life", "tmp_max", "harvest"],
     [[n, f"{d['mean_prod'].mean():.3f}", f"{d['frac_gal_ok'].mean():.3f}",
       f"{d['frac_hmw_ok'].mean():.3f}", f"{d['frac_vcd_ok'].mean():.3f}",
       f"{d['dev_rate'].mean():.3f}", f"{d['rfr'].mean():.3f}",
       f"{d['filter_life'].mean():.2f}", f"{d['tmp_max'].mean():.3f}",
       f"{d['harvest'].mean():.2f}"] for n, d in RES.items()],
     widths=[11, 7, 7, 7, 7, 9, 7, 7, 8, 8])

heading("Table 2  Paired differences against tuned PID "
        "(mean, 95 % bootstrap CI, Wilcoxon p)")
grid(["metric", "controller", "delta", "ci_lo", "ci_hi", "p"],
     [[lab, n, f"{m:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}", fmt_p(p)]
      for metric, lab in [('mean_prod', 'productivity'), ('frac_gal_ok', 'galactosylation'),
                          ('frac_hmw_ok', 'HMW in-spec'), ('frac_vcd_ok', 'VCD band'),
                          ('dev_rate', 'deviation rate'), ('rfr', 'right-first-time'),
                          ('filter_life', 'filter life (d)'), ('tmp_max', 'peak TMP')]
      for n in ['PIDplus', 'MPC', 'MPCb', 'DRL', 'DRLc', 'DRLm', 'DRLmc']
      for m, lo, hi, p in [paired_stats(RES[n][metric], RES['PID'][metric])]],
     widths=[16, 11, 9, 9, 9, 10])

heading("Table 3  Deviation rate and right-first-time by fault condition")
grid(["fault", "n", "PID_dev", "MPC_dev", "DRL_dev", "DRLc_dev",
      "PID_rfr", "DRLc_rfr", "PID_life", "DRLc_life"],
     [[f, int((FAULT == f).sum()),
       f"{RES['PID']['dev_rate'][FAULT == f].mean():.3f}",
       f"{RES['MPC']['dev_rate'][FAULT == f].mean():.3f}",
       f"{RES['DRL']['dev_rate'][FAULT == f].mean():.3f}",
       f"{RES['DRLc']['dev_rate'][FAULT == f].mean():.3f}",
       f"{RES['PID']['rfr'][FAULT == f].mean():.3f}",
       f"{RES['DRLc']['rfr'][FAULT == f].mean():.3f}",
       f"{RES['PID']['filter_life'][FAULT == f].mean():.2f}",
       f"{RES['DRLc']['filter_life'][FAULT == f].mean():.2f}"] for f in pe.FAULTS],
     widths=[14, 5, 8, 8, 8, 9, 8, 9, 9, 10])

# ----------------------------------------------------------------- 90-day set
R90, _, _ = eval_paired(controllers(), n_scen=300, chunk=150,
                        days=90.0, seed=LONG_SEED)
pickle.dump(dict(R90=R90), open(CACHE / "extra.pkl", 'wb'))

heading("Table 4  Extended 90-day runs (300 scenarios)")
print("eol_frac is the fraction of runs reaching membrane end-of-life. Filter life is\n"
      "right-censored at the horizon, so compare eol_frac rather than mean life.\n")
grid(["controller", "prod", "gal_ok", "hmw_ok", "vcd_ok", "dev_rate",
      "rfr", "life", "eol_frac", "harvest"],
     [[n, f"{d['mean_prod'].mean():.3f}", f"{d['frac_gal_ok'].mean():.3f}",
       f"{d['frac_hmw_ok'].mean():.3f}", f"{d['frac_vcd_ok'].mean():.3f}",
       f"{d['dev_rate'].mean():.3f}", f"{d['rfr'].mean():.3f}",
       f"{d['filter_life'].mean():.2f}",
       f"{(d['filter_life'] < 89.9).mean():.3f}",
       f"{d['harvest'].mean():.2f}"] for n, d in R90.items()],
     widths=[11, 7, 7, 7, 7, 9, 7, 7, 9, 8])


# ------------------------------------------------- CQA-surrogate sensitivity
def scale(sc):
    def f(p):
        p = dict(p)
        for k, v in sc.items():
            p[k] = p[k] * v
        return p
    return f


SENS = {'baseline': {}, 'k_agg x0.5': {'k_agg': 0.5}, 'k_agg x1.5': {'k_agg': 1.5},
        'gal sens x0.5': {'gal_sN': 0.5, 'gal_sG': 0.5, 'gal_sL': 0.5},
        'gal sens x1.5': {'gal_sN': 1.5, 'gal_sG': 1.5, 'gal_sL': 1.5},
        'gal span x0.6': {'gal_span': 0.6}, 'gal span x1.6': {'gal_span': 1.6},
        'h0 x2': {'h0': 2.0}}
sub = {k: controllers()[k] for k in ['PID', 'MPC', 'DRLc']}

heading("Table 5  Sensitivity of the DRL-c advantage to the CQA correlations "
        "(no retraining)")
rows = []
for lab, sc in SENS.items():
    Rs, _, _ = eval_paired(sub, n_scen=300, chunk=150, days=40.0,
                           seed=TEST_SEED, pmod=scale(sc))
    dd, lo, hi, _ = paired_stats(Rs['DRLc']['dev_rate'], Rs['PID']['dev_rate'])
    dr, lo2, hi2, _ = paired_stats(Rs['DRLc']['rfr'], Rs['PID']['rfr'])
    rows.append([lab, f"{Rs['PID']['dev_rate'].mean():.3f}",
                 f"{Rs['DRLc']['dev_rate'].mean():.3f}",
                 f"{dd:+.4f}", f"[{lo:+.3f},{hi:+.3f}]",
                 f"{dr:+.4f}", f"[{lo2:+.3f},{hi2:+.3f}]"])
grid(["perturbation", "PID_dev", "DRLc_dev", "d_dev", "d_dev CI",
      "d_rfr", "d_rfr CI"], rows,
     widths=[15, 8, 9, 9, 18, 9, 18])

print("\nEvaluation complete. Per-scenario arrays are cached in", CACHE)
