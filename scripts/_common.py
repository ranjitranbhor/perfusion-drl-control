"""Shared paths and controller construction for the driver scripts."""
import sys, os, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
CACHE = ROOT / ".cache"
for d in (TABLES, FIGS, CACHE):
    d.mkdir(parents=True, exist_ok=True)

import numpy as np                      # noqa: E402
import perfusion_env as pe              # noqa: E402
import agents as ag                     # noqa: E402
import study as st                      # noqa: E402

TUNE_SEED, TUNE_NOISE = 1000, 500       # PID tuning set
VAL_SEED = 777_000                      # validation set (inside study.train_ppo)
TEST_SEED, TEST_NOISE = 2000, 2_500_000 # 40-day test set
LONG_SEED = 6000                        # 90-day test set
W_CONSTRAINED = dict(vcd_viol=2.0, vcd_q=0.60)


def load_gains():
    return json.load(open(TABLES / "pid_gains.json"))


def build_controllers(agents):
    """agents: dict with keys 'DRL', 'DRLc', 'DRLmem'."""
    G = load_gains()
    return {
        'PID':     dict(kind='pid', K=6, obj=ag.PIDCascade(6, gains=G['pid'])),
        'PIDplus': dict(kind='pid', K=6, obj=ag.PIDCascade(6, gains=G['pidp'],
                                                           fouling_rule=True)),
        'DRL':     dict(kind='rl', K=6, obj=agents['DRL']),
        'DRLc':    dict(kind='rl', K=6, obj=agents['DRLc']),
        'DRLmem':  dict(kind='rl', K=1, obj=agents['DRLmem']),
    }


def eval_paired(ctrls, n_scen=1000, chunk=250, days=40.0, seed=TEST_SEED, pmod=None):
    """Every controller sees identical scenarios, parameters and noise seeds."""
    rec = {n: {m: [] for m in st.METRICS + ['ret']} for n in ctrls}
    faults, sevs = [], []
    for c0 in range(0, n_scen, chunk):
        n = min(chunk, n_scen - c0)
        params, fault, sev = pe.sample_scenarios(n, seed=seed + c0, run_days=days)
        if pmod:
            params = pmod(params)
        faults.append(fault); sevs.append(sev)
        for name, c in ctrls.items():
            fn = st.rollout_pid if c['kind'] == 'pid' else st.rollout_agent
            R_, s = fn(c['obj'], params, days=days,
                       seed=seed + 500_000 + c0, K=c['K'])
            rec[name]['ret'].append(R_)
            for m in st.METRICS:
                rec[name][m].append(s[m])
    return ({n: {m: np.concatenate(v) for m, v in d.items()} for n, d in rec.items()},
            np.concatenate(faults), np.concatenate(sevs))


def paired_stats(a, b, n_boot=10000, seed=0):
    from scipy import stats as sps
    d = a - b
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    try:
        p = sps.wilcoxon(a, b, zero_method='zsplit').pvalue
    except Exception:
        p = float('nan')
    return d.mean(), lo, hi, p
