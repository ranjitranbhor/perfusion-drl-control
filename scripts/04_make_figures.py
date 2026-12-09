"""Stage 4: regenerate the four manuscript figures.

Styling is inlined so the script runs anywhere; the published figures were made
with the same geometry and colours.
Runtime: ~15 s.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _common import pe, ag, st, TABLES, FIGS, CACHE, load_gains

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "normal", "legend.frameon": False,
    "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
COL = dict(PID='#8c8c8c', PIDplus='#5f7f9f', MPC='#7b3fa0', MPCb='#b08fcc',
           DRL='#e08a2e', DRLc='#c8451e', DRLm='#7aa05a', DRLmc='#4f7a3a')
SH = dict(PID='PID', PIDplus='PID+', MPC='MPC', MPCb='MPCb', DRL='DRL-y',
          DRLc='DRL-c', DRLm='DRL-m', DRLmc='DRL-mc')
NAMES = ['PID', 'PIDplus', 'MPC', 'MPCb', 'DRL', 'DRLc', 'DRLmc']
rng = np.random.default_rng(3)
def letter(ax, s, dx=-0.20):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight='bold',
            va='bottom', ha='left')
def bootd(a, b, n=4000):
    d = a - b
    bb = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), *np.percentile(bb, [2.5, 97.5])

A = pickle.load(open(CACHE/"agents.pkl", 'rb'))
E = pickle.load(open(CACHE/"eval40.pkl", 'rb'))
X = pickle.load(open(CACHE/"extra.pkl", 'rb'))
RES, FAULT, R90 = E['RES'], E['FAULT'], X['R90']
SENS = pd.read_csv(TABLES/"table5_cqa_sensitivity.csv")
G = load_gains()

# --- Figure 1: fouling -> residence time -> aggregate, PID vs MPC vs DRL-c ---
p1, _, _ = pe.sample_scenarios(1, seed=424242, run_days=40.0, fault_list=['foul_accel'])
for k, v in pe.nominal_params().items():
    if k != 'foul_mult':
        p1[k] = np.full(1, v)
p1['foul_mult'] = np.full(1, 4.0)
LBL = dict(PID='PID cascade', MPC='MPC + observer', DRLc='DRL (constrained)')
tr = {'PID': st.trace_run(ag.PIDCascade(6, gains=G['pid']), p1, days=40.0, seed=99, K=6, kind='pid')[0],
      'MPC': st.trace_run(ag.MPCController(6, gains=G['mpc'], observer=True), p1, days=40.0, seed=99, K=6, kind='pid')[0],
      'DRLc': st.trace_run(A['DRLc'], p1, days=40.0, seed=99, K=6, kind='rl')[0]}
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6))
for n, t_ in tr.items():
    t, c = t_['t'], COL[n]
    ax[0,0].plot(t, t_['S'][:,0], color=c, lw=1.5, label=LBL[n])
    ax[0,1].plot(t, 1.0/np.maximum((t_['Dp'][:,0]-t_['Db'][:,0])*t_['S'][:,0]+t_['Db'][:,0], 1e-6), color=c, lw=1.5)
    ax[1,0].plot(t, 100*t_['f_hmw'][:,0], color=c, lw=1.5)
    ax[1,1].plot(t, t_['Dp'][:,0], color=c, lw=1.5)
ax[0,0].axhline(pe.S_EOL, color='#b0b0b0', lw=0.8, ls='--')
ax[0,0].annotate('filter end-of-life', (39.5, 0.74), color='#707070', fontsize=7, ha='right')
ax[0,0].set_ylabel('sieving coefficient'); ax[0,0].set_title('Product transmission falls as the cake builds')
ax[0,0].legend(loc='lower left', fontsize=7)
ax[0,1].set_ylabel('residence time (days)'); ax[0,1].set_title('Retained product dwells longer')
ax[1,0].axhline(100*pe.HMW_MAX, color='#b0b0b0', lw=0.8, ls='--')
ax[1,0].annotate('specification limit', (39.5, 2.1), color='#707070', fontsize=7, ha='right')
ax[1,0].set_ylabel('HMW species (%)'); ax[1,0].set_title('Aggregate fraction follows residence time')
ax[1,1].set_ylabel('perfusion rate (VVD)'); ax[1,1].set_title('Controller response')
for a, L in zip(ax.ravel(), 'abcd'):
    a.set_xlabel('process day'); a.margins(0.04); letter(a, L)
fig.tight_layout(); fig.savefig(FIGS/"fig1_mechanism.png"); plt.close(fig)

# --- Figure 2: training and both objectives ---
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
for key, nm, lab in [('hist','DRL','yield'), ('hist_c','DRLc','constrained'),
                     ('hist_mc','DRLmc','constr., no memory')]:
    h = A[key]; it = np.array([x['it'] for x in h])
    v = np.array([x.get('val_ret', np.nan) for x in h]); ok = ~np.isnan(v)
    ax[0].plot(it[ok], v[ok], color=COL[nm], lw=1.4, label=lab)
    ax[1].plot(it, [x['gal'] for x in h], color=COL[nm], lw=1.2)
    ax[2].plot(it, [x['prod'] for x in h], color=COL[nm], lw=1.2)
pr = RES['PID']['ret'].mean()
ax[0].axhline(pr, color=COL['PID'], lw=1.2, ls='--')
ax[0].annotate('tuned PID', (355, pr-350), color='#707070', fontsize=7, ha='right')
ax[0].set_ylabel('validation return'); ax[0].set_title('Learning progress')
ax[0].legend(fontsize=7, loc='lower right')
ax[1].set_ylabel('fraction in spec'); ax[1].set_title('Galactosylation compliance')
ax[2].set_ylabel('g/L/day'); ax[2].set_title('Volumetric productivity')
for a, L in zip(ax, 'abc'):
    a.set_xlabel('PPO iteration'); a.margins(0.04); letter(a, L, dx=-0.26)
fig.tight_layout(); fig.savefig(FIGS/"fig2_training.png"); plt.close(fig)

# --- Figure 3: paired outcomes ---
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.2))
for a, metric, ylab, title, cue in [
        (ax[0,0], 'dev_rate', 'deviation rate', 'Fraction of control steps in deviation', 'lower = better'),
        (ax[0,1], 'mean_prod', 'g/L/day', 'Volumetric productivity', 'higher = better')]:
    for i, n in enumerate(NAMES):
        d = RES[n][metric]; sub = d[rng.choice(len(d), 300, replace=False)]
        a.scatter(i + 0.10*rng.standard_normal(len(sub)), sub, s=2.2, color=COL[n],
                  alpha=0.14, linewidths=0, rasterized=True)
        lo, md, hi = np.percentile(d, [25, 50, 75])
        a.plot([i-0.33, i+0.33], [md, md], color=COL[n], lw=2.5, solid_capstyle='butt', zorder=5)
        a.plot([i, i], [lo, hi], color=COL[n], lw=1.1, zorder=5)
    a.set_xticks(range(len(NAMES)))
    a.set_xticklabels([SH[n] for n in NAMES], fontsize=7, rotation=30, ha='right')
    a.set_ylabel(ylab); a.set_title(title)
    dmax = max(RES[n][metric].max() for n in NAMES)
    a.set_ylim(-0.04*dmax, dmax*1.16)
    a.annotate(cue, (0.02, dmax*1.09), color='#707070', fontsize=7)
a = ax[1,0]
mets = [('rfr','RFT'), ('frac_gal_ok','galact.'), ('frac_hmw_ok','HMW'), ('frac_vcd_ok','VCD band')]
w = 0.115
for k, n in enumerate(NAMES):
    for j, (m, _) in enumerate(mets):
        d = RES[n][m]; bb = d[rng.integers(0, len(d), (3000, len(d)))].mean(1)
        lo, hi = np.percentile(bb, [2.5, 97.5])
        a.bar(j + k*w - 0.35, d.mean(), width=w*0.86, color=COL[n], label=SH[n] if j == 0 else None)
        a.plot([j + k*w - 0.35]*2, [lo, hi], color='#3a3a3a', lw=0.7)
a.set_xticks(range(len(mets))); a.set_xticklabels([t for _, t in mets])
a.set_ylabel('fraction in specification'); a.set_title('Compliance (mean, 95 % CI)')
a.legend(fontsize=7, ncol=4, loc='upper center', columnspacing=0.5, handlelength=0.8)
a.set_ylim(0, 1.42)
a = ax[1,1]
fm = [('dev_rate','deviation rate'), ('rfr','right-first-time'), ('frac_gal_ok','galactosylation'),
      ('frac_hmw_ok','HMW'), ('mean_prod','productivity'), ('filter_life','filter life /40 d')]
ypos, lab = [], []
for j, (m, t) in enumerate(fm):
    for k, n in enumerate(['MPC','DRLmc','DRLc']):
        sc = 40.0 if m == 'filter_life' else 1.0
        mu, lo, hi = bootd(RES[n][m]/sc, RES['PID'][m]/sc)
        y = -(j*3.4 + k*0.9)
        a.plot([lo, hi], [y, y], color=COL[n], lw=1.4); a.plot([mu], [y], 'o', color=COL[n], ms=3.3)
        if k == 1:
            ypos.append(y); lab.append(t)
a.axvline(0, color='#b0b0b0', lw=0.8)
a.set_yticks(ypos); a.set_yticklabels(lab)
a.set_xlabel('difference vs PID (95 % CI)'); a.set_title('Paired contrasts, n = 1000'); a.margins(0.06)
for nm, txt in [('MPC','MPC'), ('DRLmc','DRL-mc'), ('DRLc','DRL-c')]:
    a.plot([], [], color=COL[nm], lw=1.4, marker='o', ms=3.3, label=txt)
a.legend(fontsize=7, loc='lower right')
for aa, L in zip(ax.ravel(), 'abcd'):
    letter(aa, L)
fig.tight_layout(); fig.savefig(FIGS/"fig3_outcomes.png"); plt.close(fig)

# --- Figure 4: faults, long runs, robustness ---
fig = plt.figure(figsize=(7.2, 5.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.62, wspace=0.30)
a = fig.add_subplot(gs[0, :])
order = sorted(pe.FAULTS, key=lambda f: -RES['PID']['dev_rate'][FAULT == f].mean())
w = 0.27
for k, n in enumerate(['PID','MPC','DRLc']):
    v = [RES[n]['dev_rate'][FAULT == f].mean() for f in order]
    a.bar(np.arange(len(order)) + (k-1)*w, v, width=w*0.88, color=COL[n], label=SH[n])
a.set_xticks(range(len(order)))
a.set_xticklabels([f.replace('_', ' ') for f in order], rotation=40, ha='right')
a.set_ylabel('deviation rate'); a.set_title('Deviation rate by fault condition')
a.legend(fontsize=7, ncol=3, loc='upper right', columnspacing=0.9, handlelength=0.9)
a.set_ylim(0, 1.18); a.margins(x=0.02); letter(a, 'a', dx=-0.07)
b = fig.add_subplot(gs[1, 0])
for i, n in enumerate(NAMES):
    d = R90[n]['filter_life']; sub = d[rng.choice(len(d), 200, replace=False)]
    b.scatter(i + 0.10*rng.standard_normal(len(sub)), sub, s=3, color=COL[n],
              alpha=0.20, linewidths=0, rasterized=True)
    lo, md, hi = np.percentile(d, [25, 50, 75])
    b.plot([i-0.33, i+0.33], [md, md], color=COL[n], lw=2.5, solid_capstyle='butt', zorder=5)
    b.plot([i, i], [lo, hi], color=COL[n], lw=1.1, zorder=5)
b.set_xticks(range(len(NAMES))); b.set_xticklabels([SH[n] for n in NAMES], fontsize=6.6)
b.set_ylabel('days to sieving < 0.70'); b.set_title('Filter life over 90-day runs')
b.margins(0.06); letter(b, 'b', dx=-0.22)
c = fig.add_subplot(gs[1, 1])
y = np.arange(len(SENS))[::-1]
c.errorbar(SENS['d_dev'], y, xerr=[SENS['d_dev']-SENS['d_dev_lo'], SENS['d_dev_hi']-SENS['d_dev']],
           fmt='o', color=COL['DRLc'], ms=3.3, lw=1.3, capsize=0)
c.axvline(0, color='#b0b0b0', lw=0.8)
c.set_yticks(y); c.set_yticklabels(list(SENS['perturbation']), fontsize=7)
c.set_xlabel('deviation rate, DRL-c - PID'); c.set_title('Sensitivity to the CQA surrogate')
c.margins(0.10); letter(c, 'c', dx=-0.42)
fig.savefig(FIGS/"fig4_faults_robustness.png"); plt.close(fig)
print("wrote figures 1-4 to", FIGS)
