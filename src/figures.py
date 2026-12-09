"""Figure builders for the DRL perfusion-control study (called from cells)."""
import numpy as np
import matplotlib.pyplot as plt
import perfusion_env as pe

CTRL = dict(PID='#8c8c8c', PIDplus='#4878a8', DRL='#c8451e', DRLmem='#7b9e3f')
LBL = dict(PID='PID cascade', PIDplus='PID + fouling rule',
           DRL='DRL (36 h history)', DRLmem='DRL (memoryless)')


def fig_training(hist, ax_set):
    """Learning curves. ax_set: 3 axes."""
    it = np.array([h['it'] for h in hist])
    axA, axB, axC = ax_set
    axA.plot(it, [h['ret'] for h in hist], color=CTRL['DRL'], lw=1.4)
    axA.set_ylabel('episode return'); axA.set_title('Training return')
    axB.plot(it, [h['prod'] for h in hist], color='#4878a8', lw=1.4)
    axB.set_ylabel('g/L/day'); axB.set_title('Volumetric productivity')
    axC.plot(it, [h['gal'] for h in hist], color='#c8451e', lw=1.4, label='galactosylation')
    axC.plot(it, [h['hmw'] for h in hist], color='#4878a8', lw=1.4, label='HMW')
    axC.set_ylabel('fraction of run in spec'); axC.set_title('CQA compliance')
    axC.legend()
    for a in ax_set:
        a.set_xlabel('PPO iteration'); a.margins(0.04)


def fig_traces(traces, axes):
    """One fouling scenario, PID vs DRL. axes: 4 stacked axes."""
    aS, aQ, aD, aT = axes
    for name, tr in traces.items():
        t = tr['t']; c = CTRL[name]
        aS.plot(t, tr['S'][:, 0], color=c, lw=1.5, label=LBL[name])
        aQ.plot(t, 100*tr['f_hmw'][:, 0], color=c, lw=1.5)
        aD.plot(t, tr['Dp'][:, 0], color=c, lw=1.5)
        aT.plot(t, tr['harv_rate'][:, 0], color=c, lw=1.5)
    aS.axhline(pe.S_EOL, color='#b0b0b0', lw=0.8, ls='--')
    aS.set_ylabel('sieving coeff.'); aS.set_title('Product transmission through the fouling filter')
    aS.legend(loc='lower left')
    aQ.axhline(100*pe.HMW_MAX, color='#b0b0b0', lw=0.8, ls='--')
    aQ.set_ylabel('HMW (%)'); aQ.set_title('Aggregate fraction rises as residence time rises')
    aD.set_ylabel('perfusion (VVD)'); aD.set_title('Commanded perfusion rate')
    aT.set_ylabel('g/L/day'); aT.set_title('Harvest rate')
    for a in axes:
        a.margins(0.04)
    aT.set_xlabel('process day')


def fig_metric_box(res, metric, ax, names=None, ylabel=None, pct=False, hline=None):
    names = names or list(res)
    data = [res[n][metric]*(100 if pct else 1) for n in names]
    for i, (n, d) in enumerate(zip(names, data)):
        x = i + 0.12*np.random.default_rng(i).standard_normal(min(len(d), 400))
        ax.scatter(x, d[:len(x)], s=3, color=CTRL[n], alpha=0.18, linewidths=0,
                   rasterized=True)
        ax.plot([i-0.3, i+0.3], [np.median(d)]*2, color=CTRL[n], lw=2.4,
                solid_capstyle='butt')
        lo, hi = np.percentile(d, [25, 75])
        ax.plot([i, i], [lo, hi], color=CTRL[n], lw=1.0)
    if hline is not None:
        ax.axhline(hline, color='#b0b0b0', lw=0.8, ls='--')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LBL[n].replace(' (', '\n(') for n in names])
    ax.set_ylabel(ylabel or metric); ax.margins(0.06)


def fig_by_fault(res, faults, metric, ax, names, order=None, ylabel=None):
    fs = order or sorted(set(faults))
    w = 0.8/len(names)
    for k, n in enumerate(names):
        v = [np.median(res[n][metric][faults == f]) for f in fs]
        ax.bar(np.arange(len(fs)) + k*w - 0.4 + w/2, v, width=w*0.9,
               color=CTRL[n], label=LBL[n])
    ax.set_xticks(range(len(fs)))
    ax.set_xticklabels(fs, rotation=55, ha='right')
    ax.set_ylabel(ylabel or metric); ax.margins(0.02)
