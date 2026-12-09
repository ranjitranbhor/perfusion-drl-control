"""Stage 5: generate Supporting Information markdown, with every table read
from the result CSVs so the document cannot drift from the computed values."""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import pandas as pd
from _common import TABLES, ROOT

SHORT = {'PID':'PID','PIDplus':'PID+','MPC':'MPC + observer','MPCb':'MPC blind',
         'DRL':'DRL-y','DRLc':'DRL-c','DRLm':'DRL-m','DRLmc':'DRL-mc'}
def sci(v):
    x = float(v)
    if x == 0: return '0'
    if x >= 1e-3: return f"{x:.3g}"
    m, e = f"{x:.1e}".split('e')
    return f"{m}e{int(e)}"
def md(df, cols=None, fmt=None, rename=None):
    df = df[cols] if cols else df
    if rename: df = df.rename(columns=rename)
    out = ['| ' + ' | '.join(str(c) for c in df.columns) + ' |',
           '|' + '|'.join(['---']*len(df.columns)) + '|']
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            cells.append(fmt(c, v) if fmt else (f"{v:.3f}" if isinstance(v, float) else str(v)))
        out.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)

t1 = pd.read_csv(TABLES/'table1_main_results.csv')
t2 = pd.read_csv(TABLES/'table2_paired_contrasts.csv')
t3 = pd.read_csv(TABLES/'table3_by_fault.csv')
t4 = pd.read_csv(TABLES/'table4_90day.csv')
t5 = pd.read_csv(TABLES/'table5_cqa_sensitivity.csv')
for t in (t1, t4):
    t['controller'] = t['controller'].map(lambda c: SHORT.get(c, c))
t2['controller'] = t2['controller'].map(lambda c: SHORT.get(c, c))
t2['CI'] = t2.apply(lambda r: f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]", axis=1)
t2['p'] = t2['p'].map(sci)
t2['delta'] = t2['delta'].map(lambda v: f"{v:+.4f}")
t3['fault'] = t3['fault'].str.replace('_', ' ')

TXT = open(_pl.Path(__file__).resolve().parents[1]/'docs'/'SI_BODY.md').read()
doc = TXT.replace('@@TABLE_S7@@', md(t3, ['fault','n','PID_dev','MPC_dev','DRLc_dev',
                                          'PID_rfr','MPC_rfr','DRLc_rfr','PID_life','DRLc_life'],
        rename={'PID_dev':'PID dev','MPC_dev':'MPC dev','DRLc_dev':'DRL-c dev','PID_rfr':'PID RFT',
                'MPC_rfr':'MPC RFT','DRLc_rfr':'DRL-c RFT','PID_life':'PID life','DRLc_life':'DRL-c life'}))
doc = doc.replace('@@TABLE_S8@@', md(t2, ['metric','controller','delta','CI','p'],
        rename={'metric':'Metric','controller':'Controller','delta':'Δ vs PID','p':'Wilcoxon p'}))
doc = doc.replace('@@TABLE_S9@@', md(t4, ['controller','prod','gal_ok','hmw_ok','vcd_ok',
                                          'dev_rate','rfr','life','eol_frac','harvest'],
        rename={'controller':'Controller','prod':'Prod.','gal_ok':'Galact.','hmw_ok':'HMW',
                'vcd_ok':'VCD','dev_rate':'Dev. rate','rfr':'RFT','life':'Filter life (d)',
                'eol_frac':'Reached EOL','harvest':'Harvest (g/L)'}))
doc = doc.replace('@@TABLE_S10@@', md(t5, ['perturbation','PID_dev','MPC_dev','DRLc_dev','d_dev',
                                           'd_dev_lo','d_dev_hi','PID_rfr','DRLc_rfr','d_rfr'],
        rename={'perturbation':'Perturbation','PID_dev':'PID dev','MPC_dev':'MPC dev',
                'DRLc_dev':'DRL-c dev','d_dev':'Δ dev','d_dev_lo':'lo','d_dev_hi':'hi',
                'PID_rfr':'PID RFT','DRLc_rfr':'DRL-c RFT','d_rfr':'Δ RFT'}))
doc = doc.replace('@@TABLE_S11@@', md(t1, ['controller','prod','gal_ok','hmw_ok','vcd_ok',
                                           'dev_rate','rfr','life','tmp_max','harvest'],
        rename={'controller':'Controller','prod':'Prod.','gal_ok':'Galact.','hmw_ok':'HMW',
                'vcd_ok':'VCD','dev_rate':'Dev. rate','rfr':'RFT','life':'Filter life (d)',
                'tmp_max':'Peak TMP','harvest':'Harvest (g/L)'}))
out = _pl.Path(__file__).resolve().parents[1]/'docs'/'SUPPORTING_INFORMATION.md'
out.write_text(doc)
print('wrote', out, len(doc.split()), 'words')
