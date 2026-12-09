"""Stage 2: train the four PPO policies.

DRL-y   yield-weighted reward, 36 h observation window
DRL-c   constrained reward, 36 h window            (the main agent)
DRL-m   yield-weighted reward, memoryless
DRL-mc  constrained reward, memoryless             (the matched ablation)

DRL-c and DRL-mc differ only in the observation window, which is what makes the
latent-state decomposition in the paper valid.
Runtime: ~12 min on 2 CPU cores.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import pickle
from _common import pe, st, CACHE, W_CONSTRAINED

out = {}
for key, hkey, K, w, label in [
        ('DRL',   'hist',    6, None,          'yield-weighted, 36 h window'),
        ('DRLc',  'hist_c',  6, W_CONSTRAINED, 'constrained, 36 h window'),
        ('DRLm',  'hist_m',  1, None,          'yield-weighted, memoryless'),
        ('DRLmc', 'hist_mc', 1, W_CONSTRAINED, 'constrained, memoryless')]:
    print(f"\n=== {key}: {label} ===")
    out[key], out[hkey] = st.train_ppo(K * pe.N_SIG + 3, iters=360, n_env=96, days=40.0,
                                       K=K, seed=11, log_every=90, reward_w=w)
pickle.dump(out, open(CACHE / "agents.pkl", 'wb'))
print("\nwrote", CACHE / "agents.pkl")
