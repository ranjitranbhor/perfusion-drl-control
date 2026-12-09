"""Stage 2: train the three PPO policies.

DRL    - yield-weighted reward (the default weights)
DRLc   - cell-density band added as a near-lexicographic constraint
DRLmem - memoryless ablation: one measurement frame instead of a 36 h window

Each returns the checkpoint with the best return on a fixed 192-scenario
validation set, disjoint from the training stream and the test set.
Runtime: ~10 min on 2 CPU cores.
"""
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import pickle
from _common import pe, st, CACHE, W_CONSTRAINED

out = {}
print("=== DRL: yield-weighted, 36 h observation window ===")
out['DRL'], out['hist'] = st.train_ppo(6 * pe.N_SIG + 3, iters=360, n_env=96,
                                       days=40.0, K=6, seed=11, log_every=40)
print("\n=== DRLc: VCD band as a hard constraint ===")
out['DRLc'], out['hist_c'] = st.train_ppo(6 * pe.N_SIG + 3, iters=360, n_env=96,
                                          days=40.0, K=6, seed=11, log_every=60,
                                          reward_w=W_CONSTRAINED)
print("\n=== DRLmem: memoryless ablation ===")
out['DRLmem'], out['hist_mem'] = st.train_ppo(1 * pe.N_SIG + 3, iters=360, n_env=96,
                                              days=40.0, K=1, seed=11, log_every=80)
pickle.dump(out, open(CACHE / "agents.pkl", 'wb'))
print("\nwrote", CACHE / "agents.pkl")
