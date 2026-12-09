"""Training and paired evaluation driver for the DRL-vs-PID perfusion study."""
import numpy as np, time
import perfusion_env as pe, agents as ag

K_WIN = 6


# ----------------------------------------------------------------- rollouts
def rollout_pid(ctrl, params, days=40.0, seed=0, K=K_WIN, reward_w=None):
    N = len(params['mu_max'])
    env = pe.PerfusionPlant(N, params, run_days=days, seed=seed, obs_window=K,
                            reward_w=reward_w)
    obs = env.reset(); ctrl.reset(N); R = np.zeros(N)
    for _ in range(env.n_ctrl):
        obs, r, done, info = env.step(ctrl.act(obs))
        R += r
    return R, env.summary()


def rollout_agent(agent, params, days=40.0, seed=0, K=K_WIN, deterministic=True,
                  reward_w=None):
    N = len(params['mu_max'])
    env = pe.PerfusionPlant(N, params, run_days=days, seed=seed, obs_window=K,
                            reward_w=reward_w)
    obs = env.reset(); R = np.zeros(N)
    for _ in range(env.n_ctrl):
        a01 = agent.act(obs, deterministic=deterministic)
        obs, r, done, info = env.step(a01)
        R += r
    return R, env.summary()


def trace_run(controller, params, days=40.0, seed=0, K=K_WIN, kind='pid'):
    """Single-scenario trace for the figures."""
    N = len(params['mu_max'])
    env = pe.PerfusionPlant(N, params, run_days=days, seed=seed, obs_window=K)
    obs = env.reset()
    if kind == 'pid':
        controller.reset(N)
    keys = ['Xv','G','L','Nh','Mp','S','tmp','Rc','f_hmw','gal','harv_rate','Dp','Db','Gin']
    out = {k: [] for k in keys}
    for _ in range(env.n_ctrl):
        a = (controller.act(obs) if kind == 'pid'
             else controller.act(obs, deterministic=True))
        obs, r, done, info = env.step(a)
        for k in keys:
            out[k].append(info[k].copy())
    out = {k: np.array(v) for k, v in out.items()}
    out['t'] = (np.arange(env.n_ctrl)+1)*pe.CTRL_DT
    return out, env.summary()


# ----------------------------------------------------------------- training
def _snapshot(a):
    import copy
    return dict(W=[w.copy() for w in a.pi.W], b=[b.copy() for b in a.pi.b],
                ls=a.log_std.copy(), nm=a.norm.mean.copy(), nv=a.norm.var.copy())


def _restore(a, snap):
    a.pi.W = [w.copy() for w in snap['W']]; a.pi.b = [b.copy() for b in snap['b']]
    a.log_std = snap['ls'].copy()
    a.norm.mean = snap['nm'].copy(); a.norm.var = snap['nv'].copy()
    return a


def train_ppo(obs_dim, iters=240, n_env=96, days=40.0, K=K_WIN, seed=0,
              lr=3e-4, log_every=20, base_seed=0, val_every=20, val_n=192,
              reward_w=None):
    """Train PPO; returns the checkpoint with the best return on a fixed
    validation scenario set, disjoint from the training stream and from the
    1000-scenario test set."""
    agent = ag.PPOAgent(obs_dim, 3, hidden=64, seed=seed, lr=lr)
    hist = []
    vparams, _, _ = pe.sample_scenarios(val_n, seed=777_000, run_days=days)
    best = (-np.inf, None, -1)
    t0 = time.time()
    for it in range(iters):
        # fresh randomised scenario batch each iteration (domain randomisation)
        params, fault, sev = pe.sample_scenarios(n_env, seed=base_seed+10_000+it,
                                                 run_days=days)
        env = pe.PerfusionPlant(n_env, params, run_days=days,
                                seed=base_seed+90_000+it, obs_window=K,
                                reward_w=reward_w)
        obs = env.reset()
        T = env.n_ctrl
        OB = np.zeros((T, n_env, obs_dim)); AC = np.zeros((T, n_env, 3))
        LP = np.zeros((T, n_env)); RW = np.zeros((T, n_env)); VL = np.zeros((T, n_env))
        for t in range(T):
            agent.norm.update(obs)
            a, lp, v = agent.act(obs)
            OB[t], AC[t], LP[t], VL[t] = agent.norm(obs), a, lp, v
            obs, r, done, info = env.step(agent.squash(a))
            RW[t] = r
        last_v = agent.vf.forward(agent.norm(obs))[:, 0]
        adv, ret = ag.gae(RW, VL, last_v)
        X = OB.reshape(-1, obs_dim); A = AC.reshape(-1, 3)
        info_u = agent.update(X, A, LP.reshape(-1), adv.reshape(-1), ret.reshape(-1))
        s = env.summary()
        hist.append(dict(it=it, ret=RW.sum(0).mean(), prod=s['mean_prod'].mean(),
                         gal=s['frac_gal_ok'].mean(), hmw=s['frac_hmw_ok'].mean(),
                         dev=s['dev_rate'].mean(), rfr=s['rfr'].mean(),
                         std=float(np.exp(agent.log_std).mean()), **info_u))
        if it % val_every == 0 or it == iters-1:
            Rv, sv = rollout_agent(agent, vparams, days=days,
                                   seed=778_000, K=K, deterministic=True,
                                   reward_w=reward_w)
            hist[-1]['val_ret'] = Rv.mean(); hist[-1]['val_rfr'] = sv['rfr'].mean()
            hist[-1]['val_prod'] = sv['mean_prod'].mean()
            if Rv.mean() > best[0]:
                best = (Rv.mean(), _snapshot(agent), it)
        if it % log_every == 0 or it == iters-1:
            h = hist[-1]
            vr = h.get('val_ret', float('nan'))
            print(f"it {it:4d} ret {h['ret']:7.2f} val {vr:7.2f} prod {h['prod']:.3f} "
                  f"gal_ok {h['gal']:.3f} hmw_ok {h['hmw']:.3f} dev {h['dev']:.3f} "
                  f"rfr {h['rfr']:.3f} std {h['std']:.3f} ({time.time()-t0:.0f}s)")
    print(f"  best validation return {best[0]:.2f} at iteration {best[2]}")
    if best[1] is not None:
        _restore(agent, best[1])
    return agent, hist


# --------------------------------------------------------------- evaluation
METRICS = ['mean_prod', 'harvest', 'frac_gal_ok', 'frac_hmw_ok', 'frac_vcd_ok',
           'dev_rate', 'n_dev', 'tmp_max', 'filter_life', 'rfr',
           'hmw_harvest', 'gal_harvest', 'xv_mean', 'xv_max',
           'frac_vcd_hi', 'frac_vcd_lo']


def evaluate(controllers, n_scen=1000, chunk=250, days=40.0, seed=2000, K=K_WIN):
    """Paired evaluation: every controller sees identical scenarios and seeds."""
    recs = {name: {m: [] for m in METRICS} for name in controllers}
    for name in controllers:
        recs[name]['ret'] = []
    faults, sevs = [], []
    for c0 in range(0, n_scen, chunk):
        n = min(chunk, n_scen-c0)
        params, fault, sev = pe.sample_scenarios(n, seed=seed+c0, run_days=days)
        faults.append(fault); sevs.append(sev)
        for name, (ctrl, kind) in controllers.items():
            if kind == 'pid':
                R, s = rollout_pid(ctrl, params, days=days, seed=seed+500_000+c0, K=K)
            else:
                R, s = rollout_agent(ctrl, params, days=days, seed=seed+500_000+c0, K=K)
            recs[name]['ret'].append(R)
            for m in METRICS:
                recs[name][m].append(s[m])
    out = {name: {m: np.concatenate(v) for m, v in d.items()} for name, d in recs.items()}
    return out, np.concatenate(faults), np.concatenate(sevs)
