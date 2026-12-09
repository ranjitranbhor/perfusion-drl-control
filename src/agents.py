"""Controllers for the perfusion plant: PID cascade, PID+ (fouling rule),
and a NumPy PPO agent with a hand-written MLP and backward pass."""
import numpy as np
import perfusion_env as pe

N_SIG = pe.N_SIG


def last_frame(obs, K):
    """Most recent measurement block from a stacked observation. (N,N_SIG)"""
    return obs[:, (K-1)*N_SIG:K*N_SIG]


def denorm(m):
    """Measurement block -> engineering units the operator would read."""
    return dict(vcd=m[:, 0]*60.0, glc=m[:, 1]*5.0, lac=m[:, 2]*25.0,
                amm=m[:, 3]*5.0, tmp=m[:, 4], dp=m[:, 5]*2.5, db=m[:, 6]*0.5,
                titre=m[:, 7]*0.5, jp=m[:, 8]*2.5, frac_t=m[:, 9],
                gin=m[:, 10]*50.0, dtmp=m[:, 11])


# --------------------------------------------------------------------- PID
class PIDCascade:
    """Industrial-standard baseline.
      Dp  <- cell-specific perfusion rate (CSPR) x measured VCD
      Db  <- PI on VCD error
      Gin <- PI on glucose error
    `fouling_rule=True` adds the PID+ TMP-triggered compensation.
    """
    DEFAULTS = dict(cspr=0.0350, vcd_sp=62.0, glc_sp=5.0,
                    kp_b=0.030, ki_b=0.010, kp_g=3.0, ki_g=1.2,
                    tmp_trig=0.55, k_tmp=0.90, k_tmp_bleed=0.12)

    def __init__(self, K, gains=None, fouling_rule=False):
        self.K = K
        self.g = dict(self.DEFAULTS); self.g.update(gains or {})
        self.fouling_rule = fouling_rule

    def reset(self, N):
        self.ib = np.zeros(N); self.ig = np.zeros(N)

    def act(self, obs):
        g = self.g
        d = denorm(last_frame(obs, self.K))
        dt = pe.CTRL_DT

        e_v = d['vcd'] - g['vcd_sp']
        self.ib = np.clip(self.ib + e_v*dt, -40.0, 40.0)
        Db = np.clip(g['kp_b']*e_v + g['ki_b']*self.ib, 0.0, 0.80)

        e_g = g['glc_sp'] - d['glc']
        self.ig = np.clip(self.ig + e_g*dt, -30.0, 30.0)
        Gin = np.clip(46.0 + g['kp_g']*e_g + g['ki_g']*self.ig, 20.0, 80.0)

        Dp = np.clip(g['cspr']*d['vcd'], 0.40, 3.00)

        if self.fouling_rule:
            over = np.maximum(0.0, d['tmp'] - g['tmp_trig'])
            Dp = np.clip(Dp + g['k_tmp']*over, 0.40, 3.00)
            Db = np.clip(Db + g['k_tmp_bleed']*over, 0.0, 0.80)

        a = np.stack([Dp, Db, Gin], axis=1)
        return (a - pe.A_LO)/(pe.A_HI - pe.A_LO)


# --------------------------------------------------------------------- MLP
class MLP:
    def __init__(self, sizes, rng, out_scale=0.01):
        self.W, self.b = [], []
        for i in range(len(sizes)-1):
            sc = (np.sqrt(2.0/sizes[i]) if i < len(sizes)-2 else out_scale)
            self.W.append(rng.standard_normal((sizes[i], sizes[i+1]))*sc)
            self.b.append(np.zeros(sizes[i+1]))

    def forward(self, x, cache=False):
        h = x; hs = [x]
        for i in range(len(self.W)-1):
            h = np.tanh(h @ self.W[i] + self.b[i]); hs.append(h)
        y = h @ self.W[-1] + self.b[-1]
        return (y, hs) if cache else y

    def backward(self, dy, hs):
        gW = [None]*len(self.W); gb = [None]*len(self.b)
        gW[-1] = hs[-1].T @ dy; gb[-1] = dy.sum(0)
        dh = dy @ self.W[-1].T
        for i in range(len(self.W)-2, -1, -1):
            dz = dh*(1.0 - hs[i+1]**2)
            gW[i] = hs[i].T @ dz; gb[i] = dz.sum(0)
            dh = dz @ self.W[i].T
        return gW, gb

    @property
    def params(self): return self.W + self.b

    def set_params(self, ps):
        n = len(self.W); self.W = list(ps[:n]); self.b = list(ps[n:])


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t = lr, b1, b2, eps, 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, params, grads, clip=0.5):
        gn = np.sqrt(sum((g**2).sum() for g in grads)) + 1e-12
        sc = min(1.0, clip/gn)
        self.t += 1
        out = []
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g*sc
            self.m[i] = self.b1*self.m[i] + (1-self.b1)*g
            self.v[i] = self.b2*self.v[i] + (1-self.b2)*g*g
            mh = self.m[i]/(1-self.b1**self.t)
            vh = self.v[i]/(1-self.b2**self.t)
            out.append(p - self.lr*mh/(np.sqrt(vh)+self.eps))
        return out, gn


class RunningNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim); self.var = np.ones(dim); self.n = 1e-4

    def update(self, x):
        bm, bv, bn = x.mean(0), x.var(0), x.shape[0]
        d = bm - self.mean; tot = self.n + bn
        self.mean += d*bn/tot
        self.var = (self.var*self.n + bv*bn + d**2*self.n*bn/tot)/tot
        self.n = tot

    def __call__(self, x):
        return np.clip((x - self.mean)/np.sqrt(self.var + 1e-8), -10, 10)


# --------------------------------------------------------------------- PPO
class PPOAgent:
    def __init__(self, obs_dim, act_dim=3, hidden=64, seed=0, lr=3e-4):
        rng = np.random.default_rng(seed)
        self.pi = MLP([obs_dim, hidden, hidden, act_dim], rng, out_scale=0.01)
        self.vf = MLP([obs_dim, hidden, hidden, 1], rng, out_scale=0.1)
        self.log_std = np.full(act_dim, -0.9)
        self.norm = RunningNorm(obs_dim)
        self.opt_pi = Adam(self.pi.params + [self.log_std], lr=lr)
        self.opt_vf = Adam(self.vf.params, lr=lr)
        self.rng = rng

    def _logp(self, a, mu):
        sd = np.exp(self.log_std)
        return (-0.5*(((a-mu)/sd)**2 + 2*self.log_std + np.log(2*np.pi))).sum(-1)

    def act(self, obs, deterministic=False):
        x = self.norm(obs)
        mu = self.pi.forward(x)
        if deterministic:
            return 1.0/(1.0+np.exp(-mu))
        a = mu + np.exp(self.log_std)*self.rng.standard_normal(mu.shape)
        return a, self._logp(a, mu), self.vf.forward(x)[:, 0]

    @staticmethod
    def squash(a):
        return 1.0/(1.0+np.exp(-a))

    def update(self, X, A, LOGP_OLD, ADV, RET, epochs=4, mb=1024,
               clip=0.2, ent_c=0.004):
        n = X.shape[0]
        ADV = (ADV - ADV.mean())/(ADV.std() + 1e-8)
        info = {}
        for _ in range(epochs):
            idx = self.rng.permutation(n)
            for s0 in range(0, n, mb):
                j = idx[s0:s0+mb]
                x, a, lo, ad, rt = X[j], A[j], LOGP_OLD[j], ADV[j], RET[j]
                mu, hs = self.pi.forward(x, cache=True)
                lp = self._logp(a, mu)
                ratio = np.exp(np.clip(lp - lo, -20, 20))
                r_cl = np.clip(ratio, 1-clip, 1+clip)
                use = (ratio*ad <= r_cl*ad)              # min() selects term 1
                coef = np.where(use, ratio, 0.0)*ad
                dlp = -coef/len(j)                        # dLoss/dlogp
                sd2 = np.exp(2*self.log_std)
                dmu = dlp[:, None]*(a-mu)/sd2
                dls = (dlp[:, None]*(((a-mu)**2)/sd2 - 1.0)).sum(0) \
                      - ent_c*np.ones_like(self.log_std)
                gW, gb = self.pi.backward(dmu, hs)
                ps, gn = self.opt_pi.step(self.pi.params + [self.log_std],
                                          gW + gb + [dls])
                self.pi.set_params(ps[:-1]); self.log_std = np.clip(ps[-1], -3.0, 0.5)

                v, hsv = self.vf.forward(x, cache=True)
                dv = 2.0*(v[:, 0]-rt)[:, None]/len(j)
                gWv, gbv = self.vf.backward(dv, hsv)
                pv, _ = self.opt_vf.step(self.vf.params, gWv + gbv)
                self.vf.set_params(pv)
                info = dict(grad_norm=float(gn), vloss=float(((v[:,0]-rt)**2).mean()),
                            ratio=float(ratio.mean()))
        return info


def gae(rew, val, last_val, gamma=0.99, lam=0.95):
    T, N = rew.shape
    adv = np.zeros((T, N)); g = np.zeros(N)
    nxt = last_val
    for t in range(T-1, -1, -1):
        delta = rew[t] + gamma*nxt - val[t]
        g = delta + gamma*lam*g
        adv[t] = g; nxt = val[t]
    return adv, adv + val
