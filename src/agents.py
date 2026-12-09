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


# ===================================================================== MPC
# Model predictive control with a nonlinear observer for the unmeasured
# cake resistance. This is the benchmark the latent-state claim needs: PID
# cannot see the device state at all, the DRL agent must infer it from a
# measurement window, and MPC is given an explicit estimate of it.

def _pred_params():
    """Nominal parameters for the predictor. The plant's true parameters are
    randomised per scenario, so the predictor always carries model mismatch."""
    p = pe.nominal_params()
    return {k: float(v) for k, v in p.items()}


def _pred_derivs(s, u, P):
    """Lean nominal-model derivatives for prediction. s: (9,...) arrays."""
    Xv, Xd, G, Q, L, Nh, Mp, Ma, Rc = s
    Dp, Db, Gin = u
    Xv = np.maximum(Xv, 1e-6)
    c_mu = P.get('c_mu', 1.0); c_qG = P.get('c_qG', 1.0); c_qP = P.get('c_qP', 1.0)
    mu = (c_mu * P['mu_max'] * G/(P['K_G']+G) * Q/(P['K_Q']+Q)
          * P['KI_L']/(P['KI_L']+L) * P['KI_N']/(P['KI_N']+Nh)
          * P['KX']/(P['KX']+Xv))
    shear = Dp
    kd = P['kd0']*(1.0 + (L/P['KdL'])**2 + (Nh/P['KdN'])**2) + P['shear_kd']*shear
    qG = c_qG * (mu/P['Y_XG'] + P['m_G']) * G/(P['Km_G']+G)
    qQ = (mu/P['Y_XQ'] + P['m_Q']) * Q/(P['Km_Q']+Q)
    qL = (P['Y_LG']*qG - P['qL_up'] * L/(P['KL_up']+L) * P['KG_shift']/(P['KG_shift']+G))
    qN = P['Y_NQ']*qQ - P['qN_up']*Nh/(1.0+Nh)
    qP = c_qP * P['qP0'] * (1.0 + P['prod_shift']*(1.0 - mu/P['mu_max']))
    Rp = qP * Xv * 1e-3
    J = np.maximum(Dp - Db, 0.0)
    dRc = P['kf']*J*(Xd + 0.02*Xv) - P['kb']*Rc
    S = np.clip(P['S_max']/(1.0 + (np.maximum(Rc, 0.0)/P['Rc50'])**P['n_sv']), 0.05, 1.0)
    out_p = J*S + Db
    leak = (1.0 - P['eta_ret'])*J
    dXv = (mu - kd)*Xv - Db*Xv - leak*Xv
    dXd = kd*Xv - Db*Xd - leak*Xd - P['k_lys']*Xd
    dG = Dp*Gin - Dp*G - qG*Xv
    dQ = Dp*(P['Qin'] - Q) - qQ*Xv
    dL = qL*Xv - Dp*L
    dNh = qN*Xv - Dp*Nh
    dMp = Rp - out_p*Mp
    dMa = P['h0']*Rp + P['k_agg']*Mp*(1.0 + P['beta_s']*shear) - out_p*Ma
    z = (P['gal_sN']*(P['gal_Nref'] - Nh)/P['gal_Nref']
         + P['gal_sG']*(np.minimum(G, P['gal_Gref']) - P['gal_Gref'])/P['gal_Gref']
         + P['gal_sL']*(P['gal_Lref'] - L)/P['gal_Lref'])
    gal = pe.GAL_REF + P['gal_span']*np.tanh(z)
    return np.stack([dXv, dXd, dG, dQ, dL, dNh, dMp, dMa, dRc]), S, J, Rp, gal, out_p


class FoulingObserver:
    """Extended-Kalman-style observer for the cell-retention device.

    Directly measured states (VCD, glucose, lactate, ammonium) are smoothed;
    reactor mAb is reconstructed from at-line titre and the sieving estimate;
    non-viable cells and glutamine are propagated model-only. The cake
    resistance is predicted from the nominal fouling model and corrected
    against the transmembrane-pressure residual, which is the only
    measurement that carries information about it.
    """

    def __init__(self, P, k_rc=0.25, alpha=0.45, enabled=True, beta=0.35):
        self.P, self.k_rc, self.alpha, self.enabled = P, k_rc, alpha, enabled
        self.beta = beta

    def reset(self, N):
        P = self.P
        self.x = np.stack([np.full(N, 12.0), np.full(N, 0.4), np.full(N, 25.0),
                           np.full(N, 6.0), np.full(N, 4.0), np.full(N, 1.0),
                           np.full(N, 0.02), np.full(N, 1.6e-4), np.zeros(N)])
        self.started = False
        self.pred = None
        # multiplicative corrections for growth, glucose demand and productivity
        self.c = dict(c_mu=np.ones(N), c_qG=np.ones(N), c_qP=np.ones(N))

    def update(self, d):
        """d: denormalised measurement dict. Returns the state estimate."""
        P, x = self.P, self.x
        a = self.alpha
        if not self.started:
            x[0] = np.maximum(d['vcd'], 1.0); x[2] = np.maximum(d['glc'], 0.1)
            x[4] = np.maximum(d['lac'], 0.1); x[5] = np.maximum(d['amm'], 0.1)
            self.started = True
        else:
            if self.pred is not None:
                b = self.beta
                xv_m = np.maximum(d['vcd'], 0.5); g_m = np.maximum(d['glc'], 0.05)
                # under-predicted biomass -> raise growth correction
                self.c['c_mu'] = np.clip(self.c['c_mu']*(1.0 + b*np.clip(
                    (xv_m - self.pred[0])/np.maximum(xv_m, 1.0), -0.4, 0.4)), 0.45, 1.8)
                # over-predicted glucose -> raise consumption correction
                self.c['c_qG'] = np.clip(self.c['c_qG']*(1.0 + b*np.clip(
                    (self.pred[2] - g_m)/np.maximum(g_m + 2.0, 1.0), -0.4, 0.4)), 0.45, 1.8)
                S_p = np.clip(P['S_max']/(1.0 + (x[8]/P['Rc50'])**P['n_sv']), 0.05, 1.0)
                ti_m = np.maximum(d['titre'], 1e-4)
                self.c['c_qP'] = np.clip(self.c['c_qP']*(1.0 + b*np.clip(
                    (ti_m - S_p*self.pred[6])/np.maximum(ti_m, 1e-3), -0.4, 0.4)), 0.45, 1.8)
            x[0] = (1-a)*x[0] + a*np.maximum(d['vcd'], 0.5)
            x[2] = (1-a)*x[2] + a*np.maximum(d['glc'], 0.05)
            x[4] = (1-a)*x[4] + a*np.maximum(d['lac'], 0.05)
            x[5] = (1-a)*x[5] + a*np.maximum(d['amm'], 0.05)

        if self.enabled:
            # correct the predicted cake resistance against the TMP residual
            J = np.maximum(d['jp'], 0.05)
            rc_meas = (d['tmp'] - P['tmp0'])/(P['tmp_c']*J) - 1.0
            rc_meas = np.clip(rc_meas, 0.0, 12.0)
            x[8] = np.clip((1-self.k_rc)*x[8] + self.k_rc*rc_meas, 0.0, 12.0)
        else:
            x[8] = 0.0                       # blind MPC: assumes a clean filter

        S_hat = np.clip(P['S_max']/(1.0 + (x[8]/P['Rc50'])**P['n_sv']), 0.05, 1.0)
        x[6] = (1-a)*x[6] + a*np.maximum(d['titre'], 1e-4)/S_hat
        self.x = x
        return x, S_hat

    def corrections(self):
        return self.c

    def propagate(self, u, dt, substeps=2):
        """Advance the model-only states (Xd, Q, Ma, Rc) one control interval."""
        h = dt/substeps
        for _ in range(substeps):
            Pc = dict(self.P); Pc.update(self.c)
            d1 = _pred_derivs(self.x, u, Pc)[0]
            d2 = _pred_derivs(self.x + 0.5*h*d1, u, Pc)[0]
            self.x = np.maximum(self.x + h*d2, 1e-9)
        self.pred = self.x.copy()


class MPCController:
    """Move-blocked MPC over the same three actuators, optimised on the same
    objective the other controllers are scored on, using the nominal model and
    the observer's state estimate. The action is held constant over the
    horizon (one block) and refined by a two-stage grid search; only the first
    action is applied."""

    DEFAULTS = dict(horizon=12, step=0.5, substeps=2, w_rc=1.2,
                    k_rc=0.25, alpha=0.45)

    def __init__(self, K, gains=None, observer=True):
        self.K = K
        self.g = dict(self.DEFAULTS); self.g.update(gains or {})
        self.observer_on = observer
        self.P = _pred_params()
        self.obs = FoulingObserver(self.P, k_rc=self.g['k_rc'],
                                   alpha=self.g['alpha'], enabled=observer,
                                   beta=self.g.get('beta', 0.35))
        lv = [np.linspace(0, 1, n) for n in (5, 3, 3)]
        self.coarse = np.stack(np.meshgrid(*lv, indexing='ij'), -1).reshape(-1, 3)
        lv2 = [np.linspace(-0.15, 0.15, 3)]*3
        self.fine = np.stack(np.meshgrid(*lv2, indexing='ij'), -1).reshape(-1, 3)

    def reset(self, N):
        self.N = N
        self.obs.reset(N)
        self.prev = np.tile(np.array([0.35, 0.3, 0.45]), (N, 1))

    def _score(self, x0, cand01):
        """cand01: (C,3) in [0,1]. Returns (C,N) cumulative objective."""
        C, N, g = cand01.shape[0], self.N, self.g
        P = dict(self.P); P.update({k: v[None, :] for k, v in self.obs.corrections().items()})
        a = pe.A_LO + cand01*(pe.A_HI - pe.A_LO)              # (C,3)
        u = [np.repeat(a[:, i:i+1], N, axis=1) for i in range(3)]
        s = np.repeat(x0[:, None, :], C, axis=1)              # (9,C,N)
        tot = np.zeros((C, N))
        h = g['step']/g['substeps']
        for _ in range(int(g['horizon'])):
            for _ in range(int(g['substeps'])):
                d1, *_ = _pred_derivs(s, u, P)
                d2, *_ = _pred_derivs(s + 0.5*h*d1, u, P)
                s = np.maximum(s + h*d2, 1e-9)
            _, S, J, Rp, gal, out_p = _pred_derivs(s, u, P)
            Mp = np.maximum(s[6], 1e-9)
            f_hmw = s[7]/Mp
            harv = J*S*Mp
            e_gal = np.maximum(0.0, np.abs(gal - pe.GAL_REF) - pe.GAL_REF*pe.GAL_TOL)
            e_hmw = np.maximum(0.0, f_hmw - pe.HMW_MAX)
            e_vcd = (np.maximum(0.0, pe.VCD_LO - s[0])
                     + np.maximum(0.0, s[0] - pe.VCD_HI))/10.0
            tmp = P['tmp0'] + P['tmp_c']*J*(1.0 + s[8])
            e_tmp = np.maximum(0.0, tmp - pe.TMP_MAX)
            tot += (2.0*harv*g['step']
                    - 2.0*(e_gal > 0) - 2.0*(e_hmw > 0)
                    - 0.80*e_gal**2 - 900.0*e_hmw**2
                    - 0.60*e_vcd**2 - 2.0*e_tmp**2)
        tot -= g['w_rc']*s[8]                                  # terminal: filter life
        return tot

    def act(self, obs):
        d = denorm(last_frame(obs, self.K))
        x0, _ = self.obs.update(d)
        sc = self._score(x0, self.coarse)
        best = self.coarse[np.argmax(sc, axis=0)]              # (N,3)
        # local refinement around the coarse optimum
        cand = np.clip(best[None, :, :] + self.fine[:, None, :], 0.0, 1.0)  # (F,N,3)
        C, N = cand.shape[0], self.N
        s = np.repeat(x0[:, None, :], C, axis=1)
        a = pe.A_LO + cand*(pe.A_HI - pe.A_LO)
        u = [a[:, :, i] for i in range(3)]
        g = self.g
        P = dict(self.P); P.update({k: v[None, :] for k, v in self.obs.corrections().items()})
        tot = np.zeros((C, N)); h = g['step']/g['substeps']
        for _ in range(int(g['horizon'])):
            for _ in range(int(g['substeps'])):
                d1, *_ = _pred_derivs(s, u, P)
                d2, *_ = _pred_derivs(s + 0.5*h*d1, u, P)
                s = np.maximum(s + h*d2, 1e-9)
            _, S, J, Rp, gal, out_p = _pred_derivs(s, u, P)
            Mp = np.maximum(s[6], 1e-9); f_hmw = s[7]/Mp
            e_gal = np.maximum(0.0, np.abs(gal - pe.GAL_REF) - pe.GAL_REF*pe.GAL_TOL)
            e_hmw = np.maximum(0.0, f_hmw - pe.HMW_MAX)
            e_vcd = (np.maximum(0.0, pe.VCD_LO - s[0])
                     + np.maximum(0.0, s[0] - pe.VCD_HI))/10.0
            tmp = P['tmp0'] + P['tmp_c']*J*(1.0 + s[8])
            tot += (2.0*J*S*Mp*g['step'] - 2.0*(e_gal > 0) - 2.0*(e_hmw > 0)
                    - 0.80*e_gal**2 - 900.0*e_hmw**2 - 0.60*e_vcd**2
                    - 2.0*np.maximum(0.0, tmp - pe.TMP_MAX)**2)
        tot -= g['w_rc']*s[8]
        pick = cand[np.argmax(tot, axis=0), np.arange(N)]      # (N,3)
        u_app = pe.A_LO + pick*(pe.A_HI - pe.A_LO)
        self.obs.propagate([u_app[:, i] for i in range(3)], pe.CTRL_DT)
        self.prev = pick
        return pick
