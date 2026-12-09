"""
Vectorised ODE simulator of a continuous (perfusion) CHO cell-culture plant
producing a monoclonal antibody, with an explicit cell-retention-device
fouling state, a fault library, sensor noise and feed fluctuation.

All quantities are per-litre of a constant-volume bioreactor. Time is in days.

State (per reactor, vectorised over N reactors):
  Xv   viable cell density              [1e6 cells/mL] == [1e9 cells/L]
  Xd   non-viable cell density          [1e6 cells/mL]
  G    glucose                          [mM]
  Q    glutamine                        [mM]
  L    lactate                          [mM]
  Nh   ammonium                         [mM]
  Mp   total mAb in reactor             [g/L]
  Ma   HMW (aggregate) mAb in reactor   [g/L]
  Mg   galactosylation moment  (Mp * %Gal)
  Rc   cake / fouling resistance        [-, normalised]

Controls (actions), held over a 6 h control interval:
  Dp   total perfusion (media) rate     [reactor volumes/day, VVD]
  Db   bleed rate                       [VVD]
  Gin  feed glucose concentration       [mM]

CQA surrogates (Mg / Ma channels) are literature-informed correlations, not
measurements; see MODEL_NOTES.md. Titre, productivity, VCD, TMP and sieving
are ODE/physics quantities.
"""
import numpy as np

# ----------------------------------------------------------------- constants
CTRL_DT   = 0.25          # control interval, days (6 h)
SUBSTEPS  = 12            # RK2 substeps per control interval (30 min)
A_LO = np.array([0.40, 0.00, 20.0])   # Dp, Db, Gin
A_HI = np.array([3.00, 0.80, 80.0])

# CQA specification windows
GAL_REF, GAL_TOL = 34.0, 0.05         # +/-5 % relative  -> [32.3, 35.7]
GAL_LO, GAL_HI = GAL_REF*(1-GAL_TOL), GAL_REF*(1+GAL_TOL)
HMW_MAX = 0.03                        # 3 % HMW
VCD_LO, VCD_HI = 40.0, 85.0           # 1e6 cells/mL operating band
TMP_MAX = 1.0                         # bar
S_EOL  = 0.70                         # sieving at end of filter life
T_WARM = 4.0                          # start-up days excluded from metrics

N_SIG = 12                            # measured signals per control step


def nominal_params():
    return dict(
        mu_max=0.72, kd0=0.012, K_G=0.25, K_Q=0.08, KI_L=120.0, KI_N=9.0,
        KdL=55.0, KdN=11.0, k_lys=0.35, eta_ret=0.995,
        Y_XG=0.583, m_G=0.60, Km_G=0.30,
        Y_XQ=1.60, m_Q=0.15, Km_Q=0.10,
        Y_LG=0.50, qL_up=0.28, KL_up=12.0, KG_shift=1.0,
        Y_NQ=0.45, qN_up=0.03,
        qP0=20.0, prod_shift=0.45, KX=170.0,
        Qin=10.0,
        # --- cell-retention device (fouling) ---
        kf=0.00233, kb=0.0040, Rc50=2.40, n_sv=2.5, S_max=1.0,
        tmp0=0.05, tmp_c=0.090, shear_kd=0.010,
        # --- CQA surrogate coefficients (model-conditional) ---
        h0=0.008, k_agg=0.0240, beta_s=0.10, beta_t=0.35,
        gal_span=6.0, gal_sN=1.20, gal_sG=1.00, gal_sL=0.55, gal_sT=0.30,
        gal_Nref=3.60, gal_Gref=5.00, gal_Lref=20.0,
        # --- fault channels (1 = healthy) ---
        foul_mult=0.0, S_hit=0.0, feed_err=1.0, pump_drift=0.0,
        bleed_fail=1.0, dT=0.0, qP_decay=0.0, lac_shift=1.0,
        shear_mult=1.0, Dp_cap=3.0, vcd_bias=1.0, glc_bias=1.0,
    )


# -------------------------------------------------------------- derivatives
def _derivs(s, u, p):
    """s: (10,N) state, u: (3,N) applied controls, p: dict of (N,) or scalar."""
    Xv, Xd, G, Q, L, Nh, Mp, Ma, Mg, Rc = s
    Dp, Db, Gin = u
    Xv = np.maximum(Xv, 1e-6); Mp_s = np.maximum(Mp, 1e-9)

    fT = np.exp(-0.5*(p['dT']/1.8)**2)            # growth penalty off setpoint
    mu = (p['mu_max'] * G/(p['K_G']+G) * Q/(p['K_Q']+Q)
          * p['KI_L']/(p['KI_L']+L) * p['KI_N']/(p['KI_N']+Nh)
          * p['KX']/(p['KX']+Xv) * fT)

    shear = p['shear_mult'] * Dp
    kd = p['kd0']*(1.0 + (L/p['KdL'])**2 + (Nh/p['KdN'])**2) + p['shear_kd']*shear

    qG = (mu/p['Y_XG'] + p['m_G']) * G/(p['Km_G']+G)
    qQ = (mu/p['Y_XQ'] + p['m_Q']) * Q/(p['Km_Q']+Q)
    qL = (p['lac_shift']*p['Y_LG']*qG
          - p['qL_up'] * L/(p['KL_up']+L) * p['KG_shift']/(p['KG_shift']+G))
    qN = p['Y_NQ']*qQ - p['qN_up']*Nh/(1.0+Nh)

    qP = (p['qP0'] * (1.0 - p['qP_decay'])
          * (1.0 + p['prod_shift']*(1.0 - mu/p['mu_max'])) * fT)
    Rp = qP * Xv * 1e-3                            # g/L/d produced

    # --- fouling / sieving / TMP -------------------------------------------
    Jp = np.maximum(Dp - Db, 0.0)                  # permeate rate, VVD
    dRc = p['kf']*Jp*(Xd + 0.02*Xv)*(1.0 + p['foul_mult']) - p['kb']*Rc
    S = p['S_max']/(1.0 + (np.maximum(Rc, 0.0)/p['Rc50'])**p['n_sv']) - p['S_hit']
    S = np.clip(S, 0.05, 1.0)

    out_p = Jp*S + Db                              # total product removal, 1/d
    leak  = (1.0 - p['eta_ret'])*Jp

    dXv = (mu - kd)*Xv - Db*Xv - leak*Xv
    dXd = kd*Xv - Db*Xd - leak*Xd - p['k_lys']*Xd
    dG  = Dp*(Gin*p['feed_err']) - Dp*G - qG*Xv
    dQ  = Dp*(p['Qin']*p['feed_err'] - Q) - qQ*Xv
    dL  = qL*Xv - Dp*L
    dNh = qN*Xv - Dp*Nh

    # --- product and CQA channels ------------------------------------------
    dMp = Rp - out_p*Mp
    agg = p['k_agg']*Mp*(1.0 + p['beta_s']*shear + p['beta_t']*np.abs(p['dT']))
    dMa = p['h0']*Rp + agg - out_p*Ma

    # Smooth, bounded galactosylation surrogate centred on the nominal
    # operating point (all drivers at their reference -> GAL_REF exactly).
    z = (p['gal_sN']*(p['gal_Nref'] - Nh)/p['gal_Nref']
         + p['gal_sG']*(np.minimum(G, p['gal_Gref']) - p['gal_Gref'])/p['gal_Gref']
         + p['gal_sL']*(p['gal_Lref'] - L)/p['gal_Lref']
         - p['gal_sT']*np.abs(p['dT']))
    gal = GAL_REF + p['gal_span']*np.tanh(z)
    dMg = gal*Rp - out_p*Mg

    return (np.stack([dXv, dXd, dG, dQ, dL, dNh, dMp, dMa, dMg, dRc]),
            S, out_p, Jp, Rp, mu)


class PerfusionPlant:
    """Vectorised perfusion plant. N independent reactors advanced in lockstep."""

    DEFAULT_W = dict(harv=2.0, gal_viol=2.0, hmw_viol=2.0, gal_q=0.80,
                     hmw_q=900.0, gal_marg=0.50, hmw_marg=0.50,
                     vcd_q=0.25, vcd_viol=0.0, tmp_q=2.0, dact=0.05)

    def __init__(self, N, params, run_days=40.0, seed=0, obs_window=6,
                 reward_w=None):
        self.w = dict(self.DEFAULT_W); self.w.update(reward_w or {})
        self.N, self.run_days, self.K = N, run_days, obs_window
        self.p = params
        self.rng = np.random.default_rng(seed)
        self.n_ctrl = int(round(run_days/CTRL_DT))
        self.reset()

    # ---------------------------------------------------------------- setup
    def reset(self):
        N = self.N
        self.t = 0.0
        self.s = np.stack([
            np.full(N, 12.0), np.full(N, 0.4), np.full(N, 25.0),
            np.full(N, 6.0), np.full(N, 4.0), np.full(N, 1.0),
            np.full(N, 0.02), np.full(N, 1.6e-4), np.full(N, 0.02*GAL_REF),
            np.zeros(N)])
        self.prev_a = np.zeros((3, N))
        self.ou = np.zeros((2, N))                 # feed / pump fluctuation
        self.titre_held = np.full(N, 0.05)
        self.hist = None
        self.cum = dict(harv_p=np.zeros(N), harv_a=np.zeros(N),
                        harv_g=np.zeros(N), t_gal_ok=np.zeros(N),
                        t_hmw_ok=np.zeros(N), t_vcd_ok=np.zeros(N),
                        n_dev=np.zeros(N), tmp_max=np.zeros(N),
                        life=np.full(N, np.nan), steps=0,
                        xv_sum=np.zeros(N), xv_max=np.zeros(N),
                        t_hi=np.zeros(N), t_lo=np.zeros(N))
        return self._obs(first=True)

    # ---------------------------------------------- measurement / observation
    def _measure(self):
        Xv, Xd, G, Q, L, Nh, Mp, Ma, Mg, Rc = self.s
        r = self.rng.standard_normal
        S = self.p['S_max']/(1.0+(np.maximum(Rc,0)/self.p['Rc50'])**self.p['n_sv']) - self.p['S_hit']
        S = np.clip(S, 0.05, 1.0)
        Jp = np.maximum(self.prev_a[0] - self.prev_a[1], 0.0)
        tmp = self.p['tmp0'] + self.p['tmp_c']*Jp*(1.0 + np.maximum(Rc, 0.0))
        titre_true = S*Mp
        dtmp = ((tmp - self.tmp_prev)/CTRL_DT if hasattr(self, 'tmp_prev')
                else np.zeros(self.N))
        # at-line titre refreshes every 12 h (2 control steps), 8 % CV
        if self.cum['steps'] % 2 == 0:
            self.titre_held = titre_true*(1.0 + 0.08*r(self.N))
        m = np.stack([
            Xv*self.p['vcd_bias']*(1.0 + 0.06*r(self.N))/60.0,
            np.maximum(G*self.p['glc_bias'] + 0.12*r(self.N), 0.0)/5.0,
            np.maximum(L*(1.0+0.05*r(self.N)), 0.0)/25.0,
            np.maximum(Nh*(1.0+0.08*r(self.N)), 0.0)/5.0,
            tmp*(1.0+0.02*r(self.N)),
            self.prev_a[0]/2.5, self.prev_a[1]/0.5,
            self.titre_held/0.5,
            Jp/2.5,
            np.full(self.N, self.t/self.run_days),
            self.prev_a[2]/50.0,
            dtmp,
        ])
        self.tmp_prev = tmp
        return m, tmp, S, titre_true

    def _obs(self, first=False):
        m, tmp, S, titre = self._measure()
        if first or self.hist is None:
            self.hist = np.repeat(m[None, ...], self.K, axis=0)   # (K,N_SIG,N)
        else:
            self.hist = np.concatenate([self.hist[1:], m[None, ...]], axis=0)
        obs = np.concatenate([self.hist.reshape(self.K*N_SIG, self.N),
                              self.prev_a/np.array(A_HI)[:, None]], axis=0)
        return np.nan_to_num(obs.T, nan=0.0, posinf=0.0, neginf=0.0)   # (N,obs)

    @property
    def obs_dim(self):
        return self.K*N_SIG + 3

    # ------------------------------------------------------------------ step
    def step(self, a01):
        """a01: (N,3) in [0,1]. Returns obs, reward, done, info."""
        a01 = np.clip(a01, 0.0, 1.0).T                       # (3,N)
        cmd = A_LO[:, None] + a01*(A_HI - A_LO)[:, None]

        # actuator faults + fluctuation (OU)
        self.ou = 0.85*self.ou + 0.15*self.rng.standard_normal((2, self.N))
        Dp = cmd[0]*(1.0 + self.p['pump_drift'] + 0.03*self.ou[0])
        Dp = np.minimum(Dp, self.p['Dp_cap'])
        Db = cmd[1]*self.p['bleed_fail']
        Gin = cmd[2]*(1.0 + 0.04*self.ou[1])
        u = np.stack([np.clip(Dp, 0.05, 3.3), np.clip(Db, 0.0, 0.9), Gin])

        h = CTRL_DT/SUBSTEPS
        for _ in range(SUBSTEPS):
            d1, S, out_p, Jp, Rp, mu = _derivs(self.s, u, self.p)
            d2, *_ = _derivs(self.s + 0.5*h*d1, u, self.p)
            self.s = self.s + h*d2
            self.s[:6] = np.maximum(self.s[:6], 1e-9)
            self.s[6:9] = np.maximum(self.s[6:9], 1e-12)
            self.s[9] = np.maximum(self.s[9], 0.0)

        self.prev_a = u
        self.t += CTRL_DT
        self.cum['steps'] += 1

        Xv, Xd, G, Q, L, Nh, Mp, Ma, Mg, Rc = self.s
        Mp_s = np.maximum(Mp, 1e-9)
        d, S, out_p, Jp, Rp, mu = _derivs(self.s, u, self.p)
        tmp = self.p['tmp0'] + self.p['tmp_c']*Jp*(1.0 + Rc)

        harv_rate = Jp*S*Mp                                   # g/L/d harvested
        f_hmw = Ma/Mp_s
        gal_pool = Mg/Mp_s

        c = self.cum
        prod_win = float(self.t > T_WARM)        # steady-state production window
        c['harv_p'] += harv_rate*CTRL_DT
        c['harv_a'] += Jp*S*Ma*CTRL_DT
        c['harv_g'] += Jp*S*Mg*CTRL_DT
        gal_ok = (gal_pool >= GAL_LO) & (gal_pool <= GAL_HI)
        hmw_ok = f_hmw <= HMW_MAX
        vcd_ok = (Xv >= VCD_LO) & (Xv <= VCD_HI)
        c['t_gal_ok'] += gal_ok*CTRL_DT*prod_win
        c['t_hmw_ok'] += hmw_ok*CTRL_DT*prod_win
        c['t_vcd_ok'] += vcd_ok*CTRL_DT*prod_win
        c['n_dev'] += (~gal_ok | ~hmw_ok | ~vcd_ok | (tmp > TMP_MAX)).astype(float)*prod_win
        c['tmp_max'] = np.maximum(c['tmp_max'], tmp)
        c['xv_sum'] += Xv*CTRL_DT*prod_win
        c['xv_max'] = np.maximum(c['xv_max'], Xv)
        c['t_hi'] += (Xv > VCD_HI)*CTRL_DT*prod_win
        c['t_lo'] += (Xv < VCD_LO)*CTRL_DT*prod_win
        newly_eol = np.isnan(c['life']) & (S < S_EOL)
        c['life'] = np.where(newly_eol, self.t, c['life'])

        # ----------------------------------------------------------- reward
        gal_err = np.maximum(0.0, np.abs(gal_pool - GAL_REF) - GAL_REF*GAL_TOL)
        hmw_err = np.maximum(0.0, f_hmw - HMW_MAX)
        vcd_err = (np.maximum(0.0, VCD_LO - Xv) + np.maximum(0.0, Xv - VCD_HI))/10.0
        tmp_err = np.maximum(0.0, tmp - TMP_MAX)
        u_n = u/np.array(A_HI)[:, None]
        da = np.abs(u_n - getattr(self, '_last_u_n', u_n))
        self._last_u_n = u_n

        # Near-lexicographic objective: maximise harvest SUBJECT TO staying in
        # specification. A CQA excursion is not tradeable against yield, so the
        # violation term dominates the largest achievable per-step yield gain
        # (~0.5 reward units). Quadratic margin terms supply a gradient before
        # the limit is reached; the barrier terms give one inside the window so
        # the policy is pushed away from the edge rather than riding it.
        gal_marg = np.maximum(0.0, np.abs(gal_pool - GAL_REF)/(GAL_REF*GAL_TOL) - 0.75)
        hmw_marg = np.maximum(0.0, f_hmw/HMW_MAX - 0.80)
        w = self.w
        r = (w['harv']*harv_rate*CTRL_DT
             + prod_win*(- w['gal_viol']*(gal_err > 0) - w['hmw_viol']*(hmw_err > 0)
                         - w['gal_q']*gal_err**2 - w['hmw_q']*hmw_err**2
                         - w['gal_marg']*gal_marg**2 - w['hmw_marg']*hmw_marg**2
                         - w['vcd_q']*vcd_err**2 - w['vcd_viol']*(~vcd_ok))
             - w['tmp_q']*tmp_err**2 - w['dact']*da.sum(axis=0))
        done = self.cum['steps'] >= self.n_ctrl

        info = dict(Xv=Xv.copy(), G=G.copy(), L=L.copy(), Nh=Nh.copy(),
                    Mp=Mp.copy(), S=S.copy(), tmp=tmp.copy(), Rc=Rc.copy(),
                    f_hmw=f_hmw.copy(), gal=gal_pool.copy(),
                    harv_rate=harv_rate.copy(), mu=mu.copy(),
                    Dp=u[0].copy(), Db=u[1].copy(), Gin=u[2].copy())
        return self._obs(), r, done, info

    # ------------------------------------------------------------- summaries
    def summary(self):
        c = self.cum
        hp = np.maximum(c['harv_p'], 1e-12)
        win = max(self.run_days - T_WARM, 1e-9)
        nwin = max(self.n_ctrl - int(round(T_WARM/CTRL_DT)), 1)
        return dict(
            harvest=c['harv_p'],
            mean_prod=c['harv_p']/self.run_days,
            hmw_harvest=c['harv_a']/hp,
            gal_harvest=c['harv_g']/hp,
            frac_gal_ok=c['t_gal_ok']/win,
            frac_hmw_ok=c['t_hmw_ok']/win,
            frac_vcd_ok=c['t_vcd_ok']/win,
            n_dev=c['n_dev'],
            dev_rate=c['n_dev']/nwin,
            tmp_max=c['tmp_max'], xv_mean=c['xv_sum']/win,
            xv_max=c['xv_max'], frac_vcd_hi=c['t_hi']/win,
            frac_vcd_lo=c['t_lo']/win,
            filter_life=np.where(np.isnan(c['life']), self.run_days, c['life']),
            rfr=((c['t_gal_ok'] >= win-1e-6)
                 & (c['t_hmw_ok'] >= win-1e-6)).astype(float),
        )


# --------------------------------------------------------- scenario sampling
FAULTS = ['none', 'foul_accel', 'sieve_step', 'feed_dilute', 'pump_drift',
          'bleed_fail', 'glc_sensor', 'vcd_sensor', 'temp_exc', 'prod_decay',
          'lactate_shift', 'shear_fault', 'harvest_restrict']


def sample_scenarios(n, seed, run_days=40.0, fault_list=None):
    """Domain-randomised plant parameters + one sampled fault per reactor."""
    rng = np.random.default_rng(seed)
    p = {k: (np.full(n, v) if np.isscalar(v) else v)
         for k, v in nominal_params().items()}
    U = lambda lo, hi: rng.uniform(lo, hi, n)

    # ---- biological / device variability (domain randomisation)
    p['mu_max'] = U(0.60, 0.85); p['kd0'] = U(0.008, 0.018)
    p['Y_XG'] = U(0.50, 0.68);  p['m_G'] = U(0.45, 0.78)
    p['Y_LG'] = U(0.42, 0.60);  p['Y_NQ'] = U(0.38, 0.54)
    p['qP0'] = U(14.0, 27.0);   p['kf'] = U(0.00185, 0.00290)
    p['Rc50'] = U(2.0, 2.9);    p['tmp_c'] = U(0.075, 0.105)
    p['k_agg'] = U(0.0190, 0.0300)
    p['gal_sN'] = U(0.95, 1.50); p['gal_sG'] = U(0.80, 1.25)

    # ---- sensor health (observation-only channels)
    p['vcd_bias'] = np.ones(n); p['glc_bias'] = np.ones(n)

    fl = fault_list if fault_list is not None else FAULTS
    fault = rng.choice(fl, n)
    sev = U(0.35, 1.0)

    def on(name):
        return fault == name

    p['foul_mult']  = np.where(on('foul_accel'), 1.5 + 4.0*sev, 0.0)
    p['S_hit']      = np.where(on('sieve_step'), 0.10 + 0.25*sev, 0.0)
    p['feed_err']   = np.where(on('feed_dilute'), 1.0 - (0.15 + 0.35*sev), 1.0)
    p['pump_drift'] = np.where(on('pump_drift'),
                               np.where(rng.random(n) < 0.5, -1, 1)*(0.10+0.20*sev), 0.0)
    p['bleed_fail'] = np.where(on('bleed_fail'), 1.0 - sev, 1.0)
    p['glc_bias']   = np.where(on('glc_sensor'), 1.0 + (0.25+0.55*sev)
                               * np.where(rng.random(n) < 0.5, -1, 1)*0.6, 1.0)
    p['vcd_bias']   = np.where(on('vcd_sensor'), 1.0 - (0.15+0.30*sev), 1.0)
    p['dT']         = np.where(on('temp_exc'),
                               np.where(rng.random(n) < 0.5, -1, 1)*(0.8+1.6*sev), 0.0)
    p['qP_decay']   = np.where(on('prod_decay'), 0.15 + 0.30*sev, 0.0)
    p['lac_shift']  = np.where(on('lactate_shift'), 1.0 + 0.35 + 0.45*sev, 1.0)
    p['shear_mult'] = np.where(on('shear_fault'), 1.0 + 0.8 + 1.4*sev, 1.0)
    p['Dp_cap']     = np.where(on('harvest_restrict'), 3.0 - (0.9 + 1.0*sev), 3.0)
    return p, fault, sev
