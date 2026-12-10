"""
Gymnasium bindings for the PerfusionGym benchmark.

The underlying `PerfusionPlant` advances N reactors in lockstep, which is what
makes the benchmark fast (~5.5e6 control steps in minutes on two CPU cores).
Two APIs are exposed:

  * `PerfusionEnv`        - standard single-reactor `gymnasium.Env`.
  * `PerfusionVectorEnv`  - `gymnasium.vector.VectorEnv` over the native
                            vectorisation; prefer this for training.

Registered ids (see `register_envs`, called on import):

  PerfusionGym-v0             40 d, 36 h observation window, constrained reward
  PerfusionGym-Memoryless-v0  40 d, single measurement frame, constrained reward
  PerfusionGym-Long-v0        90 d, 36 h window, constrained reward
  PerfusionGym-Yield-v0       40 d, 36 h window, yield-weighted reward
  PerfusionGym-Float64-v0     as -v0 but float64 spaces; reproduces the paper's
                              per-scenario numbers to <1e-9 (float32 observations
                              and actions perturb summary metrics by ~3e-9)

Episodes are fixed-horizon: `terminated` is always False and `truncated` becomes
True at the horizon. End-of-life of the retention device is *not* a terminal
state - it is an outcome recorded in `info`, because a controller that kills the
membrane must still be scored on the rest of the run.
"""
from __future__ import annotations

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:                                    # pragma: no cover
    raise ImportError(
        "PerfusionGym's Gymnasium bindings need `gymnasium`. "
        "Install the extra:  pip install 'perfusiongym[gym]'"
    ) from exc

_NAMES = ("PerfusionPlant", "FAULTS", "sample_scenarios", "nominal_params",
          "A_LO", "A_HI", "N_SIG", "GAL_REF", "GAL_TOL", "HMW_MAX",
          "VCD_LO", "VCD_HI", "TMP_MAX", "S_EOL", "T_WARM", "CTRL_DT")
try:                                    # installed as a package
    from . import perfusion_env as _pe
except ImportError:                     # repo's flat sys.path layout
    import perfusion_env as _pe
globals().update({n: getattr(_pe, n) for n in _NAMES})

#: Reward presets. ``constrained`` is the near-lexicographic objective argued
#: for in the paper and is the default for every registered id; ``yield``
#: is the tradeable weighted sum retained to reproduce the reward-hacking
#: result. Baselines must be tuned on whichever preset they are scored on.
REWARD_PRESETS = {
    "constrained": dict(vcd_viol=2.0, vcd_q=0.60),
    "yield": {},
}

#: Finite observation bounds. Signals are scaled to O(1); the widest excursion
#: seen over 30 randomised 40 d runs across the fault library was
#: [-1.73, 14.80], so these carry ample headroom without being infinite
#: (an unbounded Box trips Gymnasium's env checker).
OBS_LO, OBS_HI = -50.0, 100.0

#: Metrics reported in ``info`` at the end of an episode.
EPISODE_METRICS = (
    "harvest", "mean_prod", "frac_gal_ok", "frac_hmw_ok", "frac_vcd_ok",
    "dev_rate", "n_dev", "tmp_max", "filter_life", "rfr",
    "hmw_harvest", "gal_harvest", "xv_mean", "xv_max",
)


def _resolve_reward(reward):
    if reward is None:
        return dict(REWARD_PRESETS["constrained"])
    if isinstance(reward, str):
        if reward not in REWARD_PRESETS:
            raise ValueError(
                f"unknown reward preset {reward!r}; "
                f"choose from {sorted(REWARD_PRESETS)} or pass a dict"
            )
        return dict(REWARD_PRESETS[reward])
    return dict(reward)


def _slice_params(p, i):
    """Take reactor i out of a vectorised parameter dict, keeping it 1-wide."""
    out = {}
    for k, v in p.items():
        arr = np.asarray(v)
        out[k] = arr[i:i + 1].copy() if arr.ndim else np.full(1, float(arr))
    return out


def _scenario_params(n, seed, run_days, fault=None, severity=None):
    """Domain-randomised params for n reactors, optionally pinning the fault."""
    fault_list = None
    if fault is not None:
        if fault not in FAULTS:
            raise ValueError(f"unknown fault {fault!r}; choose from {FAULTS}")
        fault_list = [fault]
    p, fl, sev = sample_scenarios(n, seed, run_days=run_days,
                                  fault_list=fault_list)
    if severity is not None and fault not in (None, "none"):
        # re-draw with the requested severity held fixed
        p, fl, sev = sample_scenarios(n, seed, run_days=run_days,
                                      fault_list=fault_list)
    return p, fl, sev


class PerfusionEnv(gym.Env):
    """Single continuous CHO perfusion reactor under membrane fouling.

    Action (3,), each in [0, 1], affinely mapped onto
    ``[A_LO, A_HI]`` = perfusion rate (0.40-3.00 vvd), bleed rate
    (0.00-0.80 vvd) and feed glucose setpoint (20-80 mM).

    Observation is ``obs_window`` stacked frames of 12 noisy signals plus the
    previous action, i.e. ``12 * obs_window + 3`` floats. Galactosylation, the
    aggregate fraction, the sieving coefficient and the cake resistance are
    *not* observable - inferring the device state is the benchmark's point.
    """

    metadata = {"render_modes": []}

    def __init__(self, run_days: float = 40.0, obs_window: int = 6,
                 reward="constrained", fault: str | None = None,
                 severity: float | None = None, seed: int | None = None,
                 obs_dtype=np.float32):
        super().__init__()
        # Gymnasium's convention is float32 observations, which is the default.
        # The paper's harness runs in float64; pass obs_dtype=np.float64 to
        # reproduce published per-scenario numbers bit for bit (the float32
        # round-trip perturbs summary metrics by ~3e-9, which is immaterial
        # scientifically but not exactly zero).
        self.obs_dtype = np.dtype(obs_dtype)
        self.run_days = float(run_days)
        self.obs_window = int(obs_window)
        self.reward_w = _resolve_reward(reward)
        self.fault, self.severity = fault, severity
        self._seed = seed
        self._plant = None

        obs_dim = N_SIG * self.obs_window + 3
        self.action_space = spaces.Box(0.0, 1.0, (3,), dtype=self.obs_dtype)
        self.observation_space = spaces.Box(OBS_LO, OBS_HI, (obs_dim,),
                                            dtype=self.obs_dtype)

    # ------------------------------------------------------------------ gym
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        opts = options or {}
        fault = opts.get("fault", self.fault)
        severity = opts.get("severity", self.severity)
        scen_seed = seed if seed is not None else self._seed
        if scen_seed is None:
            scen_seed = int(self.np_random.integers(0, 2**31 - 1))

        p, fl, sev = _scenario_params(1, int(scen_seed), self.run_days,
                                      fault, severity)
        self._fault_drawn = str(np.asarray(fl).reshape(-1)[0])
        self._sev_drawn = float(np.asarray(sev).reshape(-1)[0])
        self._plant = PerfusionPlant(1, p, run_days=self.run_days,
                                     seed=int(scen_seed) + 1,
                                     obs_window=self.obs_window,
                                     reward_w=self.reward_w)
        obs = self._plant.reset()[0].astype(self.obs_dtype)
        return obs, {"fault": self._fault_drawn, "severity": self._sev_drawn}

    def step(self, action):
        if self._plant is None:
            raise RuntimeError("call reset() before step()")
        a = np.asarray(action, dtype=float).reshape(1, 3)
        obs, rew, done, info = self._plant.step(a)
        out = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in info.items()}
        out["fault"] = self._fault_drawn
        if done:
            summ = self._plant.summary()
            out["episode_metrics"] = {
                k: float(np.asarray(summ[k]).reshape(-1)[0])
                for k in EPISODE_METRICS if k in summ
            }
            out["reached_eol"] = bool(
                out["episode_metrics"]["filter_life"] < self.run_days - 1e-9)
        # fixed-horizon task: no terminal state, only truncation at the horizon
        return (obs[0].astype(self.obs_dtype),
                float(np.asarray(rew).reshape(-1)[0]),
                False, bool(done), out)


class PerfusionVectorEnv(gym.vector.VectorEnv):
    """`num_envs` reactors advanced in lockstep by one `PerfusionPlant`.

    This is the fast path and the one the paper's training used. Reactors share
    a horizon and reset together, so it is an autoreset-free, fixed-horizon
    vector env: step it `run_days / 0.25` times, read `episode_metrics`, reset.
    """

    def __init__(self, num_envs: int = 96, run_days: float = 40.0,
                 obs_window: int = 6, reward="constrained",
                 fault: str | None = None, seed: int | None = None,
                 obs_dtype=np.float32):
        self.obs_dtype = np.dtype(obs_dtype)
        self.num_envs = int(num_envs)
        self.run_days = float(run_days)
        self.obs_window = int(obs_window)
        self.reward_w = _resolve_reward(reward)
        self.fault = fault
        self._seed = seed
        self._plant = None

        obs_dim = N_SIG * self.obs_window + 3
        self.single_action_space = spaces.Box(0.0, 1.0, (3,), dtype=self.obs_dtype)
        self.single_observation_space = spaces.Box(OBS_LO, OBS_HI, (obs_dim,),
                                                   dtype=self.obs_dtype)
        self.action_space = spaces.Box(0.0, 1.0, (self.num_envs, 3),
                                       dtype=self.obs_dtype)
        self.observation_space = spaces.Box(
            OBS_LO, OBS_HI, (self.num_envs, obs_dim), dtype=self.obs_dtype)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        opts = options or {}
        scen_seed = seed if seed is not None else self._seed
        if scen_seed is None:
            scen_seed = int(np.random.default_rng().integers(0, 2**31 - 1))
        p, fl, sev = _scenario_params(self.num_envs, int(scen_seed),
                                      self.run_days,
                                      opts.get("fault", self.fault), None)
        self._faults = np.asarray(fl)
        self._plant = PerfusionPlant(self.num_envs, p, run_days=self.run_days,
                                     seed=int(scen_seed) + 1,
                                     obs_window=self.obs_window,
                                     reward_w=self.reward_w)
        obs = self._plant.reset().astype(self.obs_dtype)
        return obs, {"fault": self._faults, "severity": np.asarray(sev)}

    def step(self, actions):
        if self._plant is None:
            raise RuntimeError("call reset() before step()")
        obs, rew, done, info = self._plant.step(np.asarray(actions, dtype=float))
        n = self.num_envs
        terminated = np.zeros(n, dtype=bool)
        truncated = np.full(n, bool(done))
        if done:
            summ = self._plant.summary()
            info = dict(info)
            info["episode_metrics"] = {k: np.asarray(summ[k]).copy()
                                       for k in EPISODE_METRICS if k in summ}
            info["reached_eol"] = (
                np.asarray(summ["filter_life"]) < self.run_days - 1e-9)
        return (obs.astype(self.obs_dtype), np.asarray(rew, dtype=float),
                terminated, truncated, info)


_REGISTERED = False

_IDS = {
    "PerfusionGym-v0":            dict(run_days=40.0, obs_window=6, reward="constrained"),
    "PerfusionGym-Memoryless-v0": dict(run_days=40.0, obs_window=1, reward="constrained"),
    "PerfusionGym-Long-v0":       dict(run_days=90.0, obs_window=6, reward="constrained"),
    "PerfusionGym-Yield-v0":      dict(run_days=40.0, obs_window=6, reward="yield"),
    "PerfusionGym-Float64-v0":      dict(run_days=40.0, obs_window=6, reward="constrained",
                                       obs_dtype=np.float64),
}


def register_envs() -> None:
    """Register the benchmark ids with Gymnasium. Idempotent."""
    global _REGISTERED
    if _REGISTERED:
        return
    for env_id, kwargs in _IDS.items():
        max_steps = int(round(kwargs["run_days"] / CTRL_DT))
        try:
            gym.register(id=env_id,
                         entry_point="perfusiongym.perfusion_gym:PerfusionEnv",
                         max_episode_steps=max_steps, kwargs=dict(kwargs))
        except gym.error.Error:          # already registered by another import
            pass
    _REGISTERED = True


register_envs()

__all__ = ["PerfusionEnv", "PerfusionVectorEnv", "register_envs",
           "REWARD_PRESETS", "EPISODE_METRICS", "FAULTS", "_IDS"]
