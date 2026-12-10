"""Tuned reference controllers for the PerfusionGym benchmark.

A benchmark is only useful if the numbers a new method must beat are
reproducible, so the gains published with the paper ship here and are loaded by
default. Every one of them was tuned on the *constrained* reward preset and on a
96-scenario tuning set disjoint from the evaluation sets.

**Tune your own baseline on whatever objective you score it on.** Tuning a
baseline against a different objective from the learned controller manufactures
advantages that survive numerical verification but not scrutiny; that failure
mode is documented in the paper and is the reason this module exists.

    import gymnasium as gym, perfusiongym
    from perfusiongym.baselines import make_baseline

    env = gym.make("PerfusionGym-v0")
    ctrl = make_baseline("pid")
    obs, _ = env.reset(seed=2000)
    ctrl.reset(1)
    done = False
    while not done:
        obs, r, term, done, info = env.step(ctrl.act_single(obs))
"""
from __future__ import annotations

import json
import os

import numpy as np

try:
    from . import agents as _ag
except ImportError:                       # repo's flat sys.path layout
    import agents as _ag

_GAINS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           os.pardir, "results", "pid_gains.json")

#: Gains used for the published baselines, tuned on the constrained objective.
#: Falls back to the controller defaults if the results file is absent.
PUBLISHED_GAINS = {
    "pid":  dict(cspr=0.026, vcd_sp=78.0, glc_sp=7.0,
                 kp_b=0.06, ki_b=0.01, kp_g=2.0, ki_g=0.8),
    "pid+": dict(cspr=0.026, vcd_sp=78.0, glc_sp=7.0,
                 kp_b=0.06, ki_b=0.01, kp_g=2.0, ki_g=0.8,
                 tmp_trig=0.25, k_tmp=0.4, k_tmp_bleed=0.3),
}


def load_published_gains(path: str | None = None) -> dict:
    """Read the tuned gains from the results file, falling back to the copy here."""
    p = path or _GAINS_PATH
    try:
        with open(p) as fh:
            raw = json.load(fh)
        return {"pid": raw.get("pid", PUBLISHED_GAINS["pid"]),
                "pid+": raw.get("pidp", PUBLISHED_GAINS["pid+"])}
    except (OSError, ValueError):
        return {k: dict(v) for k, v in PUBLISHED_GAINS.items()}


class _SingleEnvMixin:
    """Adapt a vectorised controller to a single-reactor `gymnasium.Env`."""

    def act_single(self, obs, dtype=np.float64) -> np.ndarray:
        """Act on a single-reactor observation.

        The controller computes in float64. Pass ``dtype=env.action_space.dtype``
        to match the env's declared space; float32 perturbs published
        per-scenario metrics by ~1e-9.
        """
        a = self.act(np.asarray(obs, dtype=np.float64).reshape(1, -1))
        return np.asarray(a, dtype=dtype).reshape(3)


class PIDBaseline(_ag.PIDCascade, _SingleEnvMixin):
    """Tuned PID cascade (``pid``) or PID with the TMP fouling rule (``pid+``)."""


def make_baseline(name: str = "pid", obs_window: int = 6, gains: dict | None = None):
    """Build a tuned reference controller.

    Parameters
    ----------
    name
        ``"pid"`` or ``"pid+"``.
    obs_window
        Must match the env's window; the controller reads only the last frame.
    gains
        Override the published gains. If you change the reward preset, retune.
    """
    key = name.lower().replace("plus", "+")
    if key not in ("pid", "pid+"):
        raise ValueError(f"unknown baseline {name!r}; choose 'pid' or 'pid+'")
    g = dict(load_published_gains()[key])
    g.update(gains or {})
    return PIDBaseline(K=obs_window, gains=g, fouling_rule=(key == "pid+"))


__all__ = ["make_baseline", "PIDBaseline", "PUBLISHED_GAINS",
           "load_published_gains"]
