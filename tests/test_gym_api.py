"""Conformance tests for the PerfusionGym Gymnasium bindings."""
import numpy as np
import gymnasium as gym
import perfusiongym                                   # registers the ids
from perfusiongym.perfusion_gym import (
    PerfusionEnv, PerfusionVectorEnv, EPISODE_METRICS, _IDS,
)


def test_ids_registered():
    for env_id in _IDS:
        assert env_id in gym.registry, env_id


def test_env_checker():
    from gymnasium.utils.env_checker import check_env
    check_env(PerfusionEnv(run_days=2.0), skip_render_check=True)


def test_spaces_and_obs_window():
    assert PerfusionEnv(obs_window=6).observation_space.shape == (12 * 6 + 3,)
    assert PerfusionEnv(obs_window=1).observation_space.shape == (12 * 1 + 3,)


def test_full_episode_and_metrics():
    env = gym.make("PerfusionGym-v0")
    obs, info = env.reset(seed=2000)
    assert env.observation_space.contains(obs)
    assert info["fault"] in perfusiongym.FAULTS
    steps, last = 0, None
    while True:
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        steps += 1
        assert np.isfinite(rew), "non-finite reward"
        assert not term, "fixed-horizon task must never terminate"
        if trunc:
            last = info
            break
    assert steps == 160, steps                       # 40 d / 0.25 d
    m = last["episode_metrics"]
    for k in EPISODE_METRICS:
        assert k in m and np.isfinite(m[k]), k
    assert 0.0 <= m["dev_rate"] <= 1.0
    assert 0.0 < m["filter_life"] <= 40.0
    assert isinstance(last["reached_eol"], bool)


def test_determinism():
    a = gym.make("PerfusionGym-v0"); b = gym.make("PerfusionGym-v0")
    o1, _ = a.reset(seed=7); o2, _ = b.reset(seed=7)
    np.testing.assert_allclose(o1, o2)
    act = np.full(3, 0.5, dtype=np.float32)
    for _ in range(12):
        s1 = a.step(act); s2 = b.step(act)
        np.testing.assert_allclose(s1[0], s2[0])
        assert s1[1] == s2[1]


def test_fault_can_be_pinned():
    env = PerfusionEnv(fault="foul_accel")
    _, info = env.reset(seed=11)
    assert info["fault"] == "foul_accel"


def test_long_and_memoryless_ids():
    env = gym.make("PerfusionGym-Long-v0"); env.reset(seed=6000)
    assert env.spec.max_episode_steps == 360
    env = gym.make("PerfusionGym-Memoryless-v0")
    o, _ = env.reset(seed=1)
    assert o.shape == (15,)


def test_vector_env():
    v = PerfusionVectorEnv(num_envs=8, run_days=5.0)
    obs, info = v.reset(seed=123)
    assert obs.shape == (8, 75)
    n = 0
    while True:
        obs, rew, term, trunc, info = v.step(
            np.full((8, 3), 0.5, dtype=np.float32))
        n += 1
        assert rew.shape == (8,) and not term.any()
        if trunc.all():
            break
    assert n == 20
    assert info["episode_metrics"]["dev_rate"].shape == (8,)
    assert info["reached_eol"].shape == (8,)


def test_reward_presets_differ():
    import perfusiongym.perfusion_gym as pgm
    assert pgm.REWARD_PRESETS["constrained"]["vcd_viol"] == 2.0
    assert pgm.REWARD_PRESETS["yield"] == {}
    c = PerfusionEnv(reward="constrained"); y = PerfusionEnv(reward="yield")
    c.reset(seed=5); y.reset(seed=5)
    act = np.full(3, 0.95, dtype=np.float32)          # drives VCD out of band
    rc = ry = 0.0
    for _ in range(80):
        rc += c.step(act)[1]; ry += y.step(act)[1]
    assert rc < ry, (rc, ry)      # constrained objective punishes the excursion


def test_baselines_run_through_gym_api():
    import gymnasium as gym
    from perfusiongym.baselines import make_baseline, load_published_gains
    g = load_published_gains()
    assert g["pid"]["cspr"] == 0.026 and g["pid"]["vcd_sp"] == 78.0
    for name in ("pid", "pid+"):
        env = gym.make("PerfusionGym-v0")
        ctrl = make_baseline(name)
        obs, _ = env.reset(seed=2000)
        ctrl.reset(1)
        done, n = False, 0
        while not done:
            a = ctrl.act_single(obs, dtype=env.action_space.dtype)
            assert env.action_space.contains(a), a
            obs, r, term, done, info = env.step(a)
            n += 1
        assert n == 160
        m = info["episode_metrics"]
        assert np.isfinite(m["mean_prod"]) and m["mean_prod"] > 0
        assert 0.0 <= m["dev_rate"] <= 1.0


def test_wrapper_matches_published_harness():
    """The gym wrapper must reproduce the paper's own harness bit for bit.

    Equivalence is what makes the benchmark citable: a number obtained through
    gym.make must be the number the paper reports for the same scenario draw.
    """
    import gymnasium as gym
    import perfusion_env as pe, agents as ag, study as st
    from perfusiongym.baselines import load_published_gains

    SEED, W = 2000, {"vcd_viol": 2.0, "vcd_q": 0.60}
    gains = load_published_gains()["pid"]
    p, fl, _ = pe.sample_scenarios(1, SEED, run_days=40.0)
    R, summ = st.rollout_pid(ag.PIDCascade(K=6, gains=gains), p,
                             days=40.0, seed=SEED + 1, K=6, reward_w=W)

    from perfusiongym.baselines import make_baseline
    keys = ("mean_prod", "dev_rate", "filter_life", "frac_gal_ok",
            "frac_hmw_ok", "rfr")

    # float64 id must reproduce the published harness exactly
    for env_id, atol in (("PerfusionGym-Float64-v0", 1e-9),
                         ("PerfusionGym-v0", 1e-6)):
        env = gym.make(env_id)
        ctrl = make_baseline("pid")
        obs, info = env.reset(seed=SEED); ctrl.reset(1)
        total, done = 0.0, False
        while not done:
            obs, r, _, done, inf = env.step(
                ctrl.act_single(obs, dtype=env.action_space.dtype)); total += r
        m = inf["episode_metrics"]
        assert info["fault"] == str(fl[0])
        for k in keys:
            np.testing.assert_allclose(
                m[k], summ[k][0], rtol=0, atol=atol,
                err_msg=f"{env_id}: {k} diverged from the harness")
        # the episode return sums 160 rewards, so it accumulates the
        # per-step dtype difference; 1e-7 relative is ~5e-5 absolute here
        np.testing.assert_allclose(total, R[0], rtol=1e-7, atol=0)
