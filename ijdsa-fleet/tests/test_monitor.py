import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from monitor import monitor_log_wealth, first_alarm, bet_grid, score


def dense(x, mu, lams, R):
    """Brute-force mixture wealth on every day."""
    T = x.size
    out = np.full(T, -np.inf)
    for t in range(1, T):
        tot = 0.0
        for k in range(0, (t - 1) // R + 1):
            s = k * R
            w = 1.0 / ((k + 1) * (k + 2))
            for lam in lams:
                tot += w / lams.size * np.prod(1 + lam * (x[s + 1:t + 1] - mu))
        out[t] = np.log(tot)
    return out


def test_event_driven_matches_dense():
    rng = np.random.default_rng(0)
    mu = 0.01
    lams = bet_grid(mu, 6)
    x = np.where(rng.uniform(size=400) < 0.02, rng.uniform(0.1, 1, 400), 0.0)
    x[0] = 0.0
    t_ev = np.flatnonzero(x > 0)
    lw = monitor_log_wealth(t_ev, x[t_ev], mu, lams, R=90)
    d = dense(x, mu, lams, 90)
    assert np.allclose(lw, d[t_ev], rtol=1e-9, atol=1e-9)


def test_null_validity_monte_carlo():
    # healthy streams with mean exactly mu: alarm frequency must not exceed alpha (plus MC error)
    rng = np.random.default_rng(1)
    mu, alpha, n = 0.004, 0.05, 2000
    alarms = 0
    for _ in range(n):
        x = np.where(rng.uniform(size=730) < mu, 1.0, 0.0)
        t_ev = np.flatnonzero(x > 0)
        alarms += first_alarm(t_ev, x[t_ev], mu, alpha) >= 0
    assert alarms / n <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n)


def test_detects_burst():
    mu = 0.002
    t_ev = np.array([300, 302, 305, 309])
    assert first_alarm(t_ev, np.ones(4), mu, 1e-3) in t_ev


def test_score_bounds():
    s = score(np.array([[0, 0, 0], [1, 0, 0], [1000, 50, 3]]), c=3.0)
    assert s[0] == 0 and 0 < s[1] < 1 and s[2] == 1


def test_ctm_matches_dense():
    from monitor import ctm_log_wealth, ctm_bets, ctm_factor
    rng = np.random.default_rng(3)
    T = 300
    x = np.where(rng.random(T) < 0.03, rng.random(T), 0.0)
    t_ev = np.flatnonzero(x > 0)
    lw = ctm_log_wealth(t_ev, x[t_ev], s0=20, R=50)
    d, c = ctm_bets()
    # dense brute force
    p = np.array([np.count_nonzero(x[: t + 1] >= x[t]) / (t + 1) for t in range(T)])
    f = ctm_factor(p, d, c)
    for j, t in enumerate(t_ev):
        if t <= 20:
            continue
        tot = 0.0
        for kk, s in enumerate(range(20, t, 50)):
            w = 1.0 / ((kk + 1) * (kk + 2))
            tot += w * np.prod(f[s + 1: t + 1], axis=0).mean()
        assert np.isclose(lw[j], np.log(tot), rtol=1e-8, atol=1e-8)


def test_ctm_valid_heterogeneous_rates():
    """Exchangeable streams with drive-specific random rates: P(ever >= 1/alpha) <= alpha."""
    from monitor import ctm_log_wealth
    rng = np.random.default_rng(4)
    alpha, n, T, hits = 0.05, 3000, 700, 0
    for _ in range(n):
        r = rng.choice([0.0005, 0.005, 0.05])
        x = np.where(rng.random(T) < r, rng.random(T), 0.0)
        t_ev = np.flatnonzero(x > 0)
        if t_ev.size and ctm_log_wealth(t_ev, x[t_ev], s0=-1).max() >= np.log(1 / alpha):
            hits += 1
    assert hits / n <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n)


def test_ctm_detects_rate_increase():
    from monitor import ctm_log_wealth
    rng = np.random.default_rng(5)
    T = 600
    x = np.where(rng.random(T) < 0.002, 1.0, 0.0)
    x[500:] = np.where(rng.random(100) < 0.2, rng.random(100), 0.0)
    t_ev = np.flatnonzero(x > 0)
    assert ctm_log_wealth(t_ev, x[t_ev]).max() >= np.log(100)


def test_ctm_time_valid_powerful_and_dense():
    from monitor import ctm_time_log_wealth, M_GRID, RHOS, DELTA_MAX
    rng = np.random.default_rng(6)
    alpha, n, T, hits = 0.05, 3000, 700, 0
    for _ in range(n):
        r = rng.choice([0.0005, 0.005, 0.05])
        t_ev = np.flatnonzero(rng.random(T) < r)
        x = rng.random(t_ev.size)
        if t_ev.size and ctm_time_log_wealth(t_ev, x).max() >= np.log(1 / alpha):
            hits += 1
    assert hits / n <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n)
    assert ctm_time_log_wealth(np.arange(387, 395), np.ones(8), s0=362).max() >= np.log(100)
    # dense brute force on a short stream
    x = np.where(rng.random(200) < 0.05, rng.random(200), 0.0)
    t_ev = np.flatnonzero(x > 0)
    lw = ctm_time_log_wealth(t_ev, x[t_ev], s0=10, R=40)
    m, r = np.meshgrid(M_GRID, RHOS, indexing="ij")
    m, r = m.ravel(), r.ravel()
    f = np.ones((200, m.size))
    for t in range(200):
        p = np.count_nonzero(x[: t + 1] >= x[t]) / (t + 1) if x[t] > 0 else 1.0
        c = np.minimum(m / (t + 1), 1.0)
        d = np.minimum(r * c, DELTA_MAX)
        f[t] = 1 - d + d * (p <= c) / c
    for j, t in enumerate(t_ev):
        if t <= 10:
            continue
        tot = sum(1.0 / ((k + 1) * (k + 2)) * np.prod(f[s + 1: t + 1], axis=0).mean()
                  for k, s in enumerate(range(10, t, 40)))
        assert np.isclose(lw[j], np.log(tot))
