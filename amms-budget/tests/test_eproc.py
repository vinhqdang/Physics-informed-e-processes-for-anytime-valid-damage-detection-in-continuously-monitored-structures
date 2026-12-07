"""Tests for code/eproc.py. Run: python tests/test_eproc.py (or pytest if installed)."""
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from eproc import (mu0, bet_grid, score, alarm_times, restart_alarm_matrix,  # noqa: E402
                   crossing_times_levels, log_mixture_path, growth_rate, kappa,
                   start_logW_rows, restart_alarm_matrix_R, kappa_restart)
from eproc import (CellMonitor, cell_alarm_first, cell_slot_starts, cell_slot_weights,  # noqa: E402
                   cell_slot_of, W_BLOCK)


def test_mu0_closed_form():
    c = 3.0
    closed = (stats.norm.pdf(0) - stats.norm.pdf(c)) / c + stats.norm.sf(c)
    assert abs(mu0(c) - closed) < 1e-10


def test_score_and_grid():
    assert np.allclose(score([-1.0, 0.0, 1.5, 3.0, 9.0]), [0.0, 0.0, 0.5, 1.0, 1.0])
    g = bet_grid(mu0(3.0), 12)
    assert g.size == 12 and abs(g[0] - 0.05) < 1e-12 and abs(g[-1] - 0.9 / mu0(3.0)) < 1e-9


def test_first_crossing_matches_brute_force():
    rng = np.random.default_rng(5)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    X = score(rng.normal(1.0, 1.0, (30, 400)))
    alphas = [0.1, 0.01, 0.001]
    fast = alarm_times(X, m, alphas, lams)
    for r in range(X.shape[0]):
        path = log_mixture_path(X[r], m, lams)
        for k, a in enumerate(alphas):
            hits = np.flatnonzero(path >= -np.log(a))
            expected = hits[0] if hits.size else -1
            assert fast[k, r] == expected, (r, a, fast[k, r], expected)


def test_linear_restart_consistent_with_log_crossing():
    rng = np.random.default_rng(9)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    X = score(rng.normal(0.0, 1.0, (40, 300)))
    alpha = 0.05
    A_mat = restart_alarm_matrix(X, m, alpha, lams)
    # first alarm of the restart monitor equals the first crossing of the log monitor
    first_restart = np.where(A_mat.any(1), A_mat.argmax(1), -1)
    first_log = alarm_times(X, m, [alpha], lams)[0]
    assert np.array_equal(first_restart, first_log)


def test_mixture_is_valid_under_null():
    """Single-start mixture: two-sided band against a brute-force reference and Ville's bound."""
    rng = np.random.default_rng(13)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    alpha, T = 0.2, 150
    n_fast, n_ref = 4000, 300
    X = score(rng.normal(0.0, 1.0, (n_fast, T)))
    rate_fast = float(np.mean(alarm_times(X, m, [alpha], lams)[0] >= 0))
    Xr = score(rng.normal(0.0, 1.0, (n_ref, T)))
    rate_ref = float(np.mean([
        np.any(_brute_single_logW(Xr[r], m, lams) >= -np.log(alpha)) for r in range(n_ref)]))
    p = 0.5 * (rate_fast + rate_ref)
    se_pool = np.sqrt(max(p * (1 - p), 1e-12) * (1.0 / n_fast + 1.0 / n_ref))
    assert abs(rate_fast - rate_ref) <= 3 * se_pool, (rate_fast, rate_ref)
    assert rate_fast <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n_fast), rate_fast
    assert rate_fast >= 0.03, rate_fast


def _brute_single_logW(x, mu, lams):
    """Direct single-start wealth: log of mean_l prod_{s<=t} (1 + lam (X_s - mu))."""
    T = len(x)
    out = np.zeros(T)
    for t in range(T):
        out[t] = np.log(np.mean(np.prod(1.0 + lams[:, None] * (x[None, :t + 1] - mu), axis=1)))
    return out


def test_growth_rate_positive_under_shift():
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    g, lam_star = growth_rate(1.0, m, lams, n=100000, seed=1)
    assert g > 0 and lam_star in lams
    assert kappa(lams, m, lam_star) >= np.log(12)


def _brute_start_logW(x, mu, lams, R):
    """Direct evaluation of W^R_t = sum_k pi_k mean_l prod_{s=kR..t}(1 + lam (X_s - mu))."""
    T = len(x)
    out = np.zeros(T)
    for t in range(T):
        W = 0.0
        for k in range(t // R + 1):
            pik = 1.0 / ((k + 1) * (k + 2))
            s0 = k * R
            Wk = np.mean(np.prod(1.0 + lams[:, None] * (x[None, s0:t + 1] - mu), axis=1))
            W += pik * Wk
        out[t] = np.log(W)
    return out


def test_start_time_closed_form_matches_bruteforce():
    rng = np.random.default_rng(21)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    X = score(rng.normal(0.8, 1.0, (3, 260)))
    lw = start_logW_rows(X, m, lams, 90)
    for r in range(X.shape[0]):
        assert np.max(np.abs(lw[r] - _brute_start_logW(X[r], m, lams, 90))) < 1e-9


def test_start_time_restart_matches_sequential_simulation():
    rng = np.random.default_rng(22)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    X = score(rng.normal(0.3, 1.0, (4, 500)))
    alpha = 0.02
    fast = restart_alarm_matrix_R(X, m, alpha, lams, R=90)
    for r in range(X.shape[0]):
        origin, slow = 0, np.zeros(X.shape[1], dtype=bool)
        for t in range(X.shape[1]):
            seg = X[r, origin:t + 1]
            if seg.size and _brute_start_logW(seg, m, lams, 90)[-1] >= -np.log(alpha):
                slow[t] = True
                origin = t + 1
        assert np.array_equal(fast[r], slow), r


def _brute_first_alarm(x, mu, lams, R, alpha):
    """First alarm of the start-time monitor computed with the brute-force component sum."""
    lw = _brute_start_logW(x, mu, lams, R)
    hit = np.flatnonzero(lw >= -np.log(alpha))
    return int(hit[0]) if hit.size else -1


def test_start_time_null_two_sided_band():
    """Two-sided check of the start-time monitor under the healthy null.

    (a) the closed-form false-alarm rate must agree with a brute-force reference within 3 pooled
        standard errors (a monitor with wrong weights or no alarms fails this band);
    (b) it must satisfy Ville's bound rate <= alpha + 3 se;
    (c) it must actually alarm (rate bounded below).
    """
    rng = np.random.default_rng(31)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    alpha, T = 0.2, 150
    n_fast, n_ref = 4000, 300
    Xf = score(rng.standard_normal((n_fast, T)))
    lw = start_logW_rows(Xf, m, lams, 90)
    rate_fast = float(np.mean(np.any(lw >= -np.log(alpha), axis=1)))
    Xr = score(rng.standard_normal((n_ref, T)))
    rate_ref = float(np.mean([_brute_first_alarm(Xr[r], m, lams, 90, alpha) >= 0 for r in range(n_ref)]))
    p = 0.5 * (rate_fast + rate_ref)
    se_pool = np.sqrt(max(p * (1 - p), 1e-12) * (1.0 / n_fast + 1.0 / n_ref))
    assert abs(rate_fast - rate_ref) <= 3 * se_pool, (rate_fast, rate_ref, se_pool)
    assert rate_fast <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / n_fast), rate_fast
    assert rate_fast >= 0.03, rate_fast  # the monitor must alarm at all


def test_kappa_restart_terms_individually():
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    lam_star = lams[5]
    R, H, eta = 90, 1825, 0.3
    # log|Lambda| and B separately
    logL = np.log(lams.size)
    B = np.log1p(lam_star * (1 - m))
    # E[log(1/pi_{k*})] by direct enumeration over every integer fault epoch in the horizon
    tau = np.arange(H)
    kstar = tau // R
    e_logpi_direct = float(np.mean(np.log((kstar + 1.0) * (kstar + 2.0))))
    k = kappa_restart(lams, m, lam_star, R, eta=eta, fault_horizon=H)
    assert abs(k - (logL + B + e_logpi_direct + eta * R / 2.0)) < 1e-10, (k, e_logpi_direct)
    # the deficit term is exactly eta R / 2
    k0 = kappa_restart(lams, m, lam_star, R, eta=0.0, fault_horizon=H)
    assert abs((k - k0) - eta * R / 2.0) < 1e-12
    assert abs(k0 - (logL + B + e_logpi_direct)) < 1e-10
    # Monte Carlo check of E[log 1/pi_{k*}] with random fault times
    rng = np.random.default_rng(3)
    ks = np.floor(rng.uniform(0, H, 1_000_000) / R)
    assert abs(np.mean(np.log((ks + 1) * (ks + 2))) - e_logpi_direct) < 0.02
    # deterministic start and an explicit deficit
    kk, d = 4, 0.7
    kd = kappa_restart(lams, m, lam_star, R, k_star=kk, deficit=d)
    assert abs(kd - (logL + B + np.log((kk + 1) * (kk + 2)) + d)) < 1e-12


def test_kappa_restart_k0_reference():
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    k0 = kappa_restart(lams, m, lams[5], 90, eta=0.0, k_star=0)
    assert abs(k0 - (np.log(12) + np.log1p(lams[5] * (1 - m)) + np.log(2.0))) < 1e-12


def _brute_cell_S(x, c_slot, lams, mu, origin=0, restart_slot=None):
    """Brute-force S_t for one path: explicit slots, each the bet mixture from its start epoch.
    Slots with start >= origin are used at their calendar epoch; a restart slot (block containing
    the origin, if it started earlier) starts at the origin with its own weight."""
    T = x.size
    g, _, _ = cell_slot_starts(-(-T // 365))
    S = np.zeros(T)
    for j in range(c_slot.size):
        start = g[j]
        if start < origin:
            if j != restart_slot:
                continue
            start = origin
        if start >= T:
            continue
        f = 1.0 + lams[None, :] * (x[start:, None] - mu)
        S[start:] += c_slot[j] * np.cumprod(f, axis=0).mean(axis=1)
    return S


def test_cell_monitor_matches_brute_force_first_alarms():
    rng = np.random.default_rng(77)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    T, R = 800, 12
    Z = rng.standard_normal((R, T)) + (rng.uniform(size=(R, 1)) < 0.6) * rng.uniform(0.5, 1.5, (R, 1)) * (np.arange(T) >= 300)
    X = score(Z)
    ay = rng.uniform(0.02, 0.2, (R, 3))
    first = cell_alarm_first(X, m, lams, ay)
    c = cell_slot_weights(ay)
    n_alarm = 0
    for r in range(R):
        S = _brute_cell_S(X[r], c[r], lams, m)
        hit = np.flatnonzero(S >= 1.0)
        bf = hit[0] if hit.size else -1
        assert bf == first[r], (r, bf, first[r])
        n_alarm += bf >= 0
    assert n_alarm >= 4, "test needs alarms to be informative"


def test_cell_monitor_restart_matches_brute_force():
    """After an alarm at t the chain restarts at t+1 (pending slots kept; the block slot of t+1 is
    re-started at t+1 with its weight). The sequential monitor must agree with the brute force."""
    rng = np.random.default_rng(78)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    T = 800
    x = score(rng.standard_normal(T) + (np.arange(T) >= 200) * 1.0)
    ay = np.array([[0.15, 0.15, 0.15]])
    mon = CellMonitor(1, m, lams, 3, ay)
    alarms = []
    t = 0
    while t < T:
        hit = mon.step(t, x[t:t + 1])[0]
        if hit:
            alarms.append(t)
            mon.restart(np.array([0]), t)
        t += 1
    # brute force chain
    c = cell_slot_weights(ay)[0]
    g, _, _ = cell_slot_starts(3)
    ref = []
    origin = 0
    while True:
        jb = cell_slot_of(origin)
        restart_slot = jb if g[jb] < origin else None
        # weight of the restart slot is its own (block) weight; pending slots keep theirs
        S = _brute_cell_S(x, c, lams, m, origin=origin, restart_slot=restart_slot)
        S[:origin] = 0.0
        hit = np.flatnonzero(S >= 1.0)
        if hit.size == 0:
            break
        ref.append(int(hit[0]))
        origin = int(hit[0]) + 1
        if origin >= T:
            break
    assert alarms == ref, (alarms, ref)
    assert len(alarms) >= 1


def test_cell_monitor_null_band_and_pre_charge():
    """Under the healthy null the alarm rate lies in [lower, Ville + 3 se]; initial mass = sum alpha."""
    rng = np.random.default_rng(91)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    R, T = 4000, 730
    ay = np.tile(np.array([0.05, 0.03]), (R, 1))
    total = ay.sum(axis=1)[0]
    mon = CellMonitor(R, m, lams, 2, ay)
    assert abs(mon.slot_mass()[0] - total) <= 1e-12
    alarm = np.zeros(R, dtype=bool)
    for t in range(T):
        x = score(rng.standard_normal(R))
        alarm |= mon.step(t, x)
    p = alarm.mean()
    se = np.sqrt(total * (1 - total) / R)
    assert p <= total + 3 * se, (p, total)
    assert p >= 0.2 * total, f"monitor too conservative to be informative: {p} vs {total}"
    print(f"  cell monitor null: rate {p:.4f} vs budget {total:.2f} (3 se = {3 * se:.4f})")


def test_restarted_false_alarm_count_bound():
    """Healthy asset with restarts: E[alarms] <= a / (1 - a) for lifetime mass a (fresh chains)."""
    rng = np.random.default_rng(92)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    R, T = 3000, 730
    a_tot = 0.2
    ay = np.tile(np.array([0.1, 0.1]), (R, 1))
    mon = CellMonitor(R, m, lams, 2, ay)
    count = np.zeros(R)
    for t in range(T):
        x = score(rng.standard_normal(R))
        hit = mon.step(t, x)
        count += hit
        rows = np.flatnonzero(hit)
        if rows.size:
            mon.restart(rows, t)
    mean = count.mean()
    se = count.std(ddof=1) / np.sqrt(R)
    assert mean <= a_tot / (1 - a_tot) + 3 * se, (mean, a_tot / (1 - a_tot), se)
    print(f"  restarted healthy count: mean {mean:.4f}, bound {a_tot / (1 - a_tot):.4f}")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
