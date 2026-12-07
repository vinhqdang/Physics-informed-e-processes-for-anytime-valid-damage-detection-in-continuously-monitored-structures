"""Tests for code/eproc.py. Run: python tests/test_eproc.py (or pytest if installed)."""
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from eproc import (mu0, bet_grid, score, alarm_times, restart_alarm_matrix,  # noqa: E402
                   crossing_times_levels, log_mixture_path, growth_rate, kappa,
                   start_logW_rows, restart_alarm_matrix_R, kappa_restart)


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
    # Ville: P(ever alarm under the healthy null) <= alpha (checked loosely by Monte Carlo)
    rng = np.random.default_rng(13)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    X = score(rng.normal(0.0, 1.0, (4000, 1000)))
    t = alarm_times(X, m, [0.05], lams)[0]
    rate = np.mean(t >= 0)
    assert rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 4000), rate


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


def test_start_time_valid_under_null():
    # Ville for the start-time mixture: P(ever alarm | healthy) <= alpha; checked by Monte Carlo
    rng = np.random.default_rng(31)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    alpha = 0.05
    n, T = 5000, 1000
    X = score(rng.standard_normal((n, T)))
    lw = start_logW_rows(X, m, lams, 90)
    rate = np.mean(np.any(lw >= -np.log(alpha), axis=1))
    se = np.sqrt(alpha * (1 - alpha) / n)
    assert rate <= alpha + 3 * se, (rate, alpha)


def test_kappa_restart_components():
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    k0 = kappa_restart(lams, m, lams[5], 90, eta=0.0, k_star=0)
    assert abs(k0 - (np.log(12) + np.log1p(lams[5] * (1 - m)) + np.log(2.0))) < 1e-12
    kh = kappa_restart(lams, m, lams[5], 90, eta=0.2, fault_horizon=1825)
    assert kh > k0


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
