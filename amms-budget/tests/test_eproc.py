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
from eproc import agrapa_bet, start_logW_agrapa, AGRAPA_CAP  # noqa: E402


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


def _brute_cell_S(x, c_slot, lams, mu, origin=0, restart_mass=None):
    """Brute-force S_t for one path (no sequential state): each slot is the bet mixture from its start.

    Slots with start >= origin are used at their calendar epoch with their plan mass. The restart slot
    (block containing the origin, if it started before the origin) starts at the origin with
    restart_mass (the fresh mass granted from the reserve)."""
    T = x.size
    g, _, _ = cell_slot_starts(-(-T // 365))
    jb = cell_slot_of(origin)
    S = np.zeros(T)
    for j in range(c_slot.size):
        if g[j] >= origin:
            start, mass = g[j], c_slot[j]
        elif j == jb and restart_mass is not None and origin < T:
            start, mass = origin, restart_mass
        else:
            continue
        if start >= T or mass == 0.0:
            continue
        f = 1.0 + lams[None, :] * (x[start:, None] - mu)
        S[start:] += mass * np.cumprod(f, axis=0).mean(axis=1)
    return S


def _brute_chain(x, alpha_row, lams, mu, budget):
    """Brute-force restart chain with the reserve rule: every restart draws min(plan mass of the
    restart block, remaining reserve); masses are never re-used. Returns the alarm epochs."""
    T = x.size
    c = cell_slot_weights(np.asarray(alpha_row, dtype=float)[None, :])[0]
    reserve = budget - c.sum()
    origin, alarms = 0, []
    while origin < T:
        jb = cell_slot_of(origin)
        restart_mass = None
        if origin > 0 and jb < c.size:
            g_jb = cell_slot_starts(len(alpha_row))[0][jb]
            if g_jb < origin:
                restart_mass = min(c[jb], reserve)
                reserve -= restart_mass
        S = _brute_cell_S(x, c, lams, mu, origin=origin, restart_mass=restart_mass)
        hit = np.flatnonzero(S >= 1.0)
        if hit.size == 0:
            break
        alarms.append(int(hit[0]))
        origin = int(hit[0]) + 1
    return alarms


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


def test_cell_monitor_restart_matches_brute_force_with_reserve():
    """Restart rule with a fleet reserve: the sequential monitor and the brute-force chain give the
    same alarm epochs, with a budget tight enough that the reserve is exhausted during the path."""
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    T = 800
    n_checked = 0
    for seed in (78, 79, 80):
        rng = np.random.default_rng(seed)
        x = score(rng.standard_normal(T) + (np.arange(T) >= 200) * 1.0)
        ay = np.array([[0.15, 0.15, 0.15]])
        block_mass = cell_slot_weights(ay)[0][cell_slot_of(200)]
        budget = ay.sum() + 1.5 * block_mass            # reserve covers one full restart mass
        mon = CellMonitor(1, m, lams, 3, ay, fleet_budget=[budget])
        alarms = []
        for t in range(T):
            if mon.step(t, x[t:t + 1])[0]:
                alarms.append(t)
                mon.restart(np.array([0]), t)
        ref = _brute_chain(x, ay[0], lams, m, budget)
        assert alarms == ref, (seed, alarms, ref)
        assert np.allclose(mon.ledger(), 0.0, atol=1e-12), mon.ledger()
        n_checked += len(alarms)
    assert n_checked >= 2, "test needs restarts to be informative"


def test_cell_monitor_ledger_and_reserve_exhaustion():
    """With a budget equal to the plan, the first restart cannot draw and the asset is unmonitored
    until the next block start; the ledger balances exactly."""
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    ay = np.array([[0.1, 0.1]])
    mon = CellMonitor(1, m, lams, 2, ay, fleet_budget=[ay.sum()])
    assert abs(mon.reserve[0]) <= 1e-15
    rng = np.random.default_rng(5)
    x = score(rng.standard_normal(730) + 3.0)              # strong signal: alarms quickly
    for t in range(730):
        if mon.step(t, x[t:t + 1])[0]:
            mon.restart(np.array([0]), t)
    assert mon.unmonitored[0] >= 1
    assert np.allclose(mon.ledger(), 0.0, atol=1e-12)


def test_set_pending_weights_leaves_started_and_spent_cells_unchanged():
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    ay = np.array([[0.05, 0.05, 0.05]])
    mon = CellMonitor(1, m, lams, 3, ay, fleet_budget=[0.3])
    rng = np.random.default_rng(9)
    for t in range(200):
        mon.step(t, score(rng.standard_normal(1)))
    c_before = mon.c.copy()
    act_before = mon.act.copy()
    pend_before = mon.pend.copy()
    tot_before = mon.pending_mass()[0]
    raw = np.array([[0.0, 0.3, 0.1]])                       # new split of the pending years
    pending_slots = pend_before[0]
    scale = tot_before / cell_slot_weights(raw)[0, pending_slots].sum()
    mon.set_pending_weights(np.array([0]), 200, raw * scale)
    # started and spent slots keep their weights and activity
    fixed = ~pend_before[0]
    assert np.array_equal(mon.c[0, fixed], c_before[0, fixed])
    assert np.array_equal(mon.act, act_before)
    # pending slots now carry the new weights and the same total
    assert np.allclose(mon.c[0, pending_slots], cell_slot_weights(raw * scale)[0, pending_slots])
    assert abs(mon.pending_mass()[0] - tot_before) <= 1e-12
    assert np.allclose(mon.ledger(), 0.0, atol=1e-12)


def test_cell_monitor_path_total_mass_within_budget():
    """Simulated fleets with restarts (alarms) and a predictable re-split of the year-1 pending mass
    at the year start (same fleet total). Committed mass never exceeds the fleet budget and the
    ledger balances at every epoch."""
    rng = np.random.default_rng(2024)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    nf, n_per = 3, 5
    R = nf * n_per
    budget = np.array([0.4, 0.25, 0.6])
    fleet_of_row = np.repeat(np.arange(nf), n_per)
    plan = np.zeros((R, 2))
    for f in range(nf):
        plan[fleet_of_row == f] = 0.8 * budget[f] / (2 * n_per)     # 80% planned, 20% reserve
    mon = CellMonitor(R, m, lams, 2, plan, fleet_of_row=fleet_of_row, fleet_budget=budget)
    for t in range(730):
        if t == 365:
            pend_tot = mon.pending_mass()                          # year-1 pending mass per fleet
            w = rng.uniform(0.5, 1.5, R)
            new = mon.alpha_year.copy()
            for f in range(nf):
                rows = fleet_of_row == f
                new[rows, 1] = pend_tot[f] * w[rows] / w[rows].sum()
            mon.set_pending_weights(np.arange(R), 365, new)
            assert np.allclose(mon.pending_mass(), pend_tot, atol=1e-12)
        x = score(rng.standard_normal(R) + (rng.uniform(size=R) < 0.3) * 2.0)
        hit = mon.step(t, x)
        rows = np.flatnonzero(hit)
        if rows.size:
            mon.restart(rows, t)
        assert np.max(np.abs(mon.ledger())) <= 1e-12
        assert np.all(mon.reserve >= -1e-15)
    committed = budget - mon.reserve
    assert np.all(committed <= budget + 1e-12)
    assert mon.draws.sum() > 0


def test_restarted_null_fleet_expected_false_alarms_within_budget():
    """Two-sided null check of the fleet-level bound E[FA] <= B with reserve accounting.

    Each replication is a one-asset fleet with budget A and plan (1 - rho) A (rho = 0.2 reserve).
    Expected false alarms over 730 epochs with restarts must be <= A + 3 se, and not implausibly
    small (>= 0.05 A). The overshoot detectable at 3 se is reported."""
    rng = np.random.default_rng(92)
    m = mu0(3.0)
    lams = bet_grid(m, 12)
    R, T, A = 40000, 730, 0.2
    plan = np.tile(np.array([0.8 * A / 2, 0.8 * A / 2]), (R, 1))
    mon = CellMonitor(R, m, lams, 2, plan, fleet_of_row=np.arange(R), fleet_budget=np.full(R, A))
    count = np.zeros(R)
    for t in range(T):
        hit = mon.step(t, score(rng.standard_normal(R)))
        count += hit
        rows = np.flatnonzero(hit)
        if rows.size:
            mon.restart(rows, t)
    mean = count.mean()
    se = count.std(ddof=1) / np.sqrt(R)
    assert mean <= A + 3 * se, (mean, A, se)
    assert mean >= 0.05 * A, f"monitor too conservative to be informative: {mean} vs {A}"
    print(f"  null fleet E[FA] {mean:.4f} vs budget {A} (3 se = {3 * se:.4f}; "
          f"detectable overshoot at 3 se = {100 * 3 * se / A:.1f}% of A)")
    assert np.allclose(mon.ledger(), 0.0, atol=1e-12)



# ---------------------------------------------------------------------------
# aGRAPA betting (revision v5)
# ---------------------------------------------------------------------------

def _brute_agrapa_lams(x, mu):
    """Predictable aGRAPA bets lam_1..lam_T of one component from its own observations (python loops)."""
    lams, S1, S2 = [], 0.0, 0.0
    for n, xn in enumerate(x):
        m = (mu + S1) / (n + 1.0)
        ss = sum((xs - m) ** 2 for xs in x[:n])
        v = (mu * (1 - mu) / 4.0 + ss) / (n + 1.0)
        lam = min(max((m - mu) / (v + (m - mu) ** 2), 0.0), AGRAPA_CAP / mu)
        lams.append(lam)
        S1 += xn
        S2 += xn * xn
    return np.array(lams)


def _brute_agrapa_startlogW(x, mu, R):
    """Brute-force log of sum_k pi_k W^(k)_t over started components, one value per epoch."""
    T = len(x)
    out = np.empty(T)
    for t in range(T):
        tot = 0.0
        for k in range(t // R + 1):
            seg = x[k * R:t + 1]
            lam = _brute_agrapa_lams(x[k * R:t + 1], mu)
            logw = float(np.sum(np.log1p(lam * (np.asarray(seg) - mu))))
            tot += np.exp(logw) / ((k + 1.0) * (k + 2.0))
        out[t] = np.log(tot)
    return out


def test_agrapa_bet_bounds_and_closed_form():
    """The vectorised bet equals the formula, lies in [0, 0.9/mu], and is 0 before any observation."""
    m = mu0(3.0)
    rng = np.random.default_rng(5)
    x = score(rng.normal(1.0, 1.0, 60))
    lam_brute = _brute_agrapa_lams(x, m)
    n = np.arange(60, dtype=float)
    S1 = np.concatenate([[0.0], np.cumsum(x)[:-1]])
    S2 = np.concatenate([[0.0], np.cumsum(x * x)[:-1]])
    lam_vec = agrapa_bet(n, S1, S2, m)
    assert np.allclose(lam_vec, lam_brute, rtol=1e-10, atol=1e-12)
    assert lam_vec[0] == 0.0 and np.all(lam_vec >= 0) and np.all(lam_vec <= AGRAPA_CAP / m + 1e-12)
    assert lam_vec[-1] > 0.0   # the bet reacts to an upward shift


def test_agrapa_start_time_matches_bruteforce():
    rng = np.random.default_rng(8)
    m = mu0(3.0)
    X = score(rng.normal(0.8, 1.0, (3, 130)))
    fast = start_logW_agrapa(X, m, R=40)
    for r in range(X.shape[0]):
        slow = _brute_agrapa_startlogW(X[r], m, 40)
        assert np.allclose(fast[r], slow, rtol=1e-9, atol=1e-10), r


def test_agrapa_null_two_sided_band():
    """Under the healthy null every component wealth has expectation exactly 1 (predictable bets,
    E X = mu0), so E[W^R_t] = sum of pi_k over started components. Two-sided check within 4 se."""
    rng = np.random.default_rng(12)
    m = mu0(3.0)
    n, T, R = 20000, 200, 90
    W = np.exp(start_logW_agrapa(score(rng.standard_normal((n, T))), m, R))
    for t in (89, 199):
        expected = sum(1.0 / ((k + 1.0) * (k + 2.0)) for k in range(t // R + 1))
        mean, se = W[:, t].mean(), W[:, t].std(ddof=1) / np.sqrt(n)
        assert abs(mean - expected) <= 4 * se, (t, mean, expected, se)


def test_agrapa_restart_matches_sequential_simulation():
    rng = np.random.default_rng(21)
    m = mu0(3.0)
    X = score(rng.normal(0.4, 1.0, (3, 260)))
    alpha = 0.05
    fast = restart_alarm_matrix_R(X, m, alpha, None, R=60, rule="agrapa")
    for r in range(X.shape[0]):
        origin, slow = 0, np.zeros(X.shape[1], dtype=bool)
        for t in range(X.shape[1]):
            seg = X[r, origin:t + 1]
            if _brute_agrapa_startlogW(seg, m, 60)[-1] >= -np.log(alpha):
                slow[t] = True
                origin = t + 1
        assert np.array_equal(fast[r], slow), r


def test_cell_monitor_agrapa_matches_bruteforce():
    """Calendar-cell monitor with aGRAPA slots: the alarm vector equals the brute-force S_t >= 1."""
    rng = np.random.default_rng(33)
    m = mu0(3.0)
    R, T = 3, 500
    X = score(rng.normal(0.5, 1.0, (R, T)))
    alpha_year = np.full((R, 2), 0.3)
    mon = CellMonitor(R, m, None, 2, alpha_year, rule="agrapa")
    g, _, _ = cell_slot_starts(2)
    c = cell_slot_weights(alpha_year)
    for t in range(T):
        got = mon.step(t, X[:, t])
        for r in range(R):
            S = 0.0
            for j in range(g.size):
                if g[j] <= t:
                    seg = X[r, g[j]:t + 1]
                    lam = _brute_agrapa_lams(X[r, g[j]:t + 1], m)
                    S += c[r, j] * np.exp(np.sum(np.log1p(lam * (seg - m))))
            assert bool(got[r]) == (S >= 1.0), (t, r, S)


def test_agrapa_growth_rate_matches_mean_variance_bet():
    """Realised aGRAPA rate under a shift equals the growth of the oracle mean-variance bet
    lam = (E X - mu)/(Var X + (E X - mu)^2) (both converge to the same quantity)."""
    rng = np.random.default_rng(44)
    m = mu0(3.0)
    d = 1.0
    Xp = score(rng.normal(d, 1.0, 400000))
    lam_or = (Xp.mean() - m) / (Xp.var() + (Xp.mean() - m) ** 2)
    oracle = float(np.mean(np.log1p(lam_or * (Xp - m))))
    from eproc import growth_rate_agrapa
    rate = growth_rate_agrapa(d, m, n=3000, T=800, seed=3)
    assert abs(rate - oracle) <= 0.02 * oracle, (rate, oracle)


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
