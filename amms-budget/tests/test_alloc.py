"""Tests for code/alloc.py (Theorem 1, Propositions 1 and 3).

Runs under pytest if available, otherwise as a plain script: python tests/test_alloc.py
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from alloc import solve_allocation, objective, kl_gain, restart_schedule, harmonic, equal  # noqa: E402
from alloc import (uniform, risk_weighted_mix, risk_prop, cost_prop, optimal, optimal_shrunk,  # noqa: E402
                   fixed_sample_weights, fixed_sample_objective, weibull_year_probs,
                   schedule_cells, adaptive_cells)
from scipy.stats import norm  # noqa: E402


def _random_instance(rng):
    N = int(rng.integers(3, 9))
    a = np.exp(rng.normal(0.0, 1.0, N))
    cF = np.exp(rng.normal(0.0, 0.8, N))
    lo = 10 ** rng.uniform(-4, -2, N)
    hi = rng.uniform(0.05, 0.5, N)
    hi = np.maximum(hi, 2 * lo)
    lo_sum, hi_sum = lo.sum(), hi.sum()
    A = lo_sum + rng.uniform(0.2, 1.1) * (hi_sum - lo_sum)
    return a, cF, A, lo, hi


def _slsqp(a, cF, A, lo, hi):
    N = a.size
    best = None
    starts = [np.clip(np.full(N, A / N), lo, hi), np.clip(a / cF * 0.5, lo, hi)]
    for x0 in starts:
        res = minimize(
            lambda x: float(np.sum(cF * x + a * np.log(1.0 / x))),
            x0,
            jac=lambda x: cF - a / x,
            bounds=list(zip(lo, hi)),
            constraints=[{"type": "ineq", "fun": lambda x: A - np.sum(x),
                          "jac": lambda x: -np.ones(N)}],
            method="SLSQP",
            options={"ftol": 1e-15, "maxiter": 2000},
        )
        if res.success or np.isfinite(res.fun):
            feasible = np.sum(res.x) <= A * (1 + 1e-9) and np.all(res.x >= lo - 1e-12) \
                and np.all(res.x <= hi + 1e-12)
            if feasible and (best is None or res.fun < best.fun):
                best = res
    return best


def test_matches_slsqp_on_random_instances():
    rng = np.random.default_rng(2024)
    worst = 0.0
    for _ in range(20):
        a, cF, A, lo, hi = _random_instance(rng)
        alpha, _ = solve_allocation(a, cF, A, lo, hi)
        J = objective(alpha, a, cF)
        res = _slsqp(a, cF, A, lo, hi)
        assert res is not None, "SLSQP found no feasible point"
        rel = abs(J - res.fun) / abs(res.fun)
        worst = max(worst, rel)
        # Our solution must be feasible and match SLSQP within 1e-6 relative.
        assert np.sum(alpha) <= A * (1 + 1e-9)
        assert rel <= 1e-6, f"relative objective gap {rel:.3e}"
    print(f"  SLSQP comparison: worst relative objective gap {worst:.2e}")


def test_kkt_conditions():
    rng = np.random.default_rng(7)
    for _ in range(50):
        a, cF, A, lo, hi = _random_instance(rng)
        alpha, nu = solve_allocation(a, cF, A, lo, hi)
        assert nu >= 0
        assert np.sum(alpha) <= A * (1 + 1e-9)
        if nu > 0:
            assert abs(np.sum(alpha) - A) <= 1e-9 * A + 1e-12, "budget should bind when nu > 0"
        d = cF - a / alpha + nu  # stationarity residual with multiplier nu
        tol = 1e-7 * (cF + nu)
        at_lo = alpha <= lo * (1 + 1e-9)
        at_hi = alpha >= hi * (1 - 1e-9)
        interior = ~(at_lo | at_hi)
        assert np.all(np.abs(d[interior]) <= tol[interior]), "interior stationarity"
        assert np.all(d[at_hi] <= tol[at_hi]), "upper-bound multiplier sign"
        assert np.all(d[at_lo] >= -tol[at_lo]), "lower-bound multiplier sign"


def test_proposition1_kl_identity():
    rng = np.random.default_rng(11)
    for _ in range(10):
        N = int(rng.integers(3, 10))
        a = np.exp(rng.normal(0.0, 1.0, N))
        cF = 0.01  # common cost; budget binds when cF < sum(a) / A
        A = 0.1
        lo = np.full(N, 1e-12)
        hi = np.full(N, 1.0)
        alpha, nu = solve_allocation(a, cF, A, lo, hi)
        assert nu > 0 and np.all(alpha > lo) and np.all(alpha < hi), "box must not bind"
        assert abs(np.sum(alpha) - A) <= 1e-9 * A
        uniform = np.full(N, A / N)
        gain = objective(uniform, a, cF) - objective(alpha, a, cF)
        kl = kl_gain(a, A)
        assert abs(gain - kl) <= 1e-8 * max(1.0, abs(kl)), (gain, kl)
        assert abs(alpha - A * a / a.sum()).max() <= 1e-9 * A  # alpha* = A p


def test_slack_budget_gives_a_over_cF():
    a = np.array([0.5, 2.0, 1.2])
    cF = np.array([10.0, 20.0, 5.0])
    lo = np.full(3, 1e-8)
    hi = np.full(3, 0.5)
    alpha, nu = solve_allocation(a, cF, 10.0, lo, hi)
    assert nu == 0.0
    assert np.allclose(alpha, a / cF, rtol=1e-12, atol=0)


def test_infeasible_raises():
    try:
        solve_allocation(np.ones(3), np.ones(3), 0.001, np.full(3, 0.01), np.full(3, 0.5))
    except ValueError:
        return
    raise AssertionError("expected ValueError for sum(lo) > A")


def test_restart_schedule_properties():
    a, cF, tot, K = 1.7, 3.0, 0.05, 10
    # delta = 1: optimal equals equal split (Proposition 3)
    alpha1, _ = restart_schedule(a, cF, tot, K, 1.0)
    assert np.allclose(alpha1, equal(tot, K), rtol=1e-9)
    # delta < 1: budgets sum to alpha_tot and are decreasing in k when cF is small
    alpha, _ = restart_schedule(a, cF, tot, K, 0.8)
    assert abs(alpha.sum() - tot) <= 1e-9 * tot
    assert np.all(np.diff(alpha) <= 1e-12)
    h = harmonic(tot, K)
    assert abs(h.sum() - tot) <= 1e-12


def test_proposition3_closed_form():
    """alpha_k = delta^k a / (delta^k cF + nu) with the returned multiplier nu."""
    a, cF, tot, K = 1.7, 3.0, 0.05, 10
    for delta in (1.0, 0.95, 0.9, 0.8):
        alpha, nu = restart_schedule(a, cF, tot, K, delta)
        k = np.arange(K)
        closed = delta ** k * a / (delta ** k * cF + nu)
        assert np.allclose(alpha, closed, rtol=1e-9, atol=0), delta
        assert abs(alpha.sum() - tot) <= 1e-9 * tot


def test_proposition3_geometric_when_cF_negligible():
    """If cF << nu then alpha_k is approximately geometric with ratio delta."""
    a, cF, tot, K, delta = 1.0, 1e-9, 0.05, 10, 0.8
    alpha, nu = restart_schedule(a, cF, tot, K, delta)
    assert nu > 1.0  # the budget multiplier dominates delta^k cF
    ratios = alpha[1:] / alpha[:-1]
    assert np.allclose(ratios, delta, rtol=1e-6), ratios



def _pi_delta(rng, N):
    pi = rng.uniform(0.02, 0.7, N)
    Delta = rng.choice([0.6, 1.0, 0.8, 1.4], N) * rng.uniform(0.9, 1.1, N)
    return pi, Delta


def test_uniform_and_risk_weighted_mix_identities():
    rng = np.random.default_rng(3)
    for A, N in ((0.25, 5), (1.0, 5), (0.25, 60), (1.0, 60), (4.0, 60)):   # A <= N/2 (box)
        pi, _ = _pi_delta(rng, N)
        u = uniform(N, A)
        assert abs(u.sum() - A) <= 1e-12 * A and np.allclose(u, A / N)
        assert np.allclose(risk_weighted_mix(0.0, pi, A), u, rtol=0, atol=1e-15)   # zeta=0 is uniform
        s8 = risk_weighted_mix(0.8, pi, A)
        assert abs(s8.sum() - A) <= 1e-12 * A
        assert np.allclose(risk_weighted_mix(1.0, pi, A), risk_prop(pi, A), rtol=1e-12)
        assert np.all(s8 > 0) and np.all(s8 <= 0.5)


def test_risk_and_cost_prop_sum_and_bounds():
    rng = np.random.default_rng(4)
    pi, _ = _pi_delta(rng, 30)
    cD = np.exp(rng.normal(0, 0.5, 30))
    for A in (0.25, 4.0):
        r = risk_prop(pi, A)
        c = cost_prop(cD, pi, A)
        assert abs(r.sum() - A) <= 1e-12 * A and abs(c.sum() - A) <= 1e-12 * A
        assert np.allclose(r / r.sum(), pi / pi.sum(), rtol=1e-12)
        assert np.allclose(c / c.sum(), cD * pi / (cD * pi).sum(), rtol=1e-12)
        assert np.all(r > 0) and np.all(r <= 0.5) and np.all(c > 0) and np.all(c <= 0.5)


def test_proportional_splits_cap_at_half():
    w = np.array([1.0, 1.0, 1.0, 50.0])          # one dominant weight would exceed 0.5 at A = 2
    al = risk_prop(w, 2.0)
    assert abs(al.sum() - 2.0) <= 1e-12 and np.all(al <= 0.5 + 1e-15) and np.all(al > 0)
    assert np.isclose(al[3], 0.5)
    assert np.allclose(al[:3], al[0])            # the rest share the remaining budget equally
    al_c = cost_prop(np.array([1.0, 1.0, 1.0, 1.0]), w, 2.0)
    assert np.allclose(al_c, al)
    sm = risk_weighted_mix(0.8, w, 2.0)
    assert abs(sm.sum() - 2.0) <= 1e-12 and np.all(sm <= 0.5 + 1e-15)


def test_shrinkage_endpoints_and_budget():
    rng = np.random.default_rng(9)
    for _ in range(20):
        a, cF, A, lo, hi = _random_instance(rng)
        opt = optimal(a, cF, A, lo, hi)
        assert np.allclose(optimal_shrunk(a, cF, A, 0.0, lo, hi), opt, rtol=1e-12, atol=0)
        assert np.allclose(optimal_shrunk(a, cF, A, 1.0, lo, hi), A / a.size, rtol=1e-12, atol=0)
        for tau in (0.25, 0.5):
            sh = optimal_shrunk(a, cF, A, tau, lo, hi)
            assert sh.sum() <= A * (1 + 1e-9), "shrunk allocation must not exceed the budget"
            if abs(opt.sum() - A) <= 1e-9 * A:      # binding budget: the shrunk split also spends A
                assert abs(sh.sum() - A) <= 1e-9 * A
            assert np.all(sh > 0) and np.all(sh <= 0.5)


def test_fixed_sample_weights_properties_and_optimality():
    rng = np.random.default_rng(12)
    for N, A in ((6, 0.5), (60, 1.0), (60, 4.0)):
        pi, Delta = _pi_delta(rng, N)
        al = fixed_sample_weights(pi, Delta, A)
        assert abs(al.sum() - A) <= 1e-8 * A, al.sum()
        assert np.all(al >= 1e-8 * (1 - 1e-9)) and np.all(al <= 0.5 + 1e-12)
        uni = uniform(N, A)
        assert fixed_sample_objective(al, pi, Delta) > fixed_sample_objective(uni, pi, Delta)
        # global optimality: no multi-start SLSQP run on log-alpha finds a higher objective
        from scipy.optimize import minimize
        best = fixed_sample_objective(al, pi, Delta)
        for x0 in (np.log(uni), np.log(al), np.log(risk_prop(pi, A))):
            res = minimize(lambda x: -fixed_sample_objective(np.exp(x), pi, Delta), x0,
                           method="SLSQP",
                           bounds=[(np.log(1e-8), np.log(0.5))] * N,
                           constraints=[{"type": "eq", "fun": lambda x: np.sum(np.exp(x)) - A}],
                           options={"maxiter": 500, "ftol": 1e-15})
            if np.isfinite(res.fun) and abs(np.sum(np.exp(res.x)) - A) <= 1e-6 * A:
                assert -res.fun <= best + 1e-7, (-res.fun, best)


def test_weibull_year_probs_sum_and_conditioning():
    scale = np.array([3.0, 5.0])
    shape = np.array([2.0, 1.3])
    P = weibull_year_probs(scale, shape, 5)
    S = np.exp(-(np.arange(6)[None, :] / scale[:, None]) ** shape[:, None])
    assert np.allclose(P.sum(axis=1), 1.0 - S[:, 5], atol=1e-12)
    assert np.allclose(P[:, 0], S[:, 0] - S[:, 1], atol=1e-12)
    # conditional on surviving to year 2 (no renewal): cells before year 2 are zero, rest renormalised
    Pc = weibull_year_probs(scale, shape, 5, year_now=2)
    assert np.all(Pc[:, :2] == 0)
    assert np.allclose(Pc.sum(axis=1), (S[:, 2] - S[:, 5]) / S[:, 2], atol=1e-12)
    # a renewal at year 1 restarts the ages: onset in year 1 of a new asset equals the year-0 cell
    Pr = weibull_year_probs(scale, shape, 5, life_start=np.array([1.0, 1.0]), year_now=1)
    assert np.allclose(Pr[:, 1], 1.0 - np.exp(-(1.0 / scale) ** shape), atol=1e-12)


def test_schedule_cells_reduces_to_theorem1_and_discounting():
    rng = np.random.default_rng(21)
    N = 7
    a_i = np.exp(rng.normal(0, 0.5, N))
    cF = np.exp(rng.normal(0, 0.5, N))
    cD = np.full(N, 1.0)
    gamma = np.full(N, 0.1)
    pi1 = (a_i * gamma / cD)[:, None]                      # Y = 1: a_i = cD pi / gamma
    pi1 = np.minimum(pi1, 1.0)
    A = 0.3
    al, nu = schedule_cells(pi1, cD, cF, gamma, A)
    expected = optimal(cD * pi1[:, 0] / gamma, cF, A)
    assert np.allclose(al[:, 0], expected, rtol=1e-8)
    # several years, undiscounted: budgets sum to A, and bounds hold
    Y = 5
    pi_iy = rng.uniform(0.001, 0.05, (N, Y))
    al, _ = schedule_cells(pi_iy, cD, cF, gamma, A)
    assert abs(al.sum() - A) <= 1e-9 * A
    assert np.all(al > 0) and np.all(al <= 0.5)
    # discounting (delta < 1) closed form: alpha_iy = delta^y a/(delta^y cF + nu) with the cell multiplier
    delta = 0.8
    al_d, nu_d = schedule_cells(pi_iy, cD, cF, gamma, A, delta=delta)
    d = delta ** np.arange(Y)
    a_cells = cD[:, None] * pi_iy * d[None, :] / gamma[:, None]
    closed = a_cells / (cF[:, None] * d[None, :] + nu_d)
    assert np.allclose(al_d, closed, rtol=1e-7, atol=0)


def test_adaptive_cells_use_remaining_budget():
    rng = np.random.default_rng(33)
    N = 6
    pi_c = rng.uniform(0.001, 0.02, (N, 3))
    cD = np.exp(rng.normal(0, 0.3, N))
    cF = np.exp(rng.normal(0, 0.3, N))
    gamma = np.full(N, 0.2)
    A_rem = 0.4
    al, _ = adaptive_cells(pi_c, cD, cF, gamma, A_rem)
    assert abs(al.sum() - A_rem) <= 1e-9 * A_rem
    # predictable: the allocation depends only on the inputs, and a larger remaining budget gives
    # cell-wise larger alpha (monotone in the budget)
    al2, _ = adaptive_cells(pi_c, cD, cF, gamma, 2 * A_rem)
    assert np.all(al2 >= al - 1e-12)


def test_proximity_allowance_properties():
    """Spertus et al. (2026) allowance: normalised, uniform when A is empty or full, and the
    same-class closed form gamma_k = (1-zeta)/N + zeta/M for k outside A with M peers in touched classes."""
    from alloc import proximity_allowance
    cls = np.repeat(np.arange(4), 15)
    N, zeta = 60, 0.8
    act = np.zeros((4, N), dtype=bool)
    act[1, 0] = True                              # one active asset of class 0
    act[2, :] = True                              # every asset active
    act[3, [0, 15]] = True                        # active assets in classes 0 and 1
    g = proximity_allowance(act, cls, zeta=zeta)
    assert np.allclose(g.sum(axis=1), 1.0)
    assert np.all(g >= 0)
    assert np.allclose(g[0], 1.0 / N)              # empty active set
    assert np.allclose(g[2], 1.0 / N)              # all assets active
    assert np.isclose(g[1, 0], (1 - zeta) / N)     # active asset itself gets no attention
    M = 14                                         # other class-0 assets, all touched by asset 0
    assert np.isclose(g[1, 1], (1 - zeta) / N + zeta / M)
    assert np.isclose(g[1, 15], (1 - zeta) / N)    # class 1 is not connected to class 0
    # two touched classes: 14 + 14 peers share the mass equally
    assert np.isclose(g[3, 1], (1 - zeta) / N + zeta / 28)
    assert np.isclose(g[3, 16], (1 - zeta) / N + zeta / 28)
    assert np.isclose(g[3, 30], (1 - zeta) / N)    # class 2 untouched


def test_spend_year_budgets_shapes():
    from alloc import spend_year_budgets
    b1 = spend_year_budgets(2.0, 5, 1.0)
    assert np.allclose(b1, 0.4) and np.isclose(b1.sum(), 2.0)
    b05 = spend_year_budgets(2.0, 5, 0.5)
    b3 = spend_year_budgets(2.0, 5, 3.0)
    assert np.isclose(b05.sum(), 2.0) and np.isclose(b3.sum(), 2.0)
    assert np.all(np.diff(b05) < 0)                # front-loaded
    assert np.all(np.diff(b3) > 0)                 # back-loaded
    assert b05[0] > 0.4 > b3[0]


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
