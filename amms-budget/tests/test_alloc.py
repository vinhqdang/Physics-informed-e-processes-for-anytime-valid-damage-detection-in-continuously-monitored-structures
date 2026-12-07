"""Tests for code/alloc.py (Theorem 1, Propositions 1 and 3).

Runs under pytest if available, otherwise as a plain script: python tests/test_alloc.py
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from alloc import solve_allocation, objective, kl_gain, restart_schedule, harmonic, equal  # noqa: E402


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
