"""Box-constrained false-alarm budget allocation (Theorem 1) and its corollaries.

Problem P1: minimise sum_i J_i(alpha_i) subject to sum_i alpha_i <= A, lo_i <= alpha_i <= hi_i,
with J_i(alpha) = cF_i alpha + a_i log(1/alpha) + const, a_i = cD_i pi_i / gamma_i.
Solution: alpha_i = clip(a_i / (cF_i + nu), lo_i, hi_i), with nu >= 0 the multiplier.
"""
import numpy as np


def solve_allocation(a, cF, A, lo, hi, tol=1e-12, max_iter=500):
    """Exact solution of P1 by bisection on the budget multiplier nu.

    Returns (alpha, nu). Raises ValueError if the box lower bounds already exceed the budget.
    """
    a = np.atleast_1d(np.asarray(a, dtype=float))
    cF = np.broadcast_to(np.asarray(cF, dtype=float), a.shape).astype(float)
    lo = np.broadcast_to(np.asarray(lo, dtype=float), a.shape).astype(float)
    hi = np.broadcast_to(np.asarray(hi, dtype=float), a.shape).astype(float)
    if np.any(a <= 0) or np.any(cF <= 0):
        raise ValueError("a and cF must be strictly positive")
    if np.any(lo <= 0) or np.any(hi <= lo):
        raise ValueError("need 0 < lo < hi")
    if lo.sum() > A:
        raise ValueError("infeasible: sum(lo) exceeds the budget A")

    def g(nu):
        return np.clip(a / (cF + nu), lo, hi)

    alpha0 = g(0.0)
    if alpha0.sum() <= A:
        return alpha0, 0.0

    nu_lo, nu_hi = 0.0, 1.0
    n_expand = 0
    while g(nu_hi).sum() > A:
        nu_hi *= 2.0
        n_expand += 1
        if n_expand > 2000:
            raise RuntimeError("could not bracket the budget multiplier")
    for _ in range(max_iter):
        mid = 0.5 * (nu_lo + nu_hi)
        if g(mid).sum() > A:
            nu_lo = mid
        else:
            nu_hi = mid
        if nu_hi - nu_lo <= tol * max(1.0, nu_hi):
            break
    return g(nu_hi), nu_hi


def objective(alpha, a, cF, const=0.0):
    """sum_i cF_i alpha_i + a_i log(1/alpha_i) + const."""
    alpha = np.asarray(alpha, dtype=float)
    return float(np.sum(np.asarray(cF) * alpha + np.asarray(a) * np.log(1.0 / alpha)) + const)


def total_cost(alpha, cF, cD, pi, gamma, kappa):
    """Expected-cost upper bound J = sum_i cF_i alpha_i + cD_i pi_i (log(1/alpha_i) + kappa_i) / gamma_i."""
    alpha = np.asarray(alpha, dtype=float)
    return float(np.sum(np.asarray(cF) * alpha
                        + np.asarray(cD) * np.asarray(pi)
                        * (np.log(1.0 / alpha) + np.asarray(kappa)) / np.asarray(gamma)))


def kl_gain(a, A):
    """Proposition 1: S * KL(p || uniform), p_i = a_i / S.

    This is J(uniform) - J(optimal) when cF is common, the budget binds and no box bound binds.
    The closed form does not depend on A; A is checked only for positivity.
    """
    if A <= 0:
        raise ValueError("A must be positive")
    a = np.asarray(a, dtype=float)
    S = a.sum()
    p = a / S
    N = a.size
    return float(S * np.sum(p * np.log(p * N)))


def restart_schedule(a, cF, alpha_tot, K, delta):
    """Proposition 3: optimal per-cycle budgets over K re-commissioning cycles.

    Minimises sum_k delta^k (cF alpha_k + a log(1/alpha_k)) subject to sum_k alpha_k = alpha_tot.
    Returns (alpha, nu) with alpha of length K.
    """
    k = np.arange(K)
    w = float(delta) ** k
    a_k = w * float(a)
    cF_k = w * float(cF)
    lo = np.full(K, 1e-12)
    hi = np.full(K, 0.5)
    return solve_allocation(a_k, cF_k, alpha_tot, lo, hi)


def harmonic(alpha_tot, K):
    """Harmonic split alpha_k proportional to 1/(k+1)^2, normalised to alpha_tot."""
    w = 1.0 / np.arange(1, K + 1) ** 2
    return alpha_tot * w / w.sum()


def equal(alpha_tot, K):
    """Equal split alpha_tot / K per cycle."""
    return np.full(K, alpha_tot / K)
