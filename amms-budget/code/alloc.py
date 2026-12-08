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


# ---------------------------------------------------------------------------
# Section 8.1 comparators: budget splits of the same fleet budget A (sum alpha_i = A).
# All return arrays of length N with 0 < alpha_i <= 0.5.
# ---------------------------------------------------------------------------

N0_DEFAULT = 90          # nominal window (epochs) for the fixed-sample weights
ALPHA_LO = 1e-8
ALPHA_HI = 0.5


def uniform(N, A):
    """e-Bonferroni split alpha_i = A / N (Dandapanthula & Ramdas 2025)."""
    if A <= 0:
        raise ValueError("A must be positive")
    return np.full(int(N), A / float(N))


def capped_proportional(m, A, hi=ALPHA_HI):
    """Split A proportionally to the weights m, with every share at most hi (water-filling).

    Shares that would exceed hi are fixed at hi and the rest of the budget is re-split among the
    uncapped units in proportion to m. Equal to A m / sum m whenever no share exceeds hi.
    """
    m = np.asarray(m, dtype=float)
    N = m.size
    if A <= 0 or np.any(m <= 0):
        raise ValueError("A must be positive and the weights strictly positive")
    if A > N * hi * (1 + 1e-12):
        raise ValueError("budget A exceeds the box capacity N * hi")
    capped = np.zeros(N, dtype=bool)
    alpha = np.zeros(N)
    while True:
        free = ~capped
        rem = A - hi * capped.sum()
        alpha[free] = rem * m[free] / m[free].sum()
        over = free & (alpha > hi)
        if not over.any():
            break
        capped |= over
    alpha[capped] = hi
    return alpha


def risk_weighted_mix(zeta, pi, A, hi=ALPHA_HI):
    """Spertus-type allowance alpha_i = A[(1 - zeta)/N + zeta * pi_i / sum pi], zeta in [0, 1].

    zeta = 0 is the uniform split; zeta = 1 is the risk-proportional split. Shares above hi are
    capped and the excess re-split (capped_proportional); this changes nothing when no share exceeds hi.
    """
    if not 0.0 <= zeta <= 1.0:
        raise ValueError("zeta must lie in [0, 1]")
    pi = np.asarray(pi, dtype=float)
    N = pi.size
    m = (1.0 - zeta) / N + zeta * pi / pi.sum()
    return capped_proportional(m, A, hi)


def risk_prop(pi, A, hi=ALPHA_HI):
    """alpha_i = A pi_i / sum pi (capped at hi)."""
    return capped_proportional(np.asarray(pi, dtype=float), A, hi)


def cost_prop(cD, pi, A, hi=ALPHA_HI):
    """alpha_i = A cD_i pi_i / sum_j cD_j pi_j (capped at hi)."""
    w = np.asarray(cD, dtype=float) * np.asarray(pi, dtype=float)
    return capped_proportional(w, A, hi)


def optimal(a, cF, A, lo=ALPHA_LO, hi=ALPHA_HI):
    """Theorem 1 allocation (alpha only; see solve_allocation for the multiplier)."""
    return solve_allocation(a, cF, A, lo, hi)[0]


def optimal_shrunk(a, cF, A, tau, lo=ALPHA_LO, hi=ALPHA_HI):
    """Shrinkage towards uniform: (1 - tau) alpha* + tau A / N, tau in [0, 1]."""
    if not 0.0 <= tau <= 1.0:
        raise ValueError("tau must lie in [0, 1]")
    alpha = optimal(a, cF, A, lo, hi)
    return (1.0 - tau) * alpha + tau * A / alpha.size


def fixed_sample_weights(pi, Delta, A, n0=N0_DEFAULT, lo=ALPHA_LO, hi=ALPHA_HI, iters=200):
    """Fixed-sample optimal weights transplanted to monitoring (section 8.1).

    Maximises O(alpha) = sum_i pi_i Phi(c_i - z_i), c_i = sqrt(n0) Delta_i, z_i = z_{1-alpha_i}
    subject to sum_i alpha_i = A and lo <= alpha_i <= hi. dO/dalpha_i = pi_i exp(-c_i^2/2 + c_i z_i)
    is decreasing in alpha_i, so O is concave and the KKT point is the global maximum:
    z_i = (log(nu / pi_i) + c_i^2 / 2) / c_i, alpha_i = Phi(-z_i) clipped to [lo, hi], with the
    multiplier nu found by bisection on log(nu) so that the budget binds.
    """
    from scipy.stats import norm

    pi = np.asarray(pi, dtype=float)
    Delta = np.broadcast_to(np.asarray(Delta, dtype=float), pi.shape)
    if np.any(pi <= 0) or np.any(Delta <= 0):
        raise ValueError("pi and Delta must be strictly positive")
    N = pi.size
    if not (N * lo <= A <= N * hi):
        raise ValueError("budget A outside the box-feasible range")
    c = np.sqrt(float(n0)) * Delta
    log_pi = np.log(pi)

    def alpha_of(log_nu):
        z = (log_nu - log_pi + 0.5 * c ** 2) / c
        return np.clip(norm.sf(z), lo, hi)

    lo_ln, hi_ln = -200.0, 200.0          # alpha_of(lo_ln) -> hi, alpha_of(hi_ln) -> lo
    for _ in range(iters):
        mid = 0.5 * (lo_ln + hi_ln)
        if alpha_of(mid).sum() > A:
            lo_ln = mid                    # alpha too large: raise nu
        else:
            hi_ln = mid
        if hi_ln - lo_ln < 1e-13:
            break
    return alpha_of(0.5 * (lo_ln + hi_ln))


def fixed_sample_objective(alpha, pi, Delta, n0=N0_DEFAULT):
    """sum_i pi_i Phi(sqrt(n0) Delta_i - z_{1-alpha_i}) (the fixed-sample power objective)."""
    from scipy.stats import norm

    alpha = np.asarray(alpha, dtype=float)
    c = np.sqrt(float(n0)) * np.asarray(Delta, dtype=float)
    return float(np.sum(np.asarray(pi, dtype=float) * norm.cdf(c - norm.isf(alpha))))


# ---------------------------------------------------------------------------
# Section 8.2: joint asset x year schedule.
# ---------------------------------------------------------------------------

def weibull_year_probs(scale, shape, years, life_start=None, year_now=0):
    """Fault-onset probabilities per calendar year for Weibull lifetimes.

    scale, shape: arrays (N,) (scale in years). years: number of calendar years Y.
    life_start: renewal time of each asset in years (default 0: a new asset at time 0).
    year_now: the schedule is conditioned on survival to the start of this year (no onset before it).
    Returns (N, Y); columns y < year_now are zero. Entry (i, y) =
      P(onset in [y, y+1) | no onset before year_now) with ages measured from life_start.
    """
    scale = np.asarray(scale, dtype=float)
    shape = np.asarray(shape, dtype=float)
    r = np.zeros_like(scale) if life_start is None else np.asarray(life_start, dtype=float)

    def surv(a):
        return np.exp(-(np.maximum(a, 0.0) / scale) ** shape)

    out = np.zeros((scale.size, years))
    base = surv(year_now - r)
    for y in range(year_now, years):
        out[:, y] = (surv(y - r) - surv(y + 1 - r)) / base
    return out


def schedule_cells(pi_iy, cD, cF, gamma, A, delta=1.0, lo=1e-8, hi=0.5):
    """Theorem 1 over asset x year cells (section 8.2).

    Cell (i, y): a_iy = cD_i pi_iy delta^y / gamma_i, cost weight cF_i delta^y.
    pi_iy: (N, Y) onset probabilities (cells with pi_iy = 0 receive the lower bound).
    Returns alpha (N, Y), with sum over cells <= A, and the multiplier nu.
    """
    pi_iy = np.asarray(pi_iy, dtype=float)
    N, Y = pi_iy.shape
    d = float(delta) ** np.arange(Y)
    cD = np.asarray(cD, dtype=float)
    cF = np.asarray(cF, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    a = (cD[:, None] * pi_iy * d[None, :] / gamma[:, None]).ravel()
    cFc = np.broadcast_to(cF[:, None] * d[None, :], (N, Y)).ravel()
    alpha, nu = solve_allocation(np.maximum(a, 1e-300), cFc, A, lo, hi)
    return alpha.reshape(N, Y), nu


def adaptive_cells(pi_cond_iy, cD, cF, gamma, A_remaining, lo=1e-8, hi=0.5):
    """Re-solve of section 8.2 at a year start: the future cells (pi_cond_iy, with columns for
    the remaining years only) share the unspent budget A_remaining. Predictable by construction:
    the inputs are conditional probabilities given the observed history before the year start."""
    return schedule_cells(pi_cond_iy, cD, cF, gamma, A_remaining, lo=lo, hi=hi)


# ---------------------------------------------------------------------------
# Revision v5 comparators (time and proximity baselines from the literature).
# ---------------------------------------------------------------------------

def proximity_allowance(active, cls, zeta=0.8, xi=1.0):
    """Proximity allowance of Spertus et al. (2026, arXiv 2612.02016, Sec. 6.1), per fleet.

    active: bool (B, N), the active set A_{t-1} of each fleet (streams already declared changed).
    cls: int (N,) class label of each asset. The proximity graph joins assets of the same class with
    edge weight 1 and leaves different classes unconnected (distance inf), so
        d_G(k, A) = min_{j in A} d(k, j),   d(k, k) = 0,
    kernel kappa(d) = exp(-d / xi), attention u_k = kappa(d_G(k, A)) * 1{k not in A},
    allowance gamma_k = (1 - zeta)/N + zeta * u_k / sum_l u_l, and gamma_k = 1/N when A is empty,
    equal to all assets, or sum u = 0. Returns gamma (B, N) with rows summing to one.
    The allowance is predictable: its inputs are the decisions taken before the evaluation epoch.
    """
    active = np.asarray(active, dtype=bool)
    cls = np.asarray(cls)
    B, N = active.shape
    D = np.where(cls[:, None] == cls[None, :], 1.0, np.inf)
    np.fill_diagonal(D, 0.0)
    dist = np.where(active[:, None, :], D[None, :, :], np.inf).min(axis=2)      # (B, N)
    with np.errstate(over="ignore"):
        u = np.where(active, 0.0, np.exp(-dist / float(xi)))
    s = u.sum(axis=1)
    gam = np.full((B, N), 1.0 / N)
    ok = s > 0
    gam[ok] = (1.0 - zeta) / N + zeta * u[ok] / s[ok, None]
    return gam


def spend_year_budgets(A, Y, rho):
    """Lan-DeMets style alpha-spending over years: f(y) = A (y/Y)^rho, year budgets f(y+1) - f(y).

    rho < 1 front-loads the budget, rho = 1 is the equal split, rho > 1 back-loads it (the
    O'Brien-Fleming-like shape). Returns an array of Y non-negative budgets summing to A.
    """
    if A <= 0 or Y < 1 or rho <= 0:
        raise ValueError("need A > 0, Y >= 1 and rho > 0")
    y = np.arange(Y + 1, dtype=float)
    return np.diff(A * (y / Y) ** rho)
