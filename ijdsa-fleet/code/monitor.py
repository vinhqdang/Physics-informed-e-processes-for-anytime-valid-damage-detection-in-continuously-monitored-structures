"""Event-driven start-time mixture e-process for sparse daily scores.

A drive reports one bounded score X_t in [0, 1] per observed day t = 0, 1, 2, ... (t counts reported
days, so missing days are skipped). Most scores are zero. Under the null for a healthy drive,
E[X_t | past] <= mu. For a bet lambda in (0, 1/mu) and a component started at s, the wealth is
    W_{s,t}(lambda) = prod_{u=s+1}^{t} (1 + lambda (X_u - mu)),
so a day with X_u = 0 multiplies it by (1 - lambda mu) < 1 and only days with X_u > 0 increase it.
The monitor mixes components started every R observed days with weights w_k = 1/((k+1)(k+2)) and a
uniform weight over a geometric bet grid; it alarms at the first t with W_t >= 1/alpha. Because W only
increases on event days, the first crossing is found by evaluating W at event days only.
Under the null W is a non-negative supermartingale started at most at one (Ville), so
P(ever alarm) <= alpha.
"""
import numpy as np

R_START = 90


def bet_grid(mu, n=12, lo=0.05):
    """Geometric grid of bets between lo and 0.9/mu (all strictly inside (0, 1/mu))."""
    return np.geomspace(lo, 0.9 / mu, n)


def monitor_log_wealth(t_ev, x_ev, mu, lams=None, R=R_START):
    """Log of the mixture wealth W_t at each event day t in t_ev (-inf before the first component)."""
    if lams is None:
        lams = bet_grid(mu)
    L = lams.size
    log_dec = np.log1p(-lams * mu)
    log_up = np.log1p(lams[None, :] * (x_ev[:, None] - mu))
    cum_up = np.concatenate([np.zeros((1, L)), np.cumsum(log_up, axis=0)])
    out = np.full(t_ev.size, -np.inf)
    for j, t in enumerate(t_ev):
        k_max = (t - 1) // R                     # components start at s = kR with s < t
        if t < 1:
            continue
        ks = np.arange(k_max + 1)
        s = ks * R
        first_idx = np.searchsorted(t_ev, s, side="right")
        n_ev = j + 1 - first_idx
        n_zero = (t - s) - n_ev
        logw = (cum_up[j + 1][None, :] - cum_up[first_idx]) + n_zero[:, None] * log_dec[None, :]
        w = 1.0 / ((ks + 1.0) * (ks + 2.0))
        m = logw.max()
        out[j] = m + np.log(np.sum(w[:, None] * np.exp(logw - m)) / L)
    return out


def first_alarm(t_ev, x_ev, mu, alpha, lams=None, R=R_START):
    """First alarm (observed-day index) of the monitor at level alpha, or -1."""
    if t_ev.size == 0:
        return -1
    lw = monitor_log_wealth(t_ev, x_ev, mu, lams, R)
    hit = np.flatnonzero(lw >= np.log(1.0 / alpha))
    return int(t_ev[hit[0]]) if hit.size else -1


def max_log_wealth_before(t_ev, x_ev, mu, t_end, lams=None, R=R_START):
    """Largest monitor log-wealth over event days < t_end (alarm iff >= log(1/alpha)); -inf if none.
    Lets one compute the first alarm for every alpha from one pass."""
    keep = t_ev < t_end
    if not keep.any():
        return -np.inf
    return float(monitor_log_wealth(t_ev[keep], x_ev[keep], mu, lams, R).max())


def score(inc, c=3.0):
    """Bounded score from counter increments: min(1, sum_k log(1 + inc_k) / c)."""
    return np.minimum(1.0, np.log1p(np.clip(inc, 0, None)).sum(axis=-1) / c)


# ---------------------------------------------------------------------------------------------
# Per-drive exchangeability monitor (conformal test supermartingale with start-time mixture)
# ---------------------------------------------------------------------------------------------
# Null for one drive: its daily scores X_0, X_1, ... are exchangeable (any drive-specific rate,
# including a random one). Conservative conformal p-value on day t (0-based observed index):
#     p_t = #{s <= t : X_s >= X_t} / (t + 1),
# which equals 1 on a zero-score day and #{past events with score >= X_t, incl. itself}/(t+1) on an
# event day. Betting function f(p) = 1 - delta + delta * 1{p <= c} / c (a step calibrator) is
# non-increasing with integral one, so prod f(p_t) is dominated by the test martingale built from
# the smoothed (independent uniform) conformal p-values; Ville's inequality applies to every
# component and hence to the mixture. Zero days multiply wealth by the constant 1 - delta.
# A rate increase from r0 to r1 gives event p-values near r0, so c ~ r0 and delta ~ r1 are good bets.

DELTAS = np.geomspace(1e-3, 0.5, 6)
CS = np.geomspace(1e-3, 0.3, 8)


def conformal_p(t_ev, x_ev):
    """Conservative conformal p-values on event days (scores > 0; zero days have p = 1)."""
    n = t_ev.size
    p = np.empty(n)
    for j in range(n):
        p[j] = np.count_nonzero(x_ev[: j + 1] >= x_ev[j]) / (t_ev[j] + 1.0)
    return p


def ctm_bets(deltas=DELTAS, cs=CS):
    d, c = np.meshgrid(deltas, cs, indexing="ij")
    return d.ravel(), c.ravel()


def ctm_factor(p, d, c):
    """Betting factor f(p) = 1 - d + d 1{p <= c} / c for arrays p (n,) and bets d, c (L,)."""
    return 1.0 - d[None, :] + d[None, :] * (p[:, None] <= c[None, :]) / c[None, :]


def mixture_log_wealth(t_ev, log_up, log_dec, s0=-1, R=R_START):
    """Log mixture wealth at each event day for components started at s = s0 + kR (k >= 0).

    A component started at s collects the factors of days s+1, ..., t. log_up: (n_events, L) log
    factors on event days; log_dec: (L,) log factor of a zero day. Uniform weight over the L bets,
    weights 1/((k+1)(k+2)) over start times. -inf where no component has started.
    """
    L = log_dec.size
    cum_up = np.concatenate([np.zeros((1, L)), np.cumsum(log_up, axis=0)])
    out = np.full(t_ev.size, -np.inf)
    for j, t in enumerate(t_ev):
        if t <= s0:
            continue
        k_max = (t - 1 - s0) // R
        ks = np.arange(k_max + 1)
        s = s0 + ks * R
        first_idx = np.searchsorted(t_ev, s, side="right")
        n_ev = j + 1 - first_idx
        n_zero = (t - s) - n_ev
        logw = (cum_up[j + 1][None, :] - cum_up[first_idx]) + n_zero[:, None] * log_dec[None, :]
        w = 1.0 / ((ks + 1.0) * (ks + 2.0))
        m = logw.max()
        out[j] = m + np.log(np.sum(w[:, None] * np.exp(logw - m)) / L)
    return out


def ctm_log_wealth(t_ev, x_ev, s0=-1, deltas=DELTAS, cs=CS, R=R_START):
    """Log-wealth of the per-drive exchangeability monitor at each event day (bets after s0)."""
    if t_ev.size == 0:
        return np.zeros(0)
    d, c = ctm_bets(deltas, cs)
    p = conformal_p(t_ev, x_ev)
    log_up = np.log(ctm_factor(p, d, c))
    log_dec = np.log1p(-d)
    return mixture_log_wealth(t_ev, log_up, log_dec, s0, R)


# Time-scaled bet grid (main method). Bets are fixed functions of t, hence predictable in any
# filtration: c_t = min(m/(t+1), 1), delta_t = min(rho c_t, DELTA_MAX) for m in M_GRID, rho in RHOS.
# With a conservative p-value an event is a hit when #{s<=t: X_s >= X_t} <= m, i.e. for every
# m above the drive's count of past events with a score at least as large. Because each f_t is
# non-increasing in p and fixed in advance, the product over conservative p-values is bounded by
# the product over smoothed conformal p-values, a test martingale under exchangeability (Ville).
# The mixture over m adapts to the drive's own base rate without estimating it.
M_GRID = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
RHOS = np.array([1.0, 3.0, 10.0, 30.0, 100.0])
DELTA_MAX = 0.9


def ctm_time_log_wealth(t_ev, x_ev, s0=-1, m_grid=M_GRID, rhos=RHOS, R=R_START):
    """Log-wealth of the time-scaled per-drive exchangeability monitor at each event day."""
    out = np.full(t_ev.size, -np.inf)
    if t_ev.size == 0 or t_ev[-1] <= s0:
        return out
    m, r = np.meshgrid(m_grid, rhos, indexing="ij")
    m, r = m.ravel(), r.ravel()
    L = m.size
    T = int(t_ev[-1]) + 1
    tt = np.arange(T, dtype=float)
    c = np.minimum(m[None, :] / (tt[:, None] + 1.0), 1.0)
    delta = np.minimum(r[None, :] * c, DELTA_MAX)
    logf = np.log1p(-delta)                                   # zero days (p = 1)
    n_ge = np.array([np.count_nonzero(x_ev[: j + 1] >= x_ev[j]) for j in range(t_ev.size)])
    hit = n_ge[:, None] <= m[None, :]                          # p <= c  <=>  n_ge <= m (if m < t+1)
    hit |= c[t_ev] >= 1.0
    logf[t_ev] = np.log(1.0 - delta[t_ev] + delta[t_ev] * hit / c[t_ev])
    C = np.concatenate([np.zeros((1, L)), np.cumsum(logf, axis=0)])
    for j, t in enumerate(t_ev):
        if t <= s0:
            continue
        ks = np.arange((t - 1 - s0) // R + 1)
        s = s0 + ks * R
        logw = C[t + 1][None, :] - C[s + 1]
        w = 1.0 / ((ks + 1.0) * (ks + 2.0))
        mx = logw.max()
        out[j] = mx + np.log(np.sum(w[:, None] * np.exp(logw - mx)) / L)
    return out
