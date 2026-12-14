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
