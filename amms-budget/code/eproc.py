"""Mixture betting e-process for bounded scores in [0, 1].

Score: X = min(max(Z, 0) / c, 1). Healthy null mean mu0(c) = E[X] for Z ~ N(0, 1).
Asset monitor: W_t = mean_lam prod_{s<=t} (1 + lam (X_s - mu)), alarm when W_t >= 1/alpha.
All threshold comparisons are done in log space for the first-crossing functions.
"""
import numpy as np
from scipy import integrate, stats
from scipy.special import logsumexp

C_SCORE = 3.0


def score(z, c=C_SCORE):
    """Bounded score min(max(z, 0) / c, 1)."""
    z = np.asarray(z, dtype=float)
    return np.minimum(np.maximum(z, 0.0) / c, 1.0)


def mu0(c=C_SCORE):
    """Exact healthy mean E[min(max(Z,0)/c, 1)] for Z ~ N(0,1) by numerical integration."""
    f = lambda z: min(max(z, 0.0) / c, 1.0) * stats.norm.pdf(z)
    part1, _ = integrate.quad(f, 0.0, c, epsabs=1e-14, epsrel=1e-12)
    part2, _ = integrate.quad(f, c, 40.0, epsabs=1e-14, epsrel=1e-12)
    return part1 + part2


def bet_grid(mu0_value, n=12):
    """Geometric bet grid on [0.05, 0.9 / mu0]."""
    return np.geomspace(0.05, 0.9 / mu0_value, n)


def _check_bets(lams, mu_max):
    lams = np.asarray(lams, dtype=float)
    if np.any(lams <= 0):
        raise ValueError("bets must be positive")
    if lams.max() * mu_max >= 1.0:
        raise ValueError("bet too large: 1 + lam (X - mu) could be non-positive")
    return lams


def _row_broadcast(mu, R):
    return np.broadcast_to(np.asarray(mu, dtype=float), (R,)).astype(float)


def _levels_2d(levels, R):
    lv = np.asarray(levels, dtype=float)
    if lv.ndim == 1:
        return np.broadcast_to(lv[:, None], (lv.shape[0], R))
    if lv.ndim == 2 and lv.shape[1] == R:
        return lv
    raise ValueError("levels must have shape (K,) or (K, R)")


def crossing_times_levels(X, mu, levels, lams, block=512, max_elems=4_000_000):
    """First time the mixture log-wealth reaches each log-threshold.

    X: array (R, T) of scores. mu: scalar or length-R array (healthy mean per run).
    levels: log-thresholds, shape (K,) shared by all runs, or (K, R) per run.
    lams: bet grid. Returns int array (K, R) of 0-based first epochs, -1 if never.
    The mixture is exact: at each epoch logsumexp over bets of the cumulative log-wealth.
    Time is streamed in blocks and runs that crossed all levels are dropped.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (runs, epochs)")
    R, T = X.shape
    mu_r = _row_broadcast(mu, R)
    lams = _check_bets(lams, float(mu_r.max()))
    L = lams.size
    lv = _levels_2d(levels, R)
    K = lv.shape[0]
    out = np.full((K, R), -1, dtype=np.int64)
    state = np.zeros((R, L))
    done = np.zeros(R, dtype=bool)
    log_L = np.log(L)
    for start in range(0, T, block):
        act = np.flatnonzero(~done)
        if act.size == 0:
            break
        Xb = X[act, start:start + block]
        b = Xb.shape[1]
        rc = max(1, max_elems // (L * b))
        for s0 in range(0, act.size, rc):
            idx = act[s0:s0 + rc]
            xb = Xb[s0:s0 + rc]
            inc = np.log1p(lams[None, :, None] * (xb[:, None, :] - mu_r[idx][:, None, None]))
            cs = state[idx][:, :, None] + np.cumsum(inc, axis=2)
            m = cs.max(axis=1)
            mix = m + np.log(np.exp(cs - m[:, None, :]).sum(axis=1)) - log_L
            state[idx] = cs[:, :, -1]
            for k in range(K):
                need = out[k, idx] < 0
                if not need.any():
                    continue
                hit = mix >= lv[k, idx][:, None]
                any_hit = hit.any(axis=1) & need
                if any_hit.any():
                    first = hit.argmax(axis=1)
                    out[k, idx[any_hit]] = start + first[any_hit]
        done[act] = np.all(out[:, act] >= 0, axis=0)
    return out


def alarm_times(X, mu, alphas, lams):
    """First epoch (0-based) at which W_t >= 1/alpha, for each alpha; -1 if never.

    Returns int array of shape (len(alphas), R).
    """
    alphas = np.asarray(alphas, dtype=float)
    levels = -np.log(alphas)
    return crossing_times_levels(X, mu, levels, lams)


def restart_alarm_matrix(X, mu, alpha, lams):
    """Boolean (R, T) matrix of alarms for a monitor that restarts (W=1) after each alarm.

    alpha: scalar or length-R per-run level. Linear-space update, which is safe here because
    the wealth is reset whenever the mixture reaches 1/alpha.
    """
    X = np.asarray(X, dtype=float)
    R, T = X.shape
    mu_r = _row_broadcast(mu, R)[:, None]
    lams = _check_bets(lams, float(mu_r.max()))
    thr = 1.0 / np.broadcast_to(np.asarray(alpha, dtype=float), (R,))
    W = np.ones((R, lams.size))
    out = np.zeros((R, T), dtype=bool)
    lam_row = lams[None, :]
    for t in range(T):
        W *= 1.0 + lam_row * (X[:, t:t + 1] - mu_r)
        hit = W.mean(axis=1) >= thr
        if hit.any():
            out[:, t] = hit
            W[hit] = 1.0
    return out


def log_mixture_path(x, mu, lams):
    """Log of the mixture wealth along one score sequence (length T)."""
    x = np.asarray(x, dtype=float).ravel()
    lams = _check_bets(lams, float(mu))
    inc = np.log1p(lams[None, :] * (x[:, None] - mu))
    cs = np.cumsum(inc, axis=0)
    return logsumexp(cs, axis=1) - np.log(lams.size)


def growth_profile(delta_shift, mu, lams, c=C_SCORE, n=200000, seed=0):
    """Monte Carlo E[log(1 + lam (X - mu))] for each bet, Z ~ N(delta_shift, 1)."""
    rng = np.random.default_rng(seed)
    xs = score(rng.normal(delta_shift, 1.0, n), c)
    lams = np.asarray(lams, dtype=float)
    _check_bets(lams, mu)
    return np.array([np.mean(np.log1p(lam * (xs - mu))) for lam in lams])


def growth_rate(delta_shift, mu, lams, c=C_SCORE, n=200000, seed=0):
    """gamma = max over bets of E[log(1 + lam (X - mu))]; returns (gamma, argmax lam)."""
    prof = growth_profile(delta_shift, mu, lams, c=c, n=n, seed=seed)
    j = int(np.argmax(prof))
    return float(prof[j]), float(np.asarray(lams)[j])


def kappa(lams, mu, lam_star=None):
    """kappa = log|Lambda| + B.

    With lam_star (the bet attaining gamma), B = log(1 + lam_star (1 - mu)), as used in the
    experiments. With lam_star=None, B = max over bets of log(1 + lam (1 - mu)), a looser value.
    """
    lams = np.asarray(lams, dtype=float)
    if lam_star is None:
        B = float(np.max(np.log1p(lams * (1.0 - mu))))
    else:
        B = float(np.log1p(lam_star * (1.0 - mu)))
    return float(np.log(lams.size) + B)


def delay_bound(alpha, gamma, kap):
    """Lemma 2 bound D(alpha) = (log(1/alpha) + kappa) / gamma."""
    return (np.log(1.0 / np.asarray(alpha, dtype=float)) + kap) / gamma
