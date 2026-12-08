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


# ---------------------------------------------------------------------------
# Start-time mixture monitor (DESIGN.md section 7.1)
#
# A new component starts every R epochs (at 0, R, 2R, ...). Component k is the equal-weight bet
# mixture started at epoch kR; the monitor is W^R_t = sum_k pi_k W^(k)_t with
# pi_k = 1 / ((k+1)(k+2)) (these sum to 1, so W^R is an e-process and Ville applies).
# Closed form: with C_l(t) the cumulative log-wealth of bet l from the origin and
#   W^(k)_t = mean_l exp(C_l(t) - C_l(kR-1)),
#   log W^R_t = logsumexp_l [ C_l(t) + logG_l(t) ] - log|Lambda|,
#   logG_l(t) = logsumexp_{k <= floor(t/R)} [ log pi_k - C_l(kR-1) ].
# ---------------------------------------------------------------------------


def start_logW_rows(X, mu, lams, R=None, max_elems=4_000_000):
    """Log wealth along each row of X (rows, T) for the start-time mixture (R given) or the
    single-start mixture (R=None, one component started at the origin).

    Returns float array (rows, T): entry [r, t] is the log wealth after observing X[r, 0..t].
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    Rr, T = X.shape
    mu_r = _row_broadcast(mu, Rr)
    lams = _check_bets(lams, float(mu_r.max()))
    L = lams.size
    out = np.empty((Rr, T))
    rc = max(1, max_elems // (T * L))
    log_L = np.log(L)
    if R is None:
        starts = None
    else:
        K = -(-T // R)
        k = np.arange(K, dtype=float)
        logpi = -np.log((k + 1.0) * (k + 2.0))
        starts = np.arange(K) * R
        kidx = np.arange(T) // R
    for r0 in range(0, Rr, rc):
        xb = X[r0:r0 + rc]
        mb = mu_r[r0:r0 + rc]
        r = xb.shape[0]
        inc = np.log1p(lams[None, None, :] * (xb[:, :, None] - mb[:, None, None]))
        Cp = np.zeros((r, T + 1, L))
        np.cumsum(inc, axis=1, out=Cp[:, 1:, :])
        if R is None:
            A = Cp[:, 1:, :]
        else:
            M = logpi[None, :, None] - Cp[:, starts, :]          # (r, K, L)
            logG = np.logaddexp.accumulate(M, axis=1)
            A = Cp[:, 1:, :] + logG[:, kidx, :]
        m = A.max(axis=2)
        out[r0:r0 + r] = m + np.log(np.exp(A - m[:, :, None]).sum(axis=2)) - log_L
    return out


def first_hits(logW, levels):
    """First index where logW >= level, per row; -1 if never.

    logW: (rows, T). levels: scalar, (rows,) or (K, rows). Returns (rows,) or (K, rows) ints.
    """
    logW = np.asarray(logW)
    lv = np.asarray(levels, dtype=float)
    if lv.ndim == 0:
        lv = np.full(logW.shape[0], float(lv))
    if lv.ndim == 1:
        hit = logW >= lv[:, None]
        return np.where(hit.any(1), hit.argmax(1), -1)
    out = np.empty((lv.shape[0], logW.shape[0]), dtype=np.int64)
    for k in range(lv.shape[0]):
        hit = logW >= lv[k][:, None]
        out[k] = np.where(hit.any(1), hit.argmax(1), -1)
    return out


def start_first_alarm_times(X, mu, alphas, lams, R):
    """First-crossing times of the start-time monitor, no restarts. Returns (len(alphas), rows)."""
    alphas = np.asarray(alphas, dtype=float)
    lw = start_logW_rows(X, mu, lams, R)
    return first_hits(lw, np.broadcast_to(-np.log(alphas)[:, None], (alphas.size, lw.shape[0])))


def restart_alarm_matrix_R(X, mu, alpha, lams, R=None, logW0=None, stop_at=None, rule="grid"):
    """Alarm matrix (rows, T) for a monitor that restarts after each alarm.
    stop_at (optional, per row): the chain stops after the first alarm at or after this epoch.

    R=None gives the single-start monitor, R an integer the start-time monitor. After an alarm at
    epoch t the monitor (all its components) restarts with origin t+1. Passes recompute only the
    rows that alarmed, on the series shifted to the new origin.
    """
    X = np.asarray(X, dtype=float)
    Rr, T = X.shape
    mu_r = _row_broadcast(mu, Rr)
    thr = -np.log(np.broadcast_to(np.asarray(alpha, dtype=float), (Rr,)))
    lw = _start_logW(X, mu_r, lams, R, rule) if logW0 is None else logW0
    alarm = np.zeros((Rr, T), dtype=bool)
    tn = first_hits(lw, thr)
    rows = np.flatnonzero(tn >= 0)
    tnew = tn[rows]
    tgrid = np.arange(T)
    stop = None if stop_at is None else np.broadcast_to(np.asarray(stop_at), (Rr,))
    while rows.size:
        alarm[rows, tnew] = True
        if stop is not None:
            # a chain ends at the first alarm at or after its stop epoch (detection); later
            # alarms are not used by the detection metrics
            go = tnew < stop[rows]
            rows, tnew = rows[go], tnew[go]
            if rows.size == 0:
                break
        origin = tnew + 1
        keep = origin < T
        rows, origin = rows[keep], origin[keep]
        if rows.size == 0:
            break
        idx = origin[:, None] + tgrid[None, :]
        valid = idx < T
        Xs = np.where(valid, X[rows[:, None], np.minimum(idx, T - 1)], mu_r[rows][:, None])
        lws = _start_logW(Xs, mu_r[rows], lams, R, rule)
        hit = (lws >= thr[rows][:, None]) & valid
        any_hit = hit.any(1)
        tau = hit.argmax(1)
        rows = rows[any_hit]
        tnew = origin[any_hit] + tau[any_hit]
    return alarm


# ---------------------------------------------------------------------------
# aGRAPA betting (Waudby-Smith & Ramdas 2024), revision v5.
#
# Each component uses its own predictable bet, instead of the 12-bet grid mixture:
#   m = (mu + S1)/(n+1), v = (mu(1-mu)/4 + sum_s (X_s - m)^2)/(n+1),
#   lam = clip((m - mu)/(v + (m - mu)^2), 0, 0.9/mu),
# where n, S1 = sum X, S2 = sum X^2 are the observations of the component so far (one pseudo-
# observation at the null mean mu). The bet uses data before the current epoch only, and
# 1 + lam (X - mu) >= 1 - 0.9 > 0 on [0, 1], so each component wealth is a nonnegative test
# supermartingale and the start-time mixture keeps Ville's bound.
# ---------------------------------------------------------------------------

AGRAPA_CAP = 0.9


def agrapa_bet(n, S1, S2, mu):
    """Predictable aGRAPA bet (vectorised over n, S1, S2 and mu). lam = 0 when n = 0."""
    n = np.asarray(n, dtype=float)
    m = (mu + S1) / (n + 1.0)
    ss = np.maximum(S2 - 2.0 * m * S1 + n * m * m, 0.0)
    v = (mu * (1.0 - mu) / 4.0 + ss) / (n + 1.0)
    d = m - mu
    lam = d / (v + d * d)
    return np.clip(lam, 0.0, AGRAPA_CAP / mu)


def start_logW_agrapa(X, mu, R):
    """Log wealth along each row of X (rows, T) for the start-time mixture with aGRAPA components.

    Component k starts at epoch kR (k = 0, 1, ...) with weight pi_k = 1/((k+1)(k+2)); its wealth is
    the product of 1 + lam_t (X_t - mu) over its own epochs, with lam_t from its own past data.
    Entry [r, t] is log sum over started components of pi_k W^(k)_t (unstarted components not counted).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if R is None:
        raise ValueError("aGRAPA is defined for the start-time monitor (R given)")
    Rr, T = X.shape
    mu_c = _row_broadcast(mu, Rr)[:, None]
    K = -(-T // R)
    kk = np.arange(K)
    starts = kk * R
    logpi = -np.log((kk + 1.0) * (kk + 2.0))
    S1 = np.zeros((Rr, K))
    S2 = np.zeros((Rr, K))
    logW = np.zeros((Rr, K))
    out = np.empty((Rr, T))
    for t in range(T):
        act = kk <= t // R
        n = np.maximum(t - starts, 0).astype(float)
        lam = agrapa_bet(n[None, :], S1, S2, mu_c)
        x = X[:, t][:, None]
        logW += np.where(act[None, :], np.log1p(lam * (x - mu_c)), 0.0)
        S1 += np.where(act[None, :], x, 0.0)
        S2 += np.where(act[None, :], x * x, 0.0)
        A = np.where(act[None, :], logpi[None, :] + logW, -np.inf)
        m = A.max(axis=1)
        out[:, t] = m + np.log(np.exp(A - m[:, None]).sum(axis=1))
    return out


def _start_logW(X, mu, lams, R, rule="grid"):
    """Dispatch: rule 'grid' (12-bet mixture per component) or 'agrapa'."""
    if rule == "agrapa":
        return start_logW_agrapa(X, mu, R)
    if rule != "grid":
        raise ValueError("unknown betting rule " + str(rule))
    return start_logW_rows(X, mu, lams, R)


def growth_rate_agrapa(delta_shift, mu, c=C_SCORE, n=4000, T=1000, seed=0):
    """Realised growth rate of the aGRAPA component under Z ~ N(delta_shift, 1).

    Rate = mean over paths of (log W_T - log W_{T/2}) / (T - T/2): the second half of a single
    component, so the start-up transient of the bet is excluded. Comparable to growth_rate (grid).
    """
    rng = np.random.default_rng(seed)
    X = score(rng.normal(delta_shift, 1.0, (n, T)), c)
    lw = start_logW_agrapa(X, mu, R=T)[:, :]
    h = T // 2
    return float(np.mean((lw[:, -1] - lw[:, h - 1]) / (T - h)))


def eta_null(lam, mu, c=C_SCORE, n=400000, seed=0):
    """eta = -E_null[log(1 + lam (X - mu))] >= 0 under the healthy null Z ~ N(0,1)."""
    rng = np.random.default_rng(seed)
    xs = score(rng.standard_normal(n), c)
    return float(-np.mean(np.log1p(lam * (xs - mu))))


def kappa_restart(lams, mu, lam_star, R, eta=0.0, fault_horizon=None, k_star=None, deficit=None):
    """kappa = log|Lambda| + B + E[log(1/pi_{k*})] + d   (DESIGN.md 7.1).

    B = log(1 + lam_star (1 - mu)). Faults uniform on [0, fault_horizon) give k* = floor(tau / R);
    pass k_star to use a deterministic start instead (E[log 1/pi] = log((k*+1)(k*+2))).
    The deficit d defaults to eta R / 2 (expected deficit of a uniformly placed start); pass
    deficit explicitly for a known deficit eta (m - k* R) at a fixed fault epoch m.
    """
    lams = np.asarray(lams, dtype=float)
    B = float(np.log1p(lam_star * (1.0 - mu)))
    d = eta * R / 2.0 if deficit is None else float(deficit)
    if k_star is not None:
        e_logpi = float(np.log((k_star + 1.0) * (k_star + 2.0)))
    else:
        H = int(fault_horizon)
        K = -(-H // R)
        probs = np.array([(min((k + 1) * R, H) - k * R) / H for k in range(K)])
        logs = np.log((np.arange(K) + 1.0) * (np.arange(K) + 2.0))
        e_logpi = float(np.sum(probs * logs))
    return float(np.log(lams.size) + B + e_logpi + d)


# ---------------------------------------------------------------------------
# Calendar-cell monitor (DESIGN.md section 8.2).
#
# Components ("slots") start at epochs g = 365 y + 90 k, k = 0..4, for each year y: a slot's weight
# is c = alpha_{iy} * w_k with w_k = pi_k / sum_{k'<5} pi_{k'} and pi_k = 1/((k+1)(k+2)). Each slot
# is the equal-weight bet mixture started at its epoch. The monitor statistic is
#     S_t = sum_{slots started by t} c_j * mean_lambda prod_{s=g_j}^{t} (1 + lam (X_s - mu)),
# and the alarm is S_t >= 1. Unstarted slots are not counted in S_t, which is conservative: with
# the full (pre-charged) sum S'_t = S_t + sum_{unstarted} c_j, S' is a nonnegative supermartingale
# with S'_0 = sum_j c_j = sum_y alpha_{iy}, so P(alarm ever) <= sum_y alpha_{iy} by Ville.
#
# Restart at an alarm (or a repair) at epoch t: the chain restarts at origin o = t + 1. Slots with
# g >= o stay pending with their current weights; the slot whose block contains o is re-started at o
# with its own weight (so the mass of the new chain is at most the mass of the unfinished schedule,
# never more). Weights may be changed for pending slots at year starts (predictable re-allocation).
# ---------------------------------------------------------------------------

YEAR = 365
BLOCK = 90
N_BLOCK = 5
_PI_BLOCK = 1.0 / ((np.arange(N_BLOCK) + 1.0) * (np.arange(N_BLOCK) + 2.0))
W_BLOCK = _PI_BLOCK / _PI_BLOCK.sum()


def cell_slot_starts(years):
    """Start epoch of every slot (J = 5 * years) and its (year, block) index."""
    j = np.arange(N_BLOCK * years)
    g = YEAR * (j // N_BLOCK) + BLOCK * (j % N_BLOCK)
    return g, j // N_BLOCK, j % N_BLOCK


def cell_slot_of(origin):
    """Slot whose block contains epoch origin (the slot started at the latest block start <= origin)."""
    y = origin // YEAR
    k = min((origin % YEAR) // BLOCK, N_BLOCK - 1)
    return N_BLOCK * y + k


def cell_slot_weights(alpha_year):
    """(R, Y) yearly budgets -> (R, J) slot weights c_{y,k} = alpha_y * w_k."""
    alpha_year = np.asarray(alpha_year, dtype=float)
    R, Y = alpha_year.shape
    return (alpha_year[:, :, None] * W_BLOCK[None, None, :]).reshape(R, Y * N_BLOCK)


class CellMonitor:
    """Vectorised sequential calendar-cell monitor over R rows (assets) with fleet reserve accounting.

    Mass accounting (no mass is ever re-used). For every fleet f with budget B_f the ledger is
        reserve_f + spent_f + active_f + pending_f = B_f                       (exact, checked by ledger())
    where spent is the mass of chains that have been restarted, active the mass of started slots and
    pending the mass of calendar slots not yet started. At a restart (false alarm or renewal after a
    detection) the active slots' mass moves to spent; the restarted block slot then draws a FRESH mass
    from the fleet reserve, equal to the plan mass of its block, granted in row order as far as the
    reserve allows (a row with no grant has no active slot until the next calendar block start).
    The fleet-level supermartingale Y = reserve + pending + active + spent + (consumed S at alarms)
    starts at B_f, so E[number of alarms in the fleet] <= B_f (DESIGN 8.2 reserve argument).
    """

    def __init__(self, R, mu, lams, years, alpha_year, fleet_of_row=None, fleet_budget=None, rule="grid"):
        self.R = int(R)
        self.mu = np.broadcast_to(np.asarray(mu, dtype=float), (self.R,)).astype(float)
        self.rule = rule
        if rule == "agrapa":
            self.lams = None
            self.L = 1
        elif rule == "grid":
            self.lams = _check_bets(lams, float(self.mu.max()))
            self.L = self.lams.size
        else:
            raise ValueError("unknown betting rule " + str(rule))
        self.years = int(years)
        self.J = N_BLOCK * self.years
        self.g, _, _ = cell_slot_starts(self.years)
        self.alpha_year = np.array(alpha_year, dtype=float).reshape(self.R, self.years)
        self.c = cell_slot_weights(self.alpha_year)
        # plan[r, j]: mass a restart of slot j draws from the reserve (set at the slot's start)
        self.plan = self.c.copy()
        self.W = np.ones((self.R, self.J, self.L))
        self.S1 = np.zeros((self.R, self.J))      # aGRAPA: sum of observed scores of the slot
        self.S2 = np.zeros((self.R, self.J))      # aGRAPA: sum of squares
        self.nobs = np.zeros((self.R, self.J))    # aGRAPA: observations since the slot's origin
        self.act = np.zeros((self.R, self.J), dtype=bool)
        self.pend = np.ones((self.R, self.J), dtype=bool)
        self.origin = np.zeros(self.R, dtype=np.int64)
        self.spent = np.zeros(self.R)
        self.draws = np.zeros(self.R)
        self.unmonitored = np.zeros(self.R, dtype=np.int64)
        self._lam = None if self.lams is None else self.lams[None, None, :]
        self.fleet = np.zeros(self.R, dtype=np.int64) if fleet_of_row is None \
            else np.asarray(fleet_of_row, dtype=np.int64)
        self.nf = int(self.fleet.max()) + 1
        if fleet_budget is None:
            self.budget = np.full(self.nf, np.inf)
        else:
            self.budget = np.asarray(fleet_budget, dtype=float).reshape(self.nf)
        planned = np.bincount(self.fleet, weights=self.c.sum(1), minlength=self.nf)
        self.reserve = self.budget - planned
        if np.any(self.reserve < -1e-12 * np.maximum(1.0, np.abs(self.budget))):
            raise ValueError("planned mass exceeds the fleet budget")
        self.reserve = np.maximum(self.reserve, 0.0)

    def _fleet_sum(self, per_row):
        return np.bincount(self.fleet, weights=per_row, minlength=self.nf)

    def pending_mass(self):
        """Pending mass per fleet (budget still uncommitted to started chains)."""
        return self._fleet_sum((self.c * self.pend).sum(1))

    def active_mass(self):
        return self._fleet_sum((self.c * self.act).sum(1))

    def spent_mass(self):
        return self._fleet_sum(self.spent)

    def ledger(self):
        """Residual reserve + spent + active + pending - budget per fleet (should be ~0)."""
        tot = self.reserve + self.spent_mass() + self.active_mass() + self.pending_mass()
        return tot - self.budget

    def set_pending_weights(self, rows, year_start, alpha_year):
        """Replace the weights of PENDING slots of years >= year_start (predictable re-allocation).

        Started and spent slots are not touched. rows: index array; alpha_year: (len(rows), Y)."""
        rows = np.asarray(rows, dtype=np.int64)
        alpha_year = np.asarray(alpha_year, dtype=float).reshape(rows.size, self.years)
        self.alpha_year[rows] = alpha_year
        new = cell_slot_weights(alpha_year)
        sl = np.flatnonzero(self.g >= year_start)
        sub = np.ix_(rows, sl)
        self.c[sub] = np.where(self.pend[sub], new[:, sl], self.c[sub])
        self.plan[sub] = np.where(self.pend[sub], new[:, sl], self.plan[sub])

    def set_block_mass(self, j, masses):
        """Set the plan mass of slot j (all rows) at its start, before the slot is activated.

        Used by the proximity allowance (Spertus et al. 2026): the fleet block budget is divided
        over rows with weights computed from information before the start. The masses of a fleet
        must sum to the fleet block budget, which keeps the ledger balanced."""
        masses = np.asarray(masses, dtype=float).reshape(self.R)
        if np.any(self.pend[:, j] == False):  # noqa: E712
            raise ValueError("slot must still be pending when its mass is set")
        self.plan[:, j] = masses
        self.c[:, j] = masses

    def step(self, t, x):
        """Process epoch t for all rows with scores x (R,). Returns the boolean alarm vector."""
        js = np.flatnonzero(self.g == t)
        for j in js:
            self.act[:, j] = self.pend[:, j]
            self.pend[:, j] = False
        x = np.asarray(x, dtype=float)
        if self.rule == "agrapa":
            lam = agrapa_bet(self.nobs, self.S1, self.S2, self.mu[:, None])
            f = 1.0 + lam * (x[:, None] - self.mu[:, None])
            act = self.act
            self.W[:, :, 0] = np.where(act, self.W[:, :, 0] * f, self.W[:, :, 0])
            self.S1 = np.where(act, self.S1 + x[:, None], self.S1)
            self.S2 = np.where(act, self.S2 + (x * x)[:, None], self.S2)
            self.nobs = np.where(act, self.nobs + 1.0, self.nobs)
            S = np.einsum("rj,rj->r", self.c * act, self.W[:, :, 0])
            return S >= 1.0
        f = 1.0 + self._lam * (x[:, None, None] - self.mu[:, None, None])
        self.W = np.where(self.act[:, :, None], self.W * f, self.W)
        S = np.einsum("rj,rjl->r", self.c * self.act, self.W) / self.L
        return S >= 1.0

    def _grant(self, rows, request):
        """Grant fresh mass from the fleet reserves, in row order (never more than the reserve)."""
        out = np.zeros(rows.size)
        f = self.fleet[rows]
        for fl in np.unique(f):
            idx = np.flatnonzero(f == fl)
            m = request[idx]
            prefix = np.cumsum(m) - m
            g = np.clip(self.reserve[fl] - prefix, 0.0, m)
            out[idx] = g
            self.reserve[fl] -= g.sum()
        return out

    def restart(self, rows, t):
        """Restart the chains of the given rows at origin t + 1 (after an alarm or a repair)."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return
        o = t + 1
        self.spent[rows] += (self.c * self.act)[rows].sum(1)
        self.act[rows] = False
        self.W[rows] = 1.0
        self.S1[rows] = 0.0
        self.S2[rows] = 0.0
        self.nobs[rows] = 0.0
        self.pend[rows] = (self.g >= o)[None, :]
        jb = cell_slot_of(o)
        if jb < self.J and self.g[jb] < o:
            request = self.plan[rows, jb]
            grant = self._grant(rows, request)
            self.c[rows, jb] = grant
            self.act[rows, jb] = grant > 0
            self.pend[rows, jb] = False
            self.draws[rows] += grant
            self.unmonitored[rows] += (grant <= 0).astype(np.int64)
        self.origin[rows] = o


def cell_alarm_first(X, mu, lams, alpha_year):
    """First alarm epoch (0-based) of the calendar-cell monitor without restarts; -1 if none.

    X: (R, T) scores, alpha_year: (R, Y) budgets (Y years cover T epochs)."""
    X = np.asarray(X, dtype=float)
    R, T = X.shape
    years = -(-T // YEAR)
    mon = CellMonitor(R, mu, lams, years, np.asarray(alpha_year, dtype=float))
    first = np.full(R, -1, dtype=np.int64)
    for t in range(T):
        hit = mon.step(t, X[:, t]) & (first < 0)
        first[hit] = t
        if (first >= 0).all():
            break
    return first
