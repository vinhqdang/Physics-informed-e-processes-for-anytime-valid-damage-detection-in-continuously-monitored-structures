"""Synthetic fleet (4 classes x 15 assets), class parameters, baselines and metrics (E2-E4).

Units: epochs are days; 365 epochs per year; horizon 5 years = 1825 epochs.
Costs: cF_i = money + rho * CO2_F (per false inspection); cD_i = money/day + rho * energy/day * grid
(per epoch of undetected degradation). Both enter the model exactly as in DESIGN.md section 3.
"""
import numpy as np
from scipy import stats

from eproc import (mu0, bet_grid, growth_rate, growth_rate_agrapa, kappa, score, C_SCORE,  # noqa: E402
                   eta_null, kappa_restart, restart_alarm_matrix_R)

N_PER_CLASS = 15
N_CLASSES = 4
N_ASSETS = N_PER_CLASS * N_CLASSES
EPY = 365
YEARS = 5
H = EPY * YEARS
RHO = 0.1
GRID = 0.5
HET_SIGMA = 0.3

CLASS_NAMES = ["pump", "motor", "compressor", "conveyor"]
CLS = np.repeat(np.arange(N_CLASSES), N_PER_CLASS)
PI5 = np.array([0.10, 0.25, 0.40, 0.60])          # fault probability within 5 years
SHAPE = np.array([2.2, 1.8, 2.5, 1.3])            # Weibull shape (illustrative)
DELTA = np.array([0.6, 1.0, 0.8, 1.4])            # post-fault mean shift of Z
CF_MONEY = np.array([2000.0, 1500.0, 4000.0, 800.0])   # false-inspection money (USD)
CO2_F = np.array([600.0, 100.0, 150.0, 400.0])          # mobilisation CO2 (kg), v3 baseline
CD_MONEY = np.array([300.0, 150.0, 200.0, 80.0])        # USD per day of undetected degradation
ENERGY = np.array([10.0, 40.0, 400.0, 15.0])            # kWh per day of undetected degradation (v3)
R_START = 90                                      # start-time mixture spacing (7.1)
ALPHA_GRID = np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.002,
                       0.001, 0.0005, 0.0002, 0.0001])


def class_scales():
    """Weibull scales (years) giving P(fault within 5 years) = PI5 for each class."""
    return YEARS / (-np.log(1.0 - PI5)) ** (1.0 / SHAPE)


def class_costs(rho=RHO):
    cF = CF_MONEY + rho * CO2_F
    cD = CD_MONEY + rho * ENERGY * GRID
    return cF, cD


def class_table():
    """Class-level mu0, bet grid, gamma (growth under the post-fault shift), lam*, kappas, KL."""
    m0 = mu0(C_SCORE)
    lams = bet_grid(m0, 12)
    gam = np.zeros(N_CLASSES)
    lam_star = np.zeros(N_CLASSES)
    kap_single = np.zeros(N_CLASSES)
    kap = np.zeros(N_CLASSES)
    eta = np.zeros(N_CLASSES)
    for c in range(N_CLASSES):
        g, ls = growth_rate(DELTA[c], m0, lams, c=C_SCORE, n=200000, seed=101 + c)
        gam[c], lam_star[c] = g, ls
        kap_single[c] = kappa(lams, m0, lam_star=ls)
        eta[c] = eta_null(ls, m0, c=C_SCORE, n=400000, seed=201 + c)
        kap[c] = kappa_restart(lams, m0, ls, R_START, eta=eta[c], fault_horizon=H)
    kl = DELTA ** 2 / 2.0                              # per-epoch KL for a unit-variance mean shift
    return dict(mu0=m0, lams=lams, gamma=gam, lam_star=lam_star, kappa=kap,
                kappa_single=kap_single, eta=eta, kl=kl, kappa_cusum=np.full(N_CLASSES, np.log(H)))


def cusum_horizon_table(k, n=600000, seed=0):
    """Monte Carlo table for CUSUM (reference k, no reset) over the 5-year horizon.

    Returns (x, h): x = log(1/alpha) increasing, h = threshold with P(max_t S_t > h) = alpha.
    Below the smallest simulated alpha the table is extrapolated linearly in x.
    """
    rng = np.random.default_rng(seed)
    S = np.zeros(n)
    M = np.zeros(n)
    for _ in range(H):
        S = np.maximum(0.0, S + rng.standard_normal(n) - k)
        np.maximum(M, S, out=M)
    h = np.array([np.quantile(M, 1.0 - a, method="higher") for a in ALPHA_GRID])
    x = np.log(1.0 / ALPHA_GRID)
    order = np.argsort(x)
    return x[order], h[order]


def cusum_h_for_alpha(table, alpha):
    """Threshold for each alpha (array) from a horizon table; linear extrapolation beyond the grid."""
    x, h = table
    q = np.log(1.0 / np.asarray(alpha, dtype=float))
    out = np.interp(q, x, h)
    slope = (h[-1] - h[-3]) / (x[-1] - x[-3])
    beyond = q > x[-1]
    out = np.where(beyond, h[-1] + slope * (q - x[-1]), out)
    return out


def make_fleet(seed, rho=RHO):
    """One fleet realisation: per-asset Weibull scale and cost heterogeneity, fault times."""
    rng = np.random.default_rng(seed)
    ms = np.exp(HET_SIGMA * rng.standard_normal(N_ASSETS))   # lognormal multiplier, Weibull scale
    mc = np.exp(HET_SIGMA * rng.standard_normal(N_ASSETS))   # lognormal multiplier, cost rates
    k = SHAPE[CLS]
    scale = class_scales()[CLS] * ms
    pi = -np.expm1(-(YEARS / scale) ** k)
    tau = scale * (-np.log(rng.uniform(size=N_ASSETS))) ** (1.0 / k)
    f = np.where(tau < YEARS, np.floor(tau * EPY).astype(int), H)   # first faulted epoch; H = none
    cD_money = CD_MONEY[CLS] * mc
    energy = ENERGY[CLS] * mc
    cF_money = CF_MONEY[CLS]
    co2F = CO2_F[CLS]
    cF = cF_money + rho * co2F
    cD = cD_money + rho * energy * GRID
    return dict(seed=int(seed), cls=CLS.copy(), k=k, scale=scale, pi=pi, tau=tau, f=f,
                cF_money=cF_money, co2F=co2F, cD_money=cD_money, energy=energy,
                cF=cF, cD=cD, delta=DELTA[CLS])


def fleet_Z(fl):
    """Healthy N(0,1) scores with a fault-induced abrupt mean shift (N, H), seeded per fleet."""
    rng = np.random.default_rng(fl["seed"] + 10_000_000)
    z = rng.standard_normal((N_ASSETS, H))
    t = np.arange(H)
    shift = fl["delta"][:, None] * (t[None, :] >= fl["f"][:, None])
    return z + shift


def shewhart_threshold(A, N=N_ASSETS):
    """Per-epoch threshold so that P(alarm within one year | healthy) = A / N."""
    p = 1.0 - (1.0 - A / N) ** (1.0 / EPY)
    return float(stats.norm.isf(p))


def cusum_alarm_matrix(Z, k_row, h_row):
    """CUSUM S_t = max(0, S_{t-1} + Z_t - k), alarm when S_t > h, reset to 0 after an alarm."""
    R, T = Z.shape
    S = np.zeros(R)
    out = np.zeros((R, T), dtype=bool)
    for t in range(T):
        S = np.maximum(0.0, S + Z[:, t] - k_row)
        hit = S > h_row
        out[:, t] = hit
        S[hit] = 0.0
    return out


def cusum_calibrate(k, q, seed, n_cal=50000, n_check=50000):
    """Threshold h with P(alarm within one year | healthy) = q, from Monte Carlo (seeded).

    Returns (h, achieved_rate_on_independent_check_runs).
    """
    def max_path(n, s):
        rng = np.random.default_rng(s)
        Zc = rng.standard_normal((n, EPY))
        S = np.zeros(n)
        M = np.zeros(n)
        for t in range(EPY):
            S = np.maximum(0.0, S + Zc[:, t] - k)
            M = np.maximum(M, S)
        return M

    M = max_path(n_cal, seed)
    h = float(np.quantile(M, 1.0 - q, method="higher"))
    Mc = max_path(n_check, seed + 1)
    return h, float(np.mean(Mc > h))


def detection_metrics(alarm, f, cD_money, energy, cF_money, co2F, rho=RHO):
    """Per-asset outcome of a monitor run over the horizon.

    alarm: bool (R, H) alarms (monitor restarted after each alarm, so repeated alarms possible).
    f: first faulted epoch per row (H means no fault).
    An alarm before the fault is a false inspection. The first alarm at or after the fault is a
    detection; delay = detection epoch - f + 1 (epochs). Undetected faulted: delay = H - f.
    """
    t = np.arange(alarm.shape[1])
    pre = t[None, :] < f[:, None]
    FA = (alarm & pre).sum(axis=1)
    post = alarm & ~pre
    faulted = f < alarm.shape[1]
    det = post.any(axis=1) & faulted
    first_post = post.argmax(axis=1)
    delay = np.where(det, first_post - f + 1, np.where(faulted, alarm.shape[1] - f, 0))
    undet = faulted & ~det
    money = cF_money * FA + cD_money * delay
    co2 = co2F * FA + energy * GRID * delay
    total = money + rho * co2
    return dict(FA=FA, det=det, delay=delay, undet=undet, faulted=faulted,
                money=money, co2=co2, total=total)


def model_cost(alpha, cF, cD, pi, gamma, kap):
    """Per-asset model cost J_i = cF alpha + cD pi (log(1/alpha) + kappa) / gamma (arrays)."""
    return cF * alpha + cD * pi * (np.log(1.0 / alpha) + kap) / gamma


def run_eprocess_alarms(X, mu, alpha, lams, R=R_START, logW0=None, stop_at=None, rule="grid"):
    """Restarting e-process alarms (R = start-time spacing, or None for the single-start monitor).
    rule: 'grid' (12-bet mixture per component) or 'agrapa' (revision v5)."""
    return restart_alarm_matrix_R(X, mu, alpha, lams, R=R, logW0=logW0, stop_at=stop_at, rule=rule)


def class_gamma_agrapa(ct, n=4000, T=1000, seed0=301):
    """Realised aGRAPA growth rate per class under the post-fault shift (replaces the grid gamma when
    the aGRAPA monitor is used; the Theorem 1 allocation uses this gamma)."""
    g = np.array([growth_rate_agrapa(DELTA[c], ct["mu0"], n=n, T=T, seed=seed0 + c)
                  for c in range(N_CLASSES)])
    out = dict(ct)
    out["gamma_grid"] = ct["gamma"]
    out["gamma"] = g
    return out


__all__ = ["make_fleet", "fleet_Z", "class_table", "class_costs", "detection_metrics",
           "shewhart_threshold", "cusum_alarm_matrix", "cusum_calibrate", "model_cost",
           "cusum_horizon_table", "cusum_h_for_alpha", "score", "N_ASSETS", "H", "EPY", "CLS", "DELTA", "CLASS_NAMES",
           "CF_MONEY", "CO2_F", "CD_MONEY", "ENERGY", "GRID", "RHO", "PI5"]
