"""Simulation study for LEDGER (Proposition 2) and for thresholds calibrated over one year.

A fleet of one drive model is observed daily for two years after a calibration year. Drive j has a
frailty u_j ~ LogNormal(0, 0.8); its daily failure hazard is h0 * u_j and, if it fails, its score
rises over the 30 days before the failure. The score of a healthy drive-day is
    S_j(t) = expit(-6 + 0.8 log u_j + kappa * t / 365 + e_j(t)),  e_j AR(1) with phi = 0.7, sd 1,
so drives differ persistently (frailty) and scores are serially correlated. Scenarios:
  stationary  kappa = 0, fixed fleet of N drives
  ageing      kappa = 0.5 (scores of healthy drives drift upwards), fixed fleet
  growing     kappa = 0, half of the drives join at a uniform random day of the first year
Thresholds (quantile and Learn-then-Test, delta = 0.1) are calibrated on 2,000 independent healthy
drives over the calibration year and then frozen; LEDGER uses the LTT threshold as its floor.
For each method we record the share of drives flagged without a failure within Wc = 365 days
(the event bounded in Proposition 2(ii)), the share of never-failed drives flagged, and detection.
Output: results/sim_ledger.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_new  # noqa: E402
from ledger import policy  # noqa: E402

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
T, TC, N, NC, W, WC = 730, 365, 2000, 2000, 30, 365
H0 = 0.03 / 365
ALPHAS = [0.05, 0.01]
REPS = 200


def simulate(rng, n, days, kappa, t0=0, fail=True):
    u = rng.lognormal(0.0, 0.8, n)
    e = np.empty((n, days), np.float32)
    e[:, 0] = rng.normal(0, 1, n)
    z = rng.normal(0, np.sqrt(1 - 0.7 ** 2), (n, days)).astype(np.float32)
    for t in range(1, days):
        e[:, t] = 0.7 * e[:, t - 1] + z[:, t]
    tt = (t0 + np.arange(days)) / 365.0
    lin = -6 + 0.8 * np.log(u)[:, None] + kappa * tt[None, :] + e
    fd = np.full(n, -1, np.int64)
    if fail:
        tf = rng.exponential(1 / (H0 * u))
        fd = np.where(tf < days, tf.astype(np.int64), -1)
        for j in np.flatnonzero(fd >= 0):
            a = max(0, fd[j] - W)
            lin[j, a:fd[j] + 1] += np.linspace(0, 4, fd[j] + 1 - a)
    return expit(lin), fd


def first_cross(S, thr, alive):
    hit = (S >= thr) & alive
    any_ = hit.any(1)
    return np.where(any_, hit.argmax(1), -1)


def main():
    baselines_new.ALPHAS = ALPHAS
    rows = []
    for scen, kappa in (("stationary", 0.0), ("ageing", 0.5), ("growing", 0.0)):
        for rep in range(REPS):
            rng = np.random.default_rng(1000 * rep + {"stationary": 1, "ageing": 2, "growing": 3}[scen])
            Sc, _ = simulate(rng, NC, TC, kappa, t0=-TC, fail=False)
            thr = baselines_new.thresholds(Sc.max(1))
            S, fd = simulate(rng, N, T, kappa)
            join = np.zeros(N, np.int64)
            if scen == "growing":
                late = rng.random(N) < 0.5
                join[late] = rng.integers(0, 365, late.sum())
                fd = np.where(fd < join, -1, fd)       # a drive that would fail before joining never joins as failed
            day_idx = np.arange(T)
            alive = (day_idx[None, :] >= join[:, None]) & ((fd < 0)[:, None] | (day_idx[None, :] <= fd[:, None]))
            jj, tt = np.nonzero(alive.T)                # sorted by day, then drive
            day_arr, code_arr = jj.astype(np.int64), tt.astype(np.int64)
            s_arr = S[code_arr, day_arr]
            bounds = np.flatnonzero(np.r_[True, day_arr[1:] != day_arr[:-1], True])
            healthy = fd < 0
            for a in ALPHAS:
                flags = {
                    "ledger": policy(day_arr, code_arr, s_arr, bounds, np.zeros(N, np.int64), fd, 1, N, a,
                                     WC, 730, 365, 0, floor_of_day=lambda tau, v=thr[("ltt", a)]: v),
                    "threshold_ltt": first_cross(S, thr[("ltt", a)], alive),
                    "threshold_quantile": first_cross(S, thr[("quantile", a)], alive),
                }
                for m, f in flags.items():
                    unconf = (f >= 0) & ~((fd >= f) & (fd - f <= WC))
                    det = (fd >= 0) & (f >= 0) & (f <= fd)
                    rows.append(dict(scenario=scen, rep=rep, alpha=a, method=m,
                                     unconfirmed=unconf.mean(), fa_healthy=(f[healthy] >= 0).mean(),
                                     det=det.sum() / max(1, (fd >= 0).sum()), n_fail=int((fd >= 0).sum())))
            if rep % 20 == 0:
                print(scen, rep, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R, "sim_ledger.csv"), index=False)
    g = out.groupby(["scenario", "alpha", "method"])[["unconfirmed", "fa_healthy", "det"]]
    summ = g.mean().join(g.sem().add_suffix("_se"))
    print(summ.round(4).to_string())
    summ.reset_index().to_csv(os.path.join(R, "sim_ledger_summary.csv"), index=False)


if __name__ == "__main__":
    main()
