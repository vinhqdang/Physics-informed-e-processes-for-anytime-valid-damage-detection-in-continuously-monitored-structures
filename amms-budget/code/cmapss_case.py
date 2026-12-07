"""E6: NASA C-MAPSS case study, FD001 and FD003 (run-to-failure turbofan engines), DESIGN 7.4.

Usage:
    python code/cmapss_case.py --download     # fetch train_FD001.txt and train_FD003.txt into data/
    python code/cmapss_case.py                # run the case study (needs the downloaded files)

The data files are not redistributed; amms-budget/data/ is git-ignored.

Health index: sensors that trend with degradation (s2, s3, s4, s7, s8, s11, s12, s13, s15, s17,
s20, s21; sign flipped for s7, s12, s20, s21). Per engine, sensors are standardised with the robust
baseline (median and 1.4826 MAD of the first 30 cycles); h is their mean, re-standardised by its own
robust baseline. Score X = min(max(z, 0)/6, 1) (c = 6, to avoid saturation).
Healthy mean mu_e = mu0(6) + max(0, baseline excess + 2 se). Monitoring starts at cycle 31 with the
start-time mixture monitor (R = 90 cycles, restart after each alarm). Bets per engine:
geometric(0.05, 0.9/mu_e), 12 values.

Subsets: each fault-mode subset (FD001, FD003) has 100 engines. Engines 1-50 of each subset estimate
gamma (RUL <= 100 windows); engines 51-100 are evaluated. Criticality classes by engine id mod 3 with
cF = (5000, 3000, 1500), cD = (2000, 800, 300) per cycle, pi = 1. Budget A = 1 per subset.

Early alarm: alarm with RUL > H_r. Primary H_r = 150; sensitivity H_r = 125 and 200.

Outputs: results/e6_cmapss.json, figures/fig_e6_cmapss.pdf.
"""
import argparse
import os
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import DATA, save_json, save_fig, setup_style  # noqa: E402
from alloc import solve_allocation  # noqa: E402
from eproc import (mu0, bet_grid, score, kappa, kappa_restart, eta_null,  # noqa: E402
                   restart_alarm_matrix_R, start_logW_rows, first_hits, delay_bound)

import matplotlib.pyplot as plt  # noqa: E402

BASE_URL = ("https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/"
            "master/CMAPSSData/")
SUBSETS = ["FD001", "FD003"]
SENSORS = [2, 3, 4, 7, 8, 11, 12, 13, 15, 17, 20, 21]
FLIP = {7, 12, 20, 21}
BASE = 30
C_SCORE = 6.0
R_START = 90
HEALTHY_RULS = [150, 125, 200]           # primary 150
GAMMA_RUL = 100
CRIT_CF = np.array([5000.0, 3000.0, 1500.0])
CRIT_CD = np.array([2000.0, 800.0, 300.0])
ALPHAS_DELAY = [1e-1, 1e-2, 1e-3]
SEED = 606


def data_path(name):
    return os.path.join(DATA, f"train_{name}.txt")


def download():
    os.makedirs(DATA, exist_ok=True)
    for name in SUBSETS:
        url = BASE_URL + f"train_{name}.txt"
        tmp = data_path(name) + ".part"
        with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
            fh.write(resp.read())
        os.replace(tmp, data_path(name))
        print(f"downloaded {data_path(name)} ({os.path.getsize(data_path(name))} bytes)")


def load(name):
    path = data_path(name)
    if not os.path.exists(path):
        raise SystemExit(f"data file missing: {path}; run with --download first")
    data = np.loadtxt(path)
    if data.shape[1] != 26:
        raise SystemExit(f"unexpected column count {data.shape[1]} in {path}")
    return data


def engine_series(rows):
    """Score X, standardised health index z and cycles for one engine (all cycles)."""
    cols = [4 + s for s in SENSORS]
    S = rows[:, cols].astype(float).copy()
    for j, s in enumerate(SENSORS):
        if s in FLIP:
            S[:, j] *= -1.0
    base = S[:BASE]
    med = np.median(base, axis=0)
    sd = 1.4826 * np.median(np.abs(base - med), axis=0)
    sd = np.where(sd < 1e-9, np.std(base, axis=0) + 1e-9, sd)
    h = ((S - med) / sd).mean(axis=1)
    hb = h[:BASE]
    hm = np.median(hb)
    hs = 1.4826 * np.median(np.abs(hb - hm))
    hs = hs if hs > 1e-9 else np.std(hb) + 1e-9
    z = (h - hm) / hs
    return score(z, C_SCORE), z, rows[:, 1].astype(int)


def allowance_mu(X, m0):
    xb = X[:BASE]
    excess = xb.mean() - m0
    se = xb.std(ddof=1) / np.sqrt(BASE)
    return m0 + max(0.0, excess + 2.0 * se)


def build_engines(data, m0):
    units = data[:, 0].astype(int)
    engines = {}
    for u in np.unique(units):
        rows = data[units == u]
        rows = rows[np.argsort(rows[:, 1])]
        X, z, cyc = engine_series(rows)
        mu_e = allowance_mu(X, m0)
        last = int(cyc[-1])
        lams_e = bet_grid(mu_e, 12)
        engines[int(u)] = {"X": X, "z": z, "cyc": cyc, "last": last, "mu": mu_e, "lams": lams_e,
                           "life": last, "rul": last - cyc}
    return engines


def estimate_gamma(engines, ids):
    """Class gamma and kappa from the estimation engines (RUL <= 100 windows of the monitored part)."""
    gammas, kaps, lam_s, etas, hms = [], [], [], [], []
    for u in ids:
        e = engines[u]
        sel = (np.arange(e["X"].size) >= BASE) & (e["rul"] <= GAMMA_RUL)
        xw = e["X"][sel]
        prof = np.array([np.mean(np.log1p(lam * (xw - e["mu"]))) for lam in e["lams"]])
        j = int(np.argmax(prof))
        lam_star = float(e["lams"][j])
        Hm = e["last"] - BASE
        eta = eta_null(lam_star, e["mu"], c=C_SCORE, n=200000, seed=SEED + u)
        gammas.append(float(prof[j]))
        lam_s.append(lam_star)
        etas.append(eta)
        hms.append(Hm)
        kaps.append(kappa_restart(e["lams"], e["mu"], lam_star, R_START, eta=eta, fault_horizon=Hm))
    return {"gamma": float(np.mean(gammas)), "kappa": float(np.mean(kaps)),
            "lam_star_mean": float(np.mean(lam_s)), "eta_mean": float(np.mean(etas)),
            "monitor_horizon_mean": float(np.mean(hms)),
            "per_engine_gamma_min": float(np.min(gammas)), "per_engine_gamma_max": float(np.max(gammas)),
            "engines_nonpositive_gamma": int(np.sum(np.array(gammas) <= 0))}


def evaluate_subset(name, engines, est):
    """Evaluate the start-time monitor on engines 51-100 (uniform and optimal allocation)."""
    eval_ids = list(range(51, 101))
    cls_idx = np.array([u % 3 for u in eval_ids])
    cF = CRIT_CF[cls_idx]
    cD = CRIT_CD[cls_idx]
    gam, kap = est["gamma"], est["kappa"]
    a = cD / gam
    opt, _ = solve_allocation(a, cF, 1.0, np.full(len(eval_ids), 1e-8), np.full(len(eval_ids), 0.5))
    uni = np.full(len(eval_ids), 1.0 / len(eval_ids))
    policies = {"uniform": uni, "optimal": opt}

    # full alarm chains (no stop) so that every healthy-window definition uses the same alarms
    alarms = {}
    for pol, alloc in policies.items():
        alarms[pol] = []
        for k, u in enumerate(eval_ids):
            e = engines[u]
            Xm = e["X"][None, BASE:]
            al = restart_alarm_matrix_R(Xm, e["mu"], alloc[k], e["lams"], R=R_START)[0]
            alarms[pol].append(al)

    sens = {}
    for hr in HEALTHY_RULS:
        sens[hr] = {}
        for pol, alloc in policies.items():
            FA_tot, det, delays, cost, fa_eng = 0, 0, [], 0.0, 0
            per_eng = []
            for k, u in enumerate(eval_ids):
                e = engines[u]
                al = alarms[pol][k]
                cyc = e["cyc"][BASE:]
                ws = max(e["last"] - hr, BASE + 1)
                pre = cyc < ws
                FA = int(np.sum(al & pre))
                post = al & ~pre
                if post.any():
                    c_a = int(cyc[np.argmax(post)])
                    delay = c_a - ws + 1
                    detected = True
                    delays.append(delay)
                else:
                    delay = e["last"] - ws + 1
                    detected = False
                FA_tot += FA
                fa_eng += int(FA > 0)
                det += int(detected)
                cost += float(cF[k] * FA + cD[k] * delay)
                per_eng.append({"unit": u, "alpha": float(alloc[k]), "FA": FA,
                                "detected": detected, "delay_cycles": int(delay),
                                "window_start_cycle": int(ws), "life": e["life"]})
            d = np.array(delays, dtype=float)
            sens[hr][pol] = {
                "false_alarms_total": FA_tot, "engines_with_false_alarm": fa_eng,
                "detected_in_window": det, "undetected_in_window": len(eval_ids) - det,
                "mean_delay_cycles_detected": float(d.mean()) if d.size else None,
                "median_delay_cycles_detected": float(np.median(d)) if d.size else None,
                "total_cost_usd": cost,
                "per_engine": per_eng if hr == HEALTHY_RULS[0] else None,
            }
    model_pred = float(np.sum(cF * uni + cD * (np.log(1 / uni) + kap) / gam)
                       - np.sum(cF * opt + cD * (np.log(1 / opt) + kap) / gam))
    real = sens[HEALTHY_RULS[0]]["uniform"]["total_cost_usd"] - sens[HEALTHY_RULS[0]]["optimal"]["total_cost_usd"]

    # realised delay (fresh monitor started at the window, R = 90) versus log(1/alpha)
    delay_rows = []
    per_alpha = {a_: [] for a_ in ALPHAS_DELAY}
    cens = {a_: 0 for a_ in ALPHAS_DELAY}
    for k, u in enumerate(eval_ids):
        e = engines[u]
        ws = max(e["last"] - HEALTHY_RULS[0], BASE + 1)
        xw = e["X"][ws - 1:e["last"]]
        lw = start_logW_rows(xw[None, :], e["mu"], e["lams"], R_START)
        levels = np.array([-np.log(a_) for a_ in ALPHAS_DELAY])[:, None]
        first = first_hits(np.repeat(lw, len(ALPHAS_DELAY), axis=0), levels[:, 0])
        for j, a_ in enumerate(ALPHAS_DELAY):
            if first[j] >= 0:
                per_alpha[a_].append(first[j] + 1)
            else:
                cens[a_] += 1
                per_alpha[a_].append(xw.size)
    # bound: window start is a fresh monitor (start at k* = 0)
    n_bets = 12
    mu_bar = float(np.mean([engines[u]["mu"] for u in range(1, 51)]))
    kap_fresh = float(np.log(n_bets) + np.log1p(est["lam_star_mean"] * (1 - mu_bar)) + np.log(2.0))
    for a_ in ALPHAS_DELAY:
        d = np.array(per_alpha[a_], dtype=float)
        bound = float(delay_bound(a_, gam, kap_fresh))
        delay_rows.append({"alpha": a_, "log_inv_alpha": float(np.log(1 / a_)),
                           "mean_delay_cycles": float(d.mean()), "median_delay_cycles": float(np.median(d)),
                           "censored_engines": cens[a_], "bound_D_cycles": bound,
                           "mean_over_bound": float(d.mean() / bound)})
    x = np.array([r["log_inv_alpha"] for r in delay_rows])
    y = np.array([r["mean_delay_cycles"] for r in delay_rows])
    slope = float(np.polyfit(x, y, 1)[0])
    return {
        "subset": name,
        "engines_evaluated": len(eval_ids),
        "gamma": gam, "inv_gamma": 1.0 / gam, "kappa_restart_estimation_mean": kap,
        "kappa_fresh_window_k0": kap_fresh,
        "allocation": {"uniform_alpha": 1.0 / len(eval_ids),
                       "optimal_alpha_min": float(opt.min()), "optimal_alpha_max": float(opt.max()),
                       "optimal_alpha_sum": float(opt.sum())},
        "healthy_window_sensitivity": {str(hr): sens[hr] for hr in HEALTHY_RULS},
        "model_predicted_gain_optimal_vs_uniform_usd": model_pred,
        "realised_cost_gain_uniform_minus_optimal_usd": float(real),
        "delay_vs_log_inv_alpha": delay_rows,
        "fitted_slope_delay_vs_log_inv_alpha": slope,
        "slope_over_inv_gamma": float(slope * gam),
    }, engines, alarms


def figure(engines_by_subset, lams_mon):
    setup_style()
    fig, axes = plt.subplots(4, 3, figsize=(7.0, 6.0), sharex="col")
    for si, name in enumerate(SUBSETS):
        engines = engines_by_subset[name]
        for j, u in enumerate([51, 52, 53]):
            e = engines[u]
            cyc = e["cyc"]
            ws = max(e["last"] - HEALTHY_RULS[0], BASE + 1)
            ax = axes[2 * si, j]
            ax.plot(cyc, e["z"], lw=0.7, color="0.2")
            ax.axvline(ws, color="C3", lw=0.8, ls="--")
            ax.set_title(f"{name}, engine {u} (life {e['last']})")
            if j == 0:
                ax.set_ylabel("health index $z_t$")
            ax = axes[2 * si + 1, j]
            lw = start_logW_rows(e["X"][BASE:][None, :], e["mu"], e["lams"], R_START)[0]
            ax.plot(cyc[BASE:], lw, lw=0.8, color="C0")
            ax.axhline(np.log(100), color="C1", lw=0.8, ls="-.")
            ax.axvline(ws, color="C3", lw=0.8, ls="--")
            ax.set_xlabel("cycle")
            if j == 0:
                ax.set_ylabel(r"$\log W^R_t$")
    save_fig(fig, "fig_e6_cmapss.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        download()
        return
    t0 = time.time()
    m0 = mu0(C_SCORE)
    subsets_out = {}
    engines_by_subset = {}
    for name in SUBSETS:
        data = load(name)
        engines = build_engines(data, m0)
        assert len(engines) == 100, len(engines)
        est = estimate_gamma(engines, range(1, 51))
        print(f"{name}: gamma={est['gamma']:.4f} kappa={est['kappa']:.3f} "
              f"lam*={est['lam_star_mean']:.3f} eta={est['eta_mean']:.3f}", flush=True)
        res, engines, alarms = evaluate_subset(name, engines, est)
        life = np.array([engines[u]["life"] for u in range(1, 101)])
        res["data"] = {"file": f"train_{name}.txt (not redistributed)", "url": BASE_URL + f"train_{name}.txt",
                       "engines": 100, "life_min": int(life.min()), "life_max": int(life.max()),
                       "engines_life_le_180": int(np.sum(life <= 180))}
        res["estimation"] = est
        for pol in ("uniform", "optimal"):
            for hr in HEALTHY_RULS:
                v = res["healthy_window_sensitivity"][str(hr)][pol]
                print(f"  {pol} H_r={hr}: FA {v['false_alarms_total']} (engines {v['engines_with_false_alarm']}), "
                      f"detected {v['detected_in_window']}/50, mean delay {v['mean_delay_cycles_detected']}, "
                      f"cost {v['total_cost_usd']:.0f}", flush=True)
        print(f"  slope vs log(1/alpha) = {res['fitted_slope_delay_vs_log_inv_alpha']:.2f}, "
              f"1/gamma = {1 / est['gamma']:.2f}", flush=True)
        subsets_out[name] = res
        engines_by_subset[name] = engines
    figure(engines_by_subset, None)
    out = {
        "experiment": "E6 C-MAPSS FD001 and FD003 case study (start-time monitor, c = 6)",
        "score": {"c": C_SCORE, "mu0": m0, "X": "min(max(z,0)/6,1)"},
        "start_time_R_cycles": R_START,
        "health_index": {"sensors": SENSORS, "sign_flipped": sorted(FLIP), "baseline_cycles": BASE,
                         "monitoring_start_cycle": BASE + 1},
        "primary_healthy_rul": HEALTHY_RULS[0], "sensitivity_healthy_rul": HEALTHY_RULS[1:],
        "split": "engines 1-50 estimate gamma per subset, 51-100 evaluate",
        "criticality_classes": {"id_mod_3": {"0": {"cF": 5000, "cD": 2000},
                                             "1": {"cF": 3000, "cD": 800},
                                             "2": {"cF": 1500, "cD": 300}}},
        "budget_A_per_subset": 1.0,
        "bound_note": ("delay bound uses kappa_restart with the monitored horizon for the "
                       "estimation engines; the window delay uses a fresh monitor at the window "
                       "start (k* = 0, deficit 0)"),
        "subsets": subsets_out,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e6_cmapss.json")
    print(f"E6 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
