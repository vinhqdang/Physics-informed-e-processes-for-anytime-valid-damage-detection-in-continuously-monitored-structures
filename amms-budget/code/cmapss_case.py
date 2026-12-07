"""E6: NASA C-MAPSS FD001 case study (run-to-failure turbofan engines).

Usage:
    python code/cmapss_case.py --download     # fetch train_FD001.txt into amms-budget/data/
    python code/cmapss_case.py                # run the case study (needs the downloaded file)

The data file is not redistributed; amms-budget/data/ is git-ignored.

Health index: sensors that trend with degradation (s2, s3, s4, s7, s8, s11, s12, s13, s15, s17,
s20, s21; sign flipped for s7, s12, s20, s21). Per engine, sensors are standardised with the
robust baseline (median and 1.4826 MAD of the first 30 cycles); the health index h is their mean,
standardised again by its own robust baseline; score X = min(max(z, 0)/3, 1).
Healthy mean mu = mu0(3) + allowance, allowance = max(0, baseline excess + 2 se).
Monitoring starts at cycle 31. Assumed healthy region: RUL > 150; the window is RUL <= 150.
Engines 1-50 estimate gamma; engines 51-100 are evaluated.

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
from eproc import (mu0, bet_grid, score, kappa, restart_alarm_matrix, alarm_times,  # noqa: E402
                   log_mixture_path, delay_bound)

import matplotlib.pyplot as plt  # noqa: E402

URL = ("https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/"
       "master/CMAPSSData/train_FD001.txt")
DATA_FILE = os.path.join(DATA, "train_FD001.txt")
SENSORS = [2, 3, 4, 7, 8, 11, 12, 13, 15, 17, 20, 21]
FLIP = {7, 12, 20, 21}
BASE = 30
HEALTHY_RUL = 150
GAMMA_RUL = 100
ALPHA_UNI_N = 50
CRIT_CF = np.array([5000.0, 3000.0, 1500.0])
CRIT_CD = np.array([2000.0, 800.0, 300.0])
ALPHAS_DELAY = [1e-1, 1e-2, 1e-3]
SEED = 606


def download():
    os.makedirs(DATA, exist_ok=True)
    tmp = DATA_FILE + ".part"
    with urllib.request.urlopen(URL, timeout=120) as resp, open(tmp, "wb") as fh:
        fh.write(resp.read())
    os.replace(tmp, DATA_FILE)
    print(f"downloaded to {DATA_FILE} ({os.path.getsize(DATA_FILE)} bytes)")


def load():
    if not os.path.exists(DATA_FILE):
        raise SystemExit("data file missing: run with --download first")
    data = np.loadtxt(DATA_FILE)
    if data.shape[1] != 26:
        raise SystemExit(f"unexpected column count {data.shape[1]}")
    return data


def engine_series(rows):
    """Score sequence X and cycles for one engine (all cycles)."""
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
    X = score(z, 3.0)
    return X, z, rows[:, 1].astype(int)


def allowance_mu(X, m0):
    xb = X[:BASE]
    excess = xb.mean() - m0
    se = xb.std(ddof=1) / np.sqrt(BASE)
    return m0 + max(0.0, excess + 2.0 * se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        download()
        return

    t0 = time.time()
    data = load()
    m0 = mu0(3.0)
    units = data[:, 0].astype(int)
    engines = {}
    for u in np.unique(units):
        rows = data[units == u]
        rows = rows[np.argsort(rows[:, 1])]
        X, z, cyc = engine_series(rows)
        mu_e = allowance_mu(X, m0)
        # bet grid scaled to the engine's healthy mean (geometric 0.05 .. 0.9 / mu_e)
        lams_e = bet_grid(mu_e, 12)
        last = int(cyc[-1])
        engines[int(u)] = {"X": X, "z": z, "cyc": cyc, "last": last, "mu": mu_e, "lams": lams_e,
                           "life": last, "rul": last - cyc}
    n_eng = len(engines)
    assert n_eng == 100, n_eng

    # --- gamma from engines 1-50 (RUL <= 100 monitoring cycles)
    gammas, lam_stars, kaps, mus = [], [], [], []
    for u in range(1, 51):
        e = engines[u]
        sel = (np.arange(e["X"].size) >= BASE) & (e["rul"] <= GAMMA_RUL)
        xw = e["X"][sel]
        prof = np.array([np.mean(np.log1p(lam * (xw - e["mu"]))) for lam in e["lams"]])
        j = int(np.argmax(prof))
        gammas.append(prof[j])
        lam_stars.append(float(e["lams"][j]))
        kaps.append(kappa(e["lams"], e["mu"], lam_star=e["lams"][j]))
        mus.append(e["mu"])
    gamma_class = float(np.mean(gammas))
    kap = float(np.mean(kaps))
    lam_star = float(np.mean(lam_stars))
    mu_bar = float(np.mean(mus))
    print(f"gamma (engines 1-50) = {gamma_class:.4f}, mean lam* = {lam_star:.3f}, "
          f"kappa = {kap:.3f}, mean mu = {mu_bar:.4f}", flush=True)

    # --- evaluation engines 51-100
    eval_ids = list(range(51, 101))
    cls_idx = np.array([u % 3 for u in eval_ids])          # 0 -> (5000, 2000) ... 2 -> (1500, 300)
    cF = CRIT_CF[cls_idx]
    cD = CRIT_CD[cls_idx]
    pi = np.ones(len(eval_ids))
    a = cD * pi / gamma_class
    opt, _ = solve_allocation(a, cF, 1.0, np.full(len(eval_ids), 1e-8), np.full(len(eval_ids), 0.5))
    uni = np.full(len(eval_ids), 1.0 / len(eval_ids))
    policies = {"uniform": uni, "optimal": opt}

    results = {}
    per_engine = {}
    for name, alloc in policies.items():
        tot = {"FA": 0, "detected": 0, "undetected": 0, "delays": [], "cost": 0.0, "money": 0.0,
               "fa_engines": 0, "fa_short_life": 0, "fa_short_engines": 0}
        rec = []
        for k, u in enumerate(eval_ids):
            e = engines[u]
            alarms = restart_alarm_matrix(e["X"][None, BASE:], e["mu"], alloc[k], e["lams"])[0]
            cyc = e["cyc"][BASE:]
            ws = max(e["last"] - HEALTHY_RUL, BASE + 1)
            pre = cyc < ws
            FA = int(np.sum(alarms & pre))
            post = alarms & ~pre
            if post.any():
                c_a = int(cyc[np.argmax(post)])
                delay = c_a - ws + 1
                det = True
            else:
                delay = e["last"] - ws + 1
                det = False
            cost = float(cF[k] * FA + cD[k] * delay)
            tot["FA"] += FA
            tot["fa_engines"] += int(FA > 0)
            if e["life"] <= 180:
                tot["fa_short_life"] += FA
                tot["fa_short_engines"] += int(e["life"] <= 180)
            tot["detected"] += int(det)
            tot["undetected"] += int(not det)
            if det:
                tot["delays"].append(delay)
            tot["cost"] += cost
            tot["money"] += cost
            rec.append({"unit": u, "alpha": float(alloc[k]), "FA": FA, "detected": det,
                        "delay_cycles": int(delay), "window_start_cycle": int(ws),
                        "life": e["life"]})
        delays = np.array(tot["delays"], dtype=float)
        results[name] = {
            "alpha_sum": float(alloc.sum()),
            "false_alarms_total": tot["FA"],
            "engines_with_false_alarm": tot["fa_engines"],
            "false_alarms_short_life_engines": tot["fa_short_life"],
            "short_life_engines_count": tot["fa_short_engines"],
            "detected_in_window": tot["detected"],
            "undetected_in_window": tot["undetected"],
            "mean_delay_cycles_detected": float(delays.mean()) if delays.size else None,
            "median_delay_cycles_detected": float(np.median(delays)) if delays.size else None,
            "total_cost_usd": tot["cost"],
        }
        per_engine[name] = rec
        print(f"{name}: FA {tot['FA']}, detected {tot['detected']}/50, "
              f"mean delay {results[name]['mean_delay_cycles_detected']}, cost {tot['cost']:.0f}",
              flush=True)

    # --- realised delay (fresh monitor started at the window) versus log(1/alpha)
    delay_rows = []
    per_alpha_delays = {a_: [] for a_ in ALPHAS_DELAY}
    cens = {a_: 0 for a_ in ALPHAS_DELAY}
    for k, u in enumerate(eval_ids):
        e = engines[u]
        ws = max(e["last"] - HEALTHY_RUL, BASE + 1)
        xw = e["X"][ws - 1:e["last"]]
        first = alarm_times(xw[None, :], e["mu"], ALPHAS_DELAY, e["lams"])[:, 0]
        for j, a_ in enumerate(ALPHAS_DELAY):
            if first[j] >= 0:
                per_alpha_delays[a_].append(first[j] + 1)
            else:
                cens[a_] += 1
                per_alpha_delays[a_].append(xw.size)
    for a_ in ALPHAS_DELAY:
        d = np.array(per_alpha_delays[a_], dtype=float)
        bound = float(delay_bound(a_, gamma_class, kap))
        delay_rows.append({"alpha": a_, "log_inv_alpha": float(np.log(1 / a_)),
                           "mean_delay_cycles": float(d.mean()),
                           "median_delay_cycles": float(np.median(d)),
                           "censored_engines": cens[a_], "bound_D_cycles": bound,
                           "mean_over_bound": float(d.mean() / bound)})
    print("delay vs log(1/alpha):", [(r["alpha"], round(r["mean_delay_cycles"], 2)) for r in delay_rows],
          flush=True)

    life_all = np.array([engines[u]["life"] for u in range(1, 101)])
    out = {
        "experiment": "E6 C-MAPSS FD001 case study",
        "data": {"file": "train_FD001.txt (not redistributed)", "url": URL,
                 "engines": n_eng, "life_min": int(life_all.min()), "life_max": int(life_all.max()),
                 "short_life_engines_le_180": int(np.sum(life_all <= 180))},
        "health_index": {"sensors": SENSORS, "sign_flipped": sorted(FLIP),
                         "baseline_cycles": BASE, "score_c": 3.0,
                         "healthy_rul_threshold": HEALTHY_RUL,
                         "monitoring_start_cycle": BASE + 1,
                         "allowance": "max(0, mean baseline excess + 2 se)"},
        "gamma_estimation": {"engines": "1-50", "rul_window": f"RUL <= {GAMMA_RUL}",
                             "gamma_class_mean_of_engine_gammas": gamma_class,
                             "per_engine_gamma_min": float(np.min(gammas)),
                             "per_engine_gamma_max": float(np.max(gammas)),
                             "mean_lambda_star": lam_star,
                             "kappa_mean_over_engines": kap, "mean_mu": mu_bar,
                             "bet_grid": "per engine: geometric 0.05 .. 0.9/mu_e, 12 bets",
                             "engines_with_nonpositive_gamma": int(np.sum(np.array(gammas) <= 0))},
        "criticality_classes": {"id_mod_3": {"0": {"cF": 5000, "cD": 2000},
                                             "1": {"cF": 3000, "cD": 800},
                                             "2": {"cF": 1500, "cD": 300}}},
        "budget_A": 1.0,
        "policies": results,
        "delay_vs_log_inv_alpha": delay_rows,
        "model_predicted_gain_optimal_vs_uniform": float(
            np.sum(cF * uni + cD * (np.log(1 / uni) + kap) / gamma_class)
            - np.sum(cF * opt + cD * (np.log(1 / opt) + kap) / gamma_class)),
        "realised_cost_gain_uniform_minus_optimal_usd": results["uniform"]["total_cost_usd"]
        - results["optimal"]["total_cost_usd"],
        "per_engine": per_engine,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e6_cmapss.json")

    # --- figure: HI trajectories and log-evidence for three evaluation engines
    setup_style()
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.2), sharex="col")
    for j, u in enumerate([51, 52, 53]):
        e = engines[u]
        cyc = e["cyc"]
        ws = max(e["last"] - HEALTHY_RUL, BASE + 1)
        ax = axes[0, j]
        ax.plot(cyc, e["z"], lw=0.8, color="0.2")
        ax.axvline(ws, color="C3", lw=0.8, ls="--")
        ax.axvline(BASE + 0.5, color="0.6", lw=0.6, ls=":")
        ax.set_title(f"engine {u} (life {e['last']})")
        if j == 0:
            ax.set_ylabel("standardised health index $z_t$")
        ax = axes[1, j]
        lp = log_mixture_path(e["X"][BASE:], e["mu"], e["lams"])
        ax.plot(cyc[BASE:], lp, lw=0.8, color="C0")
        ax.axhline(np.log(1 / 0.01), color="C1", lw=0.8, ls="-.", label=r"$\alpha=0.01$")
        ax.axvline(ws, color="C3", lw=0.8, ls="--")
        ax.set_xlabel("cycle")
        if j == 0:
            ax.set_ylabel(r"$\log W_t$ (mixture)")
            ax.legend(frameon=False, fontsize=8, loc="upper left")
    save_fig(fig, "fig_e6_cmapss.pdf")
    print(f"E6 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
