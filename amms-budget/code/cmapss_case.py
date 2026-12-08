"""E6: NASA C-MAPSS case study, FD001 and FD003 (run-to-failure turbofan engines), DESIGN 7.4 (v3).

Usage:
    python code/cmapss_case.py --download     # fetch train_FD001.txt and train_FD003.txt into data/
    python code/cmapss_case.py                # run the case study (needs the downloaded files)

The data files are not redistributed; amms-budget/data/ is git-ignored.

Steps (v3):
 1. Sensor selection and signs use ONLY the estimation engines (1-50) of each subset. A candidate
    sensor is kept if its trend sign (slope on cycle over the last 100 cycles) agrees across at least
    90% of estimation engines in BOTH subsets, with the same majority sign in both. The majority sign
    is applied (flipped if negative) so that every kept sensor rises with degradation.
 2. Health index: robust per-engine standardisation with the first 30 cycles; h = mean of the
    standardised kept sensors, re-standardised by its own robust baseline; X = min(max(z,0)/6,1).
    Healthy mean mu_e = mu0(6) + max(0, baseline excess + 2 se). Monitoring from cycle 31 with the
    start-time monitor (R = 90, restart after each alarm); bets geometric(0.05, 0.9/mu_e), 12 values.
 3. Theoretical gamma/kappa (estimation engines, RUL <= 100 windows) for reference.
 4. Empirical calibration of the delay model on the SAME window definition used for evaluation: for
    estimation engines, a fresh start-time monitor started at the RUL = 150 window start, alpha in
    {1e-1, 1e-2, 1e-3, 1e-4}; delay = first alarm epoch + 1 in the window. Censored runs (no alarm
    before the end) carry the remaining window length as a LOWER BOUND (labelled). OLS fit
    delay = b0 + b1 log(1/alpha) gives gamma_eff = 1/b1 and kappa_eff = b0 / b1.
 5. Evaluation engines 51-100 of each subset: allocation with a_i = cD_i / gamma_eff (budget A = 1
    per subset). Early alarms (RUL > H_r) are false inspections; they are reported per engine. The
    null bound does not hold in the RUL > 150 region (the engine is not healthy there), so these
    counts are a property of the assumption, not a Ville violation.

Criticality classes by engine id mod 3 with cF = (5000, 3000, 1500), cD = (2000, 800, 300) per cycle.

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
from alloc import (solve_allocation, uniform, risk_weighted_mix, risk_prop, cost_prop,  # noqa: E402
                   optimal_shrunk)
from eproc import (mu0, bet_grid, score, kappa_restart, eta_null,  # noqa: E402
                   restart_alarm_matrix_R, start_logW_rows, first_hits, delay_bound)

import matplotlib.pyplot as plt  # noqa: E402

BASE_URL = ("https://raw.githubusercontent.com/hankroark/Turbofan-Engine-Degradation/"
            "master/CMAPSSData/")
SUBSETS = ["FD001", "FD003"]
CANDIDATES = [2, 3, 4, 7, 8, 11, 12, 13, 15, 17, 20, 21]
TREND_LAST = 100
AGREE_MIN = 0.9
BASE = 30
C_SCORE = 6.0
R_START = 90
HEALTHY_RULS = [150, 125, 200]           # primary 150
GAMMA_RUL = 100
CRIT_CF = np.array([5000.0, 3000.0, 1500.0])
CRIT_CD = np.array([2000.0, 800.0, 300.0])
CAL_ALPHAS = [1e-1, 1e-2, 1e-3, 1e-4]
SEED = 606
N_BETS = 12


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


def group_rows(data):
    units = data[:, 0].astype(int)
    out = {}
    for u in np.unique(units):
        rows = data[units == u]
        out[int(u)] = rows[np.argsort(rows[:, 1])]
    return out


def select_signs(groups_by_subset):
    """Sensor set and signs from estimation engines (1-50) of both subsets only."""
    table = {}
    kept = {}
    for s in CANDIDATES:
        col = 4 + s
        per_sub = {}
        for name, groups in groups_by_subset.items():
            slopes = []
            for u in range(1, 51):
                rows = groups[u]
                tail = rows[-TREND_LAST:]
                x = tail[:, 1]
                y = tail[:, col]
                xc = x - x.mean()
                slopes.append(float(np.sum(xc * (y - y.mean())) / np.sum(xc ** 2)))
            slopes = np.array(slopes)
            frac_pos = float(np.mean(slopes > 0))
            majority = 1 if frac_pos >= 0.5 else -1
            agree = max(frac_pos, 1.0 - frac_pos)
            per_sub[name] = {"frac_positive": frac_pos, "majority_sign": majority,
                             "agreement": agree}
        signs = {per_sub[n]["majority_sign"] for n in per_sub}
        keep = all(per_sub[n]["agreement"] >= AGREE_MIN for n in per_sub) and len(signs) == 1
        if keep:
            kept[s] = signs.pop()
        table[str(s)] = {"per_subset": per_sub, "kept": bool(keep),
                         "applied_sign": kept.get(s)}
    return kept, table


def engine_series(rows, sensors, signs):
    """Score X, standardised health index z and cycles for one engine (all cycles)."""
    cols = [4 + s for s in sensors]
    S = rows[:, cols].astype(float) * np.array([signs[s] for s in sensors], dtype=float)[None, :]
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


def build_engines(groups, sensors, signs, m0):
    engines = {}
    for u, rows in groups.items():
        X, z, cyc = engine_series(rows, sensors, signs)
        mu_e = allowance_mu(X, m0)
        last = int(cyc[-1])
        engines[u] = {"X": X, "z": z, "cyc": cyc, "last": last, "mu": mu_e,
                      "lams": bet_grid(mu_e, N_BETS), "life": last, "rul": last - cyc}
    return engines


def window_start(e, hr):
    return max(e["last"] - hr, BASE + 1)


def fresh_window_delays(e, alphas, hr):
    """Delay of a fresh start-time monitor started at the window start (cycles).

    Returns (delays, censored, lower_bounds): delays uses the first alarm + 1 for uncensored runs and
    the remaining window length as a LOWER BOUND for censored runs (flagged in `censored`).
    """
    ws = window_start(e, hr)
    xw = e["X"][ws - 1:e["last"]]
    lw = start_logW_rows(xw[None, :], e["mu"], e["lams"], R_START)[0]
    levels = np.array([-np.log(a) for a in alphas])
    first = first_hits(np.repeat(lw[None, :], len(alphas), axis=0), levels)
    cens = first < 0
    delays = np.where(cens, xw.size, first + 1).astype(float)
    return delays, cens, np.full(len(alphas), xw.size, dtype=float)


def theoretical_gamma_kappa(engines, ids):
    """Reference gamma/kappa from RUL <= 100 windows (theoretical, Lemma 2 form)."""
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


def calibrate_delay_model(engines, ids):
    """Least-squares fit of delay = b0 + b1 log(1/alpha) on estimation engines, window definition
    used for evaluation. Censored delays enter as their remaining-window lower bounds (counted)."""
    xs, ys, cens_n, rows = [], [], 0, []
    for u in ids:
        e = engines[u]
        delays, cens, _ = fresh_window_delays(e, CAL_ALPHAS, HEALTHY_RULS[0])
        for j, a in enumerate(CAL_ALPHAS):
            xs.append(np.log(1.0 / a))
            ys.append(delays[j])
            cens_n += int(cens[j])
            rows.append({"unit": u, "alpha": a, "delay": float(delays[j]), "censored": bool(cens[j])})
    xs = np.array(xs)
    ys = np.array(ys)
    b1, b0 = np.polyfit(xs, ys, 1)
    gamma_eff = float(1.0 / b1) if b1 > 0 else float("nan")
    kappa_eff = float(b0 * gamma_eff) if b1 > 0 else float("nan")
    means = {a: float(np.mean([r["delay"] for r in rows if r["alpha"] == a])) for a in CAL_ALPHAS}
    return {"gamma_eff": gamma_eff, "kappa_eff": kappa_eff, "b0_intercept": float(b0),
            "b1_slope": float(b1), "n_points": int(ys.size), "censored_points": int(cens_n),
            "censored_points_fraction": float(cens_n / ys.size),
            "censored_lower_bound_used_in_fit": True,
            "mean_delay_by_alpha_estimation_engines": {str(a): means[a] for a in CAL_ALPHAS},
            "rows": rows}


def evaluate_subset(name, engines, theo, cal):
    eval_ids = list(range(51, 101))
    cls_idx = np.array([u % 3 for u in eval_ids])
    cF = CRIT_CF[cls_idx]
    cD = CRIT_CD[cls_idx]
    gam_eff, kap_eff = cal["gamma_eff"], cal["kappa_eff"]
    if not (np.isfinite(gam_eff) and gam_eff > 0):
        raise SystemExit(f"{name}: calibrated gamma_eff is not positive; no allocation possible")
    # Fault probability in the monitored window: every evaluation engine fails inside its window
    # (the window ends at failure), so pi_i = 1 and the risk-based splits are uniform by construction.
    n_e = len(eval_ids)
    a = cD / gam_eff                                    # a_i = cD_i pi_i / gamma_eff with pi_i = 1
    lo_b, hi_b = np.full(n_e, 1e-8), np.full(n_e, 0.5)
    opt, _ = solve_allocation(a, cF, 1.0, lo_b, hi_b)
    uni = uniform(n_e, 1.0)
    pi_one = np.ones(n_e)
    policies = {
        "uniform": uni,
        "risk_weighted_mix(0.8)": risk_weighted_mix(0.8, pi_one, 1.0),
        "risk_prop": risk_prop(pi_one, 1.0),
        "cost_prop": cost_prop(cD, pi_one, 1.0),
        "optimal": opt,
        "optimal_shrunk(0.5)": optimal_shrunk(a, cF, 1.0, 0.5, lo_b, hi_b),
    }
    for pol_name, al in policies.items():
        assert al.min() > 0 and al.max() <= 0.5 + 1e-12 and al.sum() <= 1.0 + 1e-7, pol_name

    alarms = {pol: [] for pol in policies}
    for pol, alloc in policies.items():
        for k, u in enumerate(eval_ids):
            e = engines[u]
            alarms[pol].append(restart_alarm_matrix_R(e["X"][None, BASE:], e["mu"], alloc[k],
                                                      e["lams"], R=R_START)[0])

    sens = {}
    early = {}
    for hr in HEALTHY_RULS:
        sens[hr] = {}
        for pol, alloc in policies.items():
            FA_tot, det, delays, cost, fa_eng = 0, 0, [], 0.0, 0
            per_eng = []
            for k, u in enumerate(eval_ids):
                e = engines[u]
                al = alarms[pol][k]
                cyc = e["cyc"][BASE:]
                ws = window_start(e, hr)
                pre = cyc < ws
                FA = int(np.sum(al & pre))
                post = al & ~pre
                if post.any():
                    c_a = int(cyc[np.argmax(post)])
                    delay = c_a - ws + 1
                    detected = True
                    delays.append(delay)
                else:
                    delay = e["last"] - ws + 1          # censored: remaining window, lower bound
                    detected = False
                FA_tot += FA
                fa_eng += int(FA > 0)
                det += int(detected)
                cost += float(cF[k] * FA + cD[k] * delay)
                per_eng.append({"unit": u, "alpha": float(alloc[k]), "early_alarms_RUL_gt_H": FA,
                                "detected": detected, "delay_cycles": int(delay),
                                "delay_is_censored_lower_bound": not detected,
                                "window_start_cycle": int(ws), "life": e["life"]})
                if hr == HEALTHY_RULS[0] and pol == "uniform":
                    early[u] = FA
            d = np.array(delays, dtype=float)
            sens[hr][pol] = {
                "early_alarm_total": FA_tot, "engines_with_early_alarm": fa_eng,
                "detected_in_window": det, "undetected_in_window_censored": len(eval_ids) - det,
                "mean_delay_cycles_detected": float(d.mean()) if d.size else None,
                "median_delay_cycles_detected": float(np.median(d)) if d.size else None,
                "total_cost_usd_censored_lower_bound": cost,
                "per_engine": per_eng if hr == HEALTHY_RULS[0] else None,
            }
    model_pred = float(np.sum(cF * uni + cD * (np.log(1 / uni) + kap_eff) / gam_eff)
                       - np.sum(cF * opt + cD * (np.log(1 / opt) + kap_eff) / gam_eff))
    real = (sens[HEALTHY_RULS[0]]["uniform"]["total_cost_usd_censored_lower_bound"]
            - sens[HEALTHY_RULS[0]]["optimal"]["total_cost_usd_censored_lower_bound"])

    # evaluation delays on the calibration window definition, with both bound versions
    per_alpha = {a_: {"delays": [], "cens": 0} for a_ in CAL_ALPHAS}
    for u in eval_ids:
        dl, cn, _ = fresh_window_delays(engines[u], CAL_ALPHAS, HEALTHY_RULS[0])
        for j, a_ in enumerate(CAL_ALPHAS):
            per_alpha[a_]["delays"].append(dl[j])
            per_alpha[a_]["cens"] += int(cn[j])
    rows = []
    for a_ in CAL_ALPHAS:
        d = np.array(per_alpha[a_]["delays"], dtype=float)
        bound_th = float(delay_bound(a_, theo["gamma"], theo["kappa"]))
        bound_eff = float(delay_bound(a_, gam_eff, kap_eff))
        rows.append({"alpha": a_, "log_inv_alpha": float(np.log(1 / a_)),
                     "mean_delay_cycles": float(d.mean()), "median_delay_cycles": float(np.median(d)),
                     "censored_engines": per_alpha[a_]["cens"],
                     "mean_delay_is_lower_bound_due_to_censoring": per_alpha[a_]["cens"] > 0,
                     "bound_theoretical_cycles": bound_th,
                     "mean_over_bound_theoretical": float(d.mean() / bound_th),
                     "bound_fitted_cycles": bound_eff,
                     "mean_over_bound_fitted": float(d.mean() / bound_eff)})
    x = np.array([r["log_inv_alpha"] for r in rows])
    y = np.array([r["mean_delay_cycles"] for r in rows])
    slope = float(np.polyfit(x, y, 1)[0])
    early_list = {str(u): early[u] for u in eval_ids}
    notes = ("Early alarms (RUL > 150) are false inspections relative to the assumed healthy region. "
             "The null (Ville) bound does not hold there: these engines are not healthy in that region. "
             "Reported per engine; not interpreted as violations of the null guarantee.")
    return {
        "subset": name,
        "engines_evaluated": len(eval_ids),
        "gamma_theoretical": theo["gamma"], "kappa_theoretical": theo["kappa"],
        "inv_gamma_theoretical": 1.0 / theo["gamma"],
        "gamma_eff": gam_eff, "kappa_eff": kap_eff, "inv_gamma_eff": 1.0 / gam_eff,
        "delay_model_calibration": {k: v for k, v in cal.items() if k != "rows"},
        "allocation": {"alpha_uniform": 1.0 / len(eval_ids),
                       "optimal_alpha_min": float(opt.min()), "optimal_alpha_max": float(opt.max()),
                       "optimal_alpha_sum": float(opt.sum()),
                       "a_definition": "a_i = cD_i / gamma_eff (pi_i = 1 in the monitored window)",
                       "policy_alpha_sum": {k: float(v.sum()) for k, v in policies.items()},
                       "policy_alpha_min": {k: float(v.min()) for k, v in policies.items()},
                       "policy_alpha_max": {k: float(v.max()) for k, v in policies.items()},
                       "risk_pi_note": ("pi_i = 1 for all evaluation engines, so risk_weighted_mix(0.8) and "
                                        "risk_prop coincide with uniform by construction")},
        "healthy_window_sensitivity": {str(hr): sens[hr] for hr in HEALTHY_RULS},
        "early_alarms_per_engine_uniform_primary": early_list,
        "early_alarm_notes": notes,
        "model_predicted_gain_optimal_vs_uniform_usd": model_pred,
        "realised_cost_gain_uniform_minus_optimal_usd": float(real),
        "delay_vs_log_inv_alpha_evaluation": rows,
        "fitted_slope_delay_vs_log_inv_alpha": slope,
        "slope_over_inv_gamma_eff": float(slope * gam_eff),
        "slope_over_inv_gamma_theoretical": float(slope / (1.0 / theo["gamma"])),
    }


FIG_ENGINES = (51, 52, 53)          # evaluation engines shown in panels (a) and (b), subset FD001


def figure(engines_by_subset, results_by_subset):
    """Three panels: (a) health index z_t of three FD001 evaluation engines with the window start;
    (b) log-evidence log W^R_t of the same engines (start-time monitor from cycle 31) with each
    engine's optimal alarm threshold log(1/alpha_i) and its first crossing; (c) mean delay of the
    evaluation engines versus log(1/alpha) for FD001 and FD003 with the calibrated delay model
    b0 + b1 log(1/alpha) and the theoretical bound (log(1/alpha) + kappa)/gamma."""
    setup_style()
    fig = plt.figure(figsize=(7.0, 5.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.55, wspace=0.42)
    ax_a = fig.add_subplot(gs[0, 0:2])
    ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, :])
    fe = engines_by_subset["FD001"]
    rp = results_by_subset["FD001"]
    opt_alpha = {r["unit"]: r["alpha"] for r in
                 rp["healthy_window_sensitivity"][str(HEALTHY_RULS[0])]["optimal"]["per_engine"]}
    colours = ["C0", "C1", "C2"]
    ws_first = None
    for j, u in enumerate(FIG_ENGINES):
        e = fe[u]
        ws = window_start(e, HEALTHY_RULS[0])
        ws_first = ws if ws_first is None else ws_first
        ax_a.plot(e["cyc"], e["z"], lw=0.8, color=colours[j], label=f"engine {u} (life {e['last']})")
        ax_a.axvline(ws, color=colours[j], lw=0.6, ls=":")
        lw = start_logW_rows(e["X"][BASE:][None, :], e["mu"], e["lams"], R_START)[0]
        ax_b.plot(e["cyc"][BASE:], lw, lw=0.8, color=colours[j])
        thr = -np.log(opt_alpha[u])
        ax_b.axhline(thr, color=colours[j], lw=0.7, ls="--")
        first = first_hits(lw[None, :], thr)[0]
        if first >= 0:
            ax_b.plot([e["cyc"][BASE + first]], [lw[first]], "o", ms=3, color=colours[j])
    ax_a.set_xlabel("cycle")
    ax_a.set_ylabel("health index $z_t$")
    ax_a.set_title("(a) health index, FD001 evaluation engines (dotted: window start)")
    ax_a.legend(frameon=False, fontsize=8, loc="upper left")
    ax_b.set_xlabel("cycle")
    ax_b.set_ylabel(r"$\log W^R_t$")
    ax_b.set_title("(b) evidence and threshold")
    ax_c.set_title("(c) mean delay versus $\\log(1/\\alpha)$ (evaluation engines)")
    colours_sub = {"FD001": "C0", "FD003": "C3"}
    xs_line = np.linspace(np.log(1 / 1e-4) - 0.2, np.log(1 / 1e-1) + 0.2, 100)
    for name in SUBSETS:
        res = results_by_subset[name]
        rows = res["delay_vs_log_inv_alpha_evaluation"]
        x = np.array([r["log_inv_alpha"] for r in rows])
        y = np.array([r["mean_delay_cycles"] for r in rows])
        cal = res["delay_model_calibration"]
        c = colours_sub[name]
        ax_c.plot(x, y, "o", ms=4, color=c, label=f"{name}: evaluation engines")
        ax_c.plot(xs_line, cal["b0_intercept"] + cal["b1_slope"] * xs_line, "-", lw=1.0, color=c,
                  label=f"{name}: calibrated $b_0 + b_1\\log(1/\\alpha)$")
        th = res["theoretical_estimation"]
        bound = (xs_line + th["kappa"]) / th["gamma"]
        ax_c.plot(xs_line, bound, ":", lw=1.1, color=c,
                  label=f"{name}: theoretical bound (Lemma 2)")
    ax_c.set_xlabel(r"$\log(1/\alpha)$")
    ax_c.set_ylabel("mean delay (cycles)")
    ax_c.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    save_fig(fig, "fig_e6_cmapss.pdf", layout=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        download()
        return
    t0 = time.time()
    m0 = mu0(C_SCORE)
    raw = {name: group_rows(load(name)) for name in SUBSETS}
    kept, sign_table = select_signs(raw)
    sensors = sorted(kept)
    print(f"kept sensors (common sign, estimation engines only): {[(s, kept[s]) for s in sensors]}",
          flush=True)
    if not sensors:
        raise SystemExit("no sensor passed the 90% agreement rule")
    subsets_out, engines_by_subset = {}, {}
    for name in SUBSETS:
        engines = build_engines(raw[name], sensors, kept, m0)
        assert len(engines) == 100, len(engines)
        theo = theoretical_gamma_kappa(engines, range(1, 51))
        cal = calibrate_delay_model(engines, range(1, 51))
        print(f"{name}: theoretical gamma={theo['gamma']:.4f} kappa={theo['kappa']:.2f}; "
              f"calibrated gamma_eff={cal['gamma_eff']:.4f} kappa_eff={cal['kappa_eff']:.2f} "
              f"(censored points {cal['censored_points']}/{cal['n_points']})", flush=True)
        res = evaluate_subset(name, engines, theo, cal)
        life = np.array([engines[u]["life"] for u in range(1, 101)])
        res["data"] = {"file": f"train_{name}.txt (not redistributed)",
                       "url": BASE_URL + f"train_{name}.txt", "engines": 100,
                       "life_min": int(life.min()), "life_max": int(life.max()),
                       "engines_life_le_180": int(np.sum(life <= 180))}
        res["theoretical_estimation"] = theo
        for pol in res["healthy_window_sensitivity"][str(HEALTHY_RULS[0])]:
            v = res["healthy_window_sensitivity"][str(HEALTHY_RULS[0])][pol]
            print(f"  {pol} H_r=150: early alarms {v['early_alarm_total']} "
                  f"(engines {v['engines_with_early_alarm']}), detected {v['detected_in_window']}/50, "
                  f"mean delay {v['mean_delay_cycles_detected']}", flush=True)
        for r in res["delay_vs_log_inv_alpha_evaluation"]:
            print(f"  alpha={r['alpha']:g}: mean delay {r['mean_delay_cycles']:.1f} "
                  f"(cens {r['censored_engines']}), bound theo {r['bound_theoretical_cycles']:.1f}, "
                  f"fitted {r['bound_fitted_cycles']:.1f}", flush=True)
        subsets_out[name] = res
        engines_by_subset[name] = engines
    figure(engines_by_subset, subsets_out)
    out = {
        "experiment": "E6 C-MAPSS FD001 and FD003 case study (v3: data-driven sensor signs, calibrated delay model)",
        "score": {"c": C_SCORE, "mu0": m0, "X": "min(max(z,0)/6,1)"},
        "start_time_R_cycles": R_START,
        "sensor_selection": {"candidates": CANDIDATES, "trend_window_cycles": TREND_LAST,
                             "agreement_min": AGREE_MIN, "estimation_engines": "1-50 of each subset",
                             "kept_sensors_with_common_sign": {str(s): kept[s] for s in sensors},
                             "table": sign_table},
        "baseline_cycles": BASE, "monitoring_start_cycle": BASE + 1,
        "primary_healthy_rul": HEALTHY_RULS[0], "sensitivity_healthy_rul": HEALTHY_RULS[1:],
        "split": "engines 1-50 of each subset estimate (signs, gamma, delay model); 51-100 evaluate",
        "calibration_alphas": CAL_ALPHAS,
        "censoring_note": ("censored delays carry the remaining window length as a LOWER BOUND; "
                           "counts are reported; fits and costs use the lower bound"),
        "criticality_classes": {"id_mod_3": {"0": {"cF": 5000, "cD": 2000},
                                             "1": {"cF": 3000, "cD": 800},
                                             "2": {"cF": 1500, "cD": 300}}},
        "budget_A_per_subset": 1.0,
        "bound_note": ("theoretical bound: (log(1/alpha) + kappa_theoretical) / gamma_theoretical; "
                       "fitted bound uses gamma_eff, kappa_eff. The Lemma 2 form is an empirical "
                       "calibration target for gradual degradation; mean_over_bound > 1 shows where it "
                       "fails."),
        "subsets": subsets_out,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e6_cmapss.json")
    print(f"E6 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
