"""Appendix (DESIGN 8.1): horizon-calibrated charts and the single-start ablation on the E2 fleets.

Shewhart and CUSUM charts are context only: a chart calibrated for one year (or for the 5-year
horizon) has its error guarantee tied to that calibration horizon, whereas the start-time e-process
keeps its lifetime guarantee. This script keeps the chart code and results of the previous revision
(revision v3, section 7.2) on the same fleets (SEED0 = 1000, 1000 replications, same A list) and the
CUSUM branch of the E3 robustness analysis.

Outputs: results/appendix_charts.json, figures/fig_appendix_charts.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from alloc import solve_allocation  # noqa: E402
from eproc import score  # noqa: E402
import fleet as F  # noqa: E402
from fleet import (make_fleet, fleet_Z, class_table, detection_metrics, shewhart_threshold,  # noqa: E402
                   cusum_alarm_matrix, cusum_calibrate, cusum_horizon_table, cusum_h_for_alpha,
                   model_cost, run_eprocess_alarms, N_ASSETS, H, CLS, DELTA, CLASS_NAMES, R_START)
from eproc import start_logW_rows  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

REPS = 1000
CHUNK = 100
SEED0 = 1000
A_LIST = [0.25, 0.5, 1.0, 2.0, 4.0]
RHO = F.RHO
POLICY_LABEL = {
    "shewhart_1y": "Shewhart, 1-yr calibrated",
    "cusum_1y": "CUSUM, 1-yr calibrated",
    "cusum_h_uniform": "CUSUM, horizon-calibrated, uniform",
    "cusum_h_thm1": "CUSUM, horizon-calibrated, Thm 1",
    "ep_single_uniform": "e-process single start, uniform",
    "ep_single_optimal": "e-process single start, optimal",
}
POLICIES = list(POLICY_LABEL.keys())
ALPHA_GRID_MIN = 1e-4


def alloc_sets(fl, A, ct):
    """Per-asset budgets: e-process single start (gamma) and CUSUM (KL) Theorem 1 allocations."""
    N = N_ASSETS
    pi, cF, cD = fl["pi"], fl["cF"], fl["cD"]
    gam = ct["gamma"][fl["cls"]]
    kl = ct["kl"][fl["cls"]]
    lo, hi = np.full(N, 1e-8), np.full(N, 0.5)
    ep_opt, _ = solve_allocation(cD * pi / gam, cF, A, lo, hi)
    cu_opt, _ = solve_allocation(cD * pi / kl, cF, A, lo, hi)
    uni = np.full(N, A / N)
    return {"uniform": uni, "ep_opt": ep_opt, "cu_opt": cu_opt}


def model_J_ep(fl, alpha, ct, key="kappa"):
    gam = ct["gamma"][fl["cls"]]
    kap = ct[key][fl["cls"]]
    return float(np.sum(model_cost(alpha, fl["cF"], fl["cD"], fl["pi"], gam, kap)))


def model_J_cu(fl, alpha, ct):
    kl = ct["kl"][fl["cls"]]
    kap = ct["kappa_cusum"][fl["cls"]]
    return float(np.sum(model_cost(alpha, fl["cF"], fl["cD"], fl["pi"], kl, kap)))


def h_rows(tables, alpha_rows, cls_rows):
    h = np.empty(alpha_rows.shape[0])
    for c in range(F.N_CLASSES):
        m = cls_rows == c
        if m.any():
            h[m] = cusum_h_for_alpha(tables[c], alpha_rows[m])
    return h


def run_chunk(r0, r1, ct, cus1y_h, cus_tabs):
    fleets = [make_fleet(SEED0 + r, rho=RHO) for r in range(r0, r1)]
    R = len(fleets)
    Z = np.stack([fleet_Z(fl) for fl in fleets])
    Zf = Z.reshape(R * N_ASSETS, H)
    Xf = score(Zf)
    cat = lambda key: np.concatenate([fl[key] for fl in fleets])
    f_f = cat("f")
    cls_f = np.tile(CLS, R)
    cDm, en, cFm, co2 = cat("cD_money"), cat("energy"), cat("cF_money"), cat("co2F")
    lw_single = start_logW_rows(Xf, ct["mu0"], ct["lams"], None)
    out = {}
    for A in A_LIST:
        sets = [alloc_sets(fl, A, ct) for fl in fleets]
        cu_uni = np.full(R * N_ASSETS, A / N_ASSETS)
        ep_uni = cu_uni
        ep_opt = np.stack([s["ep_opt"] for s in sets]).reshape(-1)
        cu_opt = np.stack([s["cu_opt"] for s in sets]).reshape(-1)
        dets = {}
        dets["ep_single_uniform"] = run_eprocess_alarms(Xf, ct["mu0"], ep_uni, ct["lams"], R=None,
                                                        logW0=lw_single, stop_at=f_f)
        dets["ep_single_optimal"] = run_eprocess_alarms(Xf, ct["mu0"], ep_opt, ct["lams"], R=None,
                                                        logW0=lw_single, stop_at=f_f)
        k_row = DELTA[cls_f] / 2.0
        dets["shewhart_1y"] = Zf > shewhart_threshold(A)
        dets["cusum_1y"] = cusum_alarm_matrix(Zf, k_row, cus1y_h[A][cls_f])
        dets["cusum_h_uniform"] = cusum_alarm_matrix(Zf, k_row, h_rows(cus_tabs, cu_uni, cls_f))
        dets["cusum_h_thm1"] = cusum_alarm_matrix(Zf, k_row, h_rows(cus_tabs, cu_opt, cls_f))
        for pol in POLICIES:
            m = detection_metrics(dets[pol], f_f, cDm, en, cFm, co2, RHO)
            agg = {}
            for key in ["FA", "money", "co2", "total", "delay", "det", "undet", "faulted"]:
                agg[key] = m[key].reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["delay_det"] = (m["delay"] * m["det"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["FA_nofault"] = (m["FA"] * ~m["faulted"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            if pol.startswith("ep_single"):
                key_a = "uniform" if pol.endswith("uniform") else "ep_opt"
                J = [model_J_ep(fl, s[key_a], ct, key="kappa_single") for fl, s in zip(fleets, sets)]
            elif pol.startswith("cusum_h"):
                key_a = "uniform" if pol.endswith("uniform") else "cu_opt"
                J = [model_J_cu(fl, s[key_a], ct) for fl, s in zip(fleets, sets)]
            else:
                J = [np.nan] * R
            agg["J_model"] = np.asarray(J, dtype=float)
            out.setdefault((A, pol), []).append(agg)
        print(f"  A={A} done", flush=True)
    return out


def _cat(parts):
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def ci(x):
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return None
    return {"mean": float(np.nanmean(x)), "sd": float(np.nanstd(x, ddof=1)),
            "p2_5": float(np.nanpercentile(x, 2.5)), "p97_5": float(np.nanpercentile(x, 97.5))}


def summarise(agg):
    det_sum = agg["det"].sum()
    return {
        "false_alarms_fleet": ci(agg["FA"]),
        "false_alarms_nofault_assets": ci(agg["FA_nofault"]),
        "detection_rate": float(det_sum / max(agg["faulted"].sum(), 1)),
        "mean_delay_days_detected": float(agg["delay_det"].sum() / max(det_sum, 1)),
        "undetected_faulted": ci(agg["undet"]),
        "money_usd": ci(agg["money"]),
        "co2_kg": ci(agg["co2"]),
        "total_cost": ci(agg["total"]),
        "model_J_bound": ci(agg["J_model"]),
        "prob_any_false_alarm_in_fleet": float(np.mean(agg["FA"] > 0)),
    }


def run_appendix(ct):
    t0 = time.time()
    cus1y, cus1y_check = {}, {}
    for A in A_LIST:
        hs, checks = [], []
        for c in range(F.N_CLASSES):
            h, achieved = cusum_calibrate(DELTA[c] / 2.0, A / N_ASSETS, seed=500 + 100 * c + int(1000 * A))
            hs.append(h)
            checks.append({"class": CLASS_NAMES[c], "h": h, "achieved_rate_check": achieved})
        cus1y[A] = np.array(hs)
        cus1y_check[str(A)] = checks
    print("1-yr CUSUM thresholds calibrated", flush=True)
    tabs = [cusum_horizon_table(DELTA[c] / 2.0, n=600000, seed=700 + c) for c in range(F.N_CLASSES)]
    print("horizon CUSUM tables calibrated", flush=True)
    parts = {}
    for r0 in range(0, REPS, CHUNK):
        chunk = run_chunk(r0, min(r0 + CHUNK, REPS), ct, cus1y, tabs)
        for key, lst in chunk.items():
            parts.setdefault(key, []).extend(lst)
        print(f"  chunk {min(r0 + CHUNK, REPS)}/{REPS} ({time.time() - t0:.1f}s)", flush=True)
    agg = {key: _cat(lst) for key, lst in parts.items()}
    res = {}
    for A in A_LIST:
        pols = {pol: summarise(agg[(A, pol)]) for pol in POLICIES}
        gains = {}
        for fam, (u_key, o_key) in {"ep_single": ("ep_single_uniform", "ep_single_optimal"),
                                    "cusum_h": ("cusum_h_uniform", "cusum_h_thm1")}.items():
            u, o = agg[(A, u_key)], agg[(A, o_key)]
            gains[fam] = {
                "uniform_policy": u_key, "optimal_policy": o_key,
                "predicted_model_J": ci(u["J_model"] - o["J_model"]),
                "realised_total_cost": ci(u["total"] - o["total"]),
            }
        res[str(A)] = {"budget_A": A, "policies": pols, "gains": gains,
                       "fa_over_budget": {pol: float(pols[pol]["false_alarms_fleet"]["mean"] / A)
                                          for pol in POLICIES}}
        print(f"  A={A}: CUSUM 1-yr FA {pols['cusum_1y']['false_alarms_fleet']['mean']:.2f}, "
              f"Shewhart FA {pols['shewhart_1y']['false_alarms_fleet']['mean']:.2f}", flush=True)
    return res, cus1y_check, tabs


def run_e3_cusum(ct, n_fleets=200, n_draws=20, sigmas=(0.25, 0.5, 1.0)):
    """CUSUM family of E3 (revision v3): Theorem 1 with KL = Delta^2/2 under misestimated Delta, pi, cD."""
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    out = {}
    lo, hi = np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5)
    for si, sig in enumerate(sigmas):
        reg_cu, gain_cu, worse_cu = [], [], []
        for r in range(n_fleets):
            fl = make_fleet(SEED0 + r, rho=RHO)
            cF, cD, pi = fl["cF"], fl["cD"], fl["pi"]
            kl = ct["kl"][fl["cls"]]
            kap_cu = ct["kappa_cusum"][fl["cls"]]
            delta = fl["delta"]
            uni = np.full(N_ASSETS, 1.0 / N_ASSETS)
            opt_cu, _ = solve_allocation(cD * pi / kl, cF, 1.0, lo, hi)
            J_cu_opt = float(np.sum(model_cost(opt_cu, cF, cD, pi, kl, kap_cu)))
            J_cu_uni = float(np.sum(model_cost(uni, cF, cD, pi, kl, kap_cu)))
            rng = np.random.default_rng(9000 + 1000 * si + r)
            for _ in range(n_draws):
                ep_ = np.exp(sig * rng.standard_normal(N_ASSETS))
                ec = np.exp(sig * rng.standard_normal(N_ASSETS))
                ed = np.exp(sig * rng.standard_normal(N_ASSETS))
                p_hat = np.minimum(pi * ep_, 1.0 - 1e-9)
                c_hat = cD * ec
                kl_hat = (delta * ed) ** 2 / 2.0
                al, _ = solve_allocation(c_hat * p_hat / kl_hat, cF, 1.0, lo, hi)
                J_hat = float(np.sum(model_cost(al, cF, cD, pi, kl, kap_cu)))
                reg_cu.append((J_hat - J_cu_opt) / J_cu_opt)
                gain_cu.append(J_cu_uni - J_hat)
                worse_cu.append(J_hat > J_cu_uni)
        reg = np.array(reg_cu)
        out[str(sig)] = {"sigma": sig, "n_fleets": n_fleets, "n_draws_per_fleet": n_draws,
                         "regret_vs_true_optimal_relative": ci(reg),
                         "gain_vs_uniform_usd": ci(np.array(gain_cu)),
                         "share_worse_than_uniform": float(np.mean(worse_cu))}
        print(f"  CUSUM Thm 1 sigma={sig}: regret {100 * reg.mean():.2f}%, worse than uniform "
              f"{100 * np.mean(worse_cu):.1f}%", flush=True)
    return out


def plot_appendix(res):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
    xs = np.array(A_LIST)
    styles = {"shewhart_1y": ("v", ":", "C4"), "cusum_1y": ("x", "-.", "C3"),
              "cusum_h_uniform": ("s", "--", "C1"), "cusum_h_thm1": ("^", "--", "C2"),
              "ep_single_uniform": ("o", "-", "0.5"), "ep_single_optimal": ("d", ":", "0.2")}
    for pol, (mk, ls, col) in styles.items():
        cost = np.array([res[str(A)]["policies"][pol]["total_cost"]["mean"] for A in A_LIST])
        fa = np.array([res[str(A)]["policies"][pol]["false_alarms_fleet"]["mean"] for A in A_LIST])
        axes[0].plot(xs, cost, marker=mk, ls=ls, color=col, ms=3.5, label=POLICY_LABEL[pol])
        axes[1].plot(xs, fa, marker=mk, ls=ls, color=col, ms=3.5)
    axes[1].plot(xs, xs, color="k", lw=0.8, ls="-.")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in A_LIST])
        ax.set_xlabel("fleet budget $A$")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("mean 5-year total cost (USD)")
    axes[0].set_title("(a) total cost")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("mean false alarms per fleet")
    axes[1].set_title("(b) false alarms (dash-dot: $A$)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.33, wspace=0.3)
    save_fig(fig, "fig_appendix_charts.pdf", layout=False)


def main():
    t0 = time.time()
    ct = class_table()
    res, cus1y_check, tabs = run_appendix(ct)
    plot_appendix(res)
    cusum_e3 = run_e3_cusum(ct)
    save_json({
        "experiment": "Appendix: Shewhart and CUSUM (horizon- and 1-year calibrated) and the single-start "
                      "e-process ablation, on the E2 fleets; CUSUM branch of E3 (revision v3, 7.2)",
        "reps": REPS, "A_list": A_LIST, "policies": POLICIES,
        "policy_label": POLICY_LABEL,
        "cusum_1y_calibration": cus1y_check,
        "cusum_horizon_table_note": ("Monte Carlo over 5 years, 600000 runs per class; linear "
                                     "extrapolation in log(1/alpha) beyond alpha = 1e-4"),
        "A": res,
        "E3_cusum_theorem1": cusum_e3,
        "runtime_s": round(time.time() - t0, 1),
    }, "appendix_charts.json")
    print(f"appendix done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
