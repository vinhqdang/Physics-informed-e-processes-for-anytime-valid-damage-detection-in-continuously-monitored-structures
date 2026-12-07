"""E2: fleet allocation with the start-time e-process and detector-agnostic comparators (DESIGN 7.2),
the single-start ablation, E3 robustness and the bi-objective money/CO2 frontier (DESIGN 7.3).

Outputs: results/e2_fleet.json, results/e3_robust.json, figures/fig_e2_cost_fa.pdf,
figures/fig_e2_pareto.pdf.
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
    "ep_start_uniform": "e-process (start-time), uniform",
    "ep_start_optimal": "e-process (start-time), optimal",
    "ep_single_uniform": "e-process single start, uniform (ablation)",
    "ep_single_optimal": "e-process single start, optimal (ablation)",
}
POLICIES = list(POLICY_LABEL.keys())


def alloc_sets(fl, A, ct):
    """Per-asset budgets for the e-process (gamma) and CUSUM (KL) families."""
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


EXTRAP = {"total": 0, "below_grid_cu_thm1": 0, "below_grid_cu_uniform": 0}
ALPHA_GRID_MIN = 1e-4


def run_chunk(r0, r1, ct, cus1y_h, cus_tabs):
    fleets = [make_fleet(SEED0 + r, rho=RHO) for r in range(r0, r1)]
    R = len(fleets)
    Z = np.stack([fleet_Z(fl) for fl in fleets])                  # (R, N, H)
    Zf = Z.reshape(R * N_ASSETS, H)
    Xf = score(Zf)
    cat = lambda key: np.concatenate([fl[key] for fl in fleets])
    f_f = cat("f")
    cls_f = np.tile(CLS, R)
    cDm, en, cFm, co2 = cat("cD_money"), cat("energy"), cat("cF_money"), cat("co2F")
    lw_start = start_logW_rows(Xf, ct["mu0"], ct["lams"], R_START)
    lw_single = start_logW_rows(Xf, ct["mu0"], ct["lams"], None)
    out = {}
    for A in A_LIST:
        sets = [alloc_sets(fl, A, ct) for fl in fleets]
        cu_uni = np.full(R * N_ASSETS, A / N_ASSETS)
        alpha_rows = {
            "ep_uniform": np.full(R * N_ASSETS, A / N_ASSETS),
            "ep_optimal": np.stack([s["ep_opt"] for s in sets]).reshape(-1),
            "cu_thm1": np.stack([s["cu_opt"] for s in sets]).reshape(-1),
        }
        dets = {}
        dets["ep_start_uniform"] = run_eprocess_alarms(Xf, ct["mu0"], alpha_rows["ep_uniform"],
                                                       ct["lams"], R=R_START, logW0=lw_start, stop_at=f_f)
        dets["ep_start_optimal"] = run_eprocess_alarms(Xf, ct["mu0"], alpha_rows["ep_optimal"],
                                                       ct["lams"], R=R_START, logW0=lw_start, stop_at=f_f)
        dets["ep_single_uniform"] = run_eprocess_alarms(Xf, ct["mu0"], alpha_rows["ep_uniform"],
                                                        ct["lams"], R=None, logW0=lw_single, stop_at=f_f)
        dets["ep_single_optimal"] = run_eprocess_alarms(Xf, ct["mu0"], alpha_rows["ep_optimal"],
                                                        ct["lams"], R=None, logW0=lw_single, stop_at=f_f)
        k_row = DELTA[cls_f] / 2.0
        for key_a in ("cu_thm1", "ep_uniform"):
            EXTRAP["total"] += int(alpha_rows[key_a].size)
        EXTRAP["below_grid_cu_thm1"] += int(np.sum(alpha_rows["cu_thm1"] < ALPHA_GRID_MIN))
        EXTRAP["below_grid_cu_uniform"] += int(np.sum(cu_uni < ALPHA_GRID_MIN))
        dets["shewhart_1y"] = Zf > shewhart_threshold(A)
        dets["cusum_1y"] = cusum_alarm_matrix(Zf, k_row, cus1y_h[A][cls_f])
        dets["cusum_h_uniform"] = cusum_alarm_matrix(
            Zf, k_row, h_rows(cus_tabs, cu_uni, cls_f))
        dets["cusum_h_thm1"] = cusum_alarm_matrix(
            Zf, k_row, h_rows(cus_tabs, alpha_rows["cu_thm1"], cls_f))
        for pol in POLICIES:
            m = detection_metrics(dets[pol], f_f, cDm, en, cFm, co2, RHO)
            agg = {}
            for key in ["FA", "money", "co2", "total", "delay", "det", "undet", "faulted"]:
                agg[key] = m[key].reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["delay_det"] = (m["delay"] * m["det"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            for c in range(F.N_CLASSES):
                cm = np.tile(CLS == c, (R, 1))
                agg[f"delay_det_c{c}"] = ((m["delay"] * m["det"]).reshape(R, N_ASSETS) * cm).sum(axis=1)
                agg[f"det_c{c}"] = (m["det"].reshape(R, N_ASSETS) * cm).sum(axis=1).astype(float)
            agg["FA_assets"] = (m["FA"] > 0).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["FA_nofault"] = (m["FA"] * ~m["faulted"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            # model bound per replication for the family of the policy
            if pol.startswith("ep_start"):
                key_a = "ep_uniform" if pol.endswith("uniform") else "ep_optimal"
                J = [model_J_ep(fl, s["uniform"] if key_a == "ep_uniform" else s["ep_opt"], ct)
                     for fl, s in zip(fleets, sets)]
            elif pol.startswith("ep_single"):
                key_a = "ep_uniform" if pol.endswith("uniform") else "ep_optimal"
                J = [model_J_ep(fl, s["uniform"] if key_a == "ep_uniform" else s["ep_opt"], ct,
                                key="kappa_single") for fl, s in zip(fleets, sets)]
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
    fa = agg["FA"]
    return {
        "false_alarms_fleet": ci(fa),
        "false_alarms_nofault_assets": ci(agg["FA_nofault"]),
        "assets_with_false_alarm": ci(agg["FA_assets"]),
        "faulted_assets": ci(agg["faulted"]),
        "detection_rate": float(det_sum / max(agg["faulted"].sum(), 1)),
        "mean_delay_days_detected": float(agg["delay_det"].sum() / max(det_sum, 1)),
        "mean_delay_days_detected_by_class": {
            CLASS_NAMES[c]: float(agg[f"delay_det_c{c}"].sum() / max(agg[f"det_c{c}"].sum(), 1))
            for c in range(F.N_CLASSES)},
        "undetected_faulted": ci(agg["undet"]),
        "money_usd": ci(agg["money"]),
        "co2_kg": ci(agg["co2"]),
        "total_cost": ci(agg["total"]),
        "model_J_bound": ci(agg["J_model"]),
        "prob_any_false_alarm_in_fleet": float(np.mean(fa > 0)),
    }


def run_e2(ct):
    t0 = time.time()
    cus1y = {}
    cus1y_check = {}
    for A in A_LIST:
        hs, checks = [], []
        for c in range(F.N_CLASSES):
            h, achieved = cusum_calibrate(DELTA[c] / 2.0, A / N_ASSETS, seed=500 + 100 * c + int(1000 * A))
            hs.append(h)
            checks.append({"class": CLASS_NAMES[c], "h": h, "achieved_rate_check": achieved})
        cus1y[A] = np.array(hs)
        cus1y_check[str(A)] = checks
    print("1-yr CUSUM thresholds calibrated", flush=True)
    tabs = []
    for c in range(F.N_CLASSES):
        tabs.append(cusum_horizon_table(DELTA[c] / 2.0, n=600000, seed=700 + c))
    print("horizon CUSUM tables calibrated", flush=True)

    parts = {}
    for r0 in range(0, REPS, CHUNK):
        chunk = run_chunk(r0, min(r0 + CHUNK, REPS), ct, cus1y, tabs)
        for key, lst in chunk.items():
            parts.setdefault(key, []).extend(lst)
        print(f"  chunk {min(r0 + CHUNK, REPS)}/{REPS} ({time.time() - t0:.1f}s)", flush=True)
    agg = {key: _cat(lst) for key, lst in parts.items()}

    res = {}
    res["_extrapolation_fraction"] = {
        "horizon_cusum_table_grid_min_alpha": ALPHA_GRID_MIN,
        "fraction_thm1_cusum_alphas_below_grid": EXTRAP["below_grid_cu_thm1"] / max(EXTRAP["total"] / 2, 1),
        "fraction_uniform_cusum_alphas_below_grid": EXTRAP["below_grid_cu_uniform"] / max(EXTRAP["total"] / 2, 1),
        "note": "fractions over all allocated (replication, asset, budget) combinations",
    }
    for A in A_LIST:
        pols = {pol: summarise(agg[(A, pol)]) for pol in POLICIES}
        gains = {}
        for fam, (u_key, o_key) in {"ep_start": ("ep_start_uniform", "ep_start_optimal"),
                                    "ep_single": ("ep_single_uniform", "ep_single_optimal"),
                                    "cusum_h": ("cusum_h_uniform", "cusum_h_thm1")}.items():
            u, o = agg[(A, u_key)], agg[(A, o_key)]
            gains[fam] = {
                "uniform_policy": u_key, "optimal_policy": o_key,
                "predicted_model_J": ci(u["J_model"] - o["J_model"]),
                "realised_total_cost": ci(u["total"] - o["total"]),
                "predicted_over_realised_mean": float(np.mean(u["J_model"] - o["J_model"])
                                                      / np.mean(u["total"] - o["total"])),
            }
        res[str(A)] = {"budget_A": A, "policies": pols, "gains": gains,
                       "fa_over_budget": {pol: float(pols[pol]["false_alarms_fleet"]["mean"] / A)
                                          for pol in POLICIES}}
        print(f"  A={A}: total cost ep-start uniform {pols['ep_start_uniform']['total_cost']['mean']:.0f}, "
              f"optimal {pols['ep_start_optimal']['total_cost']['mean']:.0f}; "
              f"CUSUM-h uniform {pols['cusum_h_uniform']['total_cost']['mean']:.0f}, "
              f"Thm1 {pols['cusum_h_thm1']['total_cost']['mean']:.0f}", flush=True)
    return res, cus1y_check, tabs


def plot_e2(res):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9))
    xs = np.array(A_LIST)
    styles = {"ep_start_uniform": ("o", "-", "C0"), "ep_start_optimal": ("D", "-", "C0"),
              "ep_single_optimal": ("d", ":", "C7"), "cusum_h_uniform": ("s", "--", "C1"),
              "cusum_h_thm1": ("^", "--", "C2"), "cusum_1y": ("x", "-.", "C3"),
              "shewhart_1y": ("v", ":", "C4")}
    lines = {}
    for ax, metric in ((axes[0], "total_cost"), (axes[1], "false_alarms_fleet")):
        for pol, (mk, ls, col) in styles.items():
            if metric == "total_cost":
                m = np.array([res[str(A)]["policies"][pol]["total_cost"]["mean"] for A in A_LIST])
            else:
                m = np.array([res[str(A)]["policies"][pol]["false_alarms_fleet"]["mean"] for A in A_LIST])
            ln, = ax.plot(xs, m, marker=mk, ls=ls, color=col, ms=4, label=POLICY_LABEL[pol])
            lines[pol] = ln
    budget_line, = axes[1].plot(xs, xs, color="k", lw=0.8, ls="-.", label="budget $A$")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in A_LIST])
        ax.set_xlabel("fleet budget $A$ (expected false inspections)")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("mean 5-year total cost (USD)")
    axes[0].set_title("(a) total cost")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("mean realised false alarms per fleet")
    axes[1].set_title("(b) false alarms versus budget")
    handles = [lines[p] for p in styles] + [budget_line]
    labels = [POLICY_LABEL[p] for p in styles] + ["budget $A$"]
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.36, wspace=0.28)
    save_fig(fig, "fig_e2_cost_fa.pdf", layout=False)


def run_frontier(ct, n_fleets=REPS):
    """Bi-objective frontier c(w) = (1-w) M/M0 + w E/E0 (DESIGN 7.3). Model bounds, per fleet
    normalised by the uniform-allocation values M0, E0 of the same fleet; averaged over fleets."""
    ws = np.round(np.linspace(0.0, 1.0, 11), 2)
    fleets = [make_fleet(SEED0 + r, rho=RHO) for r in range(n_fleets)]
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    Mw = np.zeros(ws.size)
    Ew = np.zeros(ws.size)
    Mu = Eu = 0.0
    for fl in fleets:
        cFm, co2, cDm, en, pi = fl["cF_money"], fl["co2F"], fl["cD_money"], fl["energy"], fl["pi"]
        gam = gam_c[fl["cls"]]
        kap = kap_c[fl["cls"]]

        def ME(al):
            logt = np.log(1.0 / al) + kap
            return (np.sum(cFm * al + cDm * pi * logt / gam),
                    np.sum(co2 * al + en * F.GRID * pi * logt / gam))

        uni = np.full(N_ASSETS, 1.0 / N_ASSETS)
        M0, E0 = ME(uni)
        Mu += M0 / n_fleets
        Eu += E0 / n_fleets
        for j, w in enumerate(ws):
            cF_eff = (1 - w) * cFm / M0 + w * co2 / E0
            cD_eff = (1 - w) * cDm / M0 + w * en * F.GRID / E0
            al, _ = solve_allocation(cD_eff * pi / gam, cF_eff, 1.0,
                                     np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5))
            M, E = ME(al)
            Mw[j] += M / n_fleets
            Ew[j] += E / n_fleets
    rho_impl = [float((Mw[j + 1] - Mw[j]) / (Ew[j] - Ew[j + 1])) for j in range(ws.size - 1)]
    rows = []
    for j, w in enumerate(ws):
        rows.append({"w": float(w), "money_usd": float(Mw[j]), "co2_kg": float(Ew[j]),
                     "implied_carbon_price_to_next_w_usd_per_kg":
                     rho_impl[j] if j < ws.size - 1 else None})
    return {"weights": rows, "uniform_money_usd": float(Mu), "uniform_co2_kg": float(Eu),
            "normalisation": "per-fleet M0, E0 at the uniform allocation, averaged over fleets",
            "implied_price_definition": "(M_{w+1}-M_w)/(E_w-E_{w+1}): money increase per kg saved"}


def plot_frontier(fr):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ws = [r["w"] for r in fr["weights"]]
    M = [r["money_usd"] for r in fr["weights"]]
    E = [r["co2_kg"] for r in fr["weights"]]
    ax = axes[0]
    ax.plot(E, M, "o-", ms=4, label="optimal (Thm 1), $w$ = 0 to 1")
    ax.annotate("$w$=0", (E[0], M[0]), textcoords="offset points", xytext=(-14, 8), fontsize=8)
    ax.annotate("$w$=1", (E[-1], M[-1]), textcoords="offset points", xytext=(-14, -14), fontsize=8)
    ax.plot([fr["uniform_co2_kg"]], [fr["uniform_money_usd"]], "s", color="C3", ms=4,
            label="uniform allocation")
    ax.set_xlabel("expected CO$_2$ over horizon (kg)")
    ax.set_ylabel("expected money cost (USD)")
    ax.set_title("(a) money-CO$_2$ frontier")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[1]
    rp = [r["implied_carbon_price_to_next_w_usd_per_kg"] for r in fr["weights"][:-1]]
    ax.step(ws[:-1], rp, where="post", color="C2", lw=1.2)
    ax.plot(ws[:-1], rp, "o", ms=3, color="C2")
    ax.set_xlabel("weight $w$ on CO$_2$")
    ax.set_ylabel("implied carbon price (USD/kg)")
    ax.set_title("(b) implied carbon price")
    save_fig(fig, "fig_e2_pareto.pdf")


def run_e3(ct, n_fleets=200, n_draws=20, sigmas=(0.25, 0.5, 1.0)):
    """Robustness of the plug-in Theorem 1 allocation for both families.

    e-process family: gamma, pi and cD misestimated (lognormal). CUSUM family: Delta (so KL =
    Delta^2/2), pi and cD misestimated. Evaluated under the true parameters with the model bounds.
    """
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    out = {"e_process": {}, "cusum_theorem1": {}}
    lo, hi = np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5)
    for si, sig in enumerate(sigmas):
        reg_ep, gain_ep, worse_ep = [], [], []
        reg_cu, gain_cu, worse_cu = [], [], []
        for r in range(n_fleets):
            fl = make_fleet(SEED0 + r, rho=RHO)
            cF, cD, pi = fl["cF"], fl["cD"], fl["pi"]
            gam = gam_c[fl["cls"]]
            kap = kap_c[fl["cls"]]
            kl = ct["kl"][fl["cls"]]
            kap_cu = ct["kappa_cusum"][fl["cls"]]
            delta = fl["delta"]
            uni = np.full(N_ASSETS, 1.0 / N_ASSETS)
            opt_ep, _ = solve_allocation(cD * pi / gam, cF, 1.0, lo, hi)
            opt_cu, _ = solve_allocation(cD * pi / kl, cF, 1.0, lo, hi)
            J_ep_opt = float(np.sum(model_cost(opt_ep, cF, cD, pi, gam, kap)))
            J_ep_uni = float(np.sum(model_cost(uni, cF, cD, pi, gam, kap)))
            J_cu_opt = float(np.sum(model_cost(opt_cu, cF, cD, pi, kl, kap_cu)))
            J_cu_uni = float(np.sum(model_cost(uni, cF, cD, pi, kl, kap_cu)))
            rng = np.random.default_rng(9000 + 1000 * si + r)
            for _ in range(n_draws):
                eg = np.exp(sig * rng.standard_normal(N_ASSETS))
                ep_ = np.exp(sig * rng.standard_normal(N_ASSETS))
                ec = np.exp(sig * rng.standard_normal(N_ASSETS))
                ed = np.exp(sig * rng.standard_normal(N_ASSETS))
                p_hat = np.minimum(pi * ep_, 1.0 - 1e-9)
                c_hat = cD * ec
                # e-process family
                al, _ = solve_allocation(c_hat * p_hat / (gam * eg), cF, 1.0, lo, hi)
                J_hat = float(np.sum(model_cost(al, cF, cD, pi, gam, kap)))
                reg_ep.append((J_hat - J_ep_opt) / J_ep_opt)
                gain_ep.append(J_ep_uni - J_hat)
                worse_ep.append(J_hat > J_ep_uni)
                # CUSUM Theorem-1 family: Delta misestimated, KL = Delta^2 / 2
                kl_hat = (delta * ed) ** 2 / 2.0
                al, _ = solve_allocation(c_hat * p_hat / kl_hat, cF, 1.0, lo, hi)
                J_hat = float(np.sum(model_cost(al, cF, cD, pi, kl, kap_cu)))
                reg_cu.append((J_hat - J_cu_opt) / J_cu_opt)
                gain_cu.append(J_cu_uni - J_hat)
                worse_cu.append(J_hat > J_cu_uni)
        for key, reg, gain, worse in (("e_process", reg_ep, gain_ep, worse_ep),
                                      ("cusum_theorem1", reg_cu, gain_cu, worse_cu)):
            reg = np.array(reg)
            gain = np.array(gain)
            out[key][str(sig)] = {
                "sigma": sig, "n_fleets": n_fleets, "n_draws_per_fleet": n_draws,
                "regret_vs_true_optimal_relative": ci(reg),
                "gain_vs_uniform_usd": ci(gain),
                "share_worse_than_uniform": float(np.mean(worse)),
            }
            print(f"  {key} sigma={sig}: regret {100 * reg.mean():.2f}%, gain vs uniform "
                  f"{gain.mean():.0f} USD, worse than uniform {100 * np.mean(worse):.1f}%", flush=True)
    return out


def main():
    t0 = time.time()
    ct = class_table()
    print("gamma", np.round(ct["gamma"], 4), "kappa(restart)", np.round(ct["kappa"], 2), flush=True)
    e2, cus1y_check, tabs = run_e2(ct)
    extrap_frac = e2.pop("_extrapolation_fraction")
    e2_out = {
        "experiment": "E2 fleet allocation (start-time e-process; detector-agnostic comparators)",
        "reps": REPS, "n_assets": N_ASSETS, "classes": CLASS_NAMES, "horizon_epochs": H,
        "epochs_per_year": F.EPY, "rho_usd_per_kg": RHO, "grid_kg_per_kwh": F.GRID,
        "start_time": {"R_epochs": R_START, "weights": "pi_k = 1/((k+1)(k+2))"},
        "score": {"c": 3.0, "mu0": ct["mu0"], "lambda_grid": ct["lams"]},
        "class_parameters": {
            "pi_5yr_target": F.PI5, "weibull_shape": F.SHAPE, "delta_shift": DELTA,
            "cF_usd": F.class_costs(RHO)[0], "cD_usd_per_day": F.class_costs(RHO)[1],
            "CO2_mobilisation_kg": F.CO2_F, "energy_kwh_per_day": F.ENERGY,
            "gamma_ep": ct["gamma"], "lam_star": ct["lam_star"],
            "kappa_restart": ct["kappa"], "kappa_single": ct["kappa_single"],
            "eta_null": ct["eta"], "kl_cusum": ct["kl"], "kappa_cusum": ct["kappa_cusum"],
        },
        "cusum_1y_calibration": cus1y_check,
        "cusum_horizon_table_note": ("CUSUM horizon thresholds: Monte Carlo over 5 years, "
                                     "600000 runs per class; linear extrapolation in log(1/alpha) "
                                     "beyond the grid (alpha < 1e-4)"),
        "policy_notes": ("all detectors restart after each alarm (inspection resets the monitor); "
                         "delay counted in epochs (t - f + 1); undetected faulted assets carry H - f"),
        "A": e2,
        "horizon_cusum_extrapolation_usage": extrap_frac,
    }
    plot_e2(e2)
    print("E2 figure written", flush=True)
    fr = run_frontier(ct)
    e2_out["frontier_bi_objective"] = fr
    plot_frontier(fr)
    e2_out["runtime_s"] = round(time.time() - t0, 1)
    save_json(e2_out, "e2_fleet.json")
    print("E2 JSON and frontier written", flush=True)

    t1 = time.time()
    e3 = run_e3(ct)
    save_json({
        "experiment": "E3 robustness: plug-in Theorem 1 allocation under lognormal misestimation",
        "perturbed_inputs": {"e_process": ["gamma", "pi", "cD (money and energy)"],
                             "cusum_theorem1": ["Delta (KL = Delta^2/2)", "pi", "cD"]},
        "n_fleets": 200, "n_draws_per_fleet": 20,
        "evaluation": "expected model cost under true parameters (analytic, no simulation)",
        "sigmas": e3["e_process"],
        "cusum_theorem1_sigmas": e3["cusum_theorem1"],
        "runtime_s": round(time.time() - t1, 1),
    }, "e3_robust.json")
    print(f"E2/E3 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
