"""E2: fleet allocation policies (1000 replications), E3: robustness to misestimated inputs,
and the carbon-price Pareto sweep (Proposition 4).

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
from eproc import score, crossing_times_levels  # noqa: E402
import fleet as F  # noqa: E402
from fleet import (make_fleet, fleet_Z, class_table, detection_metrics, shewhart_threshold,  # noqa: E402
                   cusum_alarm_matrix, cusum_calibrate, model_cost, run_eprocess_alarms,
                   N_ASSETS, H, CLS, DELTA, CLASS_NAMES)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

REPS = 1000
CHUNK = 100
SEED0 = 1000
A_LIST = [0.25, 0.5, 1.0, 2.0, 4.0]
EP_POLICIES = ["uniform", "pi_prop", "cost_prop", "optimal"]
BASE_POLICIES = ["shewhart", "cusum"]
POLICY_LABEL = {"uniform": "uniform", "pi_prop": "pi-proportional", "cost_prop": "cost-proportional",
                "optimal": "optimal (Thm 1)", "shewhart": "Shewhart (1-yr calibrated)",
                "cusum": "CUSUM (1-yr calibrated)"}
RHO_SWEEP = [0.0, 0.05, 0.1, 0.2, 0.5]


def alloc_policies(fl, A, ct):
    N = N_ASSETS
    pi, cF, cD = fl["pi"], fl["cF"], fl["cD"]
    gam = ct["gamma"][fl["cls"]]
    out = {"uniform": np.full(N, A / N),
           "pi_prop": A * pi / pi.sum(),
           "cost_prop": A * cD * pi / np.sum(cD * pi)}
    a = cD * pi / gam
    opt, _ = solve_allocation(a, cF, A, np.full(N, 1e-8), np.full(N, 0.5))
    out["optimal"] = opt
    return out


def fresh_at_fault_delays(Xr, fr, alpha_r, lams, mu):
    """Diagnostic: detection delay when the monitor is freshly started (W = 1) at the fault.

    Xr: (R, H) scores, fr: fault epoch per row (H = none), alpha_r: per-row alarm level.
    Post-fault segment is shifted to start at 0 and padded with the healthy mean (zero increments).
    """
    R, T = Xr.shape
    idx = np.arange(T)[None, :] + fr[:, None]
    valid = idx < T
    gathered = Xr[np.arange(R)[:, None], np.minimum(idx, T - 1)]
    Xs = np.where(valid, gathered, mu)
    first = crossing_times_levels(Xs, mu, -np.log(alpha_r)[None, :], lams)[0]
    det = (first >= 0) & (fr < T)
    delay = np.where(det, first + 1, T - fr)
    return delay, det


def model_J(fl, alpha, ct):
    gam = ct["gamma"][fl["cls"]]
    kap = ct["kappa"][fl["cls"]]
    return float(np.sum(model_cost(alpha, fl["cF"], fl["cD"], fl["pi"], gam, kap)))


def run_chunk(r0, r1, ct, cus_h):
    fleets = [make_fleet(SEED0 + r) for r in range(r0, r1)]
    R = len(fleets)
    Z = np.stack([fleet_Z(fl) for fl in fleets])                  # (R, N, H)
    Zf = Z.reshape(R * N_ASSETS, H)
    Xf = score(Zf)
    cat = lambda key: np.concatenate([fl[key] for fl in fleets])
    f_f = cat("f")
    cls_f = np.tile(CLS, R)
    cDm, en, cFm, co2 = cat("cD_money"), cat("energy"), cat("cF_money"), cat("co2F")
    out = {}
    for A in A_LIST:
        allocs = [alloc_policies(fl, A, ct) for fl in fleets]
        for pol in EP_POLICIES + BASE_POLICIES:
            if pol in EP_POLICIES:
                alpha = np.stack([al[pol] for al in allocs]).reshape(-1)
                alarm = run_eprocess_alarms(Xf, ct["mu0"], alpha, ct["lams"])
                J = np.array([model_J(fl, al[pol], ct) for fl, al in zip(fleets, allocs)])
                alpha_sum = np.array([al[pol].sum() for al in allocs])
            elif pol == "shewhart":
                alarm = Zf > shewhart_threshold(A)
                J, alpha_sum = np.full(R, np.nan), np.full(R, np.nan)
            else:
                h_row = cus_h[A][cls_f]
                k_row = DELTA[cls_f] / 2.0
                alarm = cusum_alarm_matrix(Zf, k_row, h_row)
                J, alpha_sum = np.full(R, np.nan), np.full(R, np.nan)
            if pol in EP_POLICIES and abs(A - 1.0) < 1e-12 and pol in ("uniform", "optimal"):
                dl, dt = fresh_at_fault_delays(Xf, f_f, alpha, ct["lams"], ct["mu0"])
                out.setdefault((A, pol + "_fresh"), []).append(
                    {"delay": dl.astype(float), "det": dt.astype(float),
                     "faulted": (f_f < H).astype(float), "cls": cls_f.astype(float)})
            m = detection_metrics(alarm, f_f, cDm, en, cFm, co2, F.RHO)
            agg = {}
            for key in ["FA", "money", "co2", "total", "delay", "det", "undet", "faulted"]:
                agg[key] = m[key].reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["delay_det"] = (m["delay"] * m["det"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            for c in range(F.N_CLASSES):
                cm = np.tile(CLS == c, (R, 1))
                agg[f"delay_det_c{c}"] = ((m["delay"] * m["det"]).reshape(R, N_ASSETS) * cm).sum(axis=1)
                agg[f"det_c{c}"] = ((m["det"]).reshape(R, N_ASSETS) * cm).sum(axis=1).astype(float)
            agg["FA_assets"] = (m["FA"] > 0).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            nofault = ~m["faulted"]
            agg["FA_nofault"] = (m["FA"] * nofault).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["J_model"] = J
            agg["alpha_sum"] = alpha_sum
            out.setdefault((A, pol), []).append(agg)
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
    res = {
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
        "alpha_sum": ci(agg["alpha_sum"]),
        "prob_any_false_alarm_in_fleet": float(np.mean(fa > 0)),
    }
    return res


def run_e2(ct, cus_h):
    t0 = time.time()
    parts = {}
    for r0 in range(0, REPS, CHUNK):
        chunk = run_chunk(r0, min(r0 + CHUNK, REPS), ct, cus_h)
        for key, lst in chunk.items():
            parts.setdefault(key, []).extend(lst)
        print(f"  chunk {r0 + CHUNK}/{REPS} done ({time.time() - t0:.1f}s)", flush=True)
    agg = {key: _cat(lst) for key, lst in parts.items()}
    diag = {}
    for pol in ("uniform", "optimal"):
        d = agg[(1.0, pol + "_fresh")]
        det = d["det"] > 0
        diag[pol] = {
            "detection_rate": float(det.sum() / max((d["faulted"] > 0).sum(), 1)),
            "mean_delay_days_detected": float(d["delay"][det].mean()),
            "mean_delay_days_detected_by_class": {
                CLASS_NAMES[c]: float(d["delay"][det & (d["cls"] == c)].mean())
                for c in range(F.N_CLASSES)},
            "mean_delay_days_by_class_faulted_incl_censored": {
                CLASS_NAMES[c]: float(d["delay"][(d["faulted"] > 0) & (d["cls"] == c)].mean())
                for c in range(F.N_CLASSES)},
        }
    res = {"_diagnostic_fresh_at_fault_A1": diag}
    for A in A_LIST:
        pols = {pol: summarise(agg[(A, pol)]) for pol in EP_POLICIES + BASE_POLICIES}
        u, o = agg[(A, "uniform")], agg[(A, "optimal")]
        pred = u["J_model"] - o["J_model"]
        real = u["total"] - o["total"]
        res[str(A)] = {
            "budget_A": A,
            "policies": pols,
            "gain_uniform_minus_optimal": {
                "predicted_model_J": ci(pred),
                "realised_total_cost": ci(real),
                "predicted_over_realised_mean": float(np.mean(pred) / np.mean(real))
                if np.mean(real) != 0 else None,
            },
            "fa_ratio_to_budget": {pol: float(pols[pol]["false_alarms_fleet"]["mean"] / A)
                                   for pol in pols},
        }
        print(f"  A={A}: uniform cost {pols['uniform']['total_cost']['mean']:.1f}, "
              f"optimal {pols['optimal']['total_cost']['mean']:.1f}, "
              f"FA opt {pols['optimal']['false_alarms_fleet']['mean']:.3f}", flush=True)
    return res, agg


def plot_e2(res):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5))
    xs = np.array(A_LIST)
    styles = {"uniform": ("o", "-"), "pi_prop": ("s", "--"), "cost_prop": ("^", "--"),
              "optimal": ("D", "-"), "shewhart": ("v", ":"), "cusum": ("x", ":")}
    ax = axes[0]
    for pol in EP_POLICIES + BASE_POLICIES:
        m = np.array([res[str(A)]["policies"][pol]["total_cost"]["mean"] for A in A_LIST])
        mk, ls = styles[pol]
        ax.plot(xs, m, marker=mk, ls=ls, label=POLICY_LABEL[pol], ms=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in A_LIST])
    ax.set_xlabel("fleet budget $A$ (expected false inspections)")
    ax.set_ylabel("mean 5-year total cost (USD)")
    ax.set_title("(a) total cost")
    ax = axes[1]
    for pol in EP_POLICIES + BASE_POLICIES:
        m = np.array([res[str(A)]["policies"][pol]["false_alarms_fleet"]["mean"] for A in A_LIST])
        mk, ls = styles[pol]
        ax.plot(xs, m, marker=mk, ls=ls, label=POLICY_LABEL[pol], ms=4)
    budget_line, = ax.plot(xs, xs, color="k", lw=0.8, ls="-.", label="budget $A$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in A_LIST])
    ax.set_xlabel("fleet budget $A$")
    ax.set_ylabel("mean realised false alarms per fleet")
    ax.set_title("(b) false alarms vs budget")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(budget_line)
    labels.append("budget $A$")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.27, wspace=0.28)
    save_fig(fig, "fig_e2_cost_fa.pdf", layout=False)


def run_pareto(ct, n_fleets=REPS):
    rows = []
    fleets = [make_fleet(SEED0 + r, rho=0.0) for r in range(n_fleets)]
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    for rho in RHO_SWEEP:
        acc = {"optimal": [0.0, 0.0], "uniform": [0.0, 0.0]}
        for fl in fleets:
            cFm, co2, cDm, en = fl["cF_money"], fl["co2F"], fl["cD_money"], fl["energy"]
            cF = cFm + rho * co2
            cD = cDm + rho * en * F.GRID
            gam = gam_c[fl["cls"]]
            kap = kap_c[fl["cls"]]
            a = cD * fl["pi"] / gam
            opt, _ = solve_allocation(a, cF, 1.0, np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5))
            uni = np.full(N_ASSETS, 1.0 / N_ASSETS)
            for name, al in (("optimal", opt), ("uniform", uni)):
                logt = np.log(1.0 / al) + kap
                money = np.sum(cFm * al + cDm * fl["pi"] * logt / gam)
                co2_tot = np.sum(co2 * al + en * F.GRID * fl["pi"] * logt / gam)
                acc[name][0] += money / n_fleets
                acc[name][1] += co2_tot / n_fleets
        rows.append({"rho_usd_per_kg": rho,
                     "optimal_money_usd": acc["optimal"][0], "optimal_co2_kg": acc["optimal"][1],
                     "uniform_money_usd": acc["uniform"][0], "uniform_co2_kg": acc["uniform"][1]})
    return rows


def plot_pareto(rows):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ax = axes[0]
    for name, mk, ls in (("optimal", "D", "-"), ("uniform", "o", "--")):
        x = [r[f"{name}_co2_kg"] for r in rows]
        y = [r[f"{name}_money_usd"] for r in rows]
        ax.plot(x, y, marker=mk, ls=ls, ms=4, label=POLICY_LABEL[name])
    for i, r in enumerate(rows):
        if i in (0, len(rows) - 1):
            ax.annotate(f"$\\rho$={r['rho_usd_per_kg']:g}", (r["optimal_co2_kg"], r["optimal_money_usd"]),
                        textcoords="offset points", xytext=(4, -10), fontsize=8)
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.set_xlabel("expected CO$_2$ over horizon (kg)")
    ax.set_ylabel("expected money cost (USD)")
    ax.set_title("(a) money versus CO$_2$")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax = axes[1]
    rho = [r["rho_usd_per_kg"] for r in rows]
    ax.plot(rho, [r["optimal_money_usd"] for r in rows], "D-", ms=4, label="money, optimal")
    ax.plot(rho, [r["optimal_co2_kg"] for r in rows], "D-", ms=4, color="C2", label="CO$_2$, optimal")
    ax.set_xlabel(r"carbon price $\rho$ (USD/kg)")
    ax.set_ylabel("expected total over horizon")
    ax.set_title(r"(b) sweep over $\rho$ (optimal)")
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "fig_e2_pareto.pdf")


def run_e3(ct, n_fleets=200, n_draws=20, sigmas=(0.25, 0.5, 1.0)):
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    out = {}
    for si, sig in enumerate(sigmas):
        reg_opt, reg_opt_rel, gain_uni, worse_than_uni = [], [], [], []
        for r in range(n_fleets):
            fl = make_fleet(SEED0 + r)
            cF, cD, pi = fl["cF"], fl["cD"], fl["pi"]
            gam = gam_c[fl["cls"]]
            kap = kap_c[fl["cls"]]
            a_true = cD * pi / gam
            opt, _ = solve_allocation(a_true, cF, 1.0, np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5))
            uni = np.full(N_ASSETS, 1.0 / N_ASSETS)
            J_opt = float(np.sum(model_cost(opt, cF, cD, pi, gam, kap)))
            J_uni = float(np.sum(model_cost(uni, cF, cD, pi, gam, kap)))
            rng = np.random.default_rng(9000 + 1000 * si + r)
            for _ in range(n_draws):
                g_hat = gam * np.exp(sig * rng.standard_normal(N_ASSETS))
                p_hat = np.minimum(pi * np.exp(sig * rng.standard_normal(N_ASSETS)), 1.0 - 1e-9)
                c_hat = cD * np.exp(sig * rng.standard_normal(N_ASSETS))
                a_hat = c_hat * p_hat / g_hat
                al, _ = solve_allocation(a_hat, cF, 1.0, np.full(N_ASSETS, 1e-8),
                                         np.full(N_ASSETS, 0.5))
                J_hat = float(np.sum(model_cost(al, cF, cD, pi, gam, kap)))
                reg_opt.append(J_hat - J_opt)
                reg_opt_rel.append((J_hat - J_opt) / J_opt)
                gain_uni.append(J_uni - J_hat)
                worse_than_uni.append(J_hat > J_uni)
        reg_opt = np.array(reg_opt)
        reg_opt_rel = np.array(reg_opt_rel)
        gain_uni = np.array(gain_uni)
        out[str(sig)] = {
            "sigma": sig,
            "n_fleets": n_fleets,
            "n_draws_per_fleet": n_draws,
            "regret_vs_true_optimal_usd": ci(reg_opt),
            "regret_vs_true_optimal_relative": ci(reg_opt_rel),
            "gain_vs_uniform_usd": ci(gain_uni),
            "share_worse_than_uniform": float(np.mean(worse_than_uni)),
        }
        print(f"  sigma={sig}: mean regret vs optimal {100 * reg_opt_rel.mean():.2f}%, "
              f"gain vs uniform {gain_uni.mean():.1f} USD, "
              f"worse than uniform {100 * np.mean(worse_than_uni):.1f}%", flush=True)
    return out


def main():
    t0 = time.time()
    ct = class_table()
    print("class table: gamma", np.round(ct["gamma"], 4), flush=True)
    cus_h = {}
    cus_check = {}
    for A in A_LIST:
        cus_h[A] = np.zeros(4)
        cus_check[str(A)] = []
        for c in range(4):
            h, achieved = cusum_calibrate(DELTA[c] / 2.0, A / N_ASSETS, seed=500 + 10 * c + int(10 * A))
            cus_h[A][c] = h
            cus_check[str(A)].append({"class": CLASS_NAMES[c], "h": h, "achieved_rate_check": achieved})
    print("CUSUM thresholds calibrated", flush=True)

    e2, _ = run_e2(ct, cus_h)
    e2_out = {
        "experiment": "E2 fleet allocation with 1000 fleet replications (common random numbers)",
        "reps": REPS, "n_assets": N_ASSETS, "classes": CLASS_NAMES, "horizon_epochs": H,
        "epochs_per_year": F.EPY, "rho_usd_per_kg": F.RHO, "grid_kg_per_kwh": F.GRID,
        "score": {"c": 3.0, "mu0": ct["mu0"], "lambda_grid": ct["lams"]},
        "class_parameters": {
            "pi_5yr_target": F.PI5, "weibull_shape": F.SHAPE, "delta_shift": DELTA,
            "cF_usd": F.class_costs()[0], "cD_usd_per_day": F.class_costs()[1],
            "gamma": ct["gamma"], "lam_star": ct["lam_star"], "kappa": ct["kappa"],
            "kappa_max_variant": ct["kappa_max"],
        },
        "cusum_calibration": cus_check,
        "policies_note": ("false-alarm monitors restart after each alarm; alarms before the fault "
                          "are false inspections; delay counted in epochs (t - f + 1); undetected "
                          "faulted assets carry delay H - f"),
        "A": e2,
        "pareto_by_rho_optimal_vs_uniform": None,
        "runtime_s": None,
    }
    plot_e2(e2)
    print("E2 figure written", flush=True)

    pareto = run_pareto(ct)
    e2_out["pareto_by_rho_optimal_vs_uniform"] = pareto
    plot_pareto(pareto)
    e2_out["runtime_s"] = round(time.time() - t0, 1)
    save_json(e2_out, "e2_fleet.json")
    print("E2 JSON written", flush=True)

    t1 = time.time()
    e3 = run_e3(ct)
    save_json({
        "experiment": "E3 robustness: plug-in optimal allocation under lognormal misestimation",
        "perturbed_inputs": ["gamma", "pi", "cD (money and energy)"],
        "n_fleets": 200, "n_draws_per_fleet": 20,
        "evaluation": "expected model cost under true parameters (analytic, no simulation)",
        "sigmas": e3,
        "runtime_s": round(time.time() - t1, 1),
    }, "e3_robust.json")
    print(f"E2/E3 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
