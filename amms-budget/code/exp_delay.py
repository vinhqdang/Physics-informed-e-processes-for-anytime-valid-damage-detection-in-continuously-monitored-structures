"""E1: detection delay of the e-process versus the Lemma 2 bound, start-time monitor (DESIGN 7.1).

Panel data:
 (a) change at epoch 0 (no pre-change data), Z ~ N(Delta, 1), X = min(Z+/3, 1). Delay = number of
     post-change epochs up to and including the first alarm (t + 1). Start-time monitor (R = 90),
     bound with kappa_restart at k* = 0 (no healthy period), plus the single-start ablation.
 (b) deficit effect: fault after a healthy warm-up of m epochs; delay from the fault for the
     single-start monitor (no restart) and the start-time monitor.
 (c) slope of mean delay on log(1/alpha) versus 1/gamma for both monitors.

Outputs: results/e1_delay.json, figures/fig_e1_delay.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from eproc import (mu0, bet_grid, growth_rate, kappa, kappa_restart, score,  # noqa: E402
                   delay_bound, start_logW_rows, first_hits, eta_null)

import matplotlib.pyplot as plt  # noqa: E402

DELTAS = [0.5, 0.75, 1.0, 1.5]
ALPHAS = [1e-1, 1e-2, 1e-3, 1e-4]
N_RUNS = 2000
T_CAP = 20000
R = 90
CHUNK_ROWS = 40
SEED = 20240
WARMUPS = [0, 100, 300, 1000]
DEF_DELTA = 0.75
DEF_ALPHA = 1e-2
DEF_RUNS = 1000
DEF_POST = 3000


def first_alarm_all(X_gen, mu_val, levels_log, lams, R_val):
    """First-crossing epoch for each level; X_gen(n, rows) returns scores for a block of rows."""
    out = np.full((len(levels_log), N_RUNS), -1, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    for c0 in range(0, N_RUNS, CHUNK_ROWS):
        n = min(CHUNK_ROWS, N_RUNS - c0)
        X = X_gen(rng, n)
        lw = start_logW_rows(X, mu_val, lams, R_val)
        levels = np.repeat(np.asarray(levels_log)[:, None], n, axis=1)
        out[:, c0:c0 + n] = first_hits(lw, levels)
    return out


def main():
    t0 = time.time()
    m0 = mu0(3.0)
    lams = bet_grid(m0, 12)
    rows = {}
    slopes_start, slopes_single, inv_g_list = [], [], []
    deltas_done = []
    for idx, delta in enumerate(DELTAS):
        t1 = time.time()
        gamma, lam_star = growth_rate(delta, m0, lams, c=3.0, n=200000, seed=7 + idx)
        kap_single = kappa(lams, m0, lam_star=lam_star)
        kap_start = kappa_restart(lams, m0, lam_star, R, eta=0.0, k_star=0)
        levels = -np.log(np.asarray(ALPHAS))

        def gen(rng, n, d=delta):
            return score(rng.normal(d, 1.0, (n, T_CAP)))

        first_s = first_alarm_all(gen, m0, levels, lams, R)
        first_1 = first_alarm_all(gen, m0, levels, lams, None)
        per = {}
        for label, first, kap in (("start_time", first_s, kap_start), ("single_start", first_1, kap_single)):
            per_alpha = []
            for k, a in enumerate(ALPHAS):
                d = np.where(first[k] >= 0, first[k] + 1, T_CAP)
                bound = float(delay_bound(a, gamma, kap))
                per_alpha.append({
                    "alpha": a, "log_inv_alpha": float(np.log(1 / a)),
                    "mean_delay": float(d.mean()),
                    "mean_delay_se": float(d.std(ddof=1) / np.sqrt(d.size)),
                    "median_delay": float(np.median(d)),
                    "censored_runs": int(np.sum(first[k] < 0)),
                    "bound_D": bound,
                    "mean_over_bound": float(d.mean() / bound),
                })
            mean_d = np.array([p["mean_delay"] for p in per_alpha])
            x = np.array([p["log_inv_alpha"] for p in per_alpha])
            slope, intercept = np.polyfit(x, mean_d, 1)
            per[label] = {"kappa": kap, "per_alpha": per_alpha,
                          "fitted_slope": float(slope), "fitted_intercept": float(intercept),
                          "slope_over_inv_gamma": float(slope * gamma)}
        slopes_start.append(per["start_time"]["fitted_slope"])
        slopes_single.append(per["single_start"]["fitted_slope"])
        inv_g_list.append(1.0 / gamma)
        rows[str(delta)] = {"delta": delta, "gamma": gamma, "inv_gamma": 1.0 / gamma,
                            "lambda_star": lam_star, "start_time": per["start_time"],
                            "single_start": per["single_start"], "runtime_s": round(time.time() - t1, 1)}
        deltas_done.append(delta)
        print(f"Delta={delta}: gamma={gamma:.4f} slope(start)={per['start_time']['fitted_slope']:.2f} "
              f"slope(single)={per['single_start']['fitted_slope']:.2f} 1/gamma={1 / gamma:.2f} "
              f"censored(start)={[p['censored_runs'] for p in per['start_time']['per_alpha']]}",
              flush=True)

    # deficit effect (panel b)
    gd, lsd = growth_rate(DEF_DELTA, m0, lams, c=3.0, n=200000, seed=77)
    eta_d = eta_null(lsd, m0, c=3.0, n=400000, seed=78)
    rng = np.random.default_rng(SEED + 999)
    deficit = []
    for m in WARMUPS:
        T = m + DEF_POST
        Xh = score(rng.standard_normal((DEF_RUNS, m)))
        Xp = score(rng.normal(DEF_DELTA, 1.0, (DEF_RUNS, DEF_POST)))
        X = np.concatenate([Xh, Xp], axis=1)
        k_m = m // R
        kap_m = kappa_restart(lams, m0, lsd, R, eta=eta_d, k_star=k_m, deficit=eta_d * (m - k_m * R))
        entry = {"warmup_epochs": m, "k_star": k_m, "deficit_eta_times_epochs": eta_d * (m - k_m * R),
                 "log_inv_pi_kstar": float(np.log((k_m + 1.0) * (k_m + 2.0))),
                 "bound_D_for_this_warmup": float(delay_bound(DEF_ALPHA, gd, kap_m))}
        for label, Rv in (("single_start", None), ("start_time", R)):
            lw = start_logW_rows(X, m0, lams, Rv)
            first = first_hits(lw, np.full(DEF_RUNS, -np.log(DEF_ALPHA)))
            pre = (first >= 0) & (first < m)
            post = (first >= m)
            d = np.where(post, first - m + 1, DEF_POST)
            entry[label] = {"false_alarm_before_fault_fraction": float(pre.mean()),
                            "mean_delay_from_fault": float(d[~pre].mean()),
                            "censored_fraction": float(np.mean(first[~pre] < 0))}
        deficit.append(entry)
        print(f"warm-up m={m}: single {entry['single_start']['mean_delay_from_fault']:.1f}, "
              f"start-time {entry['start_time']['mean_delay_from_fault']:.1f}", flush=True)
    deficit_info = {"delta": DEF_DELTA, "alpha": DEF_ALPHA, "gamma": gd, "lambda_star": lsd,
                    "eta_null": eta_d,
                    "n_runs": DEF_RUNS, "post_fault_cap": DEF_POST, "seed": SEED + 999,
                    "bound_note": ("per warm-up m: kappa = log|L| + B + log((k*+1)(k*+2)) + eta (m - k* R), "
                                   "k* = floor(m / R); bound = (log(1/alpha) + kappa) / gamma"),
                    "rows": deficit,
                    "reference_bound_single_start": float(delay_bound(
                        DEF_ALPHA, gd, kappa(lams, m0, lam_star=lsd)))}

    inv_g = np.array(inv_g_list)
    slopes_s = np.array(slopes_start)
    slopes_1 = np.array(slopes_single)
    out = {
        "experiment": "E1 delay model with the start-time monitor (DESIGN 7.1)",
        "score": {"c": 3.0, "mu0": m0, "X": "min(max(Z,0)/3,1)"},
        "start_time_R": R,
        "bet_grid": lams,
        "change": "abrupt at epoch 0, no pre-change epochs (panel a)",
        "delay_definition": "first alarm index + 1 (post-change epochs observed, inclusive)",
        "kappa_note": "bounds use k* = 0 (fault at the first epoch, deficit 0); the fleet uses the "
                      "uniform-fault-time version",
        "n_runs": N_RUNS, "t_cap": T_CAP, "seed": SEED,
        "by_delta": rows,
        "deficit_effect": deficit_info,
        "summary": {
            "correlation_slope_vs_inv_gamma_start_time": float(np.corrcoef(inv_g, slopes_s)[0, 1]),
            "mean_ratio_slope_over_inv_gamma_start_time": float(np.mean(slopes_s / inv_g)),
            "correlation_slope_vs_inv_gamma_single_start": float(np.corrcoef(inv_g, slopes_1)[0, 1]),
            "mean_ratio_slope_over_inv_gamma_single_start": float(np.mean(slopes_1 / inv_g)),
            "all_start_time_means_below_bound": bool(all(
                p["mean_over_bound"] <= 1.0 for d in rows.values() for p in d["start_time"]["per_alpha"])),
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e1_delay.json")

    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(DELTAS)))
    ax = axes[0]
    for col, d in zip(colors, DELTAS):
        r = rows[str(d)]["start_time"]
        xs = np.array([p["log_inv_alpha"] for p in r["per_alpha"]])
        ms = np.array([p["mean_delay"] for p in r["per_alpha"]])
        bs = np.array([p["bound_D"] for p in r["per_alpha"]])
        ax.plot(xs, ms, "o-", color=col, ms=3, label=f"$\\Delta$={d}")
        ax.plot(xs, bs, "--", color=col, lw=0.9)
    ax.set_xlabel(r"$\log(1/\alpha)$")
    ax.set_ylabel("mean delay (epochs)")
    ax.set_yscale("log")
    ax.set_title("(a) delay (dots), bound (dashed)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    xm = np.array([e["warmup_epochs"] for e in deficit])
    ax.plot(xm, [e["single_start"]["mean_delay_from_fault"] for e in deficit], "s-", color="C3",
            label="single start")
    ax.plot(xm, [e["start_time"]["mean_delay_from_fault"] for e in deficit], "o-", color="C0",
            label="start-time, R=90")
    ax.plot(xm, [e["bound_D_for_this_warmup"] for e in deficit], "--", color="C0", lw=0.9,
            label="bound, start-time")
    ax.set_xlabel("healthy warm-up before fault (epochs)")
    ax.set_ylabel("mean delay from fault (epochs)")
    ax.set_title(f"(b) deficit, $\\Delta$={DEF_DELTA}, $\\alpha$={DEF_ALPHA:g}")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    ax.scatter(inv_g, slopes_s, color="C0", s=14, zorder=3, label="start-time")
    ax.scatter(inv_g, slopes_1, color="C3", marker="s", s=14, zorder=3, label="single start")
    lim = [0, max(inv_g.max(), slopes_s.max(), slopes_1.max()) * 1.1]
    ax.plot(lim, lim, color="0.5", lw=0.8, ls="--", label="slope = $1/\\gamma$")
    ax.set_xlabel(r"$1/\gamma$ (epochs)")
    ax.set_ylabel(r"slope of mean delay on $\log(1/\alpha)$")
    ax.set_title("(c) slope versus $1/\\gamma$")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "fig_e1_delay.pdf")
    print(f"E1 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
