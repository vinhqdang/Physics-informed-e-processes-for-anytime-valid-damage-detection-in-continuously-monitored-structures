"""E1: detection delay of the mixture e-process versus the Lemma 2 bound.

Healthy-to-faulty change at epoch 0 (no pre-change data), Z ~ N(Delta, 1), X = min(Z+/3, 1).
Delay = number of post-change epochs observed up to and including the first alarm (t + 1).
Runs that never alarm within the cap are censored at the cap and counted.

Outputs: results/e1_delay.json, figures/fig_e1_delay.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from eproc import mu0, bet_grid, growth_rate, kappa, alarm_times, score, delay_bound  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

DELTAS = [0.5, 0.75, 1.0, 1.5]
ALPHAS = [1e-1, 1e-2, 1e-3, 1e-4]
N_RUNS = 2000
T_CAP = 20000
CHUNK = 250
SEED = 20240


def run_one(delta, idx, mu_val, lams):
    rng = np.random.default_rng(SEED + 100 * idx)
    levels_out = np.zeros((len(ALPHAS), N_RUNS), dtype=np.int64)
    for c0 in range(0, N_RUNS, CHUNK):
        n = min(CHUNK, N_RUNS - c0)
        X = score(rng.normal(delta, 1.0, (n, T_CAP)))
        levels_out[:, c0:c0 + n] = alarm_times(X, mu_val, ALPHAS, lams)
    return levels_out


def main():
    t0 = time.time()
    mu0_val = mu0(3.0)
    lams = bet_grid(mu0_val, 12)
    rows = {}
    for idx, delta in enumerate(DELTAS):
        t1 = time.time()
        gamma, lam_star = growth_rate(delta, mu0_val, lams, c=3.0, n=200000, seed=7 + idx)
        kap = kappa(lams, mu0_val, lam_star=lam_star)
        first = run_one(delta, idx, mu0_val, lams)
        delays = np.where(first >= 0, first + 1, T_CAP)
        per_alpha = []
        for k, a in enumerate(ALPHAS):
            d = delays[k]
            cens = int(np.sum(first[k] < 0))
            bound = float(delay_bound(a, gamma, kap))
            per_alpha.append({
                "alpha": a,
                "log_inv_alpha": float(np.log(1 / a)),
                "mean_delay": float(d.mean()),
                "mean_delay_se": float(d.std(ddof=1) / np.sqrt(d.size)),
                "median_delay": float(np.median(d)),
                "censored_runs": cens,
                "censored_fraction": cens / N_RUNS,
                "bound_D": bound,
                "mean_over_bound": float(d.mean() / bound),
            })
        mean_d = np.array([p["mean_delay"] for p in per_alpha])
        x = np.array([p["log_inv_alpha"] for p in per_alpha])
        slope, intercept = np.polyfit(x, mean_d, 1)
        rows[str(delta)] = {
            "delta": delta,
            "gamma": gamma,
            "inv_gamma": 1.0 / gamma,
            "lambda_star": lam_star,
            "kappa": kap,
            "fitted_slope_mean_delay_vs_log_inv_alpha": float(slope),
            "fitted_intercept": float(intercept),
            "slope_over_inv_gamma": float(slope * gamma),
            "per_alpha": per_alpha,
            "runtime_s": round(time.time() - t1, 1),
        }
        print(f"Delta={delta}: gamma={gamma:.4f} slope={slope:.2f} 1/gamma={1 / gamma:.2f} "
              f"censored={[p['censored_runs'] for p in per_alpha]}", flush=True)

    deltas_sorted = sorted(rows.keys(), key=float)
    inv_g = np.array([rows[d]["inv_gamma"] for d in deltas_sorted])
    slopes = np.array([rows[d]["fitted_slope_mean_delay_vs_log_inv_alpha"] for d in deltas_sorted])
    corr = float(np.corrcoef(inv_g, slopes)[0, 1])
    ratio = float(np.mean(slopes / inv_g))
    out = {
        "experiment": "E1 delay model: realised delay vs (log(1/alpha) + kappa)/gamma",
        "score": {"c": 3.0, "mu0": mu0_val, "X": "min(max(Z,0)/3,1)"},
        "bet_grid": lams,
        "change": "abrupt at epoch 0, no pre-change epochs",
        "delay_definition": "first alarm index + 1 (post-change epochs observed, inclusive)",
        "n_runs": N_RUNS, "t_cap": T_CAP, "seed": SEED,
        "by_delta": rows,
        "summary": {
            "correlation_slope_vs_inv_gamma": corr,
            "mean_ratio_slope_over_inv_gamma": ratio,
            "all_means_below_bound": bool(all(p["mean_over_bound"] <= 1.0
                                              for d in rows.values() for p in d["per_alpha"])),
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e1_delay.json")

    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 0.85, len(deltas_sorted)))
    for col, d in zip(colors, deltas_sorted):
        r = rows[d]
        xs = np.array([p["log_inv_alpha"] for p in r["per_alpha"]])
        ms = np.array([p["mean_delay"] for p in r["per_alpha"]])
        bs = np.array([p["bound_D"] for p in r["per_alpha"]])
        ax.plot(xs, ms, "o-", color=col, ms=3.5, label=f"$\\Delta$={d}")
        ax.plot(xs, bs, "--", color=col, lw=0.9)
    ax.set_xlabel(r"$\log(1/\alpha)$")
    ax.set_ylabel("mean delay (epochs)")
    ax.set_yscale("log")
    ax.set_title("(a) simulated mean delay (dots) and bound (dashed)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    ax.scatter(inv_g, slopes, color="k", s=14, zorder=3)
    lim = [0, max(inv_g.max(), slopes.max()) * 1.1]
    ax.plot(lim, lim, color="0.5", lw=0.8, ls="--", label="slope = $1/\\gamma$")
    for d, xg, ys in zip(deltas_sorted, inv_g, slopes):
        ax.annotate(f"$\\Delta$={d}", (xg, ys), textcoords="offset points", xytext=(4, -8),
                    fontsize=8)
    ax.set_xlabel(r"$1/\gamma$ (epochs)")
    ax.set_ylabel(r"fitted slope of mean delay on $\log(1/\alpha)$")
    ax.set_title("(b) slope versus $1/\\gamma$")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "fig_e1_delay.pdf")
    print(f"E1 done in {time.time() - t0:.1f}s; corr={corr:.3f}; slope/(1/gamma)={ratio:.3f}")


if __name__ == "__main__":
    main()
