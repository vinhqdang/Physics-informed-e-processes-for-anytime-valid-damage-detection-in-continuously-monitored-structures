"""Beyond-horizon test: false alarms of a 5-year-calibrated CUSUM and of the start-time e-process over 5,
10 and 20 years of healthy operation (no faults), A = 1.

Fleets have the E2 structure (N = 60 assets in 4 classes, class-specific CUSUM reference DELTA/2). Every asset
gets the uniform budget alpha = A/N:
  (a) CUSUM, horizon-calibrated for 5 years: the threshold per class is the 5-year Monte Carlo quantile table of
      exp_appendix_charts.py (same seeds, 600000 runs per class, fleet.cusum_horizon_table), read at alpha = A/N.
      The chart resets after each alarm; the threshold is NOT re-calibrated beyond 5 years.
  (b) start-time e-process (R = 90, weights 1/((k+1)(k+2)), 12 bets), restarted with the full alpha after each
      alarm (the static monitor of E2). Its guarantee does not depend on the horizon.

Per fleet and horizon Y in {1..20} years we record the total number of alarms (every alarm is false,
restarts included) and the number of assets with at least one alarm (each asset counted once). Years 5, 10 and
20 are read from the same 20-year runs (alarms are causal, so the prefix equals a separate 5- or 10-year run).
Fleet means are reported with 95% normal intervals over fleets.

Outputs: results/beyond_horizon.json, figures/fig_beyond_horizon.pdf.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from eproc import mu0, bet_grid, score, C_SCORE, restart_alarm_matrix_R  # noqa: E402
import fleet as F  # noqa: E402
from fleet import cusum_horizon_table, cusum_h_for_alpha, cusum_alarm_matrix, N_ASSETS, CLS, DELTA  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

REPS_DEFAULT = 1000
CHUNK = 25
SEED0 = 8000
YEARS = 20
T = YEARS * F.EPY
A = 1.0
ALPHA = A / N_ASSETS
R_START = F.R_START
YEAR_POINTS = [5, 10, 20]


def ci_summary(x):
    x = np.asarray(x, dtype=float)
    n = x.size
    sd = float(x.std(ddof=1))
    half = 1.96 * sd / np.sqrt(n)
    return {"mean": float(x.mean()), "sd": sd, "ci95_low": float(x.mean() - half),
            "ci95_high": float(x.mean() + half)}


def first_alarm_index(alarm):
    any_ = alarm.any(axis=1)
    return np.where(any_, alarm.argmax(axis=1), T)


def run(reps):
    t0 = time.time()
    m0 = mu0(C_SCORE)
    lams = bet_grid(m0, 12)
    tabs = [cusum_horizon_table(DELTA[c] / 2.0, n=600000, seed=700 + c) for c in range(F.N_CLASSES)]
    h_class = np.array([float(cusum_h_for_alpha(tabs[c], ALPHA)) for c in range(F.N_CLASSES)])
    print(f"5-year CUSUM thresholds at alpha = A/N = {ALPHA:.5f}: {np.round(h_class, 4)} "
          f"({time.time() - t0:.1f}s)", flush=True)
    k_all = DELTA[CLS] / 2.0
    h_all = h_class[CLS]
    cus_total = np.zeros((reps, YEARS))
    cus_first = np.zeros((reps, YEARS))
    ep_total = np.zeros((reps, YEARS))
    ep_first = np.zeros((reps, YEARS))
    for r0 in range(0, reps, CHUNK):
        r1 = min(r0 + CHUNK, reps)
        R = r1 - r0
        Z = np.stack([np.random.default_rng(SEED0 + r).standard_normal((N_ASSETS, T))
                      for r in range(r0, r1)]).reshape(R * N_ASSETS, T)
        cus = cusum_alarm_matrix(Z, np.tile(k_all, R), np.tile(h_all, R))
        ep = restart_alarm_matrix_R(score(Z), m0, ALPHA, lams, R=R_START)
        for name, alarm in (("cus", cus), ("ep", ep)):
            fa_row = first_alarm_index(alarm)
            for y in range(1, YEARS + 1):
                end = y * F.EPY
                tot = alarm[:, :end].sum(axis=1).reshape(R, N_ASSETS).sum(axis=1)
                fst = (fa_row < end).reshape(R, N_ASSETS).sum(axis=1)
                if name == "cus":
                    cus_total[r0:r1, y - 1] = tot
                    cus_first[r0:r1, y - 1] = fst
                else:
                    ep_total[r0:r1, y - 1] = tot
                    ep_first[r0:r1, y - 1] = fst
        print(f"  fleets {r1}/{reps} ({time.time() - t0:.1f}s)", flush=True)
    return dict(cus_total=cus_total, cus_first=cus_first, ep_total=ep_total, ep_first=ep_first,
                h_class=h_class, tabs=tabs, runtime=time.time() - t0)


def summarise(res, reps):
    years = list(range(1, YEARS + 1))
    rows = {}
    for key, label in (("cus", "CUSUM, 5-year calibrated"), ("ep", "start-time e-process")):
        per_year = []
        for y in years:
            tot = res[f"{key}_total"][:, y - 1]
            fst = res[f"{key}_first"][:, y - 1]
            per_year.append({"years": y, "false_alarms_per_fleet": ci_summary(tot),
                             "first_alarm_assets_per_fleet": ci_summary(fst),
                             "share_fleets_with_any_alarm": float(np.mean(tot > 0))})
        rows[key] = {"label": label, "by_year": per_year,
                     "at_years": {str(y): per_year[y - 1] for y in YEAR_POINTS}}
    return rows


def plot(rows):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    years = np.arange(1, YEARS + 1)
    style = {"cus": ("s", "--", "C1"), "ep": ("o", "-", "C0")}
    for key in ("cus", "ep"):
        mk, ls, col = style[key]
        for ax, field in ((axes[0], "false_alarms_per_fleet"), (axes[1], "first_alarm_assets_per_fleet")):
            m = np.array([p[field]["mean"] for p in rows[key]["by_year"]])
            lo = np.array([p[field]["ci95_low"] for p in rows[key]["by_year"]])
            hi = np.array([p[field]["ci95_high"] for p in rows[key]["by_year"]])
            ax.plot(years, m, ls=ls, color=col, lw=1.2, label=rows[key]["label"])
            ax.fill_between(years, lo, hi, color=col, alpha=0.2, lw=0)
    for ax in axes:
        ax.axhline(A, color="k", lw=0.9, ls="-.")
        ax.axvline(5, color="0.6", lw=0.7, ls=":")
        ax.set_xlabel("years of healthy operation")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.set_xlim(0.5, YEARS + 0.5)
    axes[0].set_ylabel("false alarms per fleet")
    axes[0].set_title(f"(a) all alarms (budget $A$ = {A:g})")
    axes[1].set_ylabel("assets with an alarm per fleet")
    axes[1].set_title("(b) first alarms, asset counted once")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.27, wspace=0.32)
    save_fig(fig, "fig_beyond_horizon.pdf", layout=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=REPS_DEFAULT)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    res = run(args.reps)
    rows = summarise(res, args.reps)
    if args.no_save:
        print({k: rows[k]["at_years"] for k in rows})
        return
    plot(rows)
    save_json({
        "experiment": "Beyond-horizon test: healthy fleets, CUSUM calibrated for 5 years vs start-time e-process",
        "fleets": args.reps, "assets_per_fleet": N_ASSETS, "A": A, "alpha_per_asset": ALPHA,
        "horizon_calibration_years": 5, "years_evaluated": YEARS, "epochs_per_year": F.EPY,
        "seed0": SEED0, "cusum": {
            "reference_k": "DELTA/2 per class", "calibration": "5-year Monte Carlo, 600000 runs per class, seeds 700+c",
            "thresholds_at_alpha_A_over_N": {F.CLASS_NAMES[c]: float(res["h_class"][c]) for c in range(F.N_CLASSES)},
            "reset_after_alarm": True},
        "e_process": {"R_epochs": R_START, "bets": 12, "restart_after_alarm": True,
                      "per_asset_restart_bound": "E[alarms per asset] <= alpha/(1-alpha) over any horizon",
                      "fleet_restart_bound_A_over_1_minus_alpha": float(N_ASSETS * ALPHA / (1 - ALPHA))},
        "monitors": summarise(res, args.reps),
        "interval": "normal 95% interval of the fleet mean (1.96 sd / sqrt(fleets))",
        "runtime_s": round(res["runtime"], 1),
    }, "beyond_horizon.json")
    for key in ("cus", "ep"):
        for y in YEAR_POINTS:
            p = rows[key]["at_years"][str(y)]
            print(f"{rows[key]['label']:28s} {y:2d} yr: FA {p['false_alarms_per_fleet']['mean']:.3f} "
                  f"[{p['false_alarms_per_fleet']['ci95_low']:.3f}, {p['false_alarms_per_fleet']['ci95_high']:.3f}]  "
                  f"first-alarm assets {p['first_alarm_assets_per_fleet']['mean']:.3f} "
                  f"[{p['first_alarm_assets_per_fleet']['ci95_low']:.3f}, "
                  f"{p['first_alarm_assets_per_fleet']['ci95_high']:.3f}]", flush=True)
    print(f"beyond-horizon done in {res['runtime']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
