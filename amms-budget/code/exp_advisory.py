"""E4: human-centric advisory tier (Proposition 2).

Advisory level: a remote review is triggered when the mixture wealth reaches w_i = 1/u_i (Ville:
P(ever reach w_i | healthy) <= u_i). Review cost cR = 50 USD per advisory; soft-mitigation value
cE_i = 0.5 cD_i per epoch of earlier detection. Advisory design (Theorem 1):
    min sum_i cR u_i + cE_i pi_i (log(1/u_i) + kappa_i) / gamma_i
    s.t. sum_i u_i <= H, alpha_i <= u_i <= 1,
with alpha_i the field-alarm budgets of the optimal E2 allocation at fleet budget A = 1.

Each run: first advisory crossing and first alarm crossing of the start-time mixture (R = 90; no restart),
so the Ville bound applies to each asset. Realised false advisories = advisories before the fault
(or any advisory on a healthy asset). Lead time = alarm epoch - advisory epoch for detected assets
whose advisory came at or after the fault.

Outputs: results/e4_advisory.json, figures/fig_e4_advisory.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RESULTS, save_json, save_fig, setup_style  # noqa: E402
from alloc import solve_allocation  # noqa: E402
from eproc import score, start_logW_rows, first_hits  # noqa: E402
import fleet as F  # noqa: E402
from fleet import make_fleet, fleet_Z, class_table, model_cost, N_ASSETS, H, CLS, R_START  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

REPS = 1000
CHUNK = 100
SEED0 = 1000
H_LIST = [1, 2, 5, 10, 20]
CR = 50.0
CE_FRACTION = 0.5


def alpha_opt_A1(fl, ct):
    a = fl["cD"] * fl["pi"] / ct["gamma"][fl["cls"]]
    alpha, _ = solve_allocation(a, fl["cF"], 1.0, np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5))
    return alpha


def advisory_design(fl, ct, alpha_lo, H_cap):
    gam = ct["gamma"][fl["cls"]]
    kap = ct["kappa"][fl["cls"]]
    cE = CE_FRACTION * fl["cD"]
    a = cE * fl["pi"] / gam
    u, _ = solve_allocation(a, np.full(N_ASSETS, CR), H_cap, alpha_lo, np.ones(N_ASSETS))
    cost = float(np.sum(CR * u + cE * fl["pi"] * (np.log(1.0 / u) + kap) / gam))
    return u, cost


def plot_e4(summary):
    """Panel (a): false advisories per fleet against capacity H (log-log, mean and 95% range over fleets).
    Panel (b): mean advisory lead time (left axis, days) and share of detected assets that received a true
    advisory (right axis, %), both against H on a log axis with ticks exactly at H in H_LIST."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    hs = np.array(H_LIST, dtype=float)
    fa_m = np.array([summary[str(h)]["realised_false_advisories_fleet"]["mean"] for h in H_LIST])
    fa_lo = np.array([summary[str(h)]["realised_false_advisories_fleet"]["p2_5"] for h in H_LIST])
    fa_hi = np.array([summary[str(h)]["realised_false_advisories_fleet"]["p97_5"] for h in H_LIST])
    ax = axes[0]
    ax.errorbar(hs, fa_m, yerr=[fa_m - fa_lo, fa_hi - fa_m], fmt="o", ms=4, capsize=2, color="C0",
                label="realised (mean, 95% range)")
    ax.plot(hs, hs, "k--", lw=0.8, label="capacity $H$")
    ax.set_xlabel("operator capacity $H$ (expected false advisories)")
    ax.set_ylabel("false advisories per fleet (5 years)")
    ax.set_title("(a) workload versus capacity")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    lead = np.array([np.nan if summary[str(h)]["mean_lead_time_epochs_days"] is None
                     else summary[str(h)]["mean_lead_time_epochs_days"] for h in H_LIST])
    share = 100.0 * np.array([summary[str(h)]["detected_assets_with_true_advisory_share"] for h in H_LIST])
    ax.plot(hs, lead, "o-", ms=4, color="C0", label="mean lead time (days, left)")
    ax.set_ylabel("mean advisory lead time (days)")
    ax2 = ax.twinx()
    ax2.plot(hs, share, "s--", ms=4, color="C3", label="detected with true advisory (%, right)")
    ax2.set_ylabel("detected assets with true advisory (%)")
    ax2.set_ylim(0, 100)
    ax.set_title("(b) lead time and advisory coverage")
    for a_ in (ax, axes[0]):
        a_.set_xscale("log")
        a_.set_xticks(H_LIST)
        a_.set_xticklabels([str(h) for h in H_LIST])
        a_.xaxis.set_minor_locator(plt.NullLocator())
        a_.xaxis.set_minor_formatter(plt.NullFormatter())
        a_.set_xlim(0.8, 25)
    axes[0].set_yscale("log")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="lower right", fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.9, top=0.9, bottom=0.2, wspace=0.55)
    save_fig(fig, "fig_e4_advisory.pdf", layout=False)


def replot_from_json():
    import json
    with open(os.path.join(RESULTS, "e4_advisory.json"), encoding="utf-8") as fh:
        summary = json.load(fh)["by_capacity"]
    plot_e4(summary)


def main():
    t0 = time.time()
    ct = class_table()
    lams, mu = ct["lams"], ct["mu0"]
    fleets = [make_fleet(SEED0 + r) for r in range(REPS)]
    alpha_lo = np.stack([alpha_opt_A1(fl, ct) for fl in fleets])          # (REPS, N)
    print(f"E4: alpha_opt(A=1) sums: min {alpha_lo.sum(1).min():.6f} max {alpha_lo.sum(1).max():.6f}",
          flush=True)

    acc = {H_cap: {"fa": [], "fa_nofault": [], "fa_any": [], "planned": [], "model_cost": [],
                   "lead": [], "lead_detected_with_adv": [], "adv_before_alarm_detected": [],
                   "detected": [], "faulted": [], "adv_total": []}
           for H_cap in H_LIST}
    for r0 in range(0, REPS, CHUNK):
        r1 = min(r0 + CHUNK, REPS)
        R = r1 - r0
        Z = np.stack([fleet_Z(fleets[r]) for r in range(r0, r1)]).reshape(R * N_ASSETS, H)
        X = score(Z)
        f = np.concatenate([fleets[r]["f"] for r in range(r0, r1)])
        mu_row = mu
        alarm_alpha = alpha_lo[r0:r1].reshape(-1)
        levels = [-np.log(alarm_alpha)]
        us = {}
        for H_cap in H_LIST:
            us[H_cap] = []
            for r in range(r0, r1):
                u, cost = advisory_design(fleets[r], ct, alpha_lo[r], H_cap)
                us[H_cap].append((u, cost))
            u_flat = np.concatenate([x[0] for x in us[H_cap]])
            levels.append(-np.log(u_flat))
        levels = np.stack(levels)                                           # (1+|H|, rows)
        first = first_hits(start_logW_rows(X, mu_row, lams, R_START), levels)
        t_alarm = first[0]
        for j, H_cap in enumerate(H_LIST):
            t_adv = first[j + 1]
            has_adv = t_adv >= 0
            fa_adv = has_adv & (t_adv < f)                                  # before fault or no fault
            detected = (t_alarm >= 0) & (t_alarm >= f) & (f < H)
            true_adv_for_det = detected & has_adv & (t_adv >= f) & (t_adv <= t_alarm)
            lead = (t_alarm - t_adv)
            a_acc = acc[H_cap]
            fa_per_fleet = fa_adv.reshape(R, N_ASSETS).sum(1)
            a_acc["fa"].append(fa_per_fleet)
            a_acc["fa_nofault"].append((fa_adv & (f >= H)).reshape(R, N_ASSETS).sum(1))
            a_acc["fa_any"].append((fa_adv.reshape(R, N_ASSETS).sum(1) > 0).astype(float))
            a_acc["adv_total"].append(has_adv.reshape(R, N_ASSETS).sum(1))
            a_acc["detected"].append(detected.reshape(R, N_ASSETS).sum(1))
            a_acc["faulted"].append((f < H).reshape(R, N_ASSETS).sum(1))
            a_acc["lead"].append(np.where(true_adv_for_det, lead, 0).reshape(R, N_ASSETS).sum(1))
            a_acc["lead_detected_with_adv"].append(true_adv_for_det.reshape(R, N_ASSETS).sum(1))
            a_acc["adv_before_alarm_detected"].append(
                (detected & has_adv & (t_adv < t_alarm)).reshape(R, N_ASSETS).sum(1))
            a_acc["planned"].append(np.array([u.sum() for u, _ in us[H_cap]]))
            a_acc["model_cost"].append(np.array([c for _, c in us[H_cap]]))
        print(f"  reps {r1}/{REPS} ({time.time() - t0:.1f}s)", flush=True)

    summary = {}
    for H_cap in H_LIST:
        a_acc = {k: np.concatenate(v) for k, v in acc[H_cap].items()}
        fa = a_acc["fa"]
        lead_sum = a_acc["lead"].sum()
        n_lead = a_acc["lead_detected_with_adv"].sum()
        summary[str(H_cap)] = {
            "capacity_H": H_cap,
            "planned_sum_u_mean": float(a_acc["planned"].mean()),
            "realised_false_advisories_fleet": {
                "mean": float(fa.mean()), "sd": float(fa.std(ddof=1)),
                "p2_5": float(np.percentile(fa, 2.5)), "p97_5": float(np.percentile(fa, 97.5)),
            },
            "realised_false_advisories_nofault_assets_mean": float(a_acc["fa_nofault"].mean()),
            "share_fleets_with_false_advisory": float(a_acc["fa_any"].mean()),
            "within_capacity_mean": bool(fa.mean() <= H_cap),
            "ville_bound_H": H_cap,
            "advisories_total_mean": float(a_acc["adv_total"].mean()),
            "mean_lead_time_epochs_days": float(lead_sum / n_lead) if n_lead > 0 else None,
            "detected_assets_with_true_advisory_share": float(
                n_lead / max(a_acc["detected"].sum(), 1)),
            "detected_assets_mean": float(a_acc["detected"].mean()),
            "faulted_assets_mean": float(a_acc["faulted"].mean()),
            "model_cost_advisory_design_usd": float(a_acc["model_cost"].mean()),
        }
        print(f"  H={H_cap}: false advisories {fa.mean():.3f} (bound {H_cap}), "
              f"lead {summary[str(H_cap)]['mean_lead_time_epochs_days']}", flush=True)

    out = {
        "experiment": "E4 advisory tier (Proposition 2), 1000 fleets",
        "reps": REPS, "cR_usd": CR, "cE_fraction_of_cD": CE_FRACTION,
        "lower_bound_alpha": "optimal E2 allocation at A=1, per fleet",
        "upper_bound": 1.0,
        "by_capacity": summary,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e4_advisory.json")

    plot_e4(summary)
    print(f"E4 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        replot_from_json()
    else:
        main()
