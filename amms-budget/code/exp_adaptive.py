"""E8 adaptive (DESIGN 8.2 and 8.3): five-year fleets with renewal after detection.

Each asset runs a sequence of Weibull lives (life 0 from make_fleet; later lives drawn from the same
class Weibull, from age 0). A fault onset in a life is detected by the calendar-cell monitor
(eproc.CellMonitor); a detection repairs the asset (renewal: a new life starts at the next epoch and
the monitor restarts). A false alarm (before the onset) costs cF and restarts the monitor without
renewal. A fault that is never detected stays in place and carries delay H - f.

Policies (all on the same calendar-cell monitor, same fleet budget A; common random numbers):
  uniform            alpha_{iy} = (A/N) / 5 for every cell.
  spending_mix(0.8)  alpha_i = spending_mix(0.8, pi_i, A) (per asset, five-year pi), split equally over years.
  optimal            static Theorem 1 over the N x 5 cells with unconditional pi_{iy} (schedule_cells).
  optimal_adaptive   as optimal at year 0; at each year start y >= 1 the future cells are re-solved
                     (adaptive_cells) with the unspent budget A minus the allocated budget of the past
                     cells, and conditional onset probabilities given survival in the current life
                     (ages measured from the last renewal). Uses data before the year start only.

Validity: each chain of the monitor is a nonnegative supermartingale whose initial (pre-charged) mass
is the remaining calendar budget of the asset, so a healthy asset's expected number of false alarms
is at most its budget over the horizon (plus the geometric correction alpha/(1-alpha)) when the plan is
fixed. The adaptive re-solve reallocates across assets at the fleet level; per-asset remaining mass
can then increase, which the per-asset argument does not cover. Expected false alarms per fleet are
therefore checked by simulation against A (reported with CI).

Outputs: results/e8_adaptive.json, figures/fig_e8_adaptive.pdf.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from alloc import (uniform, spending_mix, schedule_cells, adaptive_cells,  # noqa: E402
                   weibull_year_probs)
from eproc import CellMonitor, score, mu0, bet_grid  # noqa: E402
import fleet as F  # noqa: E402
from fleet import class_table, N_ASSETS, H, EPY, YEARS, GRID, RHO, DELTA  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

N = N_ASSETS
A = 1.0
FLEETS = 500
BATCH = 100
SEED0 = 40000
K_LIVES = 6
BIG = 10 ** 9
POLICIES = ["uniform", "spending_mix(0.8)", "optimal", "optimal_adaptive"]
POLICY_LABEL = {"uniform": "uniform", "spending_mix(0.8)": "spending mix $\\zeta$=0.8",
                "optimal": "optimal, static", "optimal_adaptive": "optimal, adaptive"}


def make_lives(seed, fl):
    """Lifetime draws (years) per asset: column 0 is the fleet's life-0 draw, columns 1.. are renewals."""
    rng = np.random.default_rng(seed + 30_000_000)
    U = rng.uniform(size=(N, K_LIVES - 1))
    extra = fl["scale"][:, None] * (-np.log(U)) ** (1.0 / fl["k"][:, None])
    return np.concatenate([fl["tau"][:, None], extra], axis=1)


def fleet_batch(seed0, count):
    fleets = []
    for r in range(count):
        seed = seed0 + r
        fl = F.make_fleet(seed, rho=RHO)
        fl["tau_lives"] = make_lives(seed, fl)
        fleets.append(fl)
    return fleets


def static_plan(fl, gam, years=YEARS):
    pi_iy = weibull_year_probs(fl["scale"], fl["k"], years)
    alpha, _ = schedule_cells(pi_iy, fl["cD"], fl["cF"], gam, A)
    return alpha


def initial_plan(policy, fleets, gam_list):
    nb = len(fleets)
    plan = np.zeros((nb, N, YEARS))
    for b, fl in enumerate(fleets):
        if policy == "uniform":
            plan[b] = np.full((N, YEARS), A / N / YEARS)
        elif policy == "spending_mix(0.8)":
            a_i = spending_mix(0.8, fl["pi"], A)
            plan[b] = a_i[:, None] / YEARS
        else:                       # optimal and optimal_adaptive start from the static schedule
            plan[b] = static_plan(fl, gam_list[b])
    return plan


def replan(plan, y, fleets, gam_list, life_start_years):
    """Year-start re-solve (adaptive): future cells share A minus the allocated past cells."""
    for b, fl in enumerate(fleets):
        past = plan[b, :, :y].sum()
        A_rem = A - past
        pi_cond = weibull_year_probs(fl["scale"], fl["k"], YEARS, life_start=life_start_years[b],
                                     year_now=y)
        alpha_fut, _ = adaptive_cells(pi_cond[:, y:], fl["cD"], fl["cF"], gam_list[b], A_rem)
        plan[b, :, y:] = alpha_fut
    return plan


def simulate_batch(policy, fleets, seed):
    nb = len(fleets)
    R = nb * N
    ct = CT
    gam_list = [ct["gamma"][fl["cls"]] for fl in fleets]
    plan = initial_plan(policy, fleets, gam_list)
    TAU = np.concatenate([fl["tau_lives"] for fl in fleets])              # (R, K)
    scale_r = np.concatenate([fl["scale"] for fl in fleets])
    cls_r = np.concatenate([fl["cls"] for fl in fleets])
    delta_r = DELTA[cls_r]
    cD_r = np.concatenate([fl["cD_money"] for fl in fleets])
    en_r = np.concatenate([fl["energy"] for fl in fleets])
    cF_r = np.concatenate([fl["cF_money"] for fl in fleets])
    co2_r = np.concatenate([fl["co2F"] for fl in fleets])
    life_idx = np.zeros(R, dtype=np.int64)
    L = np.zeros(R, dtype=np.int64)
    f = np.concatenate([np.where(fl["f"] < H, fl["f"], BIG) for fl in fleets]).astype(np.int64)
    FA = np.zeros(R, dtype=np.int64)
    det = np.zeros(R, dtype=np.int64)
    dsum = np.zeros(R, dtype=np.float64)
    mon = CellMonitor(R, ct["mu0"], ct["lams"], YEARS, plan.reshape(R, YEARS))
    rng = np.random.default_rng(seed)
    rows_all = np.arange(R)
    replans = 0
    for t in range(H):
        if t > 0 and t % EPY == 0 and policy == "optimal_adaptive":
            y = t // EPY
            life_years = (L.reshape(nb, N) / EPY)
            plan = replan(plan, y, fleets, gam_list, life_years)
            mon.set_pending_weights(rows_all, t, plan.reshape(R, YEARS))
            replans += 1
        z = rng.standard_normal(R)
        faulted = t >= f
        x = score(z + delta_r * faulted)
        alarm = mon.step(t, x)
        if not alarm.any():
            continue
        rows = np.flatnonzero(alarm)
        fa_rows = rows[~faulted[rows]]
        FA[fa_rows] += 1
        det_rows = rows[faulted[rows]]
        if det_rows.size:
            det[det_rows] += 1
            dsum[det_rows] += t - f[det_rows] + 1
            life_idx[det_rows] += 1
            L[det_rows] = t + 1
            kk = life_idx[det_rows]
            tau_next = TAU[det_rows, np.minimum(kk, K_LIVES - 1)]
            onset = (t + 1) + np.floor(EPY * tau_next).astype(np.int64)
            ok = (kk < K_LIVES) & (onset < H)
            f[det_rows] = np.where(ok, onset, BIG)
        mon.restart(rows, t)
    undet = f < H
    delay_undet = np.where(undet, H - f, 0).astype(np.float64)
    delay = dsum + delay_undet
    money = cF_r * FA + cD_r * delay
    co2 = co2_r * FA + en_r * GRID * delay
    total = money + RHO * co2

    def per_fleet(x):
        return x.reshape(nb, N).sum(axis=1).astype(float)

    return {
        "FA": per_fleet(FA), "det": per_fleet(det), "undet": per_fleet(undet.astype(np.int64)),
        "faults": per_fleet(det + undet.astype(np.int64)), "delay_det": per_fleet(dsum),
        "delay_undet": per_fleet(delay_undet), "money": per_fleet(money), "co2": per_fleet(co2),
        "total": per_fleet(total), "budget_planned": plan.reshape(nb, N * YEARS).sum(axis=1),
        "replans": replans,
        "FA_assets": (FA.reshape(nb, N) > 0).sum(axis=1).astype(float),
    }


def run_policy(policy):
    t0 = time.time()
    parts = {}
    for b0 in range(0, FLEETS, BATCH):
        fleets = fleet_batch(SEED0 + b0, min(BATCH, FLEETS - b0))
        out = simulate_batch(policy, fleets, seed=SEED0 + 5_000_000 + b0)
        for k, v in out.items():
            if k == "replans":
                continue
            parts.setdefault(k, []).append(np.asarray(v))
    res = {k: np.concatenate(v) for k, v in parts.items()}
    res["runtime_s"] = time.time() - t0
    return policy, res


def init_worker(ct):
    global CT
    CT = ct


def ci(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "p2_5": float(np.percentile(x, 2.5)), "p97_5": float(np.percentile(x, 97.5))}


def paired(d):
    d = np.asarray(d, dtype=float)
    half = 1.96 * d.std(ddof=1) / np.sqrt(d.size)
    return {"mean": float(d.mean()), "ci95_low": float(d.mean() - half),
            "ci95_high": float(d.mean() + half), "share_negative": float(np.mean(d < 0))}


def summarise(res):
    det_sum = res["det"].sum()
    faults = res["faults"].sum()
    return {
        "false_alarms_fleet": ci(res["FA"]),
        "P_any_false_alarm": float(np.mean(res["FA"] > 0)),
        "false_alarm_mean_over_A": float(res["FA"].mean() / A),
        "faults_per_fleet": ci(res["faults"]),
        "detection_rate": float(det_sum / max(faults, 1)),
        "undetected_faults_per_fleet": ci(res["undet"]),
        "mean_delay_days_detected": float(res["delay_det"].sum() / max(det_sum, 1)),
        "total_cost_usd": ci(res["total"]),
        "money_usd": ci(res["money"]),
        "co2_kg": ci(res["co2"]),
        "planned_budget_sum_alpha": ci(res["budget_planned"]),
    }


def plot_e8(summary, paired_out):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    names = POLICIES
    labels = [POLICY_LABEL[p] for p in names]
    x = np.arange(len(names))
    ax = axes[0]
    means = [summary[p]["total_cost_usd"]["mean"] for p in names]
    base = summary["uniform"]["total_cost_usd"]["mean"]
    rel = [100.0 * (m / base - 1.0) for m in means]
    pc = {p: paired_out[p]["total_cost_minus_uniform_usd"] for p in names if p != "uniform"}
    lo = [100.0 * pc[p]["ci95_low"] / base if p != "uniform" else 0.0 for p in names]
    hi = [100.0 * pc[p]["ci95_high"] / base if p != "uniform" else 0.0 for p in names]
    err = np.array([[max(0.0, r - l), max(0.0, h - r)] for r, l, h in zip(rel, lo, hi)]).T
    ax.bar(x, rel, color=["0.6", "C1", "C0", "C2"], width=0.6, yerr=err, capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["uniform", "spending\nmix 0.8", "optimal\nstatic", "optimal\nadaptive"])
    ax.set_ylabel("mean total cost vs uniform (%)")
    ax.set_title("(a) cost, paired 95% CI")
    ax = axes[1]
    fa = [summary[p]["false_alarms_fleet"]["mean"] for p in names]
    fa_lo = [summary[p]["false_alarms_fleet"]["mean"] - 1.96 * summary[p]["false_alarms_fleet"]["sd"] / np.sqrt(FLEETS) for p in names]
    fa_hi = [summary[p]["false_alarms_fleet"]["mean"] + 1.96 * summary[p]["false_alarms_fleet"]["sd"] / np.sqrt(FLEETS) for p in names]
    ax.bar(x, fa, color=["0.6", "C1", "C0", "C2"], width=0.6,
           yerr=[np.array(fa) - np.array(fa_lo), np.array(fa_hi) - np.array(fa)], capsize=2)
    ax.axhline(A, color="k", lw=0.8, ls="-.")
    ax.set_xticks(x)
    ax.set_xticklabels(["uniform", "spending\nmix 0.8", "optimal\nstatic", "optimal\nadaptive"])
    ax.set_ylabel("mean false alarms per fleet")
    ax.set_title("(b) false alarms, 95% CI (dash-dot: $A$)")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.9, bottom=0.2, wspace=0.3)
    save_fig(fig, "fig_e8_adaptive.pdf", layout=False)


CT = None


def main():
    global CT
    t0 = time.time()
    CT = class_table()
    results, parts = {}, {}
    with ProcessPoolExecutor(max_workers=min(4, len(POLICIES)), initializer=init_worker,
                             initargs=(CT,)) as ex:
        for policy, res in ex.map(run_policy, POLICIES):
            parts[policy] = res
            print(f"  {policy}: {res['runtime_s']:.1f}s, mean FA {res['FA'].mean():.3f}, "
                  f"mean total {res['total'].mean():.0f}", flush=True)
    summary = {p: summarise(parts[p]) for p in POLICIES}
    paired_out = {}
    for p in POLICIES:
        if p == "uniform":
            continue
        paired_out[p] = {
            "total_cost_minus_uniform_usd": paired(parts[p]["total"] - parts["uniform"]["total"]),
            "false_alarms_minus_uniform": paired(parts[p]["FA"] - parts["uniform"]["FA"]),
        }
    if "optimal_adaptive" in parts and "optimal" in parts:
        paired_out["adaptive_minus_static_optimal"] = {
            "total_cost_usd": paired(parts["optimal_adaptive"]["total"] - parts["optimal"]["total"]),
            "false_alarms": paired(parts["optimal_adaptive"]["FA"] - parts["optimal"]["FA"]),
        }
    plot_e8(summary, paired_out)
    save_json({
        "experiment": "E8 adaptive allocation with renewal after detection (DESIGN 8.2, 8.3)",
        "A": A, "N": N, "years": YEARS, "horizon_epochs": H, "fleets": FLEETS, "batch": BATCH,
        "policies": POLICIES,
        "policy_definitions": {
            "uniform": "A/N per asset, split equally over 5 years",
            "spending_mix(0.8)": "per-asset spending mix with five-year pi, split equally over years",
            "optimal": "Theorem 1 over asset x year cells, unconditional Weibull pi_iy, delta = 1",
            "optimal_adaptive": "re-solve at each year start with unspent budget and conditional pi given "
                                "survival in the current life (renewal age)"},
        "renewal": "detection repairs the asset: new Weibull life from the next epoch; monitor restarts; "
                   "false alarms restart the monitor without renewal; undetected faults carry H - f",
        "lives_per_asset": K_LIVES,
        "summary": summary,
        "paired_vs_uniform_and_static": paired_out,
        "replans_per_fleet_run": 4,
        "runtime_s": round(time.time() - t0, 1),
    }, "e8_adaptive.json")
    print(f"E8 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
