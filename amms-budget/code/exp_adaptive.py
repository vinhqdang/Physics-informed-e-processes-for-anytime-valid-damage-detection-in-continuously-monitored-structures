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
A_LIST = [0.1, 0.25, 1.0]
RESERVE_FRAC = 0.2          # fraction of each fleet budget held back for restart draws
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


def initial_plan(policy, fleets, gam_list, A_plan):
    nb = len(fleets)
    plan = np.zeros((nb, N, YEARS))
    for b, fl in enumerate(fleets):
        if policy == "uniform":
            plan[b] = np.full((N, YEARS), A_plan / N / YEARS)
        elif policy == "spending_mix(0.8)":
            a_i = spending_mix(0.8, fl["pi"], A_plan)
            plan[b] = a_i[:, None] / YEARS
        else:                       # optimal and optimal_adaptive start from the static schedule
            pi_iy = weibull_year_probs(fl["scale"], fl["k"], YEARS)
            plan[b], _ = schedule_cells(pi_iy, fl["cD"], fl["cF"], gam_list[b], A_plan)
    return plan


def replan(plan, y, fleets, gam_list, life_start_years, pending_total, mon):
    """Year-start re-solve (adaptive). The future cells share the PENDING mass of the fleet: the
    budget not yet committed to started or spent chains (the monitor ledger, which already excludes
    every allocated past cell and every restart draw). Uses only the state before the year start
    (renewal times, the ledger) and the Weibull shapes; it never reads future onsets.
    Mass the re-solve leaves unallocated (slack) returns to the fleet reserve, so the ledger balances."""
    for b, fl in enumerate(fleets):
        pi_cond = weibull_year_probs(fl["scale"], fl["k"], YEARS, life_start=life_start_years[b],
                                     year_now=y)
        alpha_fut, _ = adaptive_cells(pi_cond[:, y:], fl["cD"], fl["cF"], gam_list[b],
                                      pending_total[b])
        slack = pending_total[b] - alpha_fut.sum()
        mon.reserve[b] += max(slack, 0.0)
        plan[b, :, y:] = alpha_fut
    return plan


def simulate_batch(policy, fleets, seed, A):
    nb = len(fleets)
    R = nb * N
    ct = CT
    gam_list = [ct["gamma"][fl["cls"]] for fl in fleets]
    plan = initial_plan(policy, fleets, gam_list, (1.0 - RESERVE_FRAC) * A)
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
    fleet_of_row = np.repeat(np.arange(nb), N)
    mon = CellMonitor(R, ct["mu0"], ct["lams"], YEARS, plan.reshape(R, YEARS),
                      fleet_of_row=fleet_of_row, fleet_budget=np.full(nb, A))
    ledger_err = 0.0
    rng = np.random.default_rng(seed)
    rows_all = np.arange(R)
    replans = 0
    for t in range(H):
        if t > 0 and t % EPY == 0 and policy == "optimal_adaptive":
            y = t // EPY
            life_years = (L.reshape(nb, N) / EPY)
            pend_f = mon.pending_mass()
            plan = replan(plan, y, fleets, gam_list, life_years, pend_f, mon)
            mon.set_pending_weights(rows_all, t, plan.reshape(R, YEARS))
            ledger_err = max(ledger_err, float(np.max(np.abs(mon.ledger()))))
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
    ledger_err = max(ledger_err, float(np.max(np.abs(mon.ledger()))))
    assert ledger_err <= 1e-9, ledger_err
    committed_f = A - mon.reserve
    assert np.all(committed_f <= A + 1e-9), committed_f.max()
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
        "committed_max": committed_f,
        "reserve_end": mon.reserve.copy(),
        "restart_draw_mass": mon.draws.reshape(nb, N).sum(axis=1),
        "unmonitored_events": mon.unmonitored.reshape(nb, N).sum(axis=1).astype(float),
        "ledger_err": np.full(nb, ledger_err),
    }


def run_policy(task):
    policy, A = task
    t0 = time.time()
    parts = {}
    for b0 in range(0, FLEETS, BATCH):
        fleets = fleet_batch(SEED0 + b0, min(BATCH, FLEETS - b0))
        out = simulate_batch(policy, fleets, seed=SEED0 + 5_000_000 + b0, A=A)
        for k, v in out.items():
            if k == "replans":
                continue
            parts.setdefault(k, []).append(np.asarray(v))
    res = {k: np.concatenate(v) for k, v in parts.items()}
    res["runtime_s"] = time.time() - t0
    return policy, A, res


def init_worker(ct):
    global CT
    CT = ct


def ci(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "se": float(x.std(ddof=1) / np.sqrt(x.size)),
            "ci95_low": float(x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(x.size)),
            "ci95_high": float(x.mean() + 1.96 * x.std(ddof=1) / np.sqrt(x.size)),
            "p2_5": float(np.percentile(x, 2.5)), "p97_5": float(np.percentile(x, 97.5))}


def paired(d):
    d = np.asarray(d, dtype=float)
    half = 1.96 * d.std(ddof=1) / np.sqrt(d.size)
    return {"mean": float(d.mean()), "ci95_low": float(d.mean() - half),
            "ci95_high": float(d.mean() + half), "share_negative": float(np.mean(d < 0))}


def summarise(res, A):
    det_sum = res["det"].sum()
    faults = res["faults"].sum()
    return {
        "budget_A": A,
        "expected_false_alarms_per_fleet": ci(res["FA"]),
        "E_FA_over_A": float(res["FA"].mean() / A),
        "P_any_false_alarm": float(np.mean(res["FA"] > 0)),
        "committed_mass_max_over_fleets": float(res["committed_max"].max()),
        "committed_mass_mean": float(res["committed_max"].mean()),
        "reserve_end_min": float(res["reserve_end"].min()),
        "restart_draw_mass_mean": float(res["restart_draw_mass"].mean()),
        "unmonitored_restart_events_per_fleet": ci(res["unmonitored_events"]),
        "unmonitored_restart_events_total": int(res["unmonitored_events"].sum()),
        "faults_per_fleet": ci(res["faults"]),
        "detection_rate": float(det_sum / max(faults, 1)),
        "undetected_faults_per_fleet": ci(res["undet"]),
        "mean_delay_days_detected": float(res["delay_det"].sum() / max(det_sum, 1)),
        "total_cost_usd": ci(res["total"]),
        "money_usd": ci(res["money"]),
        "co2_kg": ci(res["co2"]),
        "ledger_max_abs_residual": float(res["ledger_err"].max()),
    }


def plot_e8(summary_by_A, paired_by_A):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    A1 = 1.0
    summ, pair = summary_by_A[A1], paired_by_A[A1]
    names = POLICIES
    x = np.arange(len(names))
    colours = ["0.6", "C1", "C0", "C2"]
    base = summ["uniform"]["total_cost_usd"]["mean"]
    rel = [100.0 * (summ[p]["total_cost_usd"]["mean"] / base - 1.0) for p in names]
    lo = [0.0] + [100.0 * pair[p]["total_cost_minus_uniform_usd"]["ci95_low"] / base for p in names[1:]]
    hi = [0.0] + [100.0 * pair[p]["total_cost_minus_uniform_usd"]["ci95_high"] / base for p in names[1:]]
    err = np.array([[max(0.0, r - l), max(0.0, h - r)] for r, l, h in zip(rel, lo, hi)]).T
    ax = axes[0]
    ax.bar(x, rel, color=colours, width=0.6, yerr=err, capsize=2)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["uniform", "spending\nmix 0.8", "optimal\nstatic", "optimal\nadaptive"])
    ax.set_ylabel("mean total cost vs uniform (%)")
    ax.set_title("(a) cost at $A$=1, paired 95% CI")
    ax = axes[1]
    for p, col, mk in zip(names, colours, ["o", "s", "D", "^"]):
        Am = np.array(A_LIST)
        m = np.array([summary_by_A[a][p]["expected_false_alarms_per_fleet"]["mean"] for a in A_LIST])
        e = np.array([summary_by_A[a][p]["expected_false_alarms_per_fleet"]["se"] for a in A_LIST])
        ax.errorbar(Am, m, yerr=1.96 * e, marker=mk, ms=3.5, capsize=2, color=col, label=POLICY_LABEL[p])
    ax.plot(A_LIST, A_LIST, color="k", lw=0.8, ls="-.")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(A_LIST)
    ax.set_xticklabels([str(a) for a in A_LIST])
    ax.set_xlabel("fleet budget $A$")
    ax.set_ylabel("expected false alarms per fleet")
    ax.set_title("(b) $E[\\mathrm{FA}]$ vs $A$ (dash-dot: $A$)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.27, wspace=0.32)
    save_fig(fig, "fig_e8_adaptive.pdf", layout=False)


CT = None


def main():
    global CT
    t0 = time.time()
    CT = class_table()
    tasks = [(p, a) for a in A_LIST for p in POLICIES]
    parts = {}
    with ProcessPoolExecutor(max_workers=4, initializer=init_worker, initargs=(CT,)) as ex:
        for policy, A, res in ex.map(run_policy, tasks):
            parts[(policy, A)] = res
            print(f"  A={A} {policy}: {res['runtime_s']:.1f}s, E[FA] {res['FA'].mean():.4f}, "
                  f"max committed {res['committed_max'].max():.6f}, "
                  f"unmonitored {int(res['unmonitored_events'].sum())}", flush=True)
    summary_by_A, paired_by_A, out_A = {}, {}, {}
    for A in A_LIST:
        summ = {p: summarise(parts[(p, A)], A) for p in POLICIES}
        pair = {}
        for p in POLICIES[1:]:
            pair[p] = {
                "total_cost_minus_uniform_usd": paired(parts[(p, A)]["total"] - parts[("uniform", A)]["total"]),
                "false_alarms_minus_uniform": paired(parts[(p, A)]["FA"] - parts[("uniform", A)]["FA"]),
            }
        if ("optimal_adaptive", A) in parts:
            pair["adaptive_minus_static_optimal"] = {
                "total_cost_usd": paired(parts[("optimal_adaptive", A)]["total"] - parts[("optimal", A)]["total"]),
                "false_alarms": paired(parts[("optimal_adaptive", A)]["FA"] - parts[("optimal", A)]["FA"]),
            }
        summary_by_A[A], paired_by_A[A] = summ, pair
        out_A[str(A)] = {"summary": summ, "paired_vs_uniform_and_static": pair}
    plot_e8(summary_by_A, paired_by_A)
    save_json({
        "experiment": "E8 adaptive allocation with renewal after detection and fleet reserve (DESIGN 8.2, 8.3)",
        "A_list": A_LIST, "reserve_fraction": RESERVE_FRAC, "N": N, "years": YEARS,
        "horizon_epochs": H, "fleets": FLEETS, "batch": BATCH, "policies": POLICIES,
        "policy_definitions": {
            "uniform": "(1-rho)A/N per asset, split equally over 5 years",
            "spending_mix(0.8)": "per-asset spending mix on (1-rho)A with five-year pi, split equally over years",
            "optimal": "Theorem 1 over asset x year cells on (1-rho)A, unconditional Weibull pi_iy, delta = 1",
            "optimal_adaptive": "optimal at year 0; at each year start re-solve the pending mass of the fleet "
                                "(ledger) over future cells with conditional pi given the renewal age"},
        "reserve_accounting": ("fleet budget A = reserve + spent + active + pending; restarts move active mass to "
                               "spent and draw a fresh block mass from the fleet reserve; masses are never re-used; "
                               "replan redistributes only the pending mass; slack returns to the reserve"),
        "guarantee": "E[false alarms per fleet] <= A (reserve supermartingale: each chain's alarm probability is "
                     "at most its drawn mass, and total drawn mass <= A)",
        "renewal": "detection repairs the asset: new Weibull life from the next epoch; monitor restarts; "
                   "false alarms restart the monitor without renewal; undetected faults carry H - f",
        "lives_per_asset": K_LIVES,
        "results": out_A,
        "runtime_s": round(time.time() - t0, 1),
    }, "e8_adaptive.json")
    print(f"E8 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
