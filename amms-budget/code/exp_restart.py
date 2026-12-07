"""E5: budget over K re-commissioning cycles (Proposition 3).

Representative asset: motor class (nominal parameters). Per-cycle model cost
delta^k (cF alpha_k + a log(1/alpha_k)), with a = cD pi / gamma; lifetime budget alpha_tot = 0.05.
Schedules: optimal (Proposition 3), equal split, harmonic 1/(k+1)^2, Bonferroni.
Note: the Bonferroni split alpha_tot / K is the same allocation as the equal split; it is
reported separately for completeness and is identical by construction.

Simulation check per cycle (cycle length 365 epochs, change at epoch 0 for the delay):
healthy false-alarm probability within the cycle and mean detection delay, compared with
alpha_k and the Lemma 2 bound.

Outputs: results/e5_restart.json, figures/fig_e5_restart.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from alloc import restart_schedule, equal, harmonic, objective  # noqa: E402
from eproc import mu0, bet_grid, kappa, alarm_times, score, delay_bound  # noqa: E402
import fleet as F  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

K = 10
ALPHA_TOT = 0.05
DELTAS = [1.0, 0.95, 0.9, 0.8]
CYCLE_LEN = 365
N_FA = 10000
N_DELAY = 2000
T_CAP = 20000
SEED = 5150


def sim_cycle_stats(alpha, seed, m0, lams):
    """Monte Carlo FA probability within one cycle (healthy) and mean delay (shift Delta=1)."""
    rng = np.random.default_rng(seed)
    fa_hits = 0
    chunk = 2000
    for c0 in range(0, N_FA, chunk):
        X = score(rng.standard_normal((min(chunk, N_FA - c0), CYCLE_LEN)))
        fa_hits += int(np.sum(alarm_times(X, m0, [alpha], lams)[0] >= 0))
    p_fa = fa_hits / N_FA
    delays = []
    for c0 in range(0, N_DELAY, 500):
        X = score(rng.normal(1.0, 1.0, (min(500, N_DELAY - c0), T_CAP)))
        first = alarm_times(X, m0, [alpha], lams)[0]
        delays.append(np.where(first >= 0, first + 1, T_CAP))
    d = np.concatenate(delays)
    return {"p_fa_within_cycle": p_fa, "mean_delay_delta1": float(d.mean()),
            "censored_fraction": float(np.mean(d >= T_CAP))}


def main():
    t0 = time.time()
    m0 = mu0(3.0)
    lams = bet_grid(m0, 12)
    ct = F.class_table()
    c = 1  # motor
    pi = float(F.PI5[c])
    cF, cD = (float(v[c]) for v in F.class_costs())
    gamma = float(ct["gamma"][c])
    kap = float(ct["kappa_single"][c])  # fresh monitor each cycle: no start-time deficit
    a = cD * pi / gamma
    const_per_cycle = cD * pi * kap / gamma
    print(f"motor: pi={pi} cF={cF} cD={cD:.2f} gamma={gamma:.4f} a={a:.2f} kappa={kap:.3f}",
          flush=True)

    schedules = {}
    results = {}
    for delta in DELTAS:
        opt, nu = restart_schedule(a, cF, ALPHA_TOT, K, delta)
        eq = equal(ALPHA_TOT, K)
        har = harmonic(ALPHA_TOT, K)
        bon = np.full(K, ALPHA_TOT / K)
        disc = delta ** np.arange(K)
        sch = {"optimal": opt, "equal": eq, "harmonic": har, "bonferroni": bon}
        schedules[str(delta)] = {k: v.tolist() for k, v in sch.items()}
        res = {}
        for name, al in sch.items():
            obj = float(np.sum(disc * (cF * al + a * np.log(1.0 / al))))
            with_const = obj + float(np.sum(disc * const_per_cycle))
            res[name] = {
                "alpha_per_cycle": al.tolist(),
                "sum_alpha": float(al.sum()),
                "discounted_objective": obj,
                "discounted_model_cost_with_constant": with_const,
                "discounted_bound_D_cost": float(np.sum(disc * (cF * al + cD * pi * delay_bound(
                    al, gamma, kap)))),
                "optimal_nu": float(nu) if name == "optimal" else None,
            }
        results[str(delta)] = {"delta": delta, "schedules": res}
        print(f"delta={delta}: optimal obj {res['optimal']['discounted_objective']:.3f}, "
              f"equal {res['equal']['discounted_objective']:.3f}, "
              f"harmonic {res['harmonic']['discounted_objective']:.3f}", flush=True)

    # simulation check, one simulation per distinct alpha value
    unique = sorted({round(float(x), 12) for d in schedules.values()
                     for v in d.values() for x in v})
    sim = {}
    for i, al in enumerate(unique):
        sim[al] = sim_cycle_stats(al, SEED + i, m0, lams)
    print(f"simulated {len(unique)} distinct per-cycle levels", flush=True)

    for delta in DELTAS:
        for name, al_list in schedules[str(delta)].items():
            per_cycle = []
            sim_cost = 0.0
            disc = delta ** np.arange(K)
            for k, al in enumerate(al_list):
                s = sim[round(float(al), 12)]
                bound = float(delay_bound(al, gamma, kap))
                per_cycle.append({
                    "cycle": k, "alpha_k": al, "bound_D": bound,
                    "p_fa_within_cycle": s["p_fa_within_cycle"],
                    "mean_delay_delta1": s["mean_delay_delta1"],
                    "censored_fraction": s["censored_fraction"],
                    "mean_delay_over_bound": s["mean_delay_delta1"] / bound,
                })
                sim_cost += disc[k] * (cF * s["p_fa_within_cycle"] + cD * pi * s["mean_delay_delta1"])
            results[str(delta)]["schedules"][name]["simulated_cycles"] = per_cycle
            results[str(delta)]["schedules"][name]["simulated_discounted_cost"] = float(sim_cost)

    out = {
        "experiment": "E5 re-commissioning schedule (Proposition 3)",
        "representative_asset": {"class": "motor", "pi": pi, "cF_usd": cF, "cD_usd_per_epoch": cD,
                                 "gamma": gamma, "kappa": kap, "a": a},
        "K": K, "alpha_tot": ALPHA_TOT, "deltas": DELTAS,
        "bonferroni_note": "identical to equal split by construction",
        "simulation": {"cycle_length_epochs": CYCLE_LEN, "n_fa_runs": N_FA,
                       "n_delay_runs": N_DELAY, "t_cap": T_CAP, "seed": SEED,
                       "distinct_levels": len(unique)},
        "results": results,
        "runtime_s": round(time.time() - t0, 1),
    }
    save_json(out, "e5_restart.json")

    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    ax = axes[0]
    ks = np.arange(K)
    for name, mk in (("optimal", "D"), ("equal", "o"), ("harmonic", "s")):
        ax.plot(ks, schedules["0.9"][name], marker=mk, ms=3.5, label=name)
    ax.set_xlabel("cycle $k$")
    ax.set_ylabel(r"per-cycle budget $\alpha_k$")
    ax.set_title(r"(a) budgets, $\delta=0.9$")
    ax.legend(frameon=False)
    ax = axes[1]
    width = 0.2
    names = ["optimal", "equal", "harmonic", "bonferroni"]
    for j, name in enumerate(names):
        vals = [results[str(d)]["schedules"][name]["discounted_objective"] for d in DELTAS]
        ax.bar(np.arange(len(DELTAS)) + (j - 1.5) * width, vals, width=width, label=name)
    ax.set_xticks(np.arange(len(DELTAS)))
    ax.set_xticklabels([str(d) for d in DELTAS])
    ax.set_xlabel(r"discount $\delta$")
    ax.set_ylabel("discounted model objective (USD)")
    ax.set_title("(b) discounted cost by schedule")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, "fig_e5_restart.pdf")
    print(f"E5 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
