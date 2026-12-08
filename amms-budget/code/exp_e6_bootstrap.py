"""E6 bootstrap: engine-level resampling of the C-MAPSS evaluation set (RUL threshold 150).

The 50 evaluation engines of each subset are resampled with replacement (2000 draws, fixed seed); the
same resampled engines are used for every policy (paired). Per draw we record
  - the change of the total cost versus uniform, in percent of the uniform cost,
  - the mean delay (cycles, all 50 engines; every engine is detected, so no censoring issue),
  - the realised gain (uniform minus optimal, USD) and the model-predicted gain (uniform minus optimal of the
    model cost cF alpha + cD (log(1/alpha) + kappa_eff) / gamma_eff, per engine, from the calibrated
    delay model), and their ratio.
Per-engine costs are rebuilt from results/e6_cmapss.json (early alarms, delays, alphas) and checked
against the stored subset totals before resampling.

Outputs: results/e6_bootstrap.json.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import RESULTS, save_json  # noqa: E402

N_BOOT = 2000
SEED = 6061
HR = "150"
REF = "uniform"


def load_e6():
    with open(os.path.join(RESULTS, "e6_cmapss.json"), encoding="utf-8") as fh:
        return json.load(fh)


def pct_ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return {"mean": float(np.mean(x)), "ci95_low": float(lo), "ci95_high": float(hi)}


def subset_arrays(sub, crit):
    """Per-engine arrays, policy x engine: cost (USD), delay (cycles), model J (USD), alpha."""
    pols = list(sub["healthy_window_sensitivity"][HR].keys())
    gam, kap = sub["gamma_eff"], sub["kappa_eff"]
    units = [r["unit"] for r in sub["healthy_window_sensitivity"][HR][REF]["per_engine"]]
    cF = np.array([crit[str(u % 3)]["cF"] for u in units], dtype=float)
    cD = np.array([crit[str(u % 3)]["cD"] for u in units], dtype=float)
    cost, delay, J, alpha = {}, {}, {}, {}
    for p in pols:
        pe = sub["healthy_window_sensitivity"][HR][p]["per_engine"]
        assert [r["unit"] for r in pe] == units
        FA = np.array([r["early_alarms_RUL_gt_H"] for r in pe], dtype=float)
        d = np.array([r["delay_cycles"] for r in pe], dtype=float)
        al = np.array([r["alpha"] for r in pe], dtype=float)
        cost[p] = cF * FA + cD * d
        delay[p] = d
        alpha[p] = al
        J[p] = cF * al + cD * (np.log(1.0 / al) + kap) / gam
        stored = sub["healthy_window_sensitivity"][HR][p]["total_cost_usd_censored_lower_bound"]
        assert abs(cost[p].sum() - stored) < 1e-6 * max(1.0, abs(stored)), (p, cost[p].sum(), stored)
    return pols, cost, delay, J, alpha


def main():
    t0 = time.time()
    e6 = load_e6()
    crit = e6["criticality_classes"]["id_mod_3"]
    rng = np.random.default_rng(SEED)
    out = {"experiment": "E6 bootstrap over the 50 evaluation engines per subset (RUL threshold 150)",
           "n_bootstrap": N_BOOT, "seed": SEED, "resampling": "engines with replacement, same draws for all policies",
           "interval": "percentile 95% bootstrap interval", "subsets": {}}
    for name in ["FD001", "FD003"]:
        sub = e6["subsets"][name]
        pols, cost, delay, J, alpha = subset_arrays(sub, crit)
        n = len(next(iter(cost.values())))
        idx = rng.integers(0, n, size=(N_BOOT, n))
        base_cost = cost[REF]
        uni_alpha = alpha[REF]
        res = {"subset": name, "engines": n, "policies": {}}
        boot_gain_real = np.sum((base_cost - cost["optimal"])[idx], axis=1)
        boot_gain_model = np.sum((J[REF] - J["optimal"])[idx], axis=1)
        full_real = float(base_cost.sum() - cost["optimal"].sum())
        full_model = float(np.sum(J[REF] - J["optimal"]))
        for p in pols:
            c_b = np.sum(cost[p][idx], axis=1)
            u_b = np.sum(base_cost[idx], axis=1)
            chg = 100.0 * (c_b - u_b) / u_b
            d_b = np.mean(delay[p][idx], axis=1)
            full_chg = 100.0 * (cost[p].sum() - base_cost.sum()) / base_cost.sum()
            equal_uniform = bool(np.allclose(alpha[p], uni_alpha, rtol=0, atol=1e-12))
            res["policies"][p] = {
                "total_cost_usd_point": float(cost[p].sum()),
                "change_vs_uniform_pct_point": float(full_chg),
                "change_vs_uniform_pct": pct_ci(chg),
                "mean_delay_cycles_point": float(delay[p].mean()),
                "mean_delay_cycles": pct_ci(d_b),
                "equal_to_uniform_by_construction": equal_uniform,
            }
        res["gain_uniform_minus_optimal"] = {
            "realised_usd_point": full_real,
            "realised_usd": pct_ci(boot_gain_real),
            "model_predicted_usd_point": full_model,
            "model_predicted_usd": pct_ci(boot_gain_model),
            "realised_over_predicted_point": float(full_real / full_model),
            "realised_over_predicted": pct_ci(boot_gain_real / boot_gain_model),
            "share_draws_realised_positive": float(np.mean(boot_gain_real > 0)),
        }
        out["subsets"][name] = res
        print(f"{name}: realised gain {full_real:.0f} USD [{np.percentile(boot_gain_real, 2.5):.0f}, "
              f"{np.percentile(boot_gain_real, 97.5):.0f}], model {full_model:.0f} USD "
              f"[{np.percentile(boot_gain_model, 2.5):.0f}, {np.percentile(boot_gain_model, 97.5):.0f}]",
              flush=True)
        for p in pols:
            r = res["policies"][p]
            print(f"  {p:22s} change {r['change_vs_uniform_pct_point']:+.2f}% "
                  f"[{r['change_vs_uniform_pct']['ci95_low']:+.2f}, {r['change_vs_uniform_pct']['ci95_high']:+.2f}]"
                  f"  delay {r['mean_delay_cycles_point']:.2f} "
                  f"[{r['mean_delay_cycles']['ci95_low']:.2f}, {r['mean_delay_cycles']['ci95_high']:.2f}]"
                  f"{'  (= uniform by construction)' if r['equal_to_uniform_by_construction'] else ''}",
                  flush=True)
    out["runtime_s"] = round(time.time() - t0, 2)
    save_json(out, "e6_bootstrap.json")
    print(f"E6 bootstrap done in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
