"""E3 at high heterogeneity: analytic robustness on the E7 fleets (s in {1.0, 2.0}, A = 1).

Same design as the E3 robustness analysis in exp_fleet.py (DESIGN 8.3), evaluated on the E7 heterogeneity
construction of exp_heterogeneity.py (N = 60 assets, cD_i and pi_i spread with s, fleet means of cF, cD and
pi held at the base values). True inputs: cF, cD, pi of the fleet and the theoretical gamma of the motor
class. Each plug-in input (gamma, pi, cD) is multiplied by an independent lognormal factor exp(sigma eps).
Each plug-in policy is evaluated under the TRUE inputs with the model bound
    J = sum_i cF_i alpha_i + cD_i pi_i (log(1/alpha_i) + kappa) / gamma,
where kappa is the restart constant of the motor class (it does not change the optimal split).

Reported per (s, sigma, policy), over the fleets and draws:
  - regret versus the true optimum (Theorem 1 with the true inputs), relative (%);
  - share of draws whose true cost is above the uniform split (%);
  - gain versus uniform, in % of the uniform cost (mean and 95% range of draws).
The fleets are the first FLEETS fleets of E7 (same seeds), so the analytic and realised experiments use the same
fleets. Shrinkage uses the same tau values as the main E2 table.

Outputs: results/e3_robust_highhet.json.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json  # noqa: E402
from alloc import optimal, optimal_shrunk, risk_weighted_mix, uniform  # noqa: E402
from fleet import class_table, model_cost  # noqa: E402
import exp_heterogeneity as E7  # noqa: E402

S_VALUES = [1.0, 2.0]
SIGMAS = [0.25, 0.5, 1.0]
POLICIES = ["optimal", "optimal_shrunk(0.25)", "optimal_shrunk(0.5)", "risk_weighted_mix(0.8)"]
A = 1.0
N_DRAWS = 20
FLEETS = E7.FLEETS
LO, HI = 1e-8, 0.5


def ci(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            "p2_5": float(np.percentile(x, 2.5)), "p97_5": float(np.percentile(x, 97.5))}


def plug_in(pol, a_h, pi_h, cF, lo, hi):
    if pol == "optimal":
        return optimal(a_h, cF, A, lo, hi)
    if pol == "optimal_shrunk(0.25)":
        return optimal_shrunk(a_h, cF, A, 0.25, lo, hi)
    if pol == "optimal_shrunk(0.5)":
        return optimal_shrunk(a_h, cF, A, 0.5, lo, hi)
    if pol == "risk_weighted_mix(0.8)":
        return risk_weighted_mix(0.8, pi_h, A)
    raise KeyError(pol)


def run(s, s_index, base, kap):
    gam0 = base["gamma"]
    lo, hi = np.full(E7.N, LO), np.full(E7.N, HI)
    acc = {sig: {p: {"regret": [], "worse": [], "gain_pct": []} for p in POLICIES} for sig in SIGMAS}
    oracle_gain_pct = []
    for r in range(FLEETS):
        fl = E7.make_e7_fleet(E7.SEED_BASE + 100000 * s_index + r, s, base)
        cF, cD, pi = fl["cF"], fl["cD"], fl["pi"]
        J = lambda al: float(np.sum(model_cost(al, cF, cD, pi, gam0, kap)))  # noqa: E731
        uni = uniform(E7.N, A)
        J_uni = J(uni)
        opt_true = optimal(cD * pi / gam0, cF, A, lo, hi)
        J_opt = J(opt_true)
        oracle_gain_pct.append(100.0 * (J_uni - J_opt) / J_uni)
        for si, sig in enumerate(SIGMAS):
            rng = np.random.default_rng(9000 + 1000 * si + 10 * s_index + r)
            for _ in range(N_DRAWS):
                eg = np.exp(sig * rng.standard_normal(E7.N))
                ep = np.exp(sig * rng.standard_normal(E7.N))
                ec = np.exp(sig * rng.standard_normal(E7.N))
                pi_h = np.minimum(pi * ep, 1.0 - 1e-9)
                a_h = cD * ec * pi_h / (gam0 * eg)
                for p in POLICIES:
                    al = plug_in(p, a_h, pi_h, cF, lo, hi)
                    J_hat = J(al)
                    acc[sig][p]["regret"].append((J_hat - J_opt) / J_opt)
                    acc[sig][p]["worse"].append(J_hat > J_uni)
                    acc[sig][p]["gain_pct"].append(100.0 * (J_uni - J_hat) / J_uni)
    res = {}
    for sig in SIGMAS:
        res[str(sig)] = {"sigma": sig, "policies": {}}
        for p in POLICIES:
            reg = np.array(acc[sig][p]["regret"])
            worse = np.array(acc[sig][p]["worse"], dtype=float)
            gp = np.array(acc[sig][p]["gain_pct"])
            res[str(sig)]["policies"][p] = {
                "regret_vs_true_optimal_pct": ci(100.0 * reg),
                "share_draws_worse_than_uniform_pct": float(100.0 * worse.mean()),
                "gain_vs_uniform_pct_of_uniform_cost": ci(gp),
            }
            print(f"  s={s} sigma={sig} {p:22s}: regret {100 * reg.mean():.2f}% "
                  f"[{100 * np.percentile(reg, 2.5):.2f}, {100 * np.percentile(reg, 97.5):.2f}], "
                  f"worse than uniform {100 * worse.mean():.1f}%, gain {gp.mean():.2f}% of uniform",
                  flush=True)
    return res, ci(np.array(oracle_gain_pct))


def main():
    t0 = time.time()
    ct = class_table()
    kap = float(ct["kappa"][E7.DELTA_BAR_CLASS])
    base = E7.base_parameters(ct)
    out = {
        "experiment": "E3 robustness at high heterogeneity (section 8.3), E7 construction, A = 1",
        "A": A, "N_assets": E7.N, "fleets_per_s": FLEETS, "draws_per_fleet": N_DRAWS,
        "s_values": S_VALUES, "sigmas": SIGMAS, "policies": POLICIES,
        "perturbed_inputs": ["gamma", "pi", "cD (multiplicative lognormal exp(sigma eps), independent)"],
        "base_parameters_fleet_means": base,
        "kappa_restart_motor": kap,
        "evaluation": ("expected model cost under the true inputs (analytic); regret relative to the true "
                       "optimum; gain versus the uniform split in % of the uniform cost; ranges are the "
                       "2.5 and 97.5 percentiles over fleets and draws"),
        "oracle_gain_vs_uniform_pct_of_uniform_cost": {},
        "results": {},
    }
    for s in S_VALUES:
        s_index = E7.S_LIST.index(s)
        res, oracle = run(s, s_index, base, kap)
        out["results"][str(s)] = {"s": s, "sigmas": res}
        out["oracle_gain_vs_uniform_pct_of_uniform_cost"][str(s)] = oracle
        print(f"  s={s} oracle (true inputs) gain vs uniform {oracle['mean']:.2f}% of uniform cost", flush=True)
    out["runtime_s"] = round(time.time() - t0, 1)
    save_json(out, "e3_robust_highhet.json")
    print(f"E3 high heterogeneity done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
