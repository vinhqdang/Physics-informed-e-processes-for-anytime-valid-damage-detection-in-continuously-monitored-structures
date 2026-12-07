"""E7 heterogeneity (DESIGN 8.3): when does optimising the split pay off?

Base parameters are fleet means of the E2 fleets (cF, cD, five-year fault probability pi, and the
growth rate gamma of a unit mean shift). Heterogeneity s multiplies the evidence weights:
    a_i = cD_i pi_i / gamma,  log a_i ~ log abar + s eps_i,  eps_i ~ N(0, 1) (approximately),
realised through two independent factors: cD_i = cD_bar exp(s e^c_i), and pi_i = 1 - (1 - pi_bar)^{exp(s e^p_i)}
with e^c, e^p ~ N(0, 1/2). pi_i = pi_bar exactly when s = 0. The fault onset is Bernoulli(pi_i) with a
uniform onset epoch over the horizon (the Weibull shape is not needed for this experiment).

Predicted gain (Proposition 1): S KL(p || u), S = sum_i a_i, p_i = a_i / S, u_i = 1/N, for the realised
a_i of each fleet, with the closed form checked against the numerical Theorem 1 model cost.
Realised gain: simulated cost (cF per false alarm and cD_i per epoch of undetected degradation) of the
start-time e-process under uniform, spending_mix(0.8) and optimal allocations, with common random numbers.

Outputs: results/e7_heterogeneity.json, figures/fig_e7_heterogeneity.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from alloc import optimal, uniform, spending_mix  # noqa: E402
from eproc import score, start_logW_rows  # noqa: E402
import fleet as F  # noqa: E402
from fleet import class_table, detection_metrics, run_eprocess_alarms, R_START, H  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

N = 60
A = 1.0
S_LIST = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
FLEETS = 500
CHUNK = 100
SEED_BASE = 30000
DELTA_BAR_CLASS = 1               # class with mean shift DELTA = 1.0 (motor) gives gamma_bar
RHO = F.RHO


def base_parameters(ct, n_ref=200):
    """Fleet means from the E2 fleets (SEED0 = 1000)."""
    cF, cD, pi = [], [], []
    for r in range(n_ref):
        fl = F.make_fleet(1000 + r, rho=RHO)
        cF.append(fl["cF"].mean())
        cD.append(fl["cD"].mean())
        pi.append(fl["pi"].mean())
    return dict(cF=float(np.mean(cF)), cD=float(np.mean(cD)), pi=float(np.mean(pi)),
                gamma=float(ct["gamma"][DELTA_BAR_CLASS]), delta=float(F.DELTA[DELTA_BAR_CLASS]))


def make_e7_fleet(seed, s, base):
    rng = np.random.default_rng(seed)
    e_c = rng.standard_normal(N) / np.sqrt(2.0)
    e_p = rng.standard_normal(N) / np.sqrt(2.0)
    cD = base["cD"] * np.exp(s * e_c)
    pi = 1.0 - (1.0 - base["pi"]) ** np.exp(s * e_p)
    has = rng.uniform(size=N) < pi
    f = np.where(has, np.floor(rng.uniform(size=N) * H).astype(int), H)
    return dict(cD=cD, pi=pi, f=f, cF=np.full(N, base["cF"]))


def fleet_scores(fl, seed, delta):
    rng = np.random.default_rng(seed + 7_000_000)
    z = rng.standard_normal((N, H))
    t = np.arange(H)
    return z + delta * (t[None, :] >= fl["f"][:, None])


def kl_uniform(a):
    """KL(p || u) for p_i = a_i / sum a (no scale factor)."""
    p = a / a.sum()
    return float(np.sum(p * np.log(p * a.size)))


def run_s(s, base, ct, s_index):
    lams = ct["lams"]
    m0 = ct["mu0"]
    gam = base["gamma"]
    out = {k: [] for k in ["pred_gain", "realised_uni", "realised_spm", "realised_opt",
                           "model_gain", "S", "KL", "sd_log_a", "pi_mean", "cD_mean",
                           "alpha_opt_max", "alpha_opt_min"]}
    fleets = []
    for r in range(FLEETS):
        fleets.append(make_e7_fleet(SEED_BASE + 100000 * s_index + r, s, base))
    for c0 in range(0, FLEETS, CHUNK):
        batch = fleets[c0:c0 + CHUNK]
        Xs, fs, cDs, cFs = [], [], [], []
        for k, fl in enumerate(batch):
            seed = SEED_BASE + 100000 * s_index + c0 + k
            Xs.append(score(fleet_scores(fl, seed, base["delta"])))
            fs.append(fl["f"])
            cDs.append(fl["cD"])
            cFs.append(fl["cF"])
        X = np.concatenate(Xs)
        f_f = np.concatenate(fs)
        cD_f = np.concatenate(cDs)
        cF_f = np.concatenate(cFs)
        lw = start_logW_rows(X, m0, lams, R_START)
        rows = len(batch)
        for k, fl in enumerate(batch):
            a = fl["cD"] * fl["pi"] / gam
            al = {"uniform": uniform(N, A),
                  "spending_mix(0.8)": spending_mix(0.8, fl["pi"], A),
                  "optimal": optimal(a, fl["cF"], A)}
            sl = slice(k * N, (k + 1) * N)
            cost = {}
            for name, alpha in al.items():
                alarms = run_eprocess_alarms(X[sl], m0, alpha, lams, R=R_START, logW0=lw[sl],
                                             stop_at=f_f[sl])
                m = detection_metrics(alarms, f_f[sl], cD_f[sl], np.zeros(N), cF_f[sl],
                                      np.zeros(N), rho=0.0)
                cost[name] = float(m["total"].sum())
            S = a.sum()
            kl = kl_uniform(a)
            out["pred_gain"].append(S * kl)           # Proposition 1: S KL(p || u)
            out["S"].append(float(S))
            out["KL"].append(kl)
            out["realised_uni"].append(cost["uniform"] - cost["optimal"])
            out["realised_spm"].append(cost["spending_mix(0.8)"] - cost["optimal"])
            out["model_gain"].append(float(np.sum(a * np.log(1.0 / al["uniform"]))
                                           - np.sum(a * np.log(1.0 / al["optimal"]))))
            out["realised_opt"].append(cost["optimal"])
            out["sd_log_a"].append(float(np.std(np.log(a), ddof=1)))
            out["pi_mean"].append(float(fl["pi"].mean()))
            out["cD_mean"].append(float(fl["cD"].mean()))
            out["alpha_opt_max"].append(float(al["optimal"].max()))
            out["alpha_opt_min"].append(float(al["optimal"].min()))
        print(f"    s={s} fleets {c0 + rows}/{FLEETS}", flush=True)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def paired(d):
    d = np.asarray(d, dtype=float)
    sd = float(np.std(d, ddof=1))
    half = 1.96 * sd / np.sqrt(d.size)
    return {"mean": float(d.mean()), "ci95_low": float(d.mean() - half),
            "ci95_high": float(d.mean() + half), "sd": sd}


def slope_or_nan(x, y):
    """Least-squares slope of y on x; NaN when x has no spread (s = 0: all weights equal)."""
    x = np.asarray(x, dtype=float)
    if np.std(x) <= 1e-9 * max(1.0, np.mean(np.abs(x))):
        return float("nan")
    return float(np.polyfit(x, np.asarray(y, dtype=float), 1)[0])


def summarise_s(s, o, base):
    cost_u = o["realised_opt"] + o["realised_uni"]
    cost_s = o["realised_opt"] + o["realised_spm"]
    return {
        "s": s,
        "fleets": FLEETS,
        "sd_log_a_mean": float(o["sd_log_a"].mean()),
        "S_mean": float(o["S"].mean()),
        "KL_mean": float(o["KL"].mean()),
        "predicted_gain_S_KL_usd": paired(o["pred_gain"]),
        "model_gain_numerical_usd": paired(o["model_gain"]),
        "realised_gain_uniform_minus_optimal_usd": paired(o["realised_uni"]),
        "realised_gain_spending_mix_minus_optimal_usd": paired(o["realised_spm"]),
        "realised_cost_uniform_usd": paired(cost_u),
        "realised_cost_spending_mix_usd": paired(cost_s),
        "realised_cost_optimal_usd": paired(o["realised_opt"]),
        "gain_pct_of_uniform_cost": float(100.0 * o["realised_uni"].mean() / cost_u.mean()),
        "gain_pct_of_spending_mix_cost": float(100.0 * o["realised_spm"].mean() / cost_s.mean()),
        "predicted_over_realised_slope": slope_or_nan(o["pred_gain"], o["realised_uni"]),
        "share_fleets_optimal_better": float(np.mean(o["realised_uni"] > 0)),
        "alpha_opt_min_mean": float(o["alpha_opt_min"].mean()),
        "alpha_opt_max_mean": float(o["alpha_opt_max"].mean()),
    }


def plot_e7(results, base):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    ax = axes[0]
    xs = [r["predicted_gain_S_KL_usd"]["mean"] for r in results]
    ys = [r["realised_gain_uniform_minus_optimal_usd"]["mean"] for r in results]
    lo = [r["realised_gain_uniform_minus_optimal_usd"]["ci95_low"] for r in results]
    hi = [r["realised_gain_uniform_minus_optimal_usd"]["ci95_high"] for r in results]
    ys2 = [r["realised_gain_spending_mix_minus_optimal_usd"]["mean"] for r in results]
    lo2 = [r["realised_gain_spending_mix_minus_optimal_usd"]["ci95_low"] for r in results]
    hi2 = [r["realised_gain_spending_mix_minus_optimal_usd"]["ci95_high"] for r in results]
    mx = max(max(xs), max(ys + ys2 + [1e-9]))
    ax.plot([0, mx], [0, mx], color="k", lw=0.8, ls="-.", label="predicted $= S\\,\\mathrm{KL}$")
    ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)],
                fmt="o", ms=3.5, capsize=2, color="C0", label="uniform $-$ optimal (realised)")
    ax.errorbar(xs, ys2, yerr=[np.array(ys2) - np.array(lo2), np.array(hi2) - np.array(ys2)],
                fmt="s", ms=3.2, capsize=2, color="C1", label="spending mix $-$ optimal (realised)")
    ax.set_xlabel("predicted gain $S\\,\\mathrm{KL}(p\\|u)$ (USD, model)")
    ax.set_ylabel("realised cost gain (USD per fleet)")
    ax.set_title("(a) realised versus predicted gain")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[1]
    ss = [r["s"] for r in results]
    pct_u = [r["gain_pct_of_uniform_cost"] for r in results]
    pct_s = [r["gain_pct_of_spending_mix_cost"] for r in results]
    pred_pct = [100.0 * r["predicted_gain_S_KL_usd"]["mean"]
                / max(r["realised_cost_uniform_usd"]["mean"], 1e-9) for r in results]
    ax.plot(ss, pct_u, "o-", ms=3.5, color="C0", label="uniform $-$ optimal")
    ax.plot(ss, pct_s, "s--", ms=3.5, color="C1", label="spending mix $-$ optimal")
    ax.plot(ss, pred_pct, "k:", lw=1.0, label="predicted, uniform $-$ optimal")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("heterogeneity $s$")
    ax.set_ylabel("gain as % of cost")
    ax.set_title("(b) gain relative to cost")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.17, wspace=0.32)
    save_fig(fig, "fig_e7_heterogeneity.pdf", layout=False)


def main():
    t0 = time.time()
    ct = class_table()
    base = base_parameters(ct)
    print(f"base: cF {base['cF']:.1f}, cD {base['cD']:.1f}/day, pi {base['pi']:.3f}, "
          f"gamma {base['gamma']:.4f}", flush=True)
    results = []
    for si, s in enumerate(S_LIST):
        o = run_s(s, base, ct, si)
        results.append(summarise_s(s, o, base))
        r = results[-1]
        print(f"  s={s}: sd log a {r['sd_log_a_mean']:.3f}, predicted {r['predicted_gain_S_KL_usd']['mean']:.1f}, "
              f"realised uniform-opt {r['realised_gain_uniform_minus_optimal_usd']['mean']:.1f} "
              f"[{r['realised_gain_uniform_minus_optimal_usd']['ci95_low']:.1f}, "
              f"{r['realised_gain_uniform_minus_optimal_usd']['ci95_high']:.1f}], "
              f"spending-opt {r['realised_gain_spending_mix_minus_optimal_usd']['mean']:.1f}", flush=True)
    plot_e7(results, base)
    save_json({
        "experiment": "E7 heterogeneity (DESIGN 8.3): realised gain of optimal over uniform and spending mix",
        "A": A, "N": N, "fleets_per_s": FLEETS, "s_values": S_LIST,
        "base_parameters_fleet_means": base,
        "construction": ("cD_i = cD_bar exp(s e^c_i), pi_i = 1-(1-pi_bar)^{exp(s e^p_i)}, e^c, e^p ~ N(0,1/2); "
                         "log a_i = log(cD_i pi_i / gamma) has sd approximately s"),
        "gain_definition": "cost(policy) - cost(optimal) per fleet, paired (common random numbers)",
        "cost_units": "USD: cF per false alarm plus cD_i per epoch of delay (no CO2 term)",
        "results": results,
        "runtime_s": round(time.time() - t0, 1),
    }, "e7_heterogeneity.json")
    print(f"E7 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
