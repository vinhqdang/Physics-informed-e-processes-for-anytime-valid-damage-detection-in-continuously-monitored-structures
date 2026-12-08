"""E7 heterogeneity (DESIGN 8.3): when does optimising the split pay off?

Base parameters are fleet means of the E2 fleets (cF, cD, five-year fault probability pi). The growth
rate gamma is that of a unit mean shift (class 'motor', DELTA = 1.0). Heterogeneity s spreads the
evidence weights a_i = cD_i pi_i / gamma, with log a_i approximately s times N(0, 1):
    cD_i = cD_bar exp(s e^c_i) / mean_j exp(s e^c_j)                 (mean cD held at cD_bar)
    pi_i = 1 - exp(-q exp(s e^p_i)), q solved per fleet so that mean_i pi_i = pi_bar   (mean pi held fixed)
with e^c, e^p ~ N(0, 1/2) independent. At s = 0 all weights are equal. The fault onset is Bernoulli(pi_i)
with a uniform onset epoch over the horizon (the Weibull shape is not used in this experiment).

Predicted gain (Proposition 1): S KL(p || u) with S = sum_i a_i, p_i = a_i / S, u_i = 1/N. It is reported
twice: with the theoretical gamma (growth rate of the bet grid, eproc.growth_rate) and with an empirical
effective slope gamma_eff, fitted from simulated first-crossing delays of the same monitor against
log(1/alpha) (delay = b0 + b1 log(1/alpha), gamma_eff = 1/b1). Realised gain: simulated cost (cF per false
alarm and cD_i per epoch of undetected degradation) of the start-time e-process under uniform,
risk_weighted_mix(0.8) and optimal allocations (optimal computed with the theoretical gamma), with common random
numbers. The numerical model gain (sum a log(1/alpha_uniform) - sum a log(1/alpha_optimal)) is reported as
a check of the closed form.

Restart bound: the monitor restarts after each alarm with the full alpha_i, so each asset satisfies
E[FA_i] <= alpha_i/(1-alpha_i); the fleet bound sum_i alpha_i/(1-alpha_i) is reported next to the realised
false alarms (the reserve accounting of E8 is not used here).

Outputs: results/e7_heterogeneity.json, figures/fig_e7_heterogeneity.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from alloc import optimal, uniform, risk_weighted_mix  # noqa: E402
from eproc import score, start_logW_rows, first_hits  # noqa: E402
import fleet as F  # noqa: E402
from fleet import class_table, detection_metrics, run_eprocess_alarms, R_START, H  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

N = 60
A = 1.0
S_LIST = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
FLEETS = 500
CHUNK = 100
SEED_BASE = 30000
DELTA_BAR_CLASS = 1               # class with mean shift DELTA = 1.0 (motor)
RHO = F.RHO
GRID_ALPHA = [0.1, 0.03, 0.01, 0.003, 0.001]


def base_parameters(ct, n_ref=200):
    """Fleet means from the E2 fleets (SEED0 = 1000), plus the theoretical and effective gamma."""
    cF, cD, pi = [], [], []
    for r in range(n_ref):
        fl = F.make_fleet(1000 + r, rho=RHO)
        cF.append(fl["cF"].mean())
        cD.append(fl["cD"].mean())
        pi.append(fl["pi"].mean())
    return dict(cF=float(np.mean(cF)), cD=float(np.mean(cD)), pi=float(np.mean(pi)),
                gamma=float(ct["gamma"][DELTA_BAR_CLASS]), delta=float(F.DELTA[DELTA_BAR_CLASS]))


def fit_gamma_eff(ct, n=4000, T=1000, seed=31337):
    """Effective slope of the start-time monitor: first-crossing delay versus log(1/alpha) for a unit
    mean shift from epoch 0 (the E7 base class). Censored runs (no alarm within T) enter at T."""
    rng = np.random.default_rng(seed)
    X = score(rng.standard_normal((n, T)) + F.DELTA[DELTA_BAR_CLASS])
    lw = start_logW_rows(X, ct["mu0"], ct["lams"], R_START)
    rows = []
    for a in GRID_ALPHA:
        first = first_hits(lw, -np.log(a))
        cens = first < 0
        delay = np.where(cens, T, first + 1).astype(float)
        rows.append({"alpha": a, "log_inv_alpha": float(np.log(1.0 / a)),
                     "mean_delay_epochs": float(delay.mean()), "censored_share": float(cens.mean())})
    x = np.array([r["log_inv_alpha"] for r in rows])
    y = np.array([r["mean_delay_epochs"] for r in rows])
    b1, b0 = np.polyfit(x, y, 1)
    return {"gamma_eff": float(1.0 / b1), "kappa_eff": float(b0 / b1), "b0": float(b0), "b1": float(b1),
            "points": rows, "n_runs_per_alpha": n, "horizon_T": T}


def _solve_q(w, target):
    """Per fleet: find q with mean(1 - exp(-q w)) = target (increasing in q)."""
    lo, hi = 0.0, 60.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.mean(1.0 - np.exp(-mid * w)) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_e7_fleet(seed, s, base):
    rng = np.random.default_rng(seed)
    e_c = rng.standard_normal(N) / np.sqrt(2.0)
    e_p = rng.standard_normal(N) / np.sqrt(2.0)
    w_c = np.exp(s * e_c)
    cD = base["cD"] * w_c / w_c.mean()                   # mean cD held at the base value
    w_p = np.exp(s * e_p)
    q = _solve_q(w_p, base["pi"])                        # mean pi held at the base value
    pi = 1.0 - np.exp(-q * w_p)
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


def slope_or_nan(x, y):
    """Least-squares slope of y on x; NaN when x has no spread (s = 0: all weights equal)."""
    x = np.asarray(x, dtype=float)
    if np.std(x) <= 1e-9 * max(1.0, np.mean(np.abs(x))):
        return float("nan")
    return float(np.polyfit(x, np.asarray(y, dtype=float), 1)[0])


def run_s(s, base, ct, s_index):
    lams = ct["lams"]
    m0 = ct["mu0"]
    gam = base["gamma"]
    gam_eff = base["gamma_eff"]
    keys = ["pred_gamma", "pred_gamma_eff", "realised_uni", "realised_spm", "realised_opt",
            "model_gain", "S", "KL", "S_eff", "KL_eff", "sd_log_a", "pi_mean", "cD_mean",
            "alpha_opt_max", "alpha_opt_min", "bound_uni", "bound_spm", "bound_opt",
            "FA_uni", "FA_spm", "FA_opt"]
    out = {k: [] for k in keys}
    fleets = [make_e7_fleet(SEED_BASE + 100000 * s_index + r, s, base) for r in range(FLEETS)]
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
        for k, fl in enumerate(batch):
            a = fl["cD"] * fl["pi"] / gam
            a_eff = fl["cD"] * fl["pi"] / gam_eff
            al = {"uniform": uniform(N, A),
                  "risk_weighted_mix(0.8)": risk_weighted_mix(0.8, fl["pi"], A),
                  "optimal": optimal(a, fl["cF"], A)}
            sl = slice(k * N, (k + 1) * N)
            cost, fa = {}, {}
            for name, alpha in al.items():
                alarms = run_eprocess_alarms(X[sl], m0, alpha, lams, R=R_START, logW0=lw[sl],
                                             stop_at=f_f[sl])
                m = detection_metrics(alarms, f_f[sl], cD_f[sl], np.zeros(N), cF_f[sl],
                                      np.zeros(N), rho=0.0)
                cost[name] = float(m["total"].sum())
                fa[name] = float(m["FA"].sum())
            S = a.sum()
            S_eff = a_eff.sum()
            out["pred_gamma"].append(S * kl_uniform(a))           # Proposition 1 with gamma
            out["pred_gamma_eff"].append(S_eff * kl_uniform(a_eff))  # Proposition 1 with gamma_eff
            out["S"].append(float(S))
            out["KL"].append(kl_uniform(a))
            out["S_eff"].append(float(S_eff))
            out["KL_eff"].append(kl_uniform(a_eff))
            out["realised_uni"].append(cost["uniform"] - cost["optimal"])
            out["realised_spm"].append(cost["risk_weighted_mix(0.8)"] - cost["optimal"])
            out["realised_opt"].append(cost["optimal"])
            out["model_gain"].append(float(np.sum(a * np.log(1.0 / al["uniform"]))
                                           - np.sum(a * np.log(1.0 / al["optimal"]))))
            out["sd_log_a"].append(float(np.std(np.log(a), ddof=1)))
            out["pi_mean"].append(float(fl["pi"].mean()))
            out["cD_mean"].append(float(fl["cD"].mean()))
            out["alpha_opt_max"].append(float(al["optimal"].max()))
            out["alpha_opt_min"].append(float(al["optimal"].min()))
            for name, tag in (("uniform", "uni"), ("risk_weighted_mix(0.8)", "spm"), ("optimal", "opt")):
                out[f"bound_{tag}"].append(float(np.sum(al[name] / (1.0 - al[name]))))
                out[f"FA_{tag}"].append(fa[name])
        print(f"    s={s} fleets {c0 + len(batch)}/{FLEETS}", flush=True)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def paired(d):
    d = np.asarray(d, dtype=float)
    sd = float(np.std(d, ddof=1))
    half = 1.96 * sd / np.sqrt(d.size)
    return {"mean": float(d.mean()), "ci95_low": float(d.mean() - half),
            "ci95_high": float(d.mean() + half), "sd": sd}


def summarise_s(s, o):
    cost_u = o["realised_opt"] + o["realised_uni"]
    cost_s = o["realised_opt"] + o["realised_spm"]
    r_mean = float(o["realised_uni"].mean())
    return {
        "s": s,
        "fleets": FLEETS,
        "sd_log_a_mean": float(o["sd_log_a"].mean()),
        "pi_mean_realised": float(o["pi_mean"].mean()),
        "cD_mean_realised": float(o["cD_mean"].mean()),
        "S_mean": float(o["S"].mean()),
        "KL_mean": float(o["KL"].mean()),
        "predicted_gain_gamma_usd": paired(o["pred_gamma"]),
        "predicted_gain_gamma_eff_usd": paired(o["pred_gamma_eff"]),
        "model_gain_numerical_usd": paired(o["model_gain"]),
        "realised_gain_uniform_minus_optimal_usd": paired(o["realised_uni"]),
        "realised_gain_risk_weighted_mix_minus_optimal_usd": paired(o["realised_spm"]),
        "realised_cost_uniform_usd": paired(cost_u),
        "realised_cost_risk_weighted_mix_usd": paired(cost_s),
        "realised_cost_optimal_usd": paired(o["realised_opt"]),
        "realised_over_predicted_gamma": float(r_mean / o["pred_gamma"].mean()) if o["pred_gamma"].mean() > 0 else None,
        "realised_over_predicted_gamma_eff": float(r_mean / o["pred_gamma_eff"].mean()) if o["pred_gamma_eff"].mean() > 0 else None,
        "ols_slope_realised_on_predicted_gamma": slope_or_nan(o["pred_gamma"], o["realised_uni"]),
        "ols_slope_realised_on_predicted_gamma_eff": slope_or_nan(o["pred_gamma_eff"], o["realised_uni"]),
        "gain_pct_of_uniform_cost": float(100.0 * r_mean / cost_u.mean()),
        "gain_pct_of_risk_weighted_mix_cost": float(100.0 * o["realised_spm"].mean() / cost_s.mean()),
        "predicted_gain_gamma_pct_of_uniform_cost": float(100.0 * o["pred_gamma"].mean() / cost_u.mean()),
        "share_fleets_optimal_better": float(np.mean(o["realised_uni"] > 0)),
        "alpha_opt_min_mean": float(o["alpha_opt_min"].mean()),
        "alpha_opt_max_mean": float(o["alpha_opt_max"].mean()),
        "false_alarms_uniform": paired(o["FA_uni"]),
        "false_alarms_optimal": paired(o["FA_opt"]),
        "false_alarms_risk_weighted_mix": paired(o["FA_spm"]),
        "restart_bound_uniform_mean": float(o["bound_uni"].mean()),
        "restart_bound_optimal_mean": float(o["bound_opt"].mean()),
        "restart_bound_risk_weighted_mix_mean": float(o["bound_spm"].mean()),
    }


def plot_e7(results):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3))
    ax = axes[0]
    xs = np.array([r["predicted_gain_gamma_usd"]["mean"] for r in results])
    xs_e = np.array([r["predicted_gain_gamma_eff_usd"]["mean"] for r in results])
    ys = np.array([r["realised_gain_uniform_minus_optimal_usd"]["mean"] for r in results])
    lo = np.array([r["realised_gain_uniform_minus_optimal_usd"]["ci95_low"] for r in results])
    hi = np.array([r["realised_gain_uniform_minus_optimal_usd"]["ci95_high"] for r in results])
    mx = max(xs.max(), ys.max(), xs_e.max()) * 1.05 + 1e-9
    ax.plot([0, mx], [0, mx], color="k", lw=0.8, ls="-.", label="realised $=$ predicted")
    ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="o", ms=3.5, capsize=2, color="C0",
                label="uniform $-$ optimal, $\\gamma$")
    ax.plot(xs_e, ys, "s", ms=3.2, color="C2", mfc="none", label="same, $\\gamma_{\\rm eff}$ predictor")
    ax.set_xlabel("predicted gain $S\\,\\mathrm{KL}(p\\|u)$ (USD, model)")
    ax.set_ylabel("realised cost gain (USD per fleet)")
    ax.set_title("(a) realised versus predicted gain")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[1]
    ss = [r["s"] for r in results]
    pct_u = [r["gain_pct_of_uniform_cost"] for r in results]
    pct_s = [r["gain_pct_of_risk_weighted_mix_cost"] for r in results]
    pred_pct = [r["predicted_gain_gamma_pct_of_uniform_cost"] for r in results]
    ax.plot(ss, pct_u, "o-", ms=3.5, color="C0", label="uniform $-$ optimal (realised)")
    ax.plot(ss, pct_s, "s--", ms=3.5, color="C1", label="risk-weighted mix $-$ optimal (realised)")
    ax.plot(ss, pred_pct, "k:", lw=1.0, label="uniform $-$ optimal (predicted, $\\gamma$)")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("heterogeneity $s$")
    ax.set_ylabel("gain as % of cost")
    ax.set_title("(b) gain relative to cost (mean $\\pi$, mean $c_D$ fixed)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.92, bottom=0.17, wspace=0.32)
    save_fig(fig, "fig_e7_heterogeneity.pdf", layout=False)


def main():
    t0 = time.time()
    ct = class_table()
    base = base_parameters(ct)
    ge = fit_gamma_eff(ct)
    base["gamma_eff"] = ge["gamma_eff"]
    print(f"base: cF {base['cF']:.1f}, cD {base['cD']:.1f}/day, pi {base['pi']:.3f}, "
          f"gamma {base['gamma']:.4f}, gamma_eff {base['gamma_eff']:.4f}", flush=True)
    results = []
    for si, s in enumerate(S_LIST):
        o = run_s(s, base, ct, si)
        r = summarise_s(s, o)
        results.append(r)
        print(f"  s={s}: sd log a {r['sd_log_a_mean']:.3f}, pred(gamma) {r['predicted_gain_gamma_usd']['mean']:.1f}, "
              f"pred(gamma_eff) {r['predicted_gain_gamma_eff_usd']['mean']:.1f}, "
              f"realised uniform-opt {r['realised_gain_uniform_minus_optimal_usd']['mean']:.1f} "
              f"[{r['realised_gain_uniform_minus_optimal_usd']['ci95_low']:.1f}, "
              f"{r['realised_gain_uniform_minus_optimal_usd']['ci95_high']:.1f}], "
              f"risk-weighted-opt {r['realised_gain_risk_weighted_mix_minus_optimal_usd']['mean']:.1f}", flush=True)
    plot_e7(results)
    save_json({
        "experiment": "E7 heterogeneity (DESIGN 8.3): realised gain of optimal over uniform and risk-weighted mix",
        "A": A, "N": N, "fleets_per_s": FLEETS, "s_values": S_LIST,
        "base_parameters_fleet_means": base,
        "effective_slope_fit": ge,
        "construction": ("cD_i = cD_bar exp(s e^c_i)/mean, pi_i = 1-exp(-q exp(s e^p_i)) with q per fleet so that "
                         "mean pi = pi_bar; e^c, e^p ~ N(0,1/2). log a_i has sd approximately s (exact up to the "
                         "pi saturation). Mean pi and mean cD are held at the base values."),
        "predictors": {"gamma": "theoretical growth rate of the bet grid (class motor)",
                       "gamma_eff": "1/b1 from the simulated first-crossing delay vs log(1/alpha)"},
        "gain_definition": "cost(policy) - cost(optimal) per fleet, paired (common random numbers)",
        "cost_units": "USD: cF per false alarm plus cD_i per epoch of delay (no CO2 term)",
        "restart_guarantee": ("the monitor restarts after each alarm with the full alpha_i: E[FA_i] <= alpha_i/(1-alpha_i); "
                              "restart_bound_*_mean reports the fleet bound next to the realised false alarms"),
        "results": results,
        "runtime_s": round(time.time() - t0, 1),
    }, "e7_heterogeneity.json")
    print(f"E7 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
