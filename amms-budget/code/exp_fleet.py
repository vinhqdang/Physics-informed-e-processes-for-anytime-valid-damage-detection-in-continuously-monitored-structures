"""E2: fleet allocation with the start-time e-process monitor and the section 8.1 comparators, the
bi-objective money/CO2 frontier (DESIGN 7.3) and E3 robustness of the plug-in allocations (DESIGN 8.3).

Headline (section 8.1): every policy is a split of the same fleet budget A over the same start-time
e-process monitor (eproc.py), with common random numbers across policies. CUSUM and Shewhart charts
are not part of this script: they live in exp_appendix_charts.py.

Outputs: results/e2_fleet.json, results/e3_robust.json, figures/fig_e2_cost_fa.pdf,
figures/fig_e2_pareto.pdf.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import save_json, save_fig, setup_style  # noqa: E402
from alloc import (solve_allocation, uniform, risk_weighted_mix, fixed_sample_weights,  # noqa: E402
                   risk_prop, cost_prop, optimal, optimal_shrunk)
from eproc import score, _start_logW  # noqa: E402
import fleet as F  # noqa: E402
from fleet import (make_fleet, fleet_Z, class_table, detection_metrics,  # noqa: E402
                   model_cost, run_eprocess_alarms, N_ASSETS, H, CLS, CLASS_NAMES, R_START,
                   class_gamma_agrapa)

import matplotlib.pyplot as plt  # noqa: E402

REPS = 1000
CHUNK = 100
SEED0 = 1000
A_LIST = [0.25, 0.5, 1.0, 2.0, 4.0]
RHO = F.RHO
POLICIES = ["uniform", "risk_weighted_mix(0.5)", "risk_weighted_mix(0.8)", "fixed_sample_weights_best",
            "fixed_sample_weights", "risk_prop", "cost_prop", "optimal", "optimal_shrunk(0.25)",
            "optimal_shrunk(0.5)"]
POLICY_LABEL = {
    "uniform": "uniform $A/N$",
    "risk_weighted_mix(0.5)": "risk-weighted mix $\\zeta$=0.5",
    "risk_weighted_mix(0.8)": "risk-weighted mix $\\zeta$=0.8",
    "fixed_sample_weights_best": "fixed-sample weights ($n_0$ best)",
    "fixed_sample_weights": "fixed-sample weights ($n_0$=90)",
    "risk_prop": "risk-proportional",
    "cost_prop": "cost-proportional",
    "optimal": "optimal (Thm 1)",
    "optimal_shrunk(0.25)": "optimal, shrunk 0.25",
    "optimal_shrunk(0.5)": "optimal, shrunk 0.5",
}


def policy_alphas(fl, A, ct, n0=90, names=None):
    """Section 8.1 policies. 'fixed_sample_weights' uses the nominal n0 = 90; 'fixed_sample_weights_best'
    uses n0 (the value selected by the sweep at A = 1)."""
    """Section 8.1 policies for one fleet at budget A (dict name -> alpha, length N); names selects a subset."""
    pi, cF, cD, Delta = fl["pi"], fl["cF"], fl["cD"], fl["delta"]
    gam = ct["gamma"][fl["cls"]]
    a = cD * pi / gam                               # Theorem 1 evidence weights a_i = cD pi / gamma
    builders = {
        "uniform": lambda: uniform(N_ASSETS, A),
        "risk_weighted_mix(0.5)": lambda: risk_weighted_mix(0.5, pi, A),
        "risk_weighted_mix(0.8)": lambda: risk_weighted_mix(0.8, pi, A),
        "fixed_sample_weights": lambda: fixed_sample_weights(pi, Delta, A, n0=90),
        "fixed_sample_weights_best": lambda: fixed_sample_weights(pi, Delta, A, n0=n0),
        "risk_prop": lambda: risk_prop(pi, A),
        "cost_prop": lambda: cost_prop(cD, pi, A),
        "optimal": lambda: optimal(a, cF, A),
        "optimal_shrunk(0.25)": lambda: optimal_shrunk(a, cF, A, 0.25),
        "optimal_shrunk(0.5)": lambda: optimal_shrunk(a, cF, A, 0.5),
    }
    out = {k: builders[k]() for k in (names or builders.keys())}
    binding = {"uniform", "risk_weighted_mix(0.5)", "risk_weighted_mix(0.8)", "fixed_sample_weights",
               "fixed_sample_weights_best",
               "risk_prop", "cost_prop"}
    for k, v in out.items():
        assert v.min() > 0 and v.max() <= 0.5 + 1e-12, (k, v.min(), v.max())
        assert v.sum() <= A * (1 + 1e-7), (k, v.sum(), A)
        if k in binding:
            assert abs(v.sum() - A) <= 1e-7 * A, (k, v.sum(), A)
    return out


def model_J(fl, alpha, ct, key="kappa"):
    """Model cost bound of the e-process family (expected cost upper bound, DESIGN section 3)."""
    gam = ct["gamma"][fl["cls"]]
    kap = ct[key][fl["cls"]]
    return float(np.sum(model_cost(alpha, fl["cF"], fl["cD"], fl["pi"], gam, kap)))


def run_chunk(r0, r1, ct, A_list=None, names=None, n0=90, rule="grid"):
    A_list = A_LIST if A_list is None else A_list
    names = POLICIES if names is None else names
    fleets = [make_fleet(SEED0 + r, rho=RHO) for r in range(r0, r1)]
    R = len(fleets)
    Z = np.stack([fleet_Z(fl) for fl in fleets])                  # (R, N, H), common random numbers
    Xf = score(Z.reshape(R * N_ASSETS, H))
    cat = lambda key: np.concatenate([fl[key] for fl in fleets])
    f_f = cat("f")
    cDm, en, cFm, co2 = cat("cD_money"), cat("energy"), cat("cF_money"), cat("co2F")
    lw_start = _start_logW(Xf, ct["mu0"], ct["lams"], R_START, rule)
    out = {}
    for A in A_list:
        pol_alpha = [policy_alphas(fl, A, ct, n0=n0, names=names) for fl in fleets]
        for pol in names:
            alpha_rows = np.stack([p[pol] for p in pol_alpha]).reshape(-1)
            dets = run_eprocess_alarms(Xf, ct["mu0"], alpha_rows, ct["lams"], R=R_START,
                                       logW0=lw_start, stop_at=f_f, rule=rule)
            m = detection_metrics(dets, f_f, cDm, en, cFm, co2, RHO)
            agg = {}
            for key in ["FA", "money", "co2", "total", "delay", "det", "undet", "faulted"]:
                agg[key] = m[key].reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["delay_det"] = (m["delay"] * m["det"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            for c in range(F.N_CLASSES):
                cm = np.tile(CLS == c, (R, 1))
                agg[f"delay_det_c{c}"] = ((m["delay"] * m["det"]).reshape(R, N_ASSETS) * cm).sum(axis=1)
                agg[f"det_c{c}"] = (m["det"].reshape(R, N_ASSETS) * cm).sum(axis=1).astype(float)
            agg["FA_assets"] = (m["FA"] > 0).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            agg["FA_nofault"] = (m["FA"] * ~m["faulted"]).reshape(R, N_ASSETS).sum(axis=1).astype(float)
            if rule == "grid":   # the Lemma 2 cost bound is derived for the grid mixture only
                agg["J_model"] = np.array([model_J(fl, p[pol], ct) for fl, p in zip(fleets, pol_alpha)])
            agg["alpha_max"] = np.array([p[pol].max() for p in pol_alpha])
            # restart bound: each restarted chain has P(alarm | start) <= alpha_i, so E[FA_i] <= alpha_i/(1-alpha_i)
            agg["FA_bound"] = np.array([np.sum(p[pol] / (1.0 - p[pol])) for p in pol_alpha])
            agg["alpha_sum"] = np.array([p[pol].sum() for p in pol_alpha])
            out.setdefault((A, pol), []).append(agg)
        print(f"  A={A} done ({len(POLICIES)} policies)", flush=True)
    return out


def _cat(parts):
    keys = parts[0].keys()
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def ci(x):
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return None
    return {"mean": float(np.nanmean(x)), "sd": float(np.nanstd(x, ddof=1)),
            "p2_5": float(np.nanpercentile(x, 2.5)), "p97_5": float(np.nanpercentile(x, 97.5))}


def paired_ci(d):
    """Mean of paired differences with a normal 95% interval (n = number of fleets)."""
    d = np.asarray(d, dtype=float)
    n = d.size
    sd = float(np.std(d, ddof=1))
    half = 1.96 * sd / np.sqrt(n)
    return {"mean": float(d.mean()), "sd": sd, "ci95_low": float(d.mean() - half),
            "ci95_high": float(d.mean() + half), "share_negative": float(np.mean(d < 0))}


def summarise(agg, has_model=True):
    det_sum = agg["det"].sum()
    fa = agg["FA"]
    return {
        "false_alarms_fleet": ci(fa),
        "false_alarms_nofault_assets": ci(agg["FA_nofault"]),
        "assets_with_false_alarm": ci(agg["FA_assets"]),
        "faulted_assets": ci(agg["faulted"]),
        "detection_rate": float(det_sum / max(agg["faulted"].sum(), 1)),
        "mean_delay_days_detected": float(agg["delay_det"].sum() / max(det_sum, 1)),
        "mean_delay_days_detected_by_class": {
            CLASS_NAMES[c]: float(agg[f"delay_det_c{c}"].sum() / max(agg[f"det_c{c}"].sum(), 1))
            for c in range(F.N_CLASSES)},
        "undetected_faulted": ci(agg["undet"]),
        "money_usd": ci(agg["money"]),
        "co2_kg": ci(agg["co2"]),
        "total_cost": ci(agg["total"]),
        "model_J_bound": ci(agg["J_model"]) if has_model else None,
        "max_alpha_per_asset": ci(agg["alpha_max"]),
        "budget_spent_sum_alpha": ci(agg["alpha_sum"]),
        "FA_bound_sum_alpha_over_1_minus_alpha": ci(agg["FA_bound"]),
        "mean_FA_within_restart_bound": bool(np.mean(agg["FA"]) <= np.mean(agg["FA_bound"]) + 3 * np.std(agg["FA"], ddof=1) / np.sqrt(agg["FA"].size)),
        "prob_any_false_alarm_in_fleet": float(np.mean(fa > 0)),
    }


def run_e2(ct, rule="grid", n0_best=20):
    t0 = time.time()
    parts = {}
    for r0 in range(0, REPS, CHUNK):
        chunk = run_chunk(r0, min(r0 + CHUNK, REPS), ct, rule=rule, n0=n0_best)
        for key, lst in chunk.items():
            parts.setdefault(key, []).extend(lst)
        print(f"  chunk {min(r0 + CHUNK, REPS)}/{REPS} ({time.time() - t0:.1f}s)", flush=True)
    agg = {key: _cat(lst) for key, lst in parts.items()}
    res = {}
    for A in A_LIST:
        has_model = rule == "grid"
        pols = {pol: summarise(agg[(A, pol)], has_model) for pol in POLICIES}
        u = agg[(A, "uniform")]
        paired = {}
        for pol in POLICIES:
            if pol == "uniform":
                continue
            o = agg[(A, pol)]
            paired[pol] = {
                "total_cost_minus_uniform_usd": paired_ci(o["total"] - u["total"]),
                "false_alarms_minus_uniform": paired_ci(o["FA"] - u["FA"]),
                "relative_total_cost_change_pct": float(100.0 * np.mean(o["total"] - u["total"])
                                                        / np.mean(u["total"])),
            }
            if has_model:
                paired[pol]["model_J_minus_uniform_usd"] = paired_ci(o["J_model"] - u["J_model"])
        # predicted gain of optimal over uniform (Proposition 1 holds only for common cF, binding
        # budget and no box bound; the model J gain is the general quantity)
        res[str(A)] = {"budget_A": A, "policies": pols, "paired_vs_uniform": paired,
                       "fa_over_budget": {pol: float(pols[pol]["false_alarms_fleet"]["mean"] / A)
                                          for pol in POLICIES}}
        print(f"  A={A}: mean total cost "
              + ", ".join(f"{p} {pols[p]['total_cost']['mean']:.0f}" for p in POLICIES), flush=True)
    return res


E2_FIG_POLICIES = ["risk_weighted_mix(0.5)", "risk_weighted_mix(0.8)", "risk_prop", "cost_prop", "optimal",
                   "optimal_shrunk(0.25)", "optimal_shrunk(0.5)"]   # fixed-sample weights: values in the JSON only
E2_FIG_STYLE = {
    "risk_weighted_mix(0.5)": ("o", ":", "C2"),
    "risk_weighted_mix(0.8)": ("s", "--", "C1"),
    "risk_prop": ("^", "-.", "C5"),
    "cost_prop": ("<", "-.", "C6"),
    "optimal": ("D", "-", "C0"),
    "optimal_shrunk(0.25)": ("p", "--", "C4"),
    "optimal_shrunk(0.5)": ("P", "-", "C3"),
}


def plot_e2(res):
    """Figure of E2. res is the per-budget dict of e2_fleet.json (keys str(A)).

    (a) change in mean total cost versus uniform (%) with 95% intervals of the paired fleet differences;
    (b) mean false alarms per fleet against A, with the line FA = A. Fixed-sample weights are left out of
    the figure (their values are in e2_fleet.json and the caption)."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.9))
    xs = np.array(A_LIST)
    n_pol = len(E2_FIG_POLICIES)
    ax = axes[0]
    for j, pol in enumerate(E2_FIG_POLICIES):
        mk, ls, col = E2_FIG_STYLE[pol]
        mean, lo, hi = [], [], []
        for A in A_LIST:
            r = res[str(A)]
            base = r["policies"]["uniform"]["total_cost"]["mean"]
            pc = r["paired_vs_uniform"][pol]["total_cost_minus_uniform_usd"]
            mean.append(100.0 * pc["mean"] / base)
            lo.append(100.0 * pc["ci95_low"] / base)
            hi.append(100.0 * pc["ci95_high"] / base)
        mean, lo, hi = np.array(mean), np.array(lo), np.array(hi)
        shift = 1.0 + 0.035 * (j - (n_pol - 1) / 2.0)          # small horizontal offset for legibility
        ax.errorbar(xs * shift, mean, yerr=[mean - lo, hi - mean], fmt=mk + ls, color=col, ms=3.5,
                    lw=1.0, capsize=2, elinewidth=0.7, label=POLICY_LABEL[pol])
    ax.axhline(0, color="k", lw=0.8, label="uniform (reference, 0)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in A_LIST])
    ax.set_xlabel("fleet budget $A$")
    ax.set_ylabel("total cost vs uniform (%)")
    ax.set_title("(a) cost change versus uniform (95% CI)")
    ax = axes[1]
    for pol in ["uniform"] + E2_FIG_POLICIES:
        mk, ls, col = (("o", "-", "k") if pol == "uniform" else E2_FIG_STYLE[pol])
        m = np.array([res[str(A)]["policies"][pol]["false_alarms_fleet"]["mean"] for A in A_LIST])
        ax.plot(xs, m, marker=mk, ls=ls, color=col, ms=3.5, lw=1.0)
    ax.plot(xs, xs, color="k", lw=0.9, ls="-.", label="FA $=A$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in A_LIST])
    ax.set_yticks(xs)
    ax.set_yticklabels([str(x) for x in A_LIST])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("fleet budget $A$")
    ax.set_ylabel("mean false alarms per fleet")
    ax.set_title("(b) false alarms per fleet")
    handles, labels = axes[0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(handles + [h2[-1]], labels + [l2[-1]], loc="lower center", ncol=3, frameon=False, fontsize=8)
    # the uniform reference is drawn in panel (a) only; its zero line is in the legend
    fig.subplots_adjust(left=0.1, right=0.98, top=0.93, bottom=0.36, wspace=0.34)
    save_fig(fig, "fig_e2_cost_fa.pdf", layout=False)


def replot_e2_from_json():
    import json
    from common import RESULTS
    with open(os.path.join(RESULTS, "e2_fleet.json"), encoding="utf-8") as fh:
        plot_e2(json.load(fh)["A"])


N0_LIST = [10, 20, 30, 60, 90]


def run_n0(ct, rule="grid"):
    """Sensitivity of the fixed-sample weights to the nominal window n0 at A = 1 (uniform as reference).
    The best n0 (lowest mean total cost) is oracle-tuned on the same fleets, which favours this comparator."""
    res = {}
    for n0 in N0_LIST:
        parts = {}
        for r0 in range(0, REPS, CHUNK):
            chunk = run_chunk(r0, min(r0 + CHUNK, REPS), ct, A_list=[1.0], rule=rule,
                              names=["uniform", "fixed_sample_weights_best"], n0=n0)
            for key, lst in chunk.items():
                parts.setdefault(key, []).extend(lst)
        agg = {key: _cat(lst) for key, lst in parts.items()}
        u = agg[(1.0, "uniform")]
        f = agg[(1.0, "fixed_sample_weights_best")]
        res[str(n0)] = {
            "n0": n0,
            "total_cost_usd": ci(f["total"]),
            "total_cost_minus_uniform_usd": paired_ci(f["total"] - u["total"]),
            "false_alarms_fleet": ci(f["FA"]),
            "max_alpha_per_asset": ci(f["alpha_max"]),
            "detection_rate": float(f["det"].sum() / max(f["faulted"].sum(), 1)),
        }
        print(f"  n0={n0}: cost vs uniform {paired_ci(f['total'] - u['total'])['mean']:.0f} USD "
              f"({100 * paired_ci(f['total'] - u['total'])['mean'] / u['total'].mean():.2f}%)", flush=True)
    return res


def run_frontier(ct, n_fleets=REPS):
    """Bi-objective frontier c(w) = (1-w) M/M0 + w E/E0 (DESIGN 7.3). Model bounds, per fleet
    normalised by the uniform-allocation values M0, E0 of the same fleet; averaged over fleets."""
    ws = np.round(np.linspace(0.0, 1.0, 11), 2)
    fleets = [make_fleet(SEED0 + r, rho=RHO) for r in range(n_fleets)]
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    Mw = np.zeros(ws.size)
    Ew = np.zeros(ws.size)
    Mu = Eu = 0.0
    for fl in fleets:
        cFm, co2, cDm, en, pi = fl["cF_money"], fl["co2F"], fl["cD_money"], fl["energy"], fl["pi"]
        gam = gam_c[fl["cls"]]
        kap = kap_c[fl["cls"]]

        def ME(al):
            logt = np.log(1.0 / al) + kap
            return (np.sum(cFm * al + cDm * pi * logt / gam),
                    np.sum(co2 * al + en * F.GRID * pi * logt / gam))

        uni = np.full(N_ASSETS, 1.0 / N_ASSETS)
        M0, E0 = ME(uni)
        Mu += M0 / n_fleets
        Eu += E0 / n_fleets
        for j, w in enumerate(ws):
            cF_eff = (1 - w) * cFm / M0 + w * co2 / E0
            cD_eff = (1 - w) * cDm / M0 + w * en * F.GRID / E0
            al, _ = solve_allocation(cD_eff * pi / gam, cF_eff, 1.0,
                                     np.full(N_ASSETS, 1e-8), np.full(N_ASSETS, 0.5))
            M, E = ME(al)
            Mw[j] += M / n_fleets
            Ew[j] += E / n_fleets
    rho_impl = [float((Mw[j + 1] - Mw[j]) / (Ew[j] - Ew[j + 1])) for j in range(ws.size - 1)]
    rows = []
    for j, w in enumerate(ws):
        rows.append({"w": float(w), "money_usd": float(Mw[j]), "co2_kg": float(Ew[j]),
                     "implied_carbon_price_to_next_w_usd_per_kg":
                     rho_impl[j] if j < ws.size - 1 else None})
    return {"weights": rows, "uniform_money_usd": float(Mu), "uniform_co2_kg": float(Eu),
            "normalisation": "per-fleet M0, E0 at the uniform allocation, averaged over fleets",
            "implied_price_definition": "(M_{w+1}-M_w)/(E_w-E_{w+1}): money increase per kg saved"}


def plot_frontier(fr):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    ws = [r["w"] for r in fr["weights"]]
    M = [r["money_usd"] for r in fr["weights"]]
    E = [r["co2_kg"] for r in fr["weights"]]
    ax = axes[0]
    ax.plot(E, M, "o-", ms=4, label="optimal (Thm 1), $w$ = 0 to 1")
    ax.annotate("$w$=0", (E[0], M[0]), textcoords="offset points", xytext=(-14, 8), fontsize=8)
    ax.annotate("$w$=1", (E[-1], M[-1]), textcoords="offset points", xytext=(-14, -14), fontsize=8)
    ax.plot([fr["uniform_co2_kg"]], [fr["uniform_money_usd"]], "s", color="C3", ms=4,
            label="uniform allocation")
    ax.set_xlabel("expected CO$_2$ over horizon (kg)")
    ax.set_ylabel("expected money cost (USD)")
    ax.set_title("(a) money-CO$_2$ frontier")
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax = axes[1]
    rp = [r["implied_carbon_price_to_next_w_usd_per_kg"] for r in fr["weights"][:-1]]
    ax.step(ws[:-1], rp, where="post", color="C2", lw=1.2)
    ax.plot(ws[:-1], rp, "o", ms=3, color="C2")
    ax.set_xlabel("weight $w$ on CO$_2$")
    ax.set_ylabel("implied carbon price (USD/kg)")
    ax.set_title("(b) implied carbon price")
    save_fig(fig, "fig_e2_pareto.pdf")


E3_POLICIES = ["optimal", "optimal_shrunk(0.25)", "optimal_shrunk(0.5)", "risk_weighted_mix(0.8)",
               "fixed_sample_weights"]


def run_e3(ct, n_fleets=200, n_draws=20, sigmas=(0.25, 0.5, 1.0), A=1.0):
    """Robustness of the plug-in section 8.1 policies (DESIGN 8.3, E3 extended).

    Inputs gamma, pi, cD (and Delta for the fixed-sample weights) are misestimated by lognormal
    factors exp(sigma eps). Each plug-in policy is evaluated under the TRUE parameters with the
    model bound. Regret is relative to the true optimum (Theorem 1 with true inputs); the share of
    draws worse than uniform compares with the uniform split under the true inputs.
    """
    gam_c, kap_c = ct["gamma"], ct["kappa"]
    out = {}
    for si, sig in enumerate(sigmas):
        acc = {p: {"regret": [], "gain": [], "worse": []} for p in E3_POLICIES}
        for r in range(n_fleets):
            fl = make_fleet(SEED0 + r, rho=RHO)
            cF, cD, pi, Delta = fl["cF"], fl["cD"], fl["pi"], fl["delta"]
            gam = gam_c[fl["cls"]]
            kap = kap_c[fl["cls"]]
            N = N_ASSETS
            lo, hi = np.full(N, 1e-8), np.full(N, 0.5)
            J_true = lambda al: float(np.sum(model_cost(al, cF, cD, pi, gam, kap)))
            uni = uniform(N, A)
            J_uni = J_true(uni)
            opt_true = optimal(cD * pi / gam, cF, A, lo, hi)
            J_opt = J_true(opt_true)
            rng = np.random.default_rng(9000 + 1000 * si + r)
            for _ in range(n_draws):
                eg = np.exp(sig * rng.standard_normal(N))
                ep = np.exp(sig * rng.standard_normal(N))
                ec = np.exp(sig * rng.standard_normal(N))
                ed = np.exp(sig * rng.standard_normal(N))
                pi_h = np.minimum(pi * ep, 1.0 - 1e-9)
                cD_h = cD * ec
                gam_h = gam * eg
                Delta_h = Delta * ed
                a_h = cD_h * pi_h / gam_h
                plug = {
                    "optimal": optimal(a_h, cF, A, lo, hi),
                    "optimal_shrunk(0.25)": optimal_shrunk(a_h, cF, A, 0.25, lo, hi),
                    "optimal_shrunk(0.5)": optimal_shrunk(a_h, cF, A, 0.5, lo, hi),
                    "risk_weighted_mix(0.8)": risk_weighted_mix(0.8, pi_h, A),
                    "fixed_sample_weights": fixed_sample_weights(pi_h, Delta_h, A),
                }
                for p in E3_POLICIES:
                    al = plug[p]
                    J_hat = J_true(al)
                    acc[p]["regret"].append((J_hat - J_opt) / J_opt)
                    acc[p]["gain"].append(J_uni - J_hat)
                    acc[p]["worse"].append(J_hat > J_uni)
        out[str(sig)] = {"sigma": sig, "A": A, "n_fleets": n_fleets, "n_draws_per_fleet": n_draws,
                         "policies": {}}
        for p in E3_POLICIES:
            reg = np.array(acc[p]["regret"])
            gain = np.array(acc[p]["gain"])
            worse = np.array(acc[p]["worse"])
            out[str(sig)]["policies"][p] = {
                "regret_vs_true_optimal_relative": ci(reg),
                "gain_vs_uniform_usd": ci(gain),
                "share_draws_worse_than_uniform": float(np.mean(worse)),
            }
            print(f"  sigma={sig} {p}: regret {100 * reg.mean():.2f}%, gain vs uniform "
                  f"{gain.mean():.0f} USD, worse than uniform {100 * np.mean(worse):.1f}%", flush=True)
    return out


def n0_best_from(n0_res):
    """n0 with the lowest mean total cost among the sweep (oracle-tuned, see run_n0)."""
    return min(n0_res.values(), key=lambda r: r["total_cost_usd"]["mean"])["n0"]


def main_agrapa():
    """Robustness check (revision v5): E2 at A = 1 with the aGRAPA monitor and the aGRAPA class gammas."""
    t0 = time.time()
    ct_grid = class_table()
    ct = class_gamma_agrapa(ct_grid)
    print("aGRAPA gamma", np.round(ct["gamma"], 4), "grid gamma", np.round(ct_grid["gamma"], 4), flush=True)
    n0_res = run_n0(ct, rule="agrapa")
    n0_best = n0_best_from(n0_res)
    print(f"  best n0 under aGRAPA: {n0_best}", flush=True)
    e2 = run_e2(ct, rule="agrapa", n0_best=n0_best)
    res = {str(A): e2[str(A)] for A in [1.0]}
    save_json({
        "experiment": "E2 robustness (revision v5): section 8.1 policies at A = 1 with the aGRAPA monitor",
        "reps": REPS, "A_list_run": [1.0], "monitor": "start-time mixture of aGRAPA components (Waudby-Smith & Ramdas 2024)",
        "bet_rule": "lam = clip((m-mu)/(v+(m-mu)^2), 0, 0.9/mu), predictable, pseudo-observation at mu",
        "gamma_used_for_theorem1": ct["gamma"], "gamma_grid_theory": ct_grid["gamma"],
        "gamma_definition": "realised aGRAPA growth rate under the post-fault shift (second half of a 1000-epoch path, 4000 paths)",
        "model_J_bound": "not reported: the Lemma 2 bound is derived for the grid mixture",
        "n0_sensitivity_A1": {"n0_list": N0_LIST, "best_n0": n0_best, "results": n0_res},
        "policies": POLICIES,
        "A": res,
        "runtime_s": round(time.time() - t0, 1),
    }, "e2_agrapa.json")
    print(f"E2 aGRAPA done in {time.time() - t0:.1f}s", flush=True)


def main():
    t0 = time.time()
    ct = class_table()
    print("gamma", np.round(ct["gamma"], 4), "kappa(restart)", np.round(ct["kappa"], 2), flush=True)
    n0_res = run_n0(ct)
    n0_best = n0_best_from(n0_res)
    print(f"  best n0: {n0_best}", flush=True)
    e2 = run_e2(ct, rule="grid", n0_best=n0_best)
    fr = run_frontier(ct)
    plot_e2(e2)
    plot_frontier(fr)
    print("E2 figures written", flush=True)
    e2_out = {
        "experiment": "E2 fleet allocation: section 8.1 comparators on the start-time e-process",
        "reps": REPS, "n_assets": N_ASSETS, "classes": CLASS_NAMES, "horizon_epochs": H,
        "epochs_per_year": F.EPY, "rho_usd_per_kg": RHO, "grid_kg_per_kwh": F.GRID,
        "start_time": {"R_epochs": R_START, "weights": "pi_k = 1/((k+1)(k+2))"},
        "policies": POLICIES,
        "policy_definitions": {
            "uniform": "A/N", "risk_weighted_mix(zeta)": "A[(1-zeta)/N + zeta pi_i/sum pi]",
            "fixed_sample_weights": "max sum pi_i Phi(sqrt(90) Delta_i - z_{1-alpha_i}), sum alpha = A",
            "fixed_sample_weights_best": "as fixed_sample_weights with n0 = best of the sweep at A = 1",
            "risk_prop": "A pi_i / sum pi", "cost_prop": "A cD_i pi_i / sum cD pi",
            "optimal": "Theorem 1 with a_i = cD_i pi_i / gamma_i", "optimal_shrunk(tau)": "(1-tau) optimal + tau A/N"},
        "score": {"c": 3.0, "mu0": ct["mu0"], "lambda_grid": ct["lams"]},
        "class_parameters": {
            "pi_5yr_target": F.PI5, "weibull_shape": F.SHAPE, "delta_shift": F.DELTA,
            "cF_usd": F.class_costs(RHO)[0], "cD_usd_per_day": F.class_costs(RHO)[1],
            "CO2_mobilisation_kg": F.CO2_F, "energy_kwh_per_day": F.ENERGY,
            "gamma_ep": ct["gamma"], "lam_star": ct["lam_star"],
            "kappa_restart": ct["kappa"], "eta_null": ct["eta"]},
        "policy_notes": ("all policies share the start-time monitor and restart after each alarm; "
                         "delay counted in epochs (t - f + 1); undetected faulted assets carry H - f; "
                         "false alarms count every inspection (including repeats after restarts)"),
        "A": e2,
        "n0_sensitivity_A1": {"n0_list": N0_LIST, "best_n0": n0_best, "results": n0_res},
        "restart_guarantee": ("these static start-time monitors restart with the full alpha_i after each alarm "
                              "(no fleet reserve); each restarted chain has P(alarm | start) <= alpha_i, so the "
                              "expected false alarms of asset i are at most alpha_i/(1-alpha_i). The per-fleet "
                              "bound sum_i alpha_i/(1-alpha_i) is reported as FA_bound_sum_alpha_over_1_minus_alpha "
                              "for every policy and A; the reserve accounting of E8 is not applied here."),
        "frontier_bi_objective": fr,
    }
    e2_out["runtime_s_so_far"] = round(time.time() - t0, 1)
    save_json(e2_out, "e2_fleet.json")
    print("E2 JSON written", flush=True)

    t1 = time.time()
    e3 = run_e3(ct)
    save_json({
        "experiment": "E3 robustness (section 8.3): plug-in section 8.1 policies under lognormal misestimation",
        "perturbed_inputs": {"all policies": ["gamma (Theorem-1 family)", "pi", "cD"],
                             "fixed_sample_weights": ["pi", "Delta"]},
        "A": 1.0,
        "evaluation": "expected model cost under the true parameters (analytic, no simulation)",
        "sigmas": e3,
        "runtime_s": round(time.time() - t1, 1),
    }, "e3_robust.json")
    print(f"E2/E3 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        replot_e2_from_json()
    elif "--agrapa" in sys.argv:
        main_agrapa()
    else:
        main()
