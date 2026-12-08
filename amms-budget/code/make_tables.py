"""Generate the manuscript tables (booktabs tabular bodies only) from results/*.json.

Writes paper/tables/tab_e2.tex (E2 section 8.1 comparators, with the n0-tuned fixed-sample weights),
tab_e2_agrapa.tex (E2 at A = 1 with the aGRAPA monitor), tab_fsw_n0.tex (n0 sweep), tab_e8.tex (E8 with the
time and proximity baselines, paired differences vs uniform and vs the proximity allowance), tab_e3_het.tex
(E3 at high heterogeneity), tab_e5.tex (E5 with the discounted objective column, USD) and tab_e6.tex (E6 with the
bootstrap CI of the change versus uniform). Other tables are not touched.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import ROOT, RESULTS  # noqa: E402

TABLES = os.path.join(ROOT, "paper", "tables")
HEADER = "% Generated from results/*.json by code/make_tables.py (amms-budget). Plain tabular body."


def load(name):
    with open(os.path.join(RESULTS, name), encoding="utf-8") as fh:
        return json.load(fh)


def num(x, d=2, sign=False):
    """LaTeX number with a true minus sign."""
    fmt = f"{{:{'+' if sign else ''}.{d}f}}"
    s = fmt.format(x)
    return s.replace("-", "$-$")


def write(name, lines):
    path = os.path.join(TABLES, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(HEADER + "\n" + "\n".join(lines) + "\n")
    print("wrote", path)


POLICY_TEX = {
    "uniform": "Uniform",
    "risk_weighted_mix(0.8)": "Risk-weighted mix $\\zeta{=}0.8$",
    "risk_prop": "Risk-proportional",
    "cost_prop": "Cost-proportional",
    "optimal": "Optimal (Thm.~1)",
    "optimal_shrunk(0.5)": "Optimal, shrunk $\\tau{=}0.5$",
}
E6_ORDER = ["uniform", "risk_weighted_mix(0.8)", "risk_prop", "cost_prop", "optimal", "optimal_shrunk(0.5)"]


def table_e6():
    e6 = load("e6_cmapss.json")
    boot = load("e6_bootstrap.json")
    lines = [
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Subset & Policy & \\shortstack[c]{Early alarms, \\\\ {}RUL$>$150 (engines)} & Detected & "
        "\\shortstack[c]{Mean delay \\\\ {}(cycles)} & \\shortstack[c]{Total cost \\\\ {}(k USD)} & "
        "\\shortstack[c]{Change vs \\\\ {}uniform (\\%)} & \\shortstack[c]{95\\% CI of change \\\\ {}(\\%)} \\\\",
        "\\midrule",
    ]
    notes_needed = False
    for si, name in enumerate(["FD001", "FD003"]):
        sub = e6["subsets"][name]
        hw = sub["healthy_window_sensitivity"]["150"]
        bpol = boot["subsets"][name]["policies"]
        uni_alpha = np.array([r["alpha"] for r in hw["uniform"]["per_engine"]])
        for k, pol in enumerate(E6_ORDER):
            r = hw[pol]
            b = bpol[pol]
            ch = b["change_vs_uniform_pct_point"]
            equal = bool(b["equal_to_uniform_by_construction"])
            label = POLICY_TEX[pol]
            if equal and pol != "uniform":
                label += "$^\\dagger$"
                notes_needed = True
            first = name if k == 0 else ""
            cost_k = r["total_cost_usd_censored_lower_bound"] / 1000.0
            if pol == "uniform":
                change = "reference"
                ci = "reference"
            else:
                change = num(ch, 2, sign=True)
                ci = f"[{num(b['change_vs_uniform_pct']['ci95_low'], 2, sign=True)}, " \
                     f"{num(b['change_vs_uniform_pct']['ci95_high'], 2, sign=True)}]"
            lines.append(
                f"{first} & {label} & {r['early_alarm_total']} ({r['engines_with_early_alarm']}) & "
                f"{r['detected_in_window']}/50 & {num(r['mean_delay_cycles_detected'], 1)} & "
                f"{num(cost_k, 1)} & {change} & {ci} \\\\"
            )
        if si == 0:
            lines.append("\\midrule")
    if notes_needed:
        lines.append("\\midrule")
        lines.append("\\multicolumn{8}{p{0.97\\linewidth}}{\\footnotesize $^\\dagger$ Equal to uniform by "
                     "construction: every evaluation engine fails inside its window, so $\\pi_i = 1$ and the "
                     "risk-based and spending-mix splits reduce to $\\alpha_i = A/N$. Their change is zero and the "
                     "interval is $[0,0]$.} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e6.tex", lines)


def table_e5():
    e5 = load("e5_restart.json")
    lines = [
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "$\\delta$ & Schedule & \\shortstack[c]{$\\sum_k \\alpha_k$} & "
        "\\shortstack[c]{Discounted objective \\\\ {}(USD, no constant)} & "
        "\\shortstack[c]{Discounted model \\\\ {}cost (USD)} & "
        "\\shortstack[c]{Simulated discounted \\\\ {}cost (USD)} \\\\",
        "\\midrule",
    ]
    names = [("optimal", "Optimal (Thm.~1)"), ("equal", "Equal split"), ("harmonic", "Harmonic")]
    for i, d in enumerate(["1.0", "0.95", "0.9", "0.8"]):
        sch = e5["results"][d]["schedules"]
        for j, (key, label) in enumerate(names):
            s = sch[key]
            first = f"{float(d):.2f}" if j == 0 else ""
            lines.append(
                f"{first} & {label} & {s['sum_alpha']:.3f} & {s['discounted_objective']:,.0f} & "
                f"{s['discounted_model_cost_with_constant']:,.0f} & {s['simulated_discounted_cost']:,.0f} \\\\"
            )
        if i < 3:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e5.tex", lines)


def table_e3_het():
    e3 = load("e3_robust_highhet.json")
    pols = [("optimal", "Optimal (Thm.~1)"), ("optimal_shrunk(0.25)", "Optimal, shrunk $\\tau{=}0.25$"),
            ("optimal_shrunk(0.5)", "Optimal, shrunk $\\tau{=}0.5$"), ("risk_weighted_mix(0.8)", "Risk-weighted mix $\\zeta{=}0.8$")]
    lines = [
        "\\begin{tabular}{rrlrrr}",
        "\\toprule",
        "$s$ & $\\sigma$ & Policy & \\shortstack[c]{Regret (\\%) \\\\ {}[95\\% range]} & "
        "\\shortstack[c]{Worse than \\\\ {}uniform (\\%)} & "
        "\\shortstack[c]{Gain vs uniform (\\% of uniform cost) \\\\ {}[95\\% range]} \\\\",
        "\\midrule",
    ]
    for si, s in enumerate(["1.0", "2.0"]):
        sig_block = e3["results"][s]["sigmas"]
        for ki, sig in enumerate(["0.25", "0.5", "1.0"]):
            pol_block = sig_block[sig]["policies"]
            for j, (key, label) in enumerate(pols):
                p = pol_block[key]
                rg = p["regret_vs_true_optimal_pct"]
                gn = p["gain_vs_uniform_pct_of_uniform_cost"]
                first_s = f"{float(s):.1f}" if (ki == 0 and j == 0) else ""
                first_sig = sig if j == 0 else ""
                lines.append(
                    f"{first_s} & {first_sig} & {label} & "
                    f"\\shortstack[c]{{{num(rg['mean'], 2)} \\\\ {{}}[{num(rg['p2_5'], 2)}, {num(rg['p97_5'], 2)}]}} & "
                    f"{num(p['share_draws_worse_than_uniform_pct'], 1)} & "
                    f"\\shortstack[c]{{{num(gn['mean'], 2, sign=True)} \\\\ {{}}[{num(gn['p2_5'], 2, sign=True)}, "
                    f"{num(gn['p97_5'], 2, sign=True)}]}} \\\\"
                )
            if ki < 2:
                lines.append("\\cmidrule(lr){2-6}")
        if si == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e3_het.tex", lines)


E2_ORDER = ["uniform", "risk_weighted_mix(0.5)", "risk_weighted_mix(0.8)", "fixed_sample_weights_best",
            "risk_prop", "cost_prop", "optimal", "optimal_shrunk(0.25)", "optimal_shrunk(0.5)"]
E2_TEX = {
    "uniform": "Uniform $A/N$",
    "risk_weighted_mix(0.5)": "Risk-weighted mix $\\zeta{=}0.5$",
    "risk_weighted_mix(0.8)": "Risk-weighted mix $\\zeta{=}0.8$",
    "risk_prop": "Risk-proportional",
    "cost_prop": "Cost-proportional",
    "optimal": "Optimal (Thm.~1)",
    "optimal_shrunk(0.25)": "Optimal, shrunk $\\tau{=}0.25$",
    "optimal_shrunk(0.5)": "Optimal, shrunk $\\tau{=}0.5$",
}


def fsw_label(best):
    return f"Fixed-sample weights ($n_0{{=}}{best}$)"


def pct_ci(mean, lo, hi, d=2):
    return f"{num(mean, d, sign=True)} \\\\ {{}}[{num(lo, d, sign=True)}, {num(hi, d, sign=True)}]"


def e2_rows(e2a, base, n0_best, pair, pols):
    """Rows of the E2 tables: policy label and the per-policy summary."""
    rows = []
    for pol in E2_ORDER:
        label = fsw_label(n0_best) if pol == "fixed_sample_weights_best" else E2_TEX[pol]
        p = pols[pol]
        if pol == "uniform":
            change = "reference"
        else:
            pc = pair[pol]["total_cost_minus_uniform_usd"]
            change = pct_ci(100.0 * pc["mean"] / base, 100.0 * pc["ci95_low"] / base,
                            100.0 * pc["ci95_high"] / base)
        rows.append((pol, label, p, change))
    return rows


def table_e2():
    e2 = load("e2_fleet.json")
    n0_best = e2["n0_sensitivity_A1"]["best_n0"]
    lines = [
        "\\begin{tabular}{p{3.1cm}rrrrr}",
        "\\toprule",
        "Policy & \\shortstack[c]{FA per fleet, \\\\ {}mean [95\\% interval]} & \\shortstack[c]{Detection \\\\ {}rate} & "
        "\\shortstack[c]{Mean delay \\\\ {}(days)} & \\shortstack[c]{Total cost \\\\ {}(k USD)} & "
        "\\shortstack[c]{Change vs uniform (\\%) \\\\ {}[95\\% CI]} \\\\",
        "\\midrule",
    ]
    A1 = e2["A"]["1.0"]
    base = A1["policies"]["uniform"]["total_cost"]["mean"]
    for pol, label, p, change in e2_rows(e2, base, n0_best, A1["paired_vs_uniform"], A1["policies"]):
        fa = p["false_alarms_fleet"]
        lines.append(
            f"{label} & {num(fa['mean'], 2)} [{num(fa['p2_5'], 0)}, {num(fa['p97_5'], 0)}] & "
            f"{100 * p['detection_rate']:.1f}\\% & {num(p['mean_delay_days_detected'], 1)} & "
            f"{num(p['total_cost']['mean'] / 1000.0, 1)} & {change} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "", "\\medskip", "",
              "\\begin{tabular}{p{3.1cm}rr}",
              "\\toprule",
              "Policy & \\shortstack[c]{$A=0.25$: change vs uniform (\\%) \\\\ {}[95\\% CI]} & "
              "\\shortstack[c]{$A=4$: change vs uniform (\\%) \\\\ {}[95\\% CI]} \\\\",
              "\\midrule"]
    for pol in E2_ORDER[1:]:
        label = fsw_label(n0_best) if pol == "fixed_sample_weights_best" else E2_TEX[pol]
        cells = []
        for A in ("0.25", "4.0"):
            blk = e2["A"][A]
            b = blk["policies"]["uniform"]["total_cost"]["mean"]
            pc = blk["paired_vs_uniform"][pol]["total_cost_minus_uniform_usd"]
            cells.append(pct_ci(100.0 * pc["mean"] / b, 100.0 * pc["ci95_low"] / b, 100.0 * pc["ci95_high"] / b))
        lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e2.tex", lines)


def table_e2_agrapa():
    ag = load("e2_agrapa.json")
    n0_best = ag["n0_sensitivity_A1"]["best_n0"]
    blk = ag["A"]["1.0"]
    base = blk["policies"]["uniform"]["total_cost"]["mean"]
    lines = [
        "\\begin{tabular}{p{3.1cm}rrrr}",
        "\\toprule",
        "Policy & \\shortstack[c]{FA per fleet, \\\\ {}mean [95\\% interval]} & \\shortstack[c]{Mean delay \\\\ {}(days)} & "
        "\\shortstack[c]{Total cost \\\\ {}(k USD)} & \\shortstack[c]{Change vs uniform (\\%) \\\\ {}[95\\% CI]} \\\\",
        "\\midrule",
    ]
    for pol, label, p, change in e2_rows(ag, base, n0_best, blk["paired_vs_uniform"], blk["policies"]):
        fa = p["false_alarms_fleet"]
        lines.append(
            f"{label} & {num(fa['mean'], 2)} [{num(fa['p2_5'], 0)}, {num(fa['p97_5'], 0)}] & "
            f"{num(p['mean_delay_days_detected'], 1)} & {num(p['total_cost']['mean'] / 1000.0, 1)} & {change} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e2_agrapa.tex", lines)


def table_fsw_n0():
    e2 = load("e2_fleet.json")
    sw = e2["n0_sensitivity_A1"]
    lines = [
        "\\begin{tabular}{rrrrrrr}",
        "\\toprule",
        "$n_0$ & \\shortstack[c]{Total cost \\\\ {}(k USD)} & \\shortstack[c]{Change vs uniform \\\\ {}(k USD) [95\\% CI]} & "
        "\\shortstack[c]{Share cheaper \\\\ {}than uniform} & \\shortstack[c]{FA per fleet \\\\ {}(mean)} & "
        "\\shortstack[c]{Max $\\alpha_i$ \\\\ {}(mean)} & \\shortstack[c]{Detection \\\\ {}rate} \\\\",
        "\\midrule",
    ]
    for n0 in sw["n0_list"]:
        r = sw["results"][str(n0)]
        pc = r["total_cost_minus_uniform_usd"]
        star = "$^\\ast$" if n0 == sw["best_n0"] else ""
        lines.append(
            f"{n0}{star} & {num(r['total_cost_usd']['mean'] / 1000.0, 1)} & "
            f"{num(pc['mean'] / 1000.0, 1, sign=True)} [{num(pc['ci95_low'] / 1000.0, 1, sign=True)}, "
            f"{num(pc['ci95_high'] / 1000.0, 1, sign=True)}] & {100 * pc['share_negative']:.1f}\\% & "
            f"{num(r['false_alarms_fleet']['mean'], 2)} & {num(r['max_alpha_per_asset']['mean'], 3)} & "
            f"{100 * r['detection_rate']:.1f}\\% \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_fsw_n0.tex", lines)


E8_ORDER = ["uniform", "risk_weighted_mix(0.8)", "spertus_adaptive", "spend_rho0.5", "spend_rho1",
            "spend_rho3", "optimal", "optimal_adaptive"]
E8_TEX = {
    "uniform": "Uniform",
    "risk_weighted_mix(0.8)": "Risk-weighted mix $\\zeta{=}0.8$",
    "spertus_adaptive": "Proximity allowance (Spertus)",
    "spend_rho0.5": "Spending $\\rho{=}0.5$",
    "spend_rho1": "Spending $\\rho{=}1$ (equal)",
    "spend_rho3": "Spending $\\rho{=}3$",
    "optimal": "Optimal, static",
    "optimal_adaptive": "Optimal, adaptive",
}


def table_e8():
    e8 = load("e8_adaptive.json")
    lines = [
        "\\begin{tabular}{rlrrrrrr}",
        "\\toprule",
        "$A$ & Policy & \\shortstack[c]{$E[\\mathrm{FA}]$ per fleet \\\\ {}[95\\% CI]} & \\shortstack[c]{Committed \\\\ {}mass, max} & "
        "\\shortstack[c]{Total cost \\\\ {}(k USD)} & \\shortstack[c]{vs uniform \\\\ {}(k USD) [95\\% CI]} & "
        "\\shortstack[c]{vs proximity \\\\ {}(k USD) [95\\% CI]} & \\shortstack[c]{Share cheaper \\\\ {}(vs uniform / vs prox.)} \\\\",
        "\\midrule",
    ]
    for ai, A in enumerate(e8["A_list"]):
        blk = e8["results"][str(A)]
        summ, pair = blk["summary"], blk["paired"]
        for k, pol in enumerate(E8_ORDER):
            p = summ[pol]
            fa = p["expected_false_alarms_per_fleet"]
            first = f"{A:g}" if k == 0 else ""
            if pol == "uniform":
                vu = "reference"
                vs = "--"
                share = "--"
            else:
                d = pair[pol]["total_cost_minus_uniform_usd"]
                vu = f"\\shortstack[c]{{{num(d['mean'] / 1000.0, 2, sign=True)} \\\\ {{}}[{num(d['ci95_low'] / 1000.0, 2, sign=True)}, {num(d['ci95_high'] / 1000.0, 2, sign=True)}]}}"
                share_u = f"{100 * d['share_negative']:.0f}"
                if pol == "spertus_adaptive":
                    vs = "reference"
                    share = f"{share_u} / --"
                else:
                    e = pair[pol]["total_cost_minus_spertus_usd"]
                    vs = f"\\shortstack[c]{{{num(e['mean'] / 1000.0, 2, sign=True)} \\\\ {{}}[{num(e['ci95_low'] / 1000.0, 2, sign=True)}, {num(e['ci95_high'] / 1000.0, 2, sign=True)}]}}"
                    share = f"{share_u} / {100 * e['share_negative']:.0f}"
            lines.append(
                f"{first} & {E8_TEX[pol]} & "
                f"\\shortstack[c]{{{num(fa['mean'], 3)} \\\\ {{}}[{num(fa['ci95_low'], 3)}, {num(fa['ci95_high'], 3)}]}} & "
                f"{num(p['committed_mass_max_over_fleets'], 3)} & {num(p['total_cost_usd']['mean'] / 1000.0, 1)} & "
                f"{vu} & {vs} & {share} \\\\"
            )
        if ai < len(e8["A_list"]) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e8.tex", lines)


def table_e9():
    """Common-cause faults: cost change vs uniform (%) per scenario, A = 1."""
    e9 = load("e9_common_cause.json")
    slow = load("e9_common_cause_slow.json")
    scen = [("none (E8)", e9["results"]["0.0"]), ("$q{=}0.3$, 60 d", e9["results"]["0.3"]),
            ("$q{=}0.6$, 60 d", e9["results"]["0.6"]), ("$q{=}0.6$, 180 d", slow["results"]["0.6"])]
    cols = ["spertus_adaptive", "risk_weighted_mix(0.8)", "optimal", "optimal_adaptive"]
    lines = [
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "\\shortstack[l]{Common-cause \\\\ {}shock} & \\shortstack[c]{Faults \\\\ {}per fleet} & "
        "\\shortstack[c]{Uniform \\\\ {}(k USD)} & \\shortstack[c]{Proximity \\\\ {}(Spertus)} & "
        "\\shortstack[c]{Risk-weighted \\\\ {}mix $\\zeta{=}0.8$} & \\shortstack[c]{Optimal, \\\\ {}static} & "
        "\\shortstack[c]{Optimal, \\\\ {}adaptive} \\\\",
        "\\midrule",
    ]
    for label, blk in scen:
        summ, pair = blk["summary"], blk["paired"]
        base = summ["uniform"]["total_cost_usd"]["mean"]
        cells = []
        for pol in cols:
            d = pair[pol]["total_cost_minus_uniform_usd"]
            cells.append(f"{num(100 * d['mean'] / base, 2, sign=True)} [{num(100 * d['ci95_low'] / base, 2, sign=True)}, "
                         f"{num(100 * d['ci95_high'] / base, 2, sign=True)}]")
        lines.append(f"{label} & {num(summ['uniform']['faults_per_fleet']['mean'], 1)} & {num(base / 1000.0, 1)} & "
                     + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write("tab_e9.tex", lines)


def main():
    table_e2()
    table_e2_agrapa()
    table_fsw_n0()
    table_e8()
    table_e9()
    table_e6()
    table_e5()
    table_e3_het()


if __name__ == "__main__":
    main()
