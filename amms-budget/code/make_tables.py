"""Generate the manuscript tables (booktabs tabular bodies only) from results/*.json.

Writes paper/tables/tab_e3_het.tex (E3 at high heterogeneity), paper/tables/tab_e5.tex (E5 with the discounted
objective column, USD) and paper/tables/tab_e6.tex (E6 with the bootstrap CI of the change versus uniform).
Other tables are not touched.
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
    "spending_mix(0.8)": "Spending mix $\\zeta{=}0.8$",
    "risk_prop": "Risk-proportional",
    "cost_prop": "Cost-proportional",
    "optimal": "Optimal (Thm.~1)",
    "optimal_shrunk(0.5)": "Optimal, shrunk $\\tau{=}0.5$",
}
E6_ORDER = ["uniform", "spending_mix(0.8)", "risk_prop", "cost_prop", "optimal", "optimal_shrunk(0.5)"]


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
            ("optimal_shrunk(0.5)", "Optimal, shrunk $\\tau{=}0.5$"), ("spending_mix(0.8)", "Spending mix $\\zeta{=}0.8$")]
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


def main():
    table_e6()
    table_e5()
    table_e3_het()


if __name__ == "__main__":
    main()
