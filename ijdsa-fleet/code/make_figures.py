"""Figures for the IJDSA manuscript (EPS + PNG preview) from the result tables in results/.

Fig1  realised false-alarm rate vs nominal alpha (Backblaze, Alibaba)
Fig2  per-model realised false-alarm rate at alpha = 0.01, pooled vs per-drive null (Backblaze)
Fig3  evaluation sample: realised vs nominal level, and detection vs realised false-alarm rate, for
      LEDGER, STEP and the 2025-2026 comparators (results/backblaze_compare.csv)
Fig4  2026 follow-up on the evaluation sample: failure rate of flagged vs unflagged drives (alpha = 0.01)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "manuscript")
MM = 1 / 25.4
TEXT, TEXT2, GRID = "#191919", "#666666", "#d9d9d9"
# fixed method -> (label, colour, marker, linestyle); colours: validated default slots 1-5
STYLE = {
    "ctmt": ("STEP (proposed)", "#257de0", "o", "-"),
    "ctm": ("STEP, fixed bet grid", "#f47230", "s", "--"),
    "pooled": ("Model-level null", "#00b894", "^", "-."),
    "xgb_li_ltt": ("XGB-Li + LTT", "#f2a600", "D", ":"),
    "xgb_li_retrain_ltt": ("XGB-Li, quarterly retrain + LTT", "#ee7fac", "v", (0, (5, 2, 1, 2))),
    "ledger": ("LEDGER (proposed)", "#008a17", "P", "-"),
    "ledger_fleet": ("LEDGER-F (proposed)", "#003d1f", "s", "-"),
    "cctm": ("CCTM", "#6a4ce2", "h", "--"),
    "conformal_bh": ("Conformal AD + BH", "#ec4647", "<", "-."),
    "cnn_ltt": ("Cost-aware CNN + LTT", "#666666", ">", (0, (1, 1.5))),
    "smart_rule": ("SMART first-increment rule", "#191919", "X", "none"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "lines.markersize": 4.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "legend.frameon": False, "ps.fonttype": 42, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.eps"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, f"{name}.png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def line(ax, x, y, key, **kw):
    lab, col, mk, ls = STYLE[key]
    ax.plot(x, y, color=col, marker=mk, linestyle=ls, label=lab,
            markeredgecolor="white", markeredgewidth=0.6, **kw)


def fig1():
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 68 * MM), sharey=True)
    for ax, fleet in zip(axes, ["backblaze", "alibaba"]):
        s = pd.read_csv(os.path.join(RES, f"{fleet}_summary.csv"))
        for m in ["ctmt", "ctm", "pooled"]:
            d = s[s.method == m].sort_values("alpha")
            line(ax, d.alpha, d.fa_rate, m)
        a = np.array([5e-4, 0.3])
        ax.plot(a, a, color=TEXT2, lw=0.9, ls=(0, (2, 2)), zorder=0)
        ax.text(4.0e-3, 3.2e-3, "realised = nominal", color=TEXT2, fontsize=6.5, rotation=31,
                ha="center", va="top")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(7e-4, 0.3)
        ax.set_ylim(2e-4, 0.3)
        ax.set_xlabel(r"Nominal level $\alpha$ per drive")
        ax.set_title("Backblaze HDD, monitored 2024–2025" if fleet == "backblaze"
                     else "Alibaba SSD, monitored 2019", loc="left", color=TEXT)
    axes[0].set_ylabel("Share of non-failed drives ever flagged")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "Fig1")


CMP = ["ledger_fleet", "ledger", "ctmt", "cctm", "conformal_bh", "xgb_li_ltt", "xgb_li_retrain_ltt", "cnn_ltt"]


def fig2():
    c = pd.read_csv(os.path.join(RES, "backblaze_compare.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 74 * MM))
    ax = axes[0]
    for m in CMP:
        d = c[c.method == m].sort_values("alpha")
        d = d[d.fa_rate > 0]
        line(ax, d.alpha, d.fa_rate, m)
    a = np.array([5e-4, 0.3])
    ax.plot(a, a, color=TEXT2, lw=0.9, ls=(0, (2, 2)), zorder=0)
    ax.text(3.0e-3, 2.3e-3, "realised = nominal", color=TEXT2, fontsize=6.5, rotation=27,
            ha="center", va="top")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(7e-4, 0.13)
    ax.set_ylim(1.5e-5, 0.2)
    ax.set_xlabel(r"Nominal level $\alpha$")
    ax.set_ylabel("Share of non-failed drives ever flagged")
    ax.set_title("(a) Realised against nominal level", loc="left", color=TEXT)
    ax = axes[1]
    for m in CMP:
        d = c[c.method == m].sort_values("fa_rate")
        d = d[d.fa_rate > 0]
        line(ax, d.fa_rate, d.det_rate, m)
    r = c[c.method == "smart_rule"].iloc[0]
    lab, col, mk, _ = STYLE["smart_rule"]
    ax.plot([r.fa_rate], [r.det_rate], marker=mk, color=col, linestyle="none", label=lab,
            markersize=6, markeredgecolor="white", markeredgewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1.5e-4, 0.2)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Share of non-failed drives ever flagged")
    ax.set_ylabel("Share of failures flagged before failure")
    ax.set_title("(b) Detection against realised false-alarm rate", loc="left", color=TEXT)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save(fig, "Fig3")


def fig3():
    c = pd.read_csv(os.path.join(RES, "backblaze_compare.csv"))
    keys = [("ledger", 0.01), ("ctmt", 0.01), ("cctm", 0.01), ("xgb_li_retrain_ltt", 0.01),
            ("xgb_li_ltt", 0.01), ("cnn_ltt", 0.01), ("smart_rule", np.nan)]
    fig, ax = plt.subplots(figsize=(84 * MM, 60 * MM))
    for i, (m, a) in enumerate(keys):
        r = c[(c.method == m) & ((c.alpha == a) | (np.isnan(a) & c.alpha.isna()))].iloc[0]
        y = len(keys) - 1 - i
        ax.plot([r.fail26_unflagged, r.fail26_flagged], [y, y], color=GRID, lw=2, zorder=1)
        ax.plot(r.fail26_unflagged, y, "o", color="white", markeredgecolor=TEXT2, zorder=2)
        ax.plot(r.fail26_flagged, y, STYLE[m][2], color=STYLE[m][1], markersize=6,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.text(r.fail26_flagged * 1.35, y, f"{r.fail26_flagged:.0%}  (×{r.rr:.0f})",
                va="center", fontsize=6.5, color=TEXT)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([STYLE[m][0].replace(" (proposed)", "") for m, _ in keys][::-1], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(2e-3, 2.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Failure rate in 2026 Q1–Q3 (open: not flagged; filled: flagged)")
    fig.tight_layout()
    save(fig, "Fig4")


def fig4():
    pr = pd.read_csv(os.path.join(RES, "backblaze_pooled_rq1_validity.csv"))
    cr = pd.read_csv(os.path.join(RES, "backblaze_ctmt_rq1_validity.csv"))
    a = 0.01
    p = pr[(pr.alpha == a) & (pr.model != "ALL")].set_index("model")
    c = cr[(cr.alpha == a) & (cr.model != "ALL")].set_index("model")
    lg = pd.read_csv(os.path.join(RES, "backblaze_ledger_by_model.csv")).set_index("model")
    d = pd.DataFrame({"pooled": p.rate, "ctmt": c.rate, "ledger": lg.fa_rate.reindex(p.index),
                      "n": p.healthy}).sort_values("pooled")
    fig, ax = plt.subplots(figsize=(84 * MM, 105 * MM))
    y = np.arange(len(d))
    floor = 2e-4
    lo = np.minimum(np.minimum(d.ctmt, d.ledger.fillna(1)), d.pooled)
    ax.hlines(y, np.maximum(lo, floor), np.maximum(d.pooled, floor), color=GRID, lw=1.5)
    for m in ["pooled", "ctmt", "ledger"]:
        ax.plot(np.maximum(d[m], floor), y, STYLE[m][2], color=STYLE[m][1], linestyle="none",
                markeredgecolor="white", markeredgewidth=0.5, label=STYLE[m][0])
    ax.axvline(a, color=TEXT2, lw=0.9, ls=(0, (2, 2)))
    ax.text(a * 1.08, len(d) - 0.5, r"$\alpha = 0.01$", color=TEXT2, fontsize=6.5)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{m} ({n/1000:.0f}k)" for m, n in zip(d.index, d.n)], fontsize=5.5)
    ax.set_xscale("log")
    ax.set_xlim(floor * 0.8, 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of non-failed drives ever flagged")
    ax.legend(loc="lower center", bbox_to_anchor=(0.3, 1.0), fontsize=6, ncol=1)
    fig.tight_layout()
    save(fig, "Fig2")


def fig5():
    p = pd.read_csv(os.path.join(RES, "backblaze_time_profile.csv"))
    fig, ax = plt.subplots(figsize=(120 * MM, 72 * MM))
    for m in ["ledger", "ctmt", "cctm", "xgb_li_ltt", "xgb_li_retrain_ltt", "cnn_ltt", "pooled"]:
        d = p[p.method == m]
        lab, col, mk, ls = STYLE[m]
        ax.plot(d.months, d.fa, color=col, linestyle=ls, marker=mk, markevery=3, label=lab,
                markeredgecolor="white", markeredgewidth=0.6)
    t = np.linspace(0, 24, 200)
    ax.plot(t, 0.01 * (t / 12 + 2) / (t / 12 + 3), color="#008a17", lw=0.9, ls=(0, (1, 1)))
    ax.text(19.5, 0.0084, r"LEDGER cap $\alpha g(\tau)$", color="#008a17", fontsize=6.5)
    ax.axhline(0.01, color=TEXT2, lw=0.9, ls=(0, (2, 2)))
    ax.text(0.3, 0.0105, r"$\alpha = 0.01$", color=TEXT2, fontsize=6.5)
    ax.axvline(12, color=GRID, lw=1)
    ax.set_xlim(0, 24.5)
    ax.set_ylim(0, 0.042)
    ax.set_xlabel("Months of monitoring (from January 2024)")
    ax.set_ylabel("Share of non-failed drives flagged so far")
    ax.legend(loc="upper left", fontsize=6, ncol=1)
    fig.tight_layout()
    save(fig, "Fig5")


def fig6():
    b = pd.read_csv(os.path.join(RES, "backblaze_ledger_budget.csv"))
    g = b.groupby("day")[["N", "alarms", "refunds", "charged", "budget"]].sum().reset_index()
    t = (g.day - g.day.min()) / 30.44
    fig, ax = plt.subplots(figsize=(84 * MM, 62 * MM))
    ax.plot(t, g.budget, color=TEXT, lw=1.2, label=r"Budget $\lfloor\alpha g N\rfloor$, summed over models")
    ax.plot(t, g.alarms, color="#257de0", lw=1.4, label="Alarms raised")
    ax.plot(t, g.refunds, color="#f47230", lw=1.4, ls="--", label="Refunded (failed within 1 year)")
    ax.plot(t, g.charged, color="#008a17", lw=1.6, ls="-.", label="Charged (unconfirmed)")
    ax.set_xlabel("Months of monitoring")
    ax.set_ylabel(r"Drives (whole fleet, $\alpha = 0.01$)")
    ax.set_xlim(0, 24.2)
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "Fig6")


def fig7():
    a = pd.read_csv(os.path.join(RES, "backblaze_ledger_ablation.csv"))
    sty = {"default": ("LEDGER (default)", "#008a17", "P", "-"),
           "no_refund": ("No refunds", "#ec4647", "X", "--"),
           "no_spending": (r"No spending function ($g = 1$)", "#6a4ce2", "h", "-."),
           "floor_half_alpha": (r"Floor at LTT($\alpha/2$)", "#f2a600", "D", ":"),
           "floor_two_alpha": (r"Floor at LTT($2\alpha$)", "#666666", ">", (0, (1, 1.5)))}
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 68 * MM))
    for v, (lab, col, mk, ls) in sty.items():
        d = a[a.variant == v].sort_values("alpha")
        axes[0].plot(d.alpha, d.fa_rate, color=col, marker=mk, linestyle=ls, label=lab,
                     markeredgecolor="white", markeredgewidth=0.6)
        d = d.sort_values("fa_rate")
        axes[1].plot(d.fa_rate, d.det_rate, color=col, marker=mk, linestyle=ls, label=lab,
                     markeredgecolor="white", markeredgewidth=0.6)
    x = np.array([5e-4, 0.15])
    axes[0].plot(x, x, color=TEXT2, lw=0.9, ls=(0, (2, 2)), zorder=0)
    for ax in axes:
        ax.set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlim(7e-4, 0.13)
    axes[0].set_xlabel(r"Nominal level $\alpha$")
    axes[0].set_ylabel("Share of non-failed drives ever flagged")
    axes[0].set_title("(a) Realised against nominal level", loc="left", color=TEXT)
    axes[1].set_xlabel("Share of non-failed drives ever flagged")
    axes[1].set_ylabel("Share of failures flagged before failure")
    axes[1].set_title("(b) Detection against realised false-alarm rate", loc="left", color=TEXT)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    save(fig, "Fig7")


def fig8():
    s = pd.read_csv(os.path.join(RES, "sim_ledger_summary.csv"))
    sty = {"ledger": ("LEDGER", "#008a17", "P"), "threshold_ltt": ("Threshold, LTT", "#f2a600", "D"),
           "threshold_quantile": ("Threshold, quantile", "#ee7fac", "v")}
    scen = ["stationary", "growing", "ageing"]
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 60 * MM))
    for ax, a in zip(axes, [0.01, 0.05]):
        for k, (m, (lab, col, mk)) in enumerate(sty.items()):
            d = s[(s.alpha == a) & (s.method == m)].set_index("scenario").loc[scen]
            ax.errorbar(np.arange(3) + (k - 1) * 0.18, d.unconfirmed, yerr=1.96 * d.unconfirmed_se,
                        fmt=mk, color=col, label=lab, markeredgecolor="white", markersize=6, capsize=2)
        ax.axhline(a, color=TEXT2, lw=0.9, ls=(0, (2, 2)))
        ax.set_yscale("log")
        ax.set_xticks(range(3))
        ax.set_xticklabels(["Stationary", "Growing fleet", "Ageing (drift)"])
        ax.grid(axis="x", visible=False)
        ax.set_title(rf"$\alpha = {a}$", loc="left", color=TEXT)
        ax.set_ylabel("Share flagged without failure within 1 year")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09))
    fig.tight_layout()
    save(fig, "Fig8")


def fig9():
    L = pd.read_csv(os.path.join(RES, "backblaze_leads.csv"))
    fig, ax = plt.subplots(figsize=(84 * MM, 64 * MM))
    for m in ["ledger", "ctmt", "cctm", "xgb_li_retrain_ltt", "cnn_ltt"]:
        x = np.sort(L[L.method == m].lead.to_numpy())
        lab, col, mk, ls = STYLE[m]
        ax.plot(x, np.arange(1, x.size + 1) / x.size, color=col, linestyle=ls, label=lab)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, 730)
    ax.set_xticks([0, 7, 30, 90, 365, 730])
    ax.set_xticklabels(["0", "7", "30", "90", "365", "730"])
    ax.set_xlabel("Lead time of detected failures (days)")
    ax.set_ylabel("Cumulative share")
    ax.legend(loc="upper left", fontsize=6)
    fig.tight_layout()
    save(fig, "Fig9")


def fig10():
    c = pd.read_parquet(os.path.join(RES, "case_drives.parquet"))
    split = 19723
    titles = {"A": "A: failed; flagged by STEP and LEDGER", "B": "B: no failure; flagged by STEP only",
              "C": "C: failed; flagged by LEDGER only"}
    fig, axes = plt.subplots(2, 3, figsize=(174 * MM, 92 * MM), sharex=True)
    for j, k in enumerate(["A", "B", "C"]):
        d = c[c.kind == k].sort_values("day")
        t = (d.day - split) / 30.44
        ax = axes[0, j]
        e = d[d.lw.notna()]
        ax.plot((e.day - split) / 30.44, e.lw / np.log(10), "o-", color="#257de0", markersize=3, lw=1)
        ax.axhline(2, color=TEXT2, lw=0.9, ls=(0, (2, 2)))
        ax.set_title(titles[k] + f"\n{d.model.iloc[0]}", loc="left", color=TEXT, fontsize=6.8)
        ax.set_ylim(-4, 6)
        if j == 0:
            ax.set_ylabel(r"STEP $\log_{10} W$")
        ax = axes[1, j]
        ax.plot(t, d.s, color="#666666", lw=0.8)
        ax.step(t, d["floor"], where="post", color="#008a17", lw=1, ls="--")
        ax.set_yscale("logit")
        ax.set_ylim(0.05, 0.9999)
        if j == 0:
            ax.set_ylabel("Classifier score (logit scale)")
        ax.set_xlabel("Months of monitoring")
        for a_ in axes[:, j]:
            for col, name, ls in (("ledger_day", "#008a17", "-"), ("step_day", "#257de0", ":")):
                v = d[col].iloc[0]
                if v >= 0:
                    a_.axvline((v - split) / 30.44, color=name, lw=1.1, ls=ls)
            fdv = d.fail_day.iloc[0]
            if fdv >= 0:
                a_.axvline((fdv - split) / 30.44, color="#ec4647", lw=1.3)
        axes[0, j].set_xlim(0, 24.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#257de0", marker="o", markersize=3, label=r"STEP log-wealth on event days"),
         Line2D([], [], color=TEXT2, ls=(0, (2, 2)), label=r"STEP threshold $1/\alpha$"),
         Line2D([], [], color="#666666", label="Classifier score (retrained XGB-Li)"),
         Line2D([], [], color="#008a17", ls="--", label="LEDGER floor"),
         Line2D([], [], color="#008a17", label="LEDGER alarm"),
         Line2D([], [], color="#257de0", ls=":", label="STEP alarm"),
         Line2D([], [], color="#ec4647", lw=1.3, label="Failure")]
    fig.legend(handles=h, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "Fig10")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    fig9()
    fig10()
    print("done")
