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


CMP = ["ledger", "ctmt", "cctm", "conformal_bh", "xgb_li_ltt", "xgb_li_retrain_ltt", "cnn_ltt"]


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
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.13))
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
    d = pd.DataFrame({"pooled": p.rate, "ctmt": c.rate, "n": p.healthy}).sort_values("pooled")
    fig, ax = plt.subplots(figsize=(84 * MM, 105 * MM))
    y = np.arange(len(d))
    floor = 2e-4
    ax.hlines(y, np.maximum(d.ctmt, floor), np.maximum(d.pooled, floor), color=GRID, lw=1.5)
    for m in ["pooled", "ctmt"]:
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


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    print("done")
