"""Shared paths, JSON output and figure style for the amms-budget experiments."""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = os.path.join(ROOT, "code")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
DATA = os.path.join(ROOT, "data")

for _d in (RESULTS, FIGURES, DATA):
    os.makedirs(_d, exist_ok=True)


def to_builtin(obj):
    """Recursively convert numpy containers and scalars to JSON-serialisable types."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def save_json(obj, name):
    path = os.path.join(RESULTS, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_builtin(obj), fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def setup_style():
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "figure.dpi": 100,
    })


def save_fig(fig, name, layout=True):
    """Save a vector PDF exactly 7 in wide (no tight bounding box, so the width is kept)."""
    path = os.path.join(FIGURES, name)
    if layout:
        fig.tight_layout(pad=0.4)
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path
