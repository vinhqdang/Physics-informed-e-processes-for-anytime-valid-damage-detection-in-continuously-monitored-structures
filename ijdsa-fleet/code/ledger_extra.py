"""Additional LEDGER analyses on the full Backblaze fleet.

1. Ablations: no refunds, no spending function (g = 1), and score floors at the LTT threshold of
   alpha/2 and 2 alpha instead of alpha.
2. Budget trajectory at alpha = 0.01: charged alarms, budget floor(alpha g N) and refunds per day,
   summed over drive models.
3. Per-model realised false-alarm and detection rates at alpha = 0.01.

The sorted (day, code, score) arrays of the fleet are cached in data/store_all/sorted_*.npy.
Outputs: results/backblaze_ledger_ablation.csv, results/backblaze_ledger_budget.csv,
results/backblaze_ledger_by_model.csv
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baselines_new  # noqa: E402
from exp_main import FLEETS, day, shortfall  # noqa: E402
from ledger import DEFAULT, policy  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SA = os.path.join(ROOT, "data", "store_all")
R = os.path.join(ROOT, "results")
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]


def sorted_arrays(in_fleet):
    paths = [os.path.join(SA, f"sorted_{k}.npy") for k in ("day", "code", "s")]
    if all(os.path.exists(p) for p in paths):
        return [np.load(p) for p in paths]
    d, c, s = [], [], []
    for f in sorted(glob.glob(os.path.join(SA, "scores_*.parquet"))):
        t = pd.read_parquet(f)
        m = in_fleet[t["code"].to_numpy()]
        d.append(t["day"].to_numpy()[m].astype(np.int32))
        c.append(t["code"].to_numpy()[m].astype(np.int32))
        s.append(t["s"].to_numpy()[m].astype(np.float32))
        del t
    d, c, s = np.concatenate(d), np.concatenate(c), np.concatenate(s)
    o = np.lexsort((c, d))
    d, c, s = d[o], c[o], s[o]
    del o
    for p, a in zip(paths, (d, c, s)):
        np.save(p, a)
    return d, c, s


def metrics(flag, codes, fail_day):
    fd, ad = fail_day[codes], flag[codes]
    h = fd < 0
    _, lead = shortfall(fd[~h], ad[~h], 30)
    det = lead >= 0
    return dict(n_healthy=int(h.sum()), n_fail=int((~h).sum()), fa_rate=float((ad[h] >= 0).mean()),
                det_rate=float(det.mean()), median_lead=float(np.median(lead[det])) if det.any() else np.nan)


def main():
    cfgf = FLEETS["backblaze"]
    split = day(cfgf["split"])
    sets = pd.read_parquet(os.path.join(SA, "sets.parquet"))
    models = sorted(sets["model"].unique())
    ncode = int(sets["code"].max()) + 1
    fail_day = np.full(ncode, -1, np.int64)
    fail_day[sets["code"]] = sets["fail_day"]
    mcode = np.full(ncode, -1, np.int64)
    mcode[sets["code"]] = pd.Categorical(sets["model"], categories=models).codes
    fleet = sets["mon"] & ~sets["trainh"]
    in_fleet = np.zeros(ncode, bool)
    in_fleet[sets.loc[fleet, "code"]] = True
    codes = sets.loc[fleet, "code"].to_numpy()

    d, c, s = sorted_arrays(in_fleet)
    bounds = np.flatnonzero(np.r_[True, d[1:] != d[:-1], True])
    print("drive-days", d.size, "days", bounds.size - 1, flush=True)

    calmax_q = np.load(os.path.join(ROOT, "data", "store", "calmax_q.npy"))
    qstarts = np.array([day(f"{y}-{m:02d}-01") for y in (2024, 2025) for m in (1, 4, 7, 10)])
    baselines_new.ALPHAS = sorted(set(ALPHAS + [a / 2 for a in ALPHAS] + [2 * a for a in ALPHAS if a < 0.1]))
    ltt = [baselines_new.thresholds(calmax_q[q][np.isfinite(calmax_q[q])]) for q in range(len(qstarts))]

    def floor_fn(a):
        thr = np.array([ltt[q][("ltt", a)] for q in range(len(qstarts))])
        return lambda tau: thr[np.searchsorted(qstarts, tau, side="right") - 1]

    def run(a, Wc=DEFAULT["Wc"], lag=DEFAULT["lag"], tau0=DEFAULT["tau0"], floor_a=None):
        fa = a if floor_a is None else floor_a
        return policy(d, c, s, bounds, mcode, fail_day, len(models), ncode, a, Wc, lag, tau0, split,
                      floor_of_day=floor_fn(fa))

    # 1. ablations
    rows = []
    variants = [("default", {}), ("no_refund", dict(Wc=-1)), ("no_spending", dict(tau0=0)),
                ("floor_half_alpha", "half"), ("floor_two_alpha", "two")]
    for name, kw in variants:
        for a in ALPHAS:
            if kw == "half":
                flag = run(a, floor_a=a / 2)
            elif kw == "two":
                if a >= 0.1:
                    continue
                flag = run(a, floor_a=2 * a)
            else:
                flag = run(a, **kw)
            r = dict(variant=name, alpha=a, **metrics(flag, codes, fail_day))
            rows.append(r)
            print(r, flush=True)
            if name == "default" and a == 0.01:
                flag01 = flag.copy()
            pd.DataFrame(rows).to_csv(os.path.join(R, "backblaze_ledger_ablation.csv"), index=False)

    # 2. budget trajectory at alpha = 0.01 (default)
    a = 0.01
    first = np.full(ncode, -1, np.int64)
    rev = np.unique(c, return_index=True)
    first[rev[0]] = d[rev[1]]
    days = d[bounds[:-1]].astype(np.int64)
    traj = []
    fd_all = fail_day
    fl = flag01
    for m in range(len(models)):
        cm = codes[mcode[codes] == m]
        if cm.size == 0:
            continue
        f0 = np.sort(first[cm][first[cm] >= 0])
        N = np.searchsorted(f0, days, side="right")
        al = fl[cm]
        al = al[al >= 0]
        fdm = fd_all[cm][fl[cm] >= 0]
        refunded = (fdm >= al) & (fdm - al <= DEFAULT["Wc"])
        n_al = np.searchsorted(np.sort(al), days, side="right")
        n_ref = np.searchsorted(np.sort(fdm[refunded]), days, side="right")
        t = days - split
        g = (t + DEFAULT["lag"]) / (t + DEFAULT["lag"] + DEFAULT["tau0"])
        traj.append(pd.DataFrame(dict(model=models[m], day=days, N=N, alarms=n_al, refunds=n_ref,
                                      charged=n_al - n_ref, budget=np.floor(a * g * N))))
    tr = pd.concat(traj)
    tr.to_csv(os.path.join(R, "backblaze_ledger_budget.csv"), index=False)
    print(tr.groupby("day")[["N", "alarms", "refunds", "charged", "budget"]].sum().iloc[::90], flush=True)

    # 3. per model at alpha = 0.01
    pm = []
    for m in range(len(models)):
        cm = codes[mcode[codes] == m]
        if cm.size == 0:
            continue
        pm.append(dict(model=models[m], **metrics(flag01, cm, fail_day)))
    pd.DataFrame(pm).to_csv(os.path.join(R, "backblaze_ledger_by_model.csv"), index=False)
    print(pd.DataFrame(pm).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
