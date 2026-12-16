"""Fleet alarm policy with a lifetime false-alarm budget and refunds for confirmed alarms.

For each drive model m with N_m(tau) drives seen by day tau, an alarm is "charged" when it is raised
and refunded if the drive fails within Wc days after the alarm (the refund is booked on the failure
day, when it becomes known). Each day the unflagged drives that report are ranked by their failure
score, and the highest-ranked are flagged while the charged count stays at most
floor(alpha * g(tau) * N_m(tau)), with spending function g(tau) = (tau + lag) / (tau + lag + tau0)
(tau in days since the start of monitoring). Hence, deterministically, the number of drives flagged
without a failure within Wc days never exceeds alpha g(tau) N_m(tau) <= alpha N_m(tau); and if the
drives of a model are exchangeable, each drive is flagged without such a failure with probability
at most alpha.

Fleet: every monitored drive of 2024-2025 except the drives whose data trained the score.
Output: results/backblaze_ledger.csv (metrics) and results/backblaze_ledger_alarms.parquet.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import FLEETS, day, shortfall  # noqa: E402
from baselines_new import thresholds  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SA = os.path.join(ROOT, "data", "store_all")
R = os.path.join(ROOT, "results")
ALPHAS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
DEFAULT = dict(Wc=365, lag=730, tau0=365)
GRID = [dict(Wc=w, lag=l, tau0=365) for w in (180, 365, 730) for l in (365, 730, 1095)]


def policy(day_arr, code_arr, s_arr, bounds, mcode, fail_day, nmod, ncode, alpha, Wc, lag, tau0, split,
           floor_of_day=None):
    flag = np.full(ncode, -1, np.int64)
    seen = np.zeros(ncode, bool)
    N = np.zeros(nmod)
    cnt = np.zeros(nmod)
    refunds = {}
    for a, b in zip(bounds[:-1], bounds[1:]):
        tau = int(day_arr[a])
        for m in refunds.pop(tau, []):
            cnt[m] -= 1
        cc, ss = code_arr[a:b], s_arr[a:b]
        new = ~seen[cc]
        seen[cc[new]] = True
        np.add.at(N, mcode[cc[new]], 1)
        t = tau - split
        g = (t + lag) / (t + lag + tau0)
        slots = np.floor(alpha * g * N) - cnt
        fl_ = -np.inf if floor_of_day is None else floor_of_day(tau)
        un = np.flatnonzero((flag[cc] < 0) & (ss >= fl_))
        if un.size == 0:
            continue
        o = un[np.argsort(-ss[un], kind="stable")]
        mo = mcode[cc[o]]
        rank = np.zeros(o.size, np.int64)          # rank of each candidate within its model
        srt = np.argsort(mo, kind="stable")
        mos = mo[srt]
        first = np.r_[0, np.flatnonzero(mos[1:] != mos[:-1]) + 1]
        grp = np.repeat(first, np.diff(np.r_[first, mos.size]))
        rank[srt] = np.arange(mos.size) - grp
        ok = rank < slots[mo]
        if not ok.any():
            continue
        fc = cc[o[ok]]
        flag[fc] = tau
        np.add.at(cnt, mcode[fc], 1)
        fd = fail_day[fc]
        ref = (fd >= tau) & (fd - tau <= Wc)
        for c_, f_ in zip(fc[ref], fd[ref]):
            if f_ == tau:                      # failure reported on the alarm day itself
                cnt[mcode[c_]] -= 1
            else:
                refunds.setdefault(int(f_), []).append(int(mcode[c_]))
    return flag


def metrics(name, alpha, cfg, flag, codes, fail_day, f26, risk_mask, label):
    fd = fail_day[codes]
    ad = flag[codes]
    h = fd < 0
    _, lead = shortfall(fd[~h], ad[~h], 30)
    det = lead >= 0
    fl = ad >= 0
    r1 = f26[risk_mask & fl].mean() if (risk_mask & fl).any() else np.nan
    r0 = f26[risk_mask & ~fl].mean()
    return dict(method=name, population=label, alpha=alpha, **cfg, n_healthy=int(h.sum()),
                n_fail=int((~h).sum()), fa_rate=float(fl[h].mean()), det_rate=float(det.mean()),
                median_lead=float(np.median(lead[det])) if det.any() else np.nan,
                flagged_risk=int((risk_mask & fl).sum()), fail26_flagged=r1, fail26_unflagged=r0,
                rr=r1 / r0 if r0 > 0 else np.nan,
                fa_excl_fail26=float((fl & h & ~f26).sum() / max(1, h.sum())))


def main():
    cfgf = FLEETS["backblaze"]
    split, end = day(cfgf["split"]), day(cfgf["end"])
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

    sc = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(SA, "scores_*.parquet")))],
                   ignore_index=True)
    sc = sc[in_fleet[sc["code"].to_numpy()]]
    sc = sc.sort_values(["day", "code"], kind="stable")
    day_arr, code_arr, s_arr = sc["day"].to_numpy(), sc["code"].to_numpy(), sc["s"].to_numpy()
    del sc
    bounds = np.flatnonzero(np.r_[True, day_arr[1:] != day_arr[:-1], True])
    print("fleet drives", int(fleet.sum()), "scored drive-days", day_arr.size, flush=True)

    # follow-up information
    dr = pd.read_parquet(os.path.join(ROOT, "data", "derived", "drives.parquet")).set_index("code")
    failed26 = set()
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "derived", "Q*_2026.parquet"))):
        t = pq.read_table(f, columns=["serial_number", "failure"]).to_pandas()
        failed26.update(t.loc[t["failure"] == 1, "serial_number"].unique())
    pops = {"fleet": sets.loc[fleet, "code"].to_numpy(), "eval_sample": sets.loc[sets["eval"], "code"].to_numpy()}
    aux = {}
    for k, codes in pops.items():
        f26 = dr.loc[codes, "drive_id"].isin(failed26).to_numpy()
        risk = (fail_day[codes] < 0) & (dr.loc[codes, "last"].to_numpy() >= end - 7)
        aux[k] = (f26, risk)

    calmax_q = np.load(os.path.join(ROOT, "data", "store", "calmax_q.npy"))
    qstarts = np.array([day(f"{y}-{m:02d}-01") for y in (2024, 2025) for m in (1, 4, 7, 10)])
    ltt = [thresholds(calmax_q[q][np.isfinite(calmax_q[q])]) for q in range(len(qstarts))]

    def floor_fn(a):
        thr = np.array([ltt[q][("ltt", a)] for q in range(len(qstarts))])
        return lambda tau: thr[np.searchsorted(qstarts, tau, side="right") - 1]

    rows, alarms = [], pd.DataFrame({"code": pops["fleet"]})
    runs = ([("ledger", a, DEFAULT) for a in ALPHAS] + [("ledger_nofloor", a, DEFAULT) for a in ALPHAS]
            + [("ledger", 0.01, g) for g in GRID if g != DEFAULT])
    for name, a, cfg in runs:
        flag = policy(day_arr, code_arr, s_arr, bounds, mcode, fail_day, len(models), ncode, a,
                      cfg["Wc"], cfg["lag"], cfg["tau0"], split,
                      floor_of_day=floor_fn(a) if name == "ledger" else None)
        if cfg == DEFAULT:
            alarms[f"{name}@{a}"] = flag[pops["fleet"]]
        for k, codes in pops.items():
            rows.append(metrics(name, a, cfg, flag, codes, fail_day, aux[k][0], aux[k][1], k))
        r = rows[-2]
        print(name, a, cfg, "fleet FA", round(r["fa_rate"], 4), "det", round(r["det_rate"], 4),
              "lead", r["median_lead"], "RR", round(r["rr"], 1), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(R, "backblaze_ledger.csv"), index=False)
    alarms.to_parquet(os.path.join(R, "backblaze_ledger_alarms.parquet"), index=False)


if __name__ == "__main__":
    main()
