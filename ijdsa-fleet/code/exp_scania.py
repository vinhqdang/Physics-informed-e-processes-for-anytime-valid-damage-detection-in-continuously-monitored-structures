"""SCANIA Component X: per-vehicle exchangeability monitor versus horizon-calibrated classifier alarms.

Data: train split of SCANIA Component X (Kharazian et al., Sci Data 2025; CC BY 4.0), 23,550 trucks with
irregular readouts of cumulative operational counters and histograms, and the time of a component X
repair (in_study_repair = 1) or the end of the study.

Per readout we use the increase of each cumulative variable since the previous readout divided by the
elapsed time, and the share of each histogram's increase falling in each bin. A fixed score
g = P(repair within W time units | features) is learned by XGBoost on training trucks only. Two
alarm rules are then applied to held-out test trucks:
  * per-vehicle monitor: the time-scaled conformal e-process of monitor.ctm_time_log_wealth on the
    vehicle's own sequence of g, burn-in of B readouts, start-time mixture every R readouts;
  * classifier threshold: quantile or Learn-then-Test (Clopper-Pearson, delta = 0.1) on the
    per-truck maximum of g over calibration trucks, observed either over the whole study ("matched
    horizon") or only up to time H_SHORT ("short horizon").
  * LEDGER (ledger.policy) on the test trucks: one budget for the fleet, refund window WC_S time
    units, spending function (t + 2 H_SHORT) / (t + 3 H_SHORT), floor at the short-horizon LTT
    threshold; time is discretised to whole time units (highest score per truck and unit).
Writes results/scania_summary.csv and results/scania_ledger.csv.
"""
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import beta as beta_dist

sys.path.insert(0, os.path.dirname(__file__))
from monitor import ctm_time_log_wealth  # noqa: E402
from ledger import policy  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "scania")
OUT = os.path.join(ROOT, "results")
ALPHAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
W = 48.0          # label window, time units before repair (class boundary of the dataset)
B = 10            # burn-in readouts without bets
R = 10            # start-time spacing in readouts
H_SHORT = 100.0   # short calibration horizon, time units
DELTA = 0.1
AGE_BIN = 20.0   # age bin for the age-standardised score, time units
SEED = 0
WC_S = 100        # LEDGER refund window, time units


def cp_ub(k, n, delta):
    return 1.0 if k >= n else float(beta_dist.ppf(1 - delta, k + 1, n - k))


def features(ro):
    ro = ro.sort_values(["vehicle_id", "time_step"]).reset_index(drop=True)
    cols = [c for c in ro.columns if c not in ("vehicle_id", "time_step")]
    vid = ro["vehicle_id"].to_numpy()
    first = np.r_[True, vid[1:] != vid[:-1]]
    V = ro[cols].to_numpy(np.float64)
    dV = np.vstack([np.full((1, V.shape[1]), np.nan), np.diff(V, axis=0)])
    dt = np.r_[np.nan, np.diff(ro["time_step"].to_numpy())]
    dV[first] = np.nan
    dt[first] = np.nan
    dt = np.where(dt > 0, dt, np.nan)
    rate = dV / dt[:, None]
    feats = {f"r_{c}": rate[:, j] for j, c in enumerate(cols)}
    groups = {}
    for j, c in enumerate(cols):
        groups.setdefault(c.split("_")[0], []).append(j)
    for g, idx in groups.items():
        if len(idx) < 2:
            continue
        tot = np.nansum(np.clip(dV[:, idx], 0, None), axis=1)
        tot = np.where(tot > 0, tot, np.nan)
        for j in idx:
            feats[f"s_{cols[j]}"] = np.clip(dV[:, j], 0, None) / tot
    F = pd.DataFrame(feats)
    keep = ~first
    return ro.loc[keep, ["vehicle_id", "time_step"]].reset_index(drop=True), F[keep].reset_index(drop=True)


def main():
    tte = pd.read_csv(os.path.join(DATA, "train_tte.csv")).set_index("vehicle_id")
    spec = pd.read_csv(os.path.join(DATA, "train_specifications.csv")).set_index("vehicle_id")
    ro = pd.read_csv(os.path.join(DATA, "train_operational_readouts.csv"), dtype=np.float32)
    ro["vehicle_id"] = ro["vehicle_id"].astype(np.int64)
    ro["time_step"] = ro["time_step"].astype(np.float64)
    print("readouts", len(ro), "vehicles", ro.vehicle_id.nunique(), flush=True)
    key, F = features(ro)
    del ro
    for c in spec.columns:
        F[c] = pd.Categorical(spec.loc[key.vehicle_id, c].to_numpy())
    vid = key["vehicle_id"].to_numpy()
    ts = key["time_step"].to_numpy()
    L = tte.loc[vid, "length_of_study_time_step"].to_numpy()
    rep = tte.loc[vid, "in_study_repair"].to_numpy() == 1
    y = (rep & (L - ts <= W)).astype(np.int8)

    rng = np.random.default_rng(SEED)
    vehicles = tte.index.to_numpy()
    role = rng.choice(np.array(["train", "cal", "test"]), size=vehicles.size, p=[0.4, 0.2, 0.4])
    role_of = pd.Series(role, index=vehicles)
    r = role_of.loc[vid].to_numpy()

    tr = r == "train"
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", enable_categorical=True,
                            scale_pos_weight=float((y[tr] == 0).sum() / max(1, y[tr].sum())),
                            n_jobs=4, random_state=SEED)
    clf.fit(F[tr], y[tr])
    g = np.full(len(F), np.nan)
    g[~tr] = clf.predict_proba(F[~tr])[:, 1]
    print("train readouts", int(tr.sum()), "positives", int(y[tr].sum()), flush=True)

    # ---- thresholds from healthy calibration trucks ----
    thr = {}
    cal = (r == "cal") & ~rep
    for hname, mask in (("matched", cal), ("short", cal & (ts <= H_SHORT))):
        m = pd.Series(g[mask]).groupby(vid[mask]).max().to_numpy()
        n = m.size
        grid = np.unique(np.quantile(m, np.linspace(0.5, 1.0, 2001)))
        for a in ALPHAS:
            thr[(f"xgb_quantile_{hname}", a)] = float(np.quantile(m, 1 - a))
            lam = np.inf
            for v in grid[::-1]:
                if cp_ub(int((m >= v).sum()), n, DELTA) <= a:
                    lam = v
                else:
                    break
            thr[(f"xgb_ltt_{hname}", a)] = float(lam)
    print("calibration trucks", int(pd.Series(vid[cal]).nunique()), flush=True)

    # ---- age-standardised score: CDF of g among healthy calibration readouts of similar age ----
    bins = np.r_[np.arange(0, 500, AGE_BIN), np.inf]
    ab = np.digitize(ts, bins) - 1
    z = np.full(len(g), np.nan)
    for b in np.unique(ab):
        ref = np.sort(g[cal & (ab == b)])
        if ref.size < 50:
            ref = np.sort(g[cal & (ab >= b - 2) & (ab <= b + 2)])
        sel = (ab == b) & ~tr
        z[sel] = np.searchsorted(ref, g[sel], side="right") / (ref.size + 1.0)
    h = cal & ~np.isnan(g)
    print("Spearman(g, age) healthy calibration:",
          round(pd.Series(g[h]).corr(pd.Series(ts[h]), method="spearman"), 3), flush=True)

    # ---- LEDGER on test trucks ----
    te = r == "test"
    lt = pd.DataFrame({"v": vid[te], "u": np.floor(ts[te]).astype(np.int64), "g": g[te]})
    lt = lt.groupby(["u", "v"], sort=True)["g"].max().reset_index()
    codes_t, vcode = np.unique(lt["v"].to_numpy(), return_inverse=True)
    d_arr, c_arr, s_arr = lt["u"].to_numpy(), vcode.astype(np.int64), lt["g"].to_numpy()
    bnd = np.flatnonzero(np.r_[True, d_arr[1:] != d_arr[:-1], True])
    Lt = tte.loc[codes_t, "length_of_study_time_step"].to_numpy()
    rept = tte.loc[codes_t, "in_study_repair"].to_numpy() == 1
    fdt = np.where(rept, np.floor(Lt).astype(np.int64), -1)
    lrows = []
    for a in ALPHAS:
        fl = policy(d_arr, c_arr, s_arr, bnd, np.zeros(codes_t.size, np.int64), fdt, 1, codes_t.size, a,
                    WC_S, 2 * H_SHORT, H_SHORT, 0, floor_of_day=lambda tau, v=thr[("xgb_ltt_short", a)]: v)
        det = rept & (fl >= 0) & (fl <= fdt)
        lead = (Lt - fl)[det]
        unc = (fl >= 0) & ~((fdt >= fl) & (fdt - fl <= WC_S))
        lrows.append({"method": "ledger", "alpha": a, "fa_rate": float((fl[~rept] >= 0).mean()),
                      "det_rate": float(det.sum() / rept.sum()), "unconfirmed": float(unc.mean()),
                      "median_lead": float(np.median(lead)) if det.any() else np.nan,
                      "n_healthy": int((~rept).sum()), "n_repair": int(rept.sum())})
    lres = pd.DataFrame(lrows)
    lres.to_csv(os.path.join(OUT, "scania_ledger.csv"), index=False)
    print(lres.round(4).to_string(index=False), flush=True)

    # ---- monitoring of test trucks ----
    tv, tts, tg, tz = vid[te], ts[te], g[te], z[te]
    bounds = np.flatnonzero(np.r_[True, tv[1:] != tv[:-1], True])
    rows = []
    per = []
    ac = []
    for a0, b0 in zip(bounds[:-1], bounds[1:]):
        v = tv[a0]
        tt, gg = tts[a0:b0], tg[a0:b0]
        idx = np.arange(gg.size)
        lw = ctm_time_log_wealth(idx, gg, s0=B - 1, R=R) if gg.size > B else np.full(gg.size, -np.inf)
        lw = np.maximum.accumulate(lw)
        gp = rng.permutation(gg)       # control: same scores in random order (exchangeable by design)
        lwp = ctm_time_log_wealth(idx, gp, s0=B - 1, R=R) if gg.size > B else np.full(gg.size, -np.inf)
        lwp = np.maximum.accumulate(lwp)
        if gg.size > 2:
            ac.append(np.corrcoef(gg[:-1], gg[1:])[0, 1])
        zz = tz[a0:b0]
        lwz = ctm_time_log_wealth(idx, zz, s0=B - 1, R=R) if gg.size > B else np.full(gg.size, -np.inf)
        lwz = np.maximum.accumulate(lwz)
        rec = {"vehicle_id": v, "L": tte.at[v, "length_of_study_time_step"],
               "repair": int(tte.at[v, "in_study_repair"]), "n_readouts": gg.size}
        for a in ALPHAS:
            k = np.searchsorted(lw, np.log(1 / a), side="left")
            rec[("ctmt", a)] = tt[k] if k < gg.size else np.nan
            k = np.searchsorted(lwp, np.log(1 / a), side="left")
            rec[("ctmt_perm", a)] = tt[k] if k < gg.size else np.nan
            k = np.searchsorted(lwz, np.log(1 / a), side="left")
            rec[("ctmt_age", a)] = tt[k] if k < gg.size else np.nan
            gm = np.maximum.accumulate(gg)
            for name in ("xgb_quantile_matched", "xgb_ltt_matched", "xgb_quantile_short", "xgb_ltt_short"):
                k = np.searchsorted(gm, thr[(name, a)], side="left")
                rec[(name, a)] = tt[k] if k < gg.size else np.nan
        per.append(rec)
    per = pd.DataFrame(per)
    healthy = per.repair == 0
    print("lag-1 autocorrelation of g within test trucks: median", round(float(np.nanmedian(ac)), 3), flush=True)
    print("test trucks", len(per), "repairs", int((~healthy).sum()), flush=True)
    for name in ("ctmt", "ctmt_age", "ctmt_perm", "xgb_quantile_matched", "xgb_ltt_matched", "xgb_quantile_short", "xgb_ltt_short"):
        for a in ALPHAS:
            at = per[(name, a)]
            fa = float(at[healthy].notna().mean())
            det = at[~healthy].notna()
            lead = (per.L - at)[~healthy & at.notna()]
            rows.append({"method": name, "alpha": a, "fa_rate": fa, "det_rate": float(det.mean()),
                         "median_lead": float(lead.median()) if len(lead) else np.nan,
                         "n_healthy": int(healthy.sum()), "n_repair": int((~healthy).sum())})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "scania_summary.csv"), index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 100):
        print(res.round(4).to_string(index=False))
    print("readouts per test truck: median", per.n_readouts.median(), "range", per.n_readouts.min(), per.n_readouts.max())


if __name__ == "__main__":
    main()
