"""Main experiment: per-model calibration, prospective e-process monitoring, budget allocation.

Fleets: backblaze (calibrate 2023, monitor 2024-2025) and alibaba (calibrate 2018, monitor 2019).
Inputs: <fleet folder>/drives.parquet and events.parquet from build_events.py (and, for alibaba, the
failure labels). Outputs: results/<fleet>_*.csv.

Steps
1. Score each event day: X = min(1, sum_k log(1 + increment_k) / c) over the critical counters.
2. Calibration year, per drive model m: mu_m = empirical-Bernstein upper bound (level 0.99) on the mean
   score per drive-day of drives that never fail; failure probability pi_m over the monitoring
   horizon; detectability slope s_m = d E[shortfall | failure] / d log(1/alpha) from the e-process
   run on drives that fail in the calibration year (shortfall = days of the warning window W missed).
3. Monitoring period: run the e-process with mu_m on every drive (observed-day clock restarted at the
   start of monitoring); keep the running maximum of log-wealth at each event day.
4. Policies (per-drive levels alpha_i with sum_i alpha_i = A): uniform, water-filling optimum
   (a_m = cD pi_m s_m), shrunk optimum (a_m pulled half-way to the mean), risk-proportional.
5. Realised outcomes per policy: healthy drives ever flagged (vs alpha, per model), failures detected,
   lead time, realised cost cF * false alarms + cD * shortfall.
"""
import argparse
import os

import numpy as np
import pandas as pd

from monitor import bet_grid, monitor_log_wealth, ctm_log_wealth, ctm_time_log_wealth

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
EPOCH = np.datetime64("1970-01-01")

FLEETS = {
    "backblaze": dict(folder="data/derived", split="2024-01-01", end="2025-12-31",
                      calib_year=2023, mon_years=[2024, 2025],
                      crit=["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]),
    "alibaba": dict(folder="data/alibaba/derived", split="2019-01-01", end="2019-12-31",
                    calib_year=2018, mon_years=[2019],
                    crit=["r_5", "r_170", "r_181", "r_182", "r_183", "r_184", "r_187", "r_197",
                          "r_198"]),
}
ALPHAS = np.array([0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 1e-4])


def day(s):
    return int((np.datetime64(s) - EPOCH).astype(int))


def load(fleet, data_root):
    cfg = FLEETS[fleet]
    fd = os.path.join(data_root, cfg["folder"])
    dr = pd.read_parquet(os.path.join(fd, "drives.parquet"))
    ev = pd.read_parquet(os.path.join(fd, "events.parquet"))
    if fleet == "alibaba":
        lab = pd.read_csv(os.path.join(data_root, "data/alibaba/labels/ssd_failure_label.csv"))
        lab["drive_id"] = lab["model"] + ":" + lab["disk_id"].astype(str)
        fday = pd.to_datetime(lab["failure_time"]).values.astype("datetime64[D]").astype(np.int64)
        m = dict(zip(lab["drive_id"], fday))
        dr["fail_day"] = dr["drive_id"].map(m).fillna(-1).astype(np.int64)
        dr["failure"] = (dr["fail_day"] >= 0).astype(np.int8)
    dr["fail_day"] = dr["fail_day"].where(dr["failure"] == 1, -1).astype(np.int64)
    inc = ev[cfg["crit"]].to_numpy(dtype=np.float64)
    ev["x"] = np.minimum(1.0, np.log1p(np.clip(inc, 0, None)).sum(axis=1) / 3.0)
    ev = ev.loc[ev["x"] > 0, ["code", "day", "t", "x"]].sort_values(["code", "t"])
    return dr, ev.reset_index(drop=True)


def learned_events(fleet, data_root, dr, W=30, seed=0):
    """STEP-L score: x = g(same-day counter increments, model, capacity), g a gradient-boosted
    classifier of failure within W days trained on calibration-year event days, monotone increasing
    in every increment and cross-fitted over two drive folds, so that a drive's score never depends
    on its own data. Days without any counter increase keep x = 0 (not listed)."""
    import xgboost as xgb
    cfg = FLEETS[fleet]
    split = day(cfg["split"])
    raw = pd.read_parquet(os.path.join(data_root, cfg["folder"], "events.parquet"))
    cnt = [c for c in raw.columns if c not in ("code", "day", "t")]
    inc = np.log1p(np.clip(raw[cnt].to_numpy(np.float64), 0, None))
    inc = np.nan_to_num(inc)
    keep = inc.sum(axis=1) > 0
    raw, inc = raw.loc[keep].reset_index(drop=True), inc[keep]
    ncode = int(dr["code"].max()) + 1
    fail_day = np.full(ncode, -1, dtype=np.int64)
    fail_day[dr["code"]] = dr["fail_day"]
    cap = np.zeros(ncode)
    cap[dr["code"]] = dr["capacity"].fillna(0).to_numpy()
    models = sorted(dr["model"].unique())
    mcode = np.zeros(ncode, dtype=np.int32)
    mcode[dr["code"]] = pd.Categorical(dr["model"], categories=models).codes
    code, dd = raw["code"].to_numpy(), raw["day"].to_numpy()
    fd = fail_day[code]
    y = ((fd >= 0) & (fd - dd >= 0) & (fd - dd < W)).astype(np.int8)
    X = pd.DataFrame(inc.astype(np.float32), columns=cnt)
    X["capacity"] = cap[code].astype(np.float32)
    X["model"] = pd.Categorical.from_codes(mcode[code], categories=models)
    fold = (code * 2654435761 % 2**32) % 2
    x = np.zeros(len(raw))
    mono = tuple([1] * len(cnt) + [0, 0])
    for f in (0, 1):
        tr = (dd < split) & (fold != f) & ((fd < 0) | (dd <= fd))
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
                                tree_method="hist", enable_categorical=True, monotone_constraints=mono,
                                scale_pos_weight=float((y[tr] == 0).sum() / max(1, y[tr].sum())),
                                n_jobs=4, random_state=seed)
        clf.fit(X[tr], y[tr])
        te = fold == f
        x[te] = clf.predict_proba(X[te])[:, 1]
        print("STEP-L fold", f, "train events", int(tr.sum()), "positives", int(y[tr].sum()), flush=True)
    ev = pd.DataFrame({"code": code, "day": dd, "t": raw["t"].to_numpy(), "x": x})
    return ev.sort_values(["code", "t"]).reset_index(drop=True)


def bernstein_ub(sum_x, sum_x2, n, delta=0.01):
    m = sum_x / n
    v = max(sum_x2 / n - m * m, 0.0)
    L = np.log(1.0 / delta)
    return m + np.sqrt(2.0 * v * L / n) + 3.0 * L / n


def run_paths(ev_sub, t_offset, mu_of_code, R=90):
    """Running-max log-wealth at each event, per drive. Returns DataFrame code, day, cummax_lw."""
    out_code, out_day, out_lw = [], [], []
    codes = ev_sub["code"].to_numpy()
    days = ev_sub["day"].to_numpy()
    ts = ev_sub["t"].to_numpy() - t_offset[codes]
    xs = ev_sub["x"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    grids = {}
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = codes[a]
        mu = mu_of_code[c]
        if not np.isfinite(mu):
            continue
        if mu not in grids:
            grids[mu] = bet_grid(mu)
        t = ts[a:b]
        keep = t >= 1
        if not keep.any():
            continue
        lw = monitor_log_wealth(t[keep], xs[a:b][keep], mu, grids[mu], R)
        out_code.append(np.full(keep.sum(), c))
        out_day.append(days[a:b][keep])
        out_lw.append(np.maximum.accumulate(lw))
    if not out_code:
        return pd.DataFrame(columns=["code", "day", "lw"])
    return pd.DataFrame({"code": np.concatenate(out_code), "day": np.concatenate(out_day),
                         "lw": np.concatenate(out_lw)})


def run_paths_ctm(ev_sub, s0_of_code, R=90, adaptive=False):
    """Per-drive exchangeability monitor; ranks use the drive's whole history in ev_sub, bets start
    after observed index s0_of_code[code]. Returns running-max log-wealth at event days after s0."""
    out_code, out_day, out_lw = [], [], []
    codes = ev_sub["code"].to_numpy()
    days = ev_sub["day"].to_numpy()
    ts = ev_sub["t"].to_numpy()
    xs = ev_sub["x"].to_numpy()
    bounds = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        c = codes[a]
        s0 = s0_of_code[c]
        t = ts[a:b]
        if t[-1] <= s0:
            continue
        lw = ctm_time_log_wealth(t, xs[a:b], s0=s0, R=R) if adaptive else ctm_log_wealth(t, xs[a:b], s0=s0, R=R)
        keep = t > s0
        out_code.append(np.full(keep.sum(), c))
        out_day.append(days[a:b][keep])
        out_lw.append(np.maximum.accumulate(lw[keep]))
    if not out_code:
        return pd.DataFrame(columns=["code", "day", "lw"])
    return pd.DataFrame({"code": np.concatenate(out_code), "day": np.concatenate(out_day),
                         "lw": np.concatenate(out_lw)})


def alarm_day(paths, codes, thresh):
    """First day on which running-max log-wealth >= thresh[i] for drive codes[i]; -1 if never."""
    res = np.full(len(codes), -1, dtype=np.int64)
    if len(paths) == 0:
        return res
    g = paths.groupby("code", sort=True)
    first = g.indices
    pos = {c: i for i, c in enumerate(codes)}
    for c, idx in first.items():
        i = pos.get(c)
        if i is None:
            continue
        lw = paths["lw"].to_numpy()[idx]
        k = np.searchsorted(lw, thresh[i], side="left")
        if k < idx.size:
            res[i] = paths["day"].to_numpy()[idx[k]]
    return res


def shortfall(fail_day, a_day, W):
    lead = np.where(a_day >= 0, fail_day - a_day, -1)
    lead = np.where((a_day >= 0) & (a_day <= fail_day), lead, -1)
    return np.where(lead >= 0, W - np.clip(lead, 0, W), W).astype(float), lead


def solve_alloc(a, cF, A, lo, hi):
    def g(nu):
        return np.clip(a / (cF + nu), lo, hi)
    if g(0.0).sum() <= A:
        return g(0.0)
    lo_nu, hi_nu = 0.0, 1.0
    while g(hi_nu).sum() > A:
        hi_nu *= 2
    for _ in range(200):
        mid = 0.5 * (lo_nu + hi_nu)
        if g(mid).sum() > A:
            lo_nu = mid
        else:
            hi_nu = mid
    return g(hi_nu)


def empirical_alloc(models, idx, F, S, pi, cF, cD, A):
    """Per-model alpha from the grid minimising estimated cost n_m (cF F_m + cD pi_m S_m) subject to
    sum_i alpha_i <= A (Lagrangian bisection on nu; the guarantee only needs the budget)."""
    n = np.bincount(idx, minlength=len(models)).astype(float)
    cost = np.array([cF * F[m] + cD * pi[m] * S[m] for m in models])      # (M, len(ALPHAS))

    def pick(nu):
        j = np.argmin(cost + nu * ALPHAS[None, :], axis=1)
        return ALPHAS[j]

    a = pick(0.0)
    if (n * a).sum() > A:
        lo_nu, hi_nu = 0.0, 1.0
        while (n * pick(hi_nu)).sum() > A:
            hi_nu *= 2
        for _ in range(100):
            mid = 0.5 * (lo_nu + hi_nu)
            if (n * pick(mid)).sum() > A:
                lo_nu = mid
            else:
                hi_nu = mid
        a = pick(hi_nu)
    return a[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fleet", choices=list(FLEETS))
    ap.add_argument("--data-root", default=ROOT)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--min-drives", type=int, default=500)
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--max-drives", type=int, default=0, help="subsample for a quick test")
    ap.add_argument("--method", choices=["pooled", "ctm", "ctmt", "ctmtl"], default="ctmt",
                    help="pooled: model-level mean null (mu_m); ctm: per-drive exchangeability null")
    args = ap.parse_args()
    cfg = FLEETS[args.fleet]
    os.makedirs(args.out, exist_ok=True)
    dr, ev = load(args.fleet, args.data_root)
    if args.method == "ctmtl":
        ev = learned_events(args.fleet, args.data_root, dr, W=args.W)
    if args.max_drives:
        keep = dr.sample(min(args.max_drives, len(dr)), random_state=0)["code"]
        dr = dr[dr["code"].isin(keep)]
        ev = ev[ev["code"].isin(keep)]
    split, end = day(cfg["split"]), day(cfg["end"])
    ncal = f"n_days_{cfg['calib_year']}"
    nmon = dr[[f"n_days_{y}" for y in cfg["mon_years"]]].sum(axis=1)
    dr["n_cal"], dr["n_mon"] = dr[ncal], nmon
    ncode = int(dr["code"].max()) + 1
    fail_day = np.full(ncode, -1, dtype=np.int64)
    fail_day[dr["code"]] = dr["fail_day"]
    ev = ev[(fail_day[ev["code"]] < 0) | (ev["day"] <= fail_day[ev["code"]])]

    # ---- calibration ----
    cal_ev = ev[ev["day"] < split]
    healthy = dr["failure"] == 0
    cal_h = dr[healthy & (dr["n_cal"] > 0)]
    sx = cal_ev[cal_ev["code"].isin(cal_h["code"])].assign(x2=lambda d: d["x"] ** 2)
    sx = sx.merge(dr[["code", "model"]], on="code").groupby("model")[["x", "x2"]].sum()
    nd = cal_h.groupby("model")["n_cal"].sum()
    cal_fail = dr[(dr["fail_day"] >= 0) & (dr["fail_day"] < split)]
    cal_pop = dr[dr["n_cal"] > 0]
    models = []
    rows = []
    mon_pop = dr[(dr["n_mon"] > 0) & ((dr["fail_day"] < 0) | (dr["fail_day"] >= split))]
    horizon_years = (end - split + 1) / 365.25
    for m, n_m in mon_pop.groupby("model").size().items():
        if n_m < args.min_drives or nd.get(m, 0) < 365 * 200:
            continue
        s1 = sx["x"].get(m, 0.0)
        s2 = sx["x2"].get(m, 0.0)
        mu = max(bernstein_ub(s1, s2, nd[m]), 1e-5)
        drive_years = cal_pop.loc[cal_pop["model"] == m, "n_cal"].sum() / 365.25
        nf = int((cal_fail["model"] == m).sum())
        afr = (nf + 0.5) / drive_years
        pi = 1.0 - np.exp(-afr * horizon_years)
        rows.append(dict(model=m, mu_hat=s1 / nd[m], mu=mu, drive_days_cal=int(nd[m]),
                         fail_cal=nf, afr_cal=afr, pi=pi, n_mon=int(n_m)))
        models.append(m)
    cal = pd.DataFrame(rows).set_index("model")
    mu_of_code = np.full(ncode, np.nan)
    cmap = dr.set_index("code")["model"]
    mu_of_code[cmap.index] = cmap.map(cal["mu"]).to_numpy(dtype=float)

    # detectability slope from calibration-year failures (clock = observed days since study start)
    t0 = np.zeros(ncode, dtype=np.int64)
    cf = cal_fail[cal_fail["model"].isin(models)]
    if args.method == "pooled":
        p_cal = run_paths(cal_ev[cal_ev["code"].isin(cf["code"])], t0, mu_of_code)
    else:
        p_cal = run_paths_ctm(cal_ev[cal_ev["code"].isin(cf["code"])], t0 - 1,
                              adaptive=args.method in ("ctmt", "ctmtl"))
    X = np.log(1.0 / ALPHAS)
    slopes = {}
    pooled = []
    for m in models:
        sub = cf[cf["model"] == m]
        if len(sub) == 0:
            continue
        codes = sub["code"].to_numpy()
        means = []
        for a in ALPHAS:
            ad = alarm_day(p_cal, codes, np.full(len(codes), np.log(1 / a)))
            sf, _ = shortfall(sub["fail_day"].to_numpy(), ad, args.W)
            means.append(sf.mean())
        means = np.array(means)
        slope = np.polyfit(X, means, 1)[0]
        slopes[m] = (slope, len(sub), means)
        pooled.append(means * len(sub))
    pooled_means = np.sum(pooled, axis=0) / max(1, len(cf))
    pooled_slope = max(np.polyfit(X, pooled_means, 1)[0], 1e-3)
    s_used = {}
    for m in models:
        if m in slopes and slopes[m][1] >= 10:
            s_used[m] = max(slopes[m][0], 0.1 * pooled_slope)
        else:
            s_used[m] = pooled_slope
    cal["slope_raw"] = [slopes.get(m, (np.nan,))[0] for m in models]
    cal["slope"] = [s_used[m] for m in models]
    cal["mean_shortfall_alpha01"] = [slopes[m][2][list(ALPHAS).index(0.01)] if m in slopes else np.nan
                                     for m in models]
    # empirical curves on the calibration year: share of healthy drives flagged, F_m(alpha)
    ch = cal_h[cal_h["model"].isin(models)]
    if args.method == "pooled":
        p_h = run_paths(cal_ev[cal_ev["code"].isin(ch["code"])], t0, mu_of_code)
    else:
        p_h = run_paths_ctm(cal_ev[cal_ev["code"].isin(ch["code"])], t0 - 1,
                            adaptive=args.method in ("ctmt", "ctmtl"))
    mx_h = ch["code"].map(p_h.groupby("code")["lw"].max()).fillna(-np.inf).to_numpy()
    F = {m: np.array([(mx_h[ch["model"].to_numpy() == m] >= np.log(1 / a)).mean() for a in ALPHAS])
         for m in models}
    S = {m: (slopes[m][2] if (m in slopes and slopes[m][1] >= 10) else pooled_means) for m in models}
    for i, a in enumerate(ALPHAS):
        cal[f"F_{a:g}"] = [F[m][i] for m in models]
        cal[f"S_{a:g}"] = [S[m][i] for m in models]
    cal.to_csv(os.path.join(args.out, f"{args.fleet}_{args.method}_calibration.csv"))
    print(cal.round(5).to_string())

    # ---- monitoring ----
    mon = mon_pop[mon_pop["model"].isin(models)].copy()
    t_off = np.zeros(ncode, dtype=np.int64)
    t_off[dr["code"]] = dr["n_cal"]          # clock restarts at the first monitoring day
    if args.method == "pooled":
        mev = ev[(ev["day"] >= split) & ev["code"].isin(mon["code"])]
        paths = run_paths(mev, t_off, mu_of_code)
    else:   # whole history for ranks, bets from the first monitoring day
        paths = run_paths_ctm(ev[ev["code"].isin(mon["code"])], t_off - 1,
                              adaptive=args.method in ("ctmt", "ctmtl"))
    paths.to_parquet(os.path.join(args.out, f"{args.fleet}_{args.method}_paths.parquet"), index=False)
    codes = mon["code"].to_numpy()
    maxlw = paths.groupby("code")["lw"].max().reindex(codes).fillna(-np.inf).to_numpy()
    mon["maxlw"] = maxlw

    # RQ1: realised proportion of healthy drives ever flagged, per model and alpha (common alpha)
    hmask = mon["failure"].to_numpy() == 0
    rq1 = []
    for a in ALPHAS:
        flag = maxlw >= np.log(1 / a)
        for m in models:
            sel = hmask & (mon["model"].to_numpy() == m)
            k, n = int(flag[sel].sum()), int(sel.sum())
            rq1.append(dict(model=m, alpha=a, healthy=n, flagged=k, rate=k / max(n, 1)))
        rq1.append(dict(model="ALL", alpha=a, healthy=int(hmask.sum()),
                        flagged=int(flag[hmask].sum()), rate=flag[hmask].mean()))
    pd.DataFrame(rq1).to_csv(os.path.join(args.out, f"{args.fleet}_{args.method}_rq1_validity.csv"), index=False)

    # RQ2: allocation
    N = len(mon)
    mvec = mon["model"].to_numpy()
    fdays = mon["fail_day"].to_numpy()
    fail_mask = ~hmask
    res = []
    for abar in (0.01, 0.05):
        A = abar * N
        for ratio in (1.0, 10.0, 100.0):
            cF, cD = 1.0, ratio / args.W
            a_m = np.array([cD * cal.loc[m, "pi"] * cal.loc[m, "slope"] for m in models])
            pi_m = np.array([cal.loc[m, "pi"] for m in models])
            idx = pd.Index(models).get_indexer(mvec)
            pols = {}
            pols["uniform"] = np.full(N, abar)
            lo, hi = 1e-6, 0.5
            pols["optimal"] = solve_alloc(a_m[idx], cF, A, lo, hi)
            a_sh = 0.5 * a_m + 0.5 * np.average(a_m, weights=np.bincount(idx, minlength=len(models)))
            pols["shrunk"] = solve_alloc(a_sh[idx], cF, A, lo, hi)
            rp = pi_m[idx]
            pols["risk_prop"] = np.clip(rp / rp.sum() * A, lo, hi)
            pols["empirical"] = empirical_alloc(models, idx, F, S, cal["pi"], cF, cD, A)
            for name, al in pols.items():
                ad = alarm_day(paths, codes, np.log(1.0 / al))
                flagged = ad >= 0
                fa = int((flagged & hmask).sum())
                sf, lead = shortfall(fdays[fail_mask], ad[fail_mask], args.W)
                det = lead >= 0
                cost = cF * fa + cD * sf.sum()
                res.append(dict(abar=abar, ratio=ratio, policy=name, false_alarms=fa,
                                expected_fa_bound=float(al[hmask].sum()), failures=int(fail_mask.sum()),
                                detected=int(det.sum()), det_rate=det.mean(),
                                median_lead=float(np.median(lead[det])) if det.any() else np.nan,
                                shortfall_days=float(sf.sum()), cost=cost))
    rq2 = pd.DataFrame(res)
    rq2.to_csv(os.path.join(args.out, f"{args.fleet}_{args.method}_rq2_allocation.csv"), index=False)
    print(pd.DataFrame(rq1).query("model=='ALL'").to_string(index=False))
    print(rq2.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
