"""E9 common-cause faults: the E8 fleet with class-level shocks (a shared supply batch, a common environment).

Setting in which the proximity allowance of Spertus et al. (2026) is designed to help: a detection
in one asset signals that assets of the same class are likely to fail soon.

Shock model (per fleet, per class, independent of the Weibull lives): with probability P_SHOCK a
shock occurs at a time S uniform on the 5-year horizon. Each asset of that class is affected with
probability q; an affected asset becomes faulty at S + L, L ~ Exponential(mean LAG_MEAN days),
if it is healthy in its current life at that epoch (otherwise the shock has no effect). The Weibull
lives are unchanged, so the shocks add faults on top of the E8 fleet.

All policies keep the E8 inputs: Theorem 1 and the adaptive re-solve use the Weibull onset
probabilities and do not know the shock model (neither does the proximity allowance; it reacts to
detections only). A = 1, 500 fleets, common random numbers across policies (same fleets, shocks and
score noise). Scenarios: q in Q_LIST.

Output: results/e9_common_cause.json; with --slow (mean lag 180 days, q = 0.6) results/e9_common_cause_slow.json.
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import exp_adaptive as E8  # noqa: E402
from common import save_json  # noqa: E402
from fleet import class_table, N_ASSETS, H, EPY, N_CLASSES, CLS  # noqa: E402

N = N_ASSETS
A = 1.0
P_SHOCK = 0.5
LAG_MEAN = 60.0
Q_LIST = [0.0, 0.3, 0.6]
POLICIES = ["uniform", "risk_weighted_mix(0.8)", "spertus_adaptive", "optimal", "optimal_adaptive"]
SEED_SHOCK = 70_000_000


def make_shocks(seed, q):
    """Common-cause fault epochs (N,) for one fleet; BIG where none. Same uniforms for every q,
    so the affected sets are nested in q."""
    rng = np.random.default_rng(seed + SEED_SHOCK)
    occurs = rng.uniform(size=N_CLASSES) < P_SHOCK
    S = rng.uniform(0, H, size=N_CLASSES)
    u_aff = rng.uniform(size=N)
    lag = rng.exponential(LAG_MEAN, size=N)
    hit = occurs[CLS] & (u_aff < q)
    onset = np.floor(S[CLS] + lag).astype(np.int64)
    return np.where(hit & (onset < H), onset, E8.BIG)


def run_task(task):
    global LAG_MEAN
    policy, q, LAG_MEAN = task
    t0 = time.time()
    parts = {}
    shocks_total = 0
    for b0 in range(0, E8.FLEETS, E8.BATCH):
        nb = min(E8.BATCH, E8.FLEETS - b0)
        fleets = E8.fleet_batch(E8.SEED0 + b0, nb)
        shock = np.concatenate([make_shocks(E8.SEED0 + b0 + r, q) for r in range(nb)])
        shocks_total += int((shock < H).sum())
        out = E8.simulate_batch(policy, fleets, seed=E8.SEED0 + 5_000_000 + b0, A=A, shock=shock)
        for k, v in out.items():
            if k == "replans":
                continue
            parts.setdefault(k, []).append(np.asarray(v))
    res = {k: np.concatenate(v) for k, v in parts.items()}
    res["runtime_s"] = time.time() - t0
    res["shock_faults_scheduled_per_fleet"] = shocks_total / E8.FLEETS
    return policy, q, res


def main(argv=()):
    global LAG_MEAN, Q_LIST
    t0 = time.time()
    fname = "e9_common_cause.json"
    if "--slow" in argv:                    # slower propagation: mean lag 180 days, q = 0.6 only
        LAG_MEAN, Q_LIST, fname = 180.0, [0.6], "e9_common_cause_slow.json"
    ct = class_table()
    tasks = [(p, q, LAG_MEAN) for q in Q_LIST for p in POLICIES]
    parts = {}
    with ProcessPoolExecutor(max_workers=4, initializer=E8.init_worker, initargs=(ct,)) as ex:
        for policy, q, res in ex.map(run_task, tasks):
            parts[(policy, q)] = res
            print(f"  q={q} {policy}: {res['runtime_s']:.1f}s, cost {res['total'].mean():.0f}, "
                  f"E[FA] {res['FA'].mean():.3f}, faults {res['faults'].mean():.2f}", flush=True)
    out = {}
    for q in Q_LIST:
        summ = {p: E8.summarise(parts[(p, q)], A) for p in POLICIES}
        base = parts[("uniform", q)]["total"]
        sp = parts[("spertus_adaptive", q)]["total"]
        pair = {}
        for p in POLICIES:
            if p == "uniform":
                continue
            entry = {"total_cost_minus_uniform_usd": E8.paired(parts[(p, q)]["total"] - base),
                     "false_alarms_minus_uniform": E8.paired(parts[(p, q)]["FA"] - parts[("uniform", q)]["FA"])}
            if p != "spertus_adaptive":
                entry["total_cost_minus_spertus_usd"] = E8.paired(parts[(p, q)]["total"] - sp)
            pair[p] = entry
        out[str(q)] = {"summary": summ, "paired": pair,
                       "shock_faults_scheduled_per_fleet": parts[("uniform", q)]["shock_faults_scheduled_per_fleet"]}
    save_json({
        "experiment": "E9 common-cause faults (class-level shocks) on the E8 adaptive fleet",
        "A": A, "fleets": E8.FLEETS, "policies": POLICIES,
        "shock_model": {"P_shock_per_class": P_SHOCK, "shock_time": "uniform on [0, H)",
                        "q_affected_fraction": Q_LIST, "lag": f"Exponential, mean {LAG_MEAN} days",
                        "effect": "affected asset becomes faulty at S + lag if healthy in its current life"},
        "policy_inputs": "Weibull onset probabilities only; no policy knows the shock model",
        "results": out,
        "runtime_s": round(time.time() - t0, 1),
    }, fname)
    print(f"E9 done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
