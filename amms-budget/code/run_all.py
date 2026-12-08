"""Run the tests and every experiment in order. Records return codes and runtimes.

Usage (from the amms-budget directory or any directory):
    python code/run_all.py

Writes results/run_all_log.json with the status and wall-clock time of each step.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_FILES = [os.path.join(ROOT, "data", f"train_{n}.txt") for n in ("FD001", "FD003")]

STEPS = [
    ("tests: allocation (Theorem 1, Prop 1, Prop 3, section 8.1 and 8.2 policies)", [sys.executable, "tests/test_alloc.py"]),
    ("tests: e-process (incl. start-time and calendar-cell monitors)", [sys.executable, "tests/test_eproc.py"]),
    ("tests: fleet detection metrics", [sys.executable, "tests/test_fleet.py"]),
    ("tests: adaptive re-solve uses only past information (E8)", [sys.executable, "tests/test_adaptive.py"]),
    ("E1 delay model and deficit effect", [sys.executable, "code/exp_delay.py"]),
    ("E2/E3 fleet allocation with section 8.1 comparators (n0 sweep), frontier and robustness", [sys.executable, "code/exp_fleet.py"]),
    ("E2 robustness with the aGRAPA monitor (A = 1)", [sys.executable, "code/exp_fleet.py", "--agrapa"]),
    ("Appendix: Shewhart and CUSUM charts, single-start ablation, CUSUM robustness", [sys.executable, "code/exp_appendix_charts.py"]),
    ("E4 advisory tier", [sys.executable, "code/exp_advisory.py"]),
    ("E5 re-commissioning schedule", [sys.executable, "code/exp_restart.py"]),
    ("E6 C-MAPSS FD001 and FD003 case study (download if needed)", None),
    ("E6 engine bootstrap (2000 draws)", [sys.executable, "code/exp_e6_bootstrap.py"]),
    ("E7 heterogeneity (gain versus S KL)", [sys.executable, "code/exp_heterogeneity.py"]),
    ("E3 robustness at high heterogeneity (E7 fleets, s = 1, 2)", [sys.executable, "code/exp_e3_highhet.py"]),
    ("E8 adaptive allocation with renewals and time/proximity baselines", [sys.executable, "code/exp_adaptive.py"]),
    ("E8 robustness with the aGRAPA monitor (A = 1)", [sys.executable, "code/exp_adaptive.py", "--agrapa"]),
    ("E9 common-cause faults (class-level shocks), q = 0, 0.3, 0.6", [sys.executable, "code/exp_common_cause.py"]),
    ("E9 common-cause faults, slow propagation (mean lag 180 days)", [sys.executable, "code/exp_common_cause.py", "--slow"]),
    ("Beyond-horizon test: 5-year CUSUM and e-process over 20 healthy years", [sys.executable, "code/exp_beyond_horizon.py"]),
    ("Manuscript tables from results (tab_e2, tab_e2_agrapa, tab_fsw_n0, tab_e8, tab_e9, tab_e3_het, tab_e5, tab_e6)", [sys.executable, "code/make_tables.py"]),
]


def run(cmd, label):
    t0 = time.time()
    print(f"\n=== {label} ===", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT)
    return {"step": label, "command": " ".join(["python3"] + cmd[1:]),
            "returncode": proc.returncode, "runtime_s": round(time.time() - t0, 1)}


def main():
    t_all = time.time()
    log = []
    for label, cmd in STEPS:
        if cmd is None:
            if not all(os.path.exists(f) for f in DATA_FILES):
                log.append(run([sys.executable, "code/cmapss_case.py", "--download"],
                               "E6 download of train_FD001.txt and train_FD003.txt"))
                if log[-1]["returncode"] != 0:
                    log.append({"step": label, "returncode": -1,
                                "note": "skipped: data download failed"})
                    continue
            cmd = [sys.executable, "code/cmapss_case.py"]
        log.append(run(cmd, label))
    total = round(time.time() - t_all, 1)
    out = {"steps": log, "total_runtime_s": total,
           "all_ok": all(s.get("returncode") == 0 for s in log)}
    path = os.path.join(ROOT, "results", "run_all_log.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    for s in log:
        print(f"{s['returncode']:>3}  {s.get('runtime_s', '-'):>8}s  {s['step']}")
    print(f"total {total}s, all ok: {out['all_ok']}")
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
