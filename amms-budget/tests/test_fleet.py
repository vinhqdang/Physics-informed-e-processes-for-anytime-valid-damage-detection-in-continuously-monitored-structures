"""Hand-made checks of fleet.detection_metrics (false alarm, detection, censoring, restart).

Run: python tests/test_fleet.py (or pytest if installed).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from fleet import detection_metrics, GRID  # noqa: E402

H = 10


def _case():
    # rows: fault epoch f, alarm matrix
    f = np.array([3, 10, 5, 4])         # 10 = no fault in horizon
    alarm = np.zeros((4, H), dtype=bool)
    alarm[0, [1, 5]] = True             # FA at 1 (before fault 3), detection at 5
    alarm[1, [2]] = True                # healthy asset: alarm is a false inspection
    # row 2: no alarm at all -> undetected faulted asset, censored at H - f
    alarm[3, [2, 6]] = True             # FA at 2 (before fault 4), restart, detection at 6
    return f, alarm


def test_false_alarm_detection_censoring_and_restart():
    f, alarm = _case()
    n = f.size
    m = detection_metrics(alarm, f, cD_money=np.full(n, 10.0), energy=np.full(n, 1.0),
                          cF_money=np.full(n, 100.0), co2F=np.full(n, 5.0), rho=0.1)
    assert m["FA"].tolist() == [1, 1, 0, 1]
    assert m["det"].tolist() == [True, False, False, True]
    assert m["faulted"].tolist() == [True, False, True, True]
    assert m["undet"].tolist() == [False, False, True, False]
    assert m["delay"].tolist() == [3, 0, 5, 3]       # 5-3+1, healthy 0, censored H-f=5, 6-4+1
    # money = cF FA + cD delay ; co2 = co2F FA + energy GRID delay ; total = money + rho co2
    assert np.allclose(m["money"], [100 * 1 + 10 * 3, 100 * 1, 0 + 10 * 5, 100 + 10 * 3])
    assert np.allclose(m["co2"], [5 + 1 * GRID * 3, 5, 0 + 1 * GRID * 5, 5 + 1 * GRID * 3])
    assert np.allclose(m["total"], m["money"] + 0.1 * m["co2"])


def test_alarm_after_detection_is_ignored_and_pre_fault_only_counts():
    f = np.array([4])
    alarm = np.zeros((1, H), dtype=bool)
    alarm[0, [0, 1, 7, 9]] = True       # two pre-fault FAs, detection at 7, later alarm at 9
    m = detection_metrics(alarm, f, cD_money=np.array([1.0]), energy=np.array([0.0]),
                          cF_money=np.array([1.0]), co2F=np.array([0.0]), rho=0.0)
    assert m["FA"][0] == 2
    assert m["det"][0]
    assert m["delay"][0] == 7 - 4 + 1


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
