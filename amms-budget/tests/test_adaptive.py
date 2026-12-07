"""Tests for the adaptive re-solve of code/exp_adaptive.py (DESIGN 8.2).

Run: python tests/test_adaptive.py (or pytest if installed).
"""
import os
import sys
from copy import deepcopy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

import exp_adaptive as E  # noqa: E402
from eproc import CellMonitor, bet_grid, mu0  # noqa: E402
from fleet import class_table  # noqa: E402


def _setup(n_fleets=3):
    E.CT = class_table()
    fleets = E.fleet_batch(777, n_fleets)
    gam = [E.CT["gamma"][fl["cls"]] for fl in fleets]
    plan = E.initial_plan("optimal", fleets, gam, 0.8)
    R = n_fleets * E.N
    mon = CellMonitor(R, mu0(3.0), bet_grid(mu0(3.0), 12), E.YEARS, plan.reshape(R, E.YEARS),
                      fleet_of_row=np.repeat(np.arange(n_fleets), E.N),
                      fleet_budget=np.full(n_fleets, 1.0))
    return fleets, gam, plan, mon


def test_replan_uses_only_past_information():
    """Changing future onsets and future renewal lives must not change the year-1 re-solve."""
    fleets, gam, plan, mon = _setup()
    life_years = np.zeros((len(fleets), E.N))
    pend = mon.pending_mass()

    plan_a = E.replan(plan.copy(), 1, deepcopy(fleets), gam, life_years, pend, deepcopy(mon))

    altered = deepcopy(fleets)
    rng = np.random.default_rng(1)
    for fl in altered:
        fl["f"] = rng.integers(0, E.H, E.N)                       # different future onsets
        fl["tau_lives"] = fl["tau_lives"] * 3.0                    # different future renewal lives
    plan_b = E.replan(plan.copy(), 1, altered, gam, life_years, pend, deepcopy(mon))
    assert np.array_equal(plan_a, plan_b)


def test_replan_pending_total_and_past_cells_unchanged():
    fleets, gam, plan, mon = _setup()
    pend = mon.pending_mass()
    mon_copy = deepcopy(mon)
    life_years = np.zeros((len(fleets), E.N))
    new = E.replan(plan.copy(), 1, fleets, gam, life_years, pend, mon_copy)
    # the year-0 cells are untouched; the future total equals the pending total minus any slack
    assert np.array_equal(new[:, :, 0], plan[:, :, 0])
    for b in range(len(fleets)):
        assert new[b, :, 1:].sum() <= pend[b] + 1e-12
        assert abs(new[b, :, 1:].sum() + (mon_copy.reserve[b] - mon.reserve[b]) - pend[b]) <= 1e-12


def test_replan_is_predictable_in_life_state():
    """A renewal that happened before the year start changes the conditional onset probabilities
    (ages restart), so the re-solve reacts to the observed history."""
    fleets, gam, plan, mon = _setup()
    pend = mon.pending_mass()
    no_renewal = np.zeros((len(fleets), E.N))
    renewed = np.full((len(fleets), E.N), 0.5)                    # renewed at 0.5 years (age restarts)
    a = E.replan(plan.copy(), 1, fleets, gam, no_renewal, pend, deepcopy(mon))
    b = E.replan(plan.copy(), 1, fleets, gam, renewed, pend, deepcopy(mon))
    assert not np.allclose(a, b)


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
