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
from fleet import class_table, class_gamma_agrapa  # noqa: E402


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


def test_proximity_block_masses_keep_fleet_block_budget():
    """Re-splitting a block's fleet mass with the proximity allowance keeps every fleet's block total and
    the ledger unchanged: the per-asset masses change, the fleet budget does not."""
    from alloc import proximity_allowance
    fleets, gam, plan, mon = _setup(2)
    j = 5 * 1 + 1                                   # year 1, block 1: component start at epoch 455
    assert np.isclose(mon.g[j], 455)
    assert np.allclose(mon.ledger(), 0.0, atol=1e-12)
    before = mon.c[:, j].reshape(2, E.N).sum(axis=1)
    act = np.zeros((2, E.N), dtype=bool)
    act[0, 3] = True                                # fleet 0: one detection this year (asset 3, class 0)
    act[1, 20] = True                               # fleet 1: one detection (asset 20, class 1)
    gam_p = proximity_allowance(act, E.F.CLS, zeta=0.8)
    assert np.allclose(gam_p.sum(axis=1), 1.0)
    masses = (before[:, None] * gam_p).reshape(-1)
    mon.set_block_mass(j, masses)
    assert np.allclose(mon.c[:, j].reshape(2, E.N).sum(axis=1), before, rtol=1e-12)
    assert np.allclose(mon.ledger(), 0.0, atol=1e-12)
    assert np.allclose(mon.c[:, j], masses)             # the per-asset masses were applied


def test_spend_rho1_equals_uniform_plan():
    fleets, gam, _, _ = _setup(2)
    u = E.initial_plan("uniform", fleets, gam, 0.8)
    r1 = E.initial_plan("spend_rho1", fleets, gam, 0.8)
    assert np.allclose(u, r1, rtol=1e-12, atol=1e-15)
    r3 = E.initial_plan("spend_rho3", fleets, gam, 0.8)
    assert np.allclose(r3.sum(axis=(1, 2)), 0.8) and np.allclose(r3.sum(axis=(1, 2)), u.sum(axis=(1, 2)))


def test_spertus_and_agrapa_runs_keep_the_reserve_ledger():
    """Short end-to-end runs (2 fleets): the fleet reserve ledger balances, committed mass stays within A,
    under the proximity allowance and under the aGRAPA monitor (simulate_batch asserts both)."""
    E.CT = class_table()
    fleets = E.fleet_batch(777, 2)
    out = E.simulate_batch("spertus_adaptive", fleets, seed=9, A=1.0, rule="grid")
    assert out["ledger_err"].max() <= 1e-9 and out["committed_max"].max() <= 1.0 + 1e-9
    E.CT = class_gamma_agrapa(E.CT)
    out = E.simulate_batch("spertus_adaptive", fleets, seed=9, A=1.0, rule="agrapa")
    assert out["ledger_err"].max() <= 1e-9 and out["committed_max"].max() <= 1.0 + 1e-9
    E.CT = class_table()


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


def test_common_cause_shocks_class_level_and_nested():
    import exp_common_cause as E9
    from fleet import CLS, H
    s3 = E9.make_shocks(123, 0.3)
    s6 = E9.make_shocks(123, 0.6)
    s0 = E9.make_shocks(123, 0.0)
    assert np.all(s0 == E9.E8.BIG)
    hit3, hit6 = s3 < H, s6 < H
    assert np.all(hit6[hit3])                      # affected sets are nested in q
    assert np.array_equal(s3[hit3], s6[hit3])     # same onset for an asset affected at both levels
    for c in np.unique(CLS[hit6]):                 # onsets of one class follow one shock time
        on = s6[hit6 & (CLS == c)]
        assert on.max() - on.min() < H
