# amms-budget: allocating lifetime false-alarm budgets in anytime-valid condition monitoring

Code, tests and outputs for the optimisation and fleet experiments described in `DESIGN.md`
(sections 2 to 5). Python 3 with numpy, scipy and matplotlib only. All random generators are
seeded.

## Layout

| Path | Contents |
|---|---|
| `code/eproc.py` | Mixture betting e-process: `mu0`, `bet_grid`, `score`, `alarm_times`, `crossing_times_levels`, `restart_alarm_matrix`, `growth_rate`, `kappa`, `delay_bound`. |
| `code/alloc.py` | Theorem 1 solver `solve_allocation`, `total_cost`, `objective`, `kl_gain` (Prop. 1), `restart_schedule` (Prop. 3), `harmonic`, `equal`. |
| `code/fleet.py` | Synthetic fleet (4 classes x 15 assets), class parameters, detector helpers, detection metrics. |
| `code/exp_delay.py` | E1: delay of the e-process versus the Lemma 2 bound. |
| `code/exp_fleet.py` | E2 (fleet policies, 1000 replications, Pareto sweep) and E3 (robustness). |
| `code/exp_advisory.py` | E4: advisory tier (Proposition 2). |
| `code/exp_restart.py` | E5: budgets over re-commissioning cycles (Proposition 3). |
| `code/cmapss_case.py` | E6: NASA C-MAPSS FD001 case study; `--download` fetches the data. |
| `code/common.py` | Paths, JSON writer, figure style (vector PDF, 7 in wide, fonts at least 8 pt, Type 42 fonts). |
| `code/run_all.py` | Runs the tests and every experiment in order; writes `results/run_all_log.json`. |
| `tests/test_alloc.py` | Allocation tests: SLSQP comparison on 20 random instances, KKT conditions, Proposition 1 identity, slack budget, Proposition 3 checks. |
| `tests/test_eproc.py` | E-process tests: closed-form `mu0`, brute-force first crossings, log-space and linear-space monitors agree, Ville check under the null. |
| `results/*.json` | Outputs of each experiment (`e1_delay`, `e2_fleet`, `e3_robust`, `e4_advisory`, `e5_restart`, `e6_cmapss`). |
| `figures/*.pdf` | Vector figures (`fig_e1_delay`, `fig_e2_cost_fa`, `fig_e2_pareto`, `fig_e4_advisory`, `fig_e5_restart`, `fig_e6_cmapss`). |
| `data/` | Downloaded C-MAPSS file. Git-ignored (repository `.gitignore`); not redistributed. |

## Commands

Run from any directory; paths are resolved relative to this folder.

```
python tests/test_alloc.py          # allocation tests (also runnable with pytest)
python tests/test_eproc.py          # e-process tests
python code/cmapss_case.py --download   # fetch train_FD001.txt into data/ (E6 only)
python code/exp_delay.py            # E1
python code/exp_fleet.py            # E2 and E3, Pareto sweep
python code/exp_advisory.py         # E4
python code/exp_restart.py          # E5
python code/cmapss_case.py          # E6
python code/run_all.py              # everything above, in order
```

Requirements: numpy, scipy and matplotlib. pytest is optional.

## Conventions

- Epochs are days; 365 epochs per year; horizon 5 years = 1825 epochs.
- Score `X = min(max(Z, 0) / 3, 1)`; healthy mean `mu0 = E[X]` for `Z ~ N(0,1)` (integrated with quad).
- Alarm of a monitor: mixture wealth `W_t >= 1/alpha`. Delay counted as the number of observed
  post-change epochs up to and including the first alarm (`t - f + 1` for a fault starting at `f`).
- Fleet monitors restart (wealth reset to 1) after each alarm, because each alarm triggers an
  inspection. The first alarm before a fault is a false inspection. Undetected faulted assets carry
  delay `H - f`.
- Model cost per asset: `cF alpha + cD pi (log(1/alpha) + kappa) / gamma`, with
  `cF = money + rho CO2_F` and `cD = money/day + rho energy/day grid`.
- Fixed seeds are set in each script; `run_all.py` reproduces every output.

## Choices and deviations from the design text

- `kappa`: the experiments use `B = log(1 + lam* (1 - mu))` at the bet `lam*` that attains gamma
  (as stated in the implementation spec). The literal maximum over bets is also available
  (`kappa(lams, mu)` without `lam_star`) and is larger, hence more conservative.
- `crossing_times_levels` takes the bet grid as a fourth argument (`lams`), because the mixture
  needs it. Levels may be shared (shape `(K,)`) or per run (shape `(K, R)`).
- The mixture crossing is exact (log-space logsumexp over bets at each epoch, streamed in blocks),
  not a per-bet running maximum, which would not give the crossing time of the mixture.
- Delay is counted as `t - f + 1` epochs (inclusive of the first alarm epoch).
- Fleet and C-MAPSS monitors restart after each alarm. The first alarm before a fault is a false
  inspection; the monitor is then reset. The design model runs the wealth from the first epoch;
  this is reported as a diagnostic: see below.
- Bonferroni in E5 is the equal split `alpha_tot / K`, which is the same allocation as the equal
  split by construction.
- E4 uses first-crossing semantics (no restart) for both the advisory and the alarm, so the Ville
  bound applies per asset.
- E3 is evaluated analytically (expected model cost under the true parameters) over 200 fleets,
  20 perturbation draws each, rather than by simulation.
- C-MAPSS: the bet grid is built per engine as `geometric(0.05, 0.9 / mu_e)`, because the
  allowance makes `mu_e` larger than `mu0` for most engines (`lam * mu_e < 1` must hold).
  Class `gamma` is the mean of the per-engine gammas for engines 1 to 50 (RUL <= 100).
- Fleet heterogeneity uses two independent lognormal(0, 0.3) draws per asset: one multiplies the
  Weibull scale, the other multiplies the cost rates (money and energy).

## Diagnostics reported in the results

- Deficit of the delay bound. Lemma 2 implicitly assumes the wealth is near 1 when the fault starts
  (the design's `deficit` term is ignored). With a monitor running from commissioning, the wealth at
  fault onset is far below 1, and the realised delay is much larger than the bound. `e2_fleet.json`
  reports both: the realised delay (monitor not reset at fault) and the delay when the monitor is
  freshly started at the fault (`_diagnostic_fresh_at_fault_A1`). The second is below the bound.
- C-MAPSS: engines degrade gradually and the healthy-window assumption (RUL > 150) does not hold,
  so false alarms there are a property of the assumption as well as of the monitor.
