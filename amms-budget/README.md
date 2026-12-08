# amms-budget: allocating lifetime false-alarm budgets in anytime-valid condition monitoring

Code, tests and outputs for the optimisation and fleet experiments in `DESIGN.md` (sections 2 to 5,
with the revisions of sections 7 and 8). Python 3 with numpy, scipy and matplotlib only. All random
generators are seeded.

## Layout

| Path | Contents |
|---|---|
| `code/eproc.py` | Betting e-process for bounded scores. Single-start and start-time (R-spaced components, weights 1/((k+1)(k+2))) monitors, first-crossing and restart alarm functions, `kappa` and `kappa_restart`, `eta_null`, `growth_rate`, `mu0`, `bet_grid`. Revision v5: `agrapa_bet`, `start_logW_agrapa` and `growth_rate_agrapa` (aGRAPA betting, selected by `rule="agrapa"`), `CellMonitor(rule=...)` with `set_block_mass`. |
| `code/alloc.py` | Theorem 1 solver `solve_allocation`, `total_cost`, `objective`, `kl_gain` (Prop. 1), `restart_schedule` (Prop. 3), `harmonic`, `equal`. Section 8: `uniform`, `risk_weighted_mix(zeta)`, `risk_prop`, `cost_prop` (capped at 0.5), `optimal`, `optimal_shrunk(tau)`, `fixed_sample_weights` (Lagrangian bisection, nominal n0 = 90 and the swept n0), `schedule_cells` (asset x year, Thm 1), `weibull_year_probs`, `adaptive_cells`. Revision v5: `proximity_allowance` (Spertus et al. 2026, Sec. 6.1) and `spend_year_budgets` (Lan-DeMets style spending over years). |
| `code/fleet.py` | Synthetic fleet (4 classes x 15 assets), class parameters (including the section 7.3 emission parameters), class table (gamma, kappa, eta, KL), detection metrics. |
| `code/exp_delay.py` | E1: delay of the start-time monitor versus the Lemma 2 bound; deficit effect (warm-up before the fault) for single-start and start-time monitors. |
| `code/exp_fleet.py` | E2: section 8.1 policies on common fleets (1000 replications, start-time e-process only), with the n0 sweep (n0 in {10, 20, 30, 60, 90}) that selects `fixed_sample_weights_best`; bi-objective money/CO2 frontier; E3 robustness of the plug-in policies (section 8.3). `--agrapa`: E2 at A = 1 with the aGRAPA monitor (`results/e2_agrapa.json`). |
| `code/exp_appendix_charts.py` | Appendix: Shewhart and CUSUM (1-year and horizon-calibrated), the single-start e-process ablation, and the CUSUM branch of E3 (revision v3 code and results, kept for context only). |
| `code/exp_advisory.py` | E4: advisory tier (Proposition 2), first-crossing semantics on the start-time monitor. |
| `code/exp_restart.py` | E5: budgets over re-commissioning cycles (Proposition 3). |
| `code/cmapss_case.py` | E6: NASA C-MAPSS FD001 and FD003 case study (c = 6, start-time monitor), policies uniform, risk-weighted mix 0.8, risk/cost proportional, optimal, optimal shrunk 0.5. Sensor signs use estimation engines only; `--download` fetches both training files. |
| `code/exp_e3_highhet.py` | E3 at high heterogeneity: analytic robustness of optimal, shrunk and risk-weighted-mix splits on the E7 fleets (s in {1, 2}, sigma in {0.25, 0.5, 1}). |
| `code/exp_e6_bootstrap.py` | E6 bootstrap: 2000 engine-level resamples of the 50 evaluation engines per subset (cost change vs uniform, mean delay, model versus realised gain). |
| `code/exp_beyond_horizon.py` | Beyond-horizon test: 5-year-calibrated CUSUM and the start-time e-process on healthy fleets over 5, 10 and 20 years (1000 fleets). |
| `code/make_tables.py` | Writes `paper/tables/tab_e2.tex`, `tab_e2_agrapa.tex`, `tab_fsw_n0.tex`, `tab_e8.tex`, `tab_e3_het.tex`, `tab_e5.tex`, `tab_e6.tex` from the JSON results. |
| `code/exp_heterogeneity.py` | E7: realised gain of optimal over uniform and risk-weighted mix versus S KL(p‖u), s in {0, 0.25, 0.5, 1, 1.5, 2}, 500 fleets each. |
| `code/exp_adaptive.py` | E8: five-year fleets with renewal after detection and a fleet reserve of 20% of A for restart draws; A in {0.1, 0.25, 1}; 500 fleets. Policies: uniform, risk-weighted mix 0.8, proximity allowance (`spertus_adaptive`), Lan-DeMets spending `spend_rho0.5`, `spend_rho1` (equal, a check), `spend_rho3`, static optimal, adaptive optimal. `--agrapa`: A = 1 with the aGRAPA monitor (`results/e8_agrapa.json`). |
| `code/exp_common_cause.py` | E9: the E8 fleets (A = 1, 500 fleets) with class-level common-cause shocks: per class a shock with probability 0.5 at a uniform time; each class-mate becomes faulty with probability q in {0, 0.3, 0.6} after an exponential lag (mean 60 days). No policy knows the shocks. q = 0 reproduces E8. `--slow`: mean lag 180 days, q = 0.6 (`results/e9_common_cause_slow.json`). |
| `code/eproc.py` (section 8.2) | Also `CellMonitor` and `cell_alarm_first`: calendar-cell start-time monitor with predictable weights, restarts and fleet reserve accounting (restart masses drawn from a reserve, never re-used; ledger reserve + spent + active + pending = budget). |
| `code/common.py` | Paths, JSON writer, figure style (vector PDF, 7 in wide, fonts at least 8 pt, Type 42 fonts). |
| `code/run_all.py` | Runs the tests and every experiment in order; writes `results/run_all_log.json`. |
| `tests/test_alloc.py` | Revision v5: proximity allowance (normalisation, empty and full active sets, closed form on the same-class graph), Lan-DeMets year budgets. Allocation tests: SLSQP comparison, KKT conditions, Proposition 1 identity, slack budget, Proposition 3; section 8.1 identities (risk_weighted_mix(0)=uniform, risk_weighted_mix(1)=risk_prop, shrink(0)=optimal, shrink(1)=uniform, sums and bounds, capping), fixed-sample weights against multi-start SLSQP, cell schedule reduction to Theorem 1 and discounting closed form, Weibull year probabilities, adaptive budget. |
| `tests/test_eproc.py` | Revision v5 aGRAPA tests: bet formula and bounds against python loops, start-time and restart chains against brute force, calendar-cell monitor against brute force, two-sided null band of E[W] (exactly the mass of the started components), growth rate against the oracle mean-variance bet. E-process tests: closed-form `mu0`; first crossings and restarts against brute force; start-time closed form; two-sided null bands; `kappa_restart` terms; calendar-cell monitor against brute-force slots (first alarms and restart chain), null band with pre-charged mass, and the restarted false-alarm bound alpha/(1-alpha). |
| `tests/test_fleet.py` | Hand-made checks of `detection_metrics`. |
| `tests/test_adaptive.py` | Revision v5: proximity block masses keep each fleet's block budget and the ledger; `spend_rho1` equals the uniform plan; short end-to-end runs under the proximity allowance and the aGRAPA monitor keep the ledger and committed mass within A. Adaptive re-solve (E8): the year-1 plan does not depend on future onsets or future renewal lives; pending total and past cells are preserved. |
| `results/*.json` | `e1_delay`, `e2_fleet` (includes the n0 sensitivity), `e3_robust`, `e3_robust_highhet`, `e6_bootstrap`, `beyond_horizon`, `e4_advisory`, `e5_restart`, `e6_cmapss`, `e7_heterogeneity` (gamma and gamma_eff predictors), `e8_adaptive` (A in {0.1, 0.25, 1}), `appendix_charts`, `run_all_log`. |
| `figures/*.pdf` | `fig_e1_delay`, `fig_e2_cost_fa`, `fig_e2_pareto`, `fig_e4_advisory`, `fig_e5_restart`, `fig_e6_cmapss`, `fig_e7_heterogeneity`, `fig_e8_adaptive`, `fig_appendix_charts`, `fig_beyond_horizon`. |
| `data/` | Downloaded C-MAPSS files (`train_FD001.txt`, `train_FD003.txt`). Git-ignored by the repository `.gitignore`; not redistributed. |

## Commands

Run from any directory; paths are resolved relative to this folder.

```
python tests/test_alloc.py              # allocation tests (also runnable with pytest)
python tests/test_eproc.py              # e-process tests
python code/cmapss_case.py --download   # fetch train_FD001.txt and train_FD003.txt into data/
python code/exp_delay.py                # E1
python code/exp_fleet.py                # E2 (section 8.1 comparators, frontier) and E3
python code/exp_fleet.py --replot      # redraw fig_e2_cost_fa.pdf from results/e2_fleet.json only
python code/exp_appendix_charts.py     # appendix: Shewhart, CUSUM, single-start ablation
python code/exp_advisory.py             # E4
python code/exp_advisory.py --replot   # redraw fig_e4_advisory.pdf from results/e4_advisory.json only
python code/exp_restart.py              # E5
python code/cmapss_case.py              # E6
python code/exp_heterogeneity.py        # E7
python code/exp_adaptive.py             # E8 (also the time and proximity baselines)
python code/exp_adaptive.py --agrapa    # E8 at A = 1 with the aGRAPA monitor
python code/exp_common_cause.py         # E9 common-cause faults (and --slow)
python code/exp_fleet.py --agrapa       # E2 at A = 1 with the aGRAPA monitor
python code/exp_e3_highhet.py           # E3 at high heterogeneity (E7 fleets)
python code/exp_e6_bootstrap.py         # E6 engine bootstrap
python code/exp_beyond_horizon.py       # beyond-horizon test (1000 fleets, about 5 minutes)
python code/make_tables.py              # manuscript tables from results
python code/run_all.py                  # everything above, in order
```

Requirements: numpy, scipy and matplotlib. pytest is optional.

## Conventions

- Epochs are days; 365 epochs per year; horizon 5 years = 1825 epochs.
- Score `X = min(max(Z, 0) / 3, 1)` for the fleet (`c = 6` for C-MAPSS); healthy mean `mu0 = E[X]`
  for `Z ~ N(0,1)`, integrated with quad.
- Start-time monitor: components start at epochs 0, 90, 180, ...; component k has weight
  `pi_k = 1/((k+1)(k+2))`; alarm when `W^R_t >= 1/alpha`. Each component is the equal-weight mixture
  over the 12 bets. The closed form is evaluated in log space.
- Delay counted as `t - f + 1` epochs (inclusive of the first alarm epoch).
- All fleet detectors restart after each alarm (the inspection resets the monitor). The first alarm
  before a fault is a false inspection. Undetected faulted assets carry delay `H - f`.
- Model cost per asset: `cF alpha + cD pi (log(1/alpha) + kappa) / gamma` for the e-process family,
  and `cF alpha + cD pi (log(1/alpha) + log H) / KL` for the CUSUM family (KL = Delta^2 / 2).
- Costs: `cF = money + rho CO2_F` and `cD = money/day + rho energy/day * grid` with rho = 0.1 USD/kg.
- Fixed seeds are set in each script; `run_all.py` reproduces every output.

## Choices and deviations from the design text

- Unstarted components: the start-time mixture sums only components that have started by epoch t, so the weight of not-yet-started components (sum of pi_k over k > floor(t/R)) is not counted in W^R_t. This is conservative: Ville's bound still holds, and the wealth is never overstated.
- Restart `kappa` (section 7.1): `log|Lambda| + B + E[log 1/pi_{k*}] + eta R / 2`, with
  `B = log(1 + lam* (1 - mu))`, `eta = -E_null log(1 + lam* (X - mu))` (Monte Carlo), and k* uniform
  over the horizon for the fleet. For E1 and the fresh C-MAPSS windows the fault starts at the
  monitor origin (k* = 0, deficit 0).
- Single-start `kappa` (ablation and E5, where each cycle starts a fresh monitor): `log|Lambda| + B`
  with `B` at the bet attaining gamma. The literal maximum over bets is available as
  `kappa(lams, mu)` without `lam_star`.
- `crossing_times_levels` takes the bet grid as a fourth argument, because the mixture needs it.
- E2 headline (section 8.1): all nine policies use the start-time e-process; CUSUM and Shewhart are in the
  appendix script. The CUSUM-family Theorem 1 allocation (KL = Delta^2/2) is in the appendix as well. The horizon CUSUM thresholds are
  Monte Carlo quantiles of the running maximum over 1825 epochs (600000 runs per class). Below the
  simulated grid (alpha < 1e-4) the table is extrapolated linearly in `log(1/alpha)`; the fraction of
  allocated alphas that actually falls below the grid is recorded in `e2_fleet.json`
  (`horizon_cusum_extrapolation_usage`) and reported in the results.
- One-year CUSUM calibration: 50000 Monte Carlo runs per (class, A), a distinct seed per (class, A),
  and the achieved rate is checked on 50000 independent runs.
- The E2 policy list follows section 7.2. The earlier pi-proportional and cost-proportional
  allocations were dropped from E2 to keep the run time reasonable.
- The E2 frontier (section 7.3) normalises each fleet's money and CO2 by its uniform-allocation
  values and averages over fleets. Implied carbon prices are `(M_{w+1} - M_w) / (E_w - E_{w+1})`.
- E4 uses first-crossing semantics (no restart) for both the advisory and the alarm, so the Ville
  bound applies per asset.
- E3 is evaluated analytically (expected model cost under the true parameters) over 200 fleets,
  20 perturbation draws each, for the section 8.1 plug-in policies (gamma, pi, cD misestimated; Delta too for
  fixed-sample weights). The CUSUM family is in the appendix.
- C-MAPSS: bets are built per engine as `geometric(0.05, 0.9 / mu_e)`, because the allowance makes
  `mu_e` exceed `mu0`; `lam * mu_e < 1` must hold.
- C-MAPSS sensors and signs: a candidate sensor (of 12 trend candidates) is kept only if its trend sign
  agrees across at least 90% of estimation engines (1-50) in BOTH subsets, with the same majority sign;
  that sign is applied. Evaluation engines are not used. The kept set is in `e6_cmapss.json`.
- C-MAPSS delay model: estimated on estimation engines with the window definition used for evaluation
  (fresh monitor at the RUL = 150 window start, alpha in {1e-1..1e-4}). Least squares of delay on
  log(1/alpha) gives `gamma_eff` and `kappa_eff`; the allocation uses `a_i = cD_i / gamma_eff`. The
  theoretical gamma and kappa are kept, and `mean_over_bound` is reported for both bounds. Censored
  delays use the remaining window length as a labelled lower bound; counts are reported.
- C-MAPSS early alarms (RUL > 150) are reported per engine. The null bound does not apply there.
- E5 drops the Bonferroni schedule because the Bonferroni split alpha_tot/K is identical to the equal split.
- E1 deficit panel: the bound drawn for each warm-up m uses k* = floor(m/R), E[log 1/pi_{k*}] and the
  deficit eta (m - k* R) at lambda*.
- Fleet heterogeneity uses two independent lognormal(0, 0.3) draws per asset: one multiplies the
  Weibull scale, the other multiplies the cost rates (money and energy).
- Weibull shapes (2.2, 1.8, 2.5, 1.3) and the post-fault shifts are illustrative choices.

## Section 8 (revision v4) choices and deviations

- Budgets: all section 8.1 policies spend A, except the optimal family, which is an upper bound
  (sum alpha <= A). When the budget is slack (large A), Theorem 1 spends less than A; this is reported
  as `budget_spent_sum_alpha` in `e2_fleet.json`.
- Proportional splits (`risk_prop`, `cost_prop`, `risk_weighted_mix`) are capped at 0.5 with redistribution
  (`capped_proportional`). This binds only for large A with a dominant weight (found in E2, A = 4).
- `fixed_sample_weights`: maximises the concave objective through the KKT condition
  z_i = (log(nu/pi_i) + c_i^2/2)/c_i, c_i = sqrt(90) Delta_i, with nu found by bisection. It is checked
  against multi-start SLSQP in the tests.
- Calendar-cell monitor (8.2): slots start at 365y + 90k (k = 0..4); the slot weight is alpha_{iy} times
  the normalised 1/((k+1)(k+2)) weight. Unstarted slots are not counted in S_t, which is conservative. A
  restart at origin o uses the pending slots plus the slot whose block contains o, so the chain mass never
  exceeds the remaining calendar budget.
- Restart accounting differs by experiment. E8 (CellMonitor) uses a fleet reserve: 20% of A is held back,
  each restart draws a fresh block mass from the reserve and active mass is moved to a spent ledger, so the
  total committed mass never exceeds A and E[FA] <= A (reserve supermartingale; tested and reported with the
  ledger maximum). E2, E7 and the appendix use the static start-time monitor, which restarts with the full
  alpha_i after each alarm: there the expected false alarms of asset i are at most alpha_i/(1-alpha_i) and
  the fleet bound sum_i alpha_i/(1-alpha_i) is reported in the JSON (`FA_bound_sum_alpha_over_1_minus_alpha`,
  `restart_bound_*_mean`). E4 uses first-crossing semantics (no restarts), so Lemma 1 applies directly.
- Null validity test of the reserve monitor: one-asset fleets, 40000 replications; the overshoot detectable at
  3 standard errors is reported in the test output (about 2% of A).
- `optimal_adaptive` re-solves at fleet level, so an individual asset's remaining mass can increase. The
  per-asset Ville argument does not cover this; expected false alarms are checked by simulation (E8).
- E6: every evaluation engine fails inside its window, so pi_i = 1 and risk_weighted_mix(0.8), risk_prop and
  uniform coincide. The risk heuristics cannot be separated in this case study.
- E7: heterogeneity is built through both risk and cost (log a_i approximately s times N(0,1)): cD_i =
  cD_bar exp(s e^c_i)/mean, pi_i = 1 - exp(-q exp(s e^p_i)) with q solved per fleet so that the mean pi equals
  the base value (mean cD and mean pi are held fixed across s). A pure cost heterogeneity would make
  risk_weighted_mix identical to uniform. Fault onsets are Bernoulli(pi_i) with uniform onset time (the Weibull
  shape is not used in E7). Predicted gain is reported with the theoretical gamma and with gamma_eff (fitted
  from the simulated first-crossing delay against log(1/alpha)); the OLS slope of realised on predicted gain
  is `ols_slope_realised_on_predicted_gamma` (not a ratio).
- E8: cells use an equal split over years for uniform and risk-weighted mix; delta = 1 (undiscounted).
  Renewal after detection restarts the monitor; the restart block draws its mass from the fleet reserve.
  Replanning redistributes only the pending mass; slack from the re-solve returns to the reserve.

## Revision v5 choices and deviations (time, proximity and betting baselines)

- Names: `spending_mix(zeta)` is renamed `risk_weighted_mix(zeta)` everywhere (code, JSON keys, tables). It is the
  static risk-weighted split of section 8.1, not a time or graph allowance. The paper text (`paper/*.tex`) is not
  edited here and still says "spending mix" in places.
- Proximity allowance (`spertus_adaptive`, E8). Gamma follows Spertus et al. (2026, Sec. 6.1) with zeta = 0.8,
  xi = 1, unit edges within a class and no edges between classes. The active set A is the assets with a true
  detection earlier in the same calendar year (year-to-date). The alternative "since the last renewal" is almost
  always empty here, because a detection repairs and renews the asset at once. Assets in A get no attention for
  the rest of that year. The fleet block budget of each component start (A_plan/5 times the within-year block
  weight, as in `uniform`) is divided over assets by gamma, evaluated before the start (predictable). Restart draws
  use the plan mass of the block, as for the other policies, so the fleet reserve argument and the ledger apply.
- Spending over years (`spend_rho0.5`, `spend_rho1`, `spend_rho3`): f(y) = A_plan (y/5)^rho, year budget f(y+1) - f(y),
  split uniformly over assets, then the within-year block weights. `spend_rho1` equals `uniform` and is kept as a
  check: its results must coincide with `uniform` (identical plan, identical common random numbers).
  Alpha-investing is not implemented: it controls mFDR, a different error criterion from the per-fleet expected
  false alarms used here. The rho = 3 shape is only O'Brien-Fleming-like.
- aGRAPA (revision v5 monitor). Each start-time component uses its own predictable bet
  lam = clip((m - mu)/(v + (m - mu)^2), 0, 0.9/mu), with one pseudo-observation at the null mean (m = mu, v = mu(1-mu)/4
  at the start). Components are mixed with the same weights 1/((k+1)(k+2)), so Ville's bound and the restart chain
  are unchanged. In `--agrapa` runs the Theorem 1 inputs use the realised aGRAPA growth rate per class
  (`class_gamma_agrapa`: second half of a 1000-epoch path, 4000 paths), not the grid growth rate. The Lemma 2 cost
  bound is derived for the grid mixture only, so `model_J_bound` is not reported for aGRAPA.
- Best fixed-sample window (`fixed_sample_weights_best`). The n0 sweep runs over {10, 20, 30, 60, 90} at A = 1 on the
  same 1000 fleets as E2. The lowest mean total cost is chosen, which favours this comparator (oracle tuning on the
  evaluation fleets). The same selection is repeated under aGRAPA. The nominal n0 = 90 policy stays in the JSON.
- E8 policy list and outputs: `results/e8_adaptive.json` has all policies at A in {0.1, 0.25, 1}, with paired
  differences versus uniform and versus `spertus_adaptive` (95% intervals and share of fleets cheaper).
  `results/e8_agrapa.json` has A = 1 under aGRAPA. The figure `fig_e8_adaptive.pdf` is the grid run.
