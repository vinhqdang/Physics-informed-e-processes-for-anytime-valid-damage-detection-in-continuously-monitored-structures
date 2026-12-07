# amms-budget: allocating lifetime false-alarm budgets in anytime-valid condition monitoring

Code, tests and outputs for the optimisation and fleet experiments in `DESIGN.md` (sections 2 to 5,
with the revisions of section 7). Python 3 with numpy, scipy and matplotlib only. All random
generators are seeded.

## Layout

| Path | Contents |
|---|---|
| `code/eproc.py` | Betting e-process for bounded scores. Single-start and start-time (R-spaced components, weights 1/((k+1)(k+2))) monitors, first-crossing and restart alarm functions, `kappa` and `kappa_restart`, `eta_null`, `growth_rate`, `mu0`, `bet_grid`. |
| `code/alloc.py` | Theorem 1 solver `solve_allocation`, `total_cost`, `objective`, `kl_gain` (Prop. 1), `restart_schedule` (Prop. 3), `harmonic`, `equal`. |
| `code/fleet.py` | Synthetic fleet (4 classes x 15 assets), class parameters (including the section 7.3 emission parameters), class table (gamma, kappa, eta, KL), Shewhart and CUSUM detectors, horizon-calibrated CUSUM table, detection metrics. |
| `code/exp_delay.py` | E1: delay of the start-time monitor versus the Lemma 2 bound; deficit effect (warm-up before the fault) for single-start and start-time monitors. |
| `code/exp_fleet.py` | E2: eight detector and allocation policies on common fleets (1000 replications); bi-objective money/CO2 frontier; E3 robustness for the e-process and CUSUM Theorem 1 allocations. |
| `code/exp_advisory.py` | E4: advisory tier (Proposition 2), first-crossing semantics on the start-time monitor. |
| `code/exp_restart.py` | E5: budgets over re-commissioning cycles (Proposition 3). |
| `code/cmapss_case.py` | E6: NASA C-MAPSS FD001 and FD003 case study (c = 6, start-time monitor). Sensor signs are chosen from estimation engines only; the delay model is calibrated on the evaluation window definition; `--download` fetches both training files. |
| `code/common.py` | Paths, JSON writer, figure style (vector PDF, 7 in wide, fonts at least 8 pt, Type 42 fonts). |
| `code/run_all.py` | Runs the tests and every experiment in order; writes `results/run_all_log.json`. |
| `tests/test_alloc.py` | Allocation tests: SLSQP comparison on 20 random instances, KKT conditions, Proposition 1 identity, slack budget; Proposition 3 closed form alpha_k = delta^k a/(delta^k cF + nu) and geometric behaviour when cF << nu; equal split at delta = 1. |
| `tests/test_eproc.py` | E-process tests: closed-form `mu0`; first crossings against brute force; start-time closed form against the direct component sum; restart chain against a sequential simulation; two-sided null bands for the single-start and start-time monitors (rate within 3 pooled SEs of a brute-force reference, Ville bound, and a lower bound so a non-alarming monitor fails); `kappa_restart` terms individually (E[log 1/pi_{k*}] by direct enumeration and Monte Carlo, the eta R/2 deficit, deterministic-start branch). |
| `tests/test_fleet.py` | Hand-made checks of `detection_metrics`: false alarm before fault, detection, censoring at H - f, restart after an alarm, money/CO2/total formulas. |
| `results/*.json` | `e1_delay`, `e2_fleet`, `e3_robust`, `e4_advisory`, `e5_restart`, `e6_cmapss`, `run_all_log`. |
| `figures/*.pdf` | `fig_e1_delay`, `fig_e2_cost_fa`, `fig_e2_pareto`, `fig_e4_advisory`, `fig_e5_restart`, `fig_e6_cmapss`. |
| `data/` | Downloaded C-MAPSS files (`train_FD001.txt`, `train_FD003.txt`). Git-ignored by the repository `.gitignore`; not redistributed. |

## Commands

Run from any directory; paths are resolved relative to this folder.

```
python tests/test_alloc.py              # allocation tests (also runnable with pytest)
python tests/test_eproc.py              # e-process tests
python code/cmapss_case.py --download   # fetch train_FD001.txt and train_FD003.txt into data/
python code/exp_delay.py                # E1
python code/exp_fleet.py                # E2 (comparators, frontier) and E3
python code/exp_advisory.py             # E4
python code/exp_restart.py              # E5
python code/cmapss_case.py              # E6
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
- E2 comparators: detector-agnostic allocation uses Theorem 1 with the e-process gamma for the
  e-process family and with `KL = Delta^2/2` for the CUSUM family. The horizon CUSUM thresholds are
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
  20 perturbation draws each, for both families: the e-process (gamma, pi, cD misestimated) and the
  CUSUM Theorem 1 allocation (Delta, pi, cD misestimated; KL = Delta^2/2).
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
