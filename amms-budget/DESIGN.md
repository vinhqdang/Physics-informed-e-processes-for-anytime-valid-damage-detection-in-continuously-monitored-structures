# Design: optimal allocation of lifetime false-alarm budgets for anytime-valid condition monitoring

Target: American Journal of Mathematical and Management Sciences (Taylor & Francis), special issue
"Mathematical Modeling and Optimization for Sustainable Operations in the Era of Industry 5.0"
(deadline 30 June 2027).

Working title: **Allocating lifetime false-alarm budgets in anytime-valid condition monitoring:
a convex optimisation model for sustainable and human-centric maintenance operations**

## 1. Relation to the earlier paper (to avoid duplicate publication)

The earlier paper (PHASE, under review at AISBE) builds one monitor for one structure: a
physics-derived damage cone, a betting e-process, and its calibration. It does not decide
*how much* false-alarm budget each asset, each operator tier or each re-commissioning cycle
should receive. This paper is a decision layer above any e-process monitor. It uses a generic
bounded score (no physics cone, no structural model), its contributions are the optimisation
model, its closed-form solution and the fleet-level evaluation, and its case study is an
industrial data set (NASA C-MAPSS turbofan degradation) rather than bridges. The earlier
paper is cited for the single-asset monitor and the delay bound, which is re-stated (with a
short proof) so that this paper is self-contained.

## 2. Setting

A fleet of N assets (pumps, motors, compressors, conveyors, engines) is monitored at epochs
t = 1, 2, .... Each asset i produces a bounded score X_{i,t} in [0, 1]. Under the healthy
null, E[X_{i,t} | F_{t-1}] <= mu_i (design constant plus allowance). After an unknown fault
time tau_i the conditional mean rises.

Asset monitor: mixture betting e-process
W_{i,t} = |Lambda|^{-1} sum_{lambda in Lambda} prod_{s<=t} (1 + lambda (X_{i,s} - mu_i)),
alarm at T_i = inf{t : W_{i,t} >= 1/alpha_i}. Ville: P_null(T_i < inf) <= alpha_i.

Optional advisory tier (human-centric): a lower evidence level w_i < 1/alpha_i triggers a
cheap remote review by an operator, not a field inspection. Ville: P_null(ever reach w_i)
<= 1/w_i.

## 3. Results to state and prove

**Lemma 1 (fleet budget).** Under the nulls, E[number of healthy assets that ever false-alarm]
<= sum_i alpha_i and P(any) <= sum_i alpha_i, for arbitrary dependence between assets.
(Linearity of expectation + Ville; union bound.)

**Lemma 2 (delay bound).** If after tau_i the component with bet lambda has conditional log-growth
at least gamma_i > 0, then E[(T_i - tau_i)^+ | F_tau] <= (log(1/alpha_i) + kappa_i)/gamma_i,
kappa_i = log|Lambda| + B_i + deficit. (Optional stopping on bounded stopping times; cite
PHASE paper, give proof in appendix.) Write D_i(alpha) = (log(1/alpha) + kappa_i)/gamma_i.

**Cost model (per asset, planning horizon).**
J_i(alpha_i) = cF_i * alpha_i + cD_i * pi_i * D_i(alpha_i)
- pi_i: probability the fault occurs within the horizon (Weibull reliability model).
- cF_i: cost of one false field inspection = money + rho * CO2_F (rho = carbon price).
- cD_i: cost per epoch of undetected degradation = repair-cost escalation + extra energy
  (kWh/epoch x grid factor x rho) + production risk.
J_i is an upper bound on expected cost (both terms use the guaranteed bounds), so the
programme is a robust (conservative) design.
Write a_i = cD_i * pi_i / gamma_i (the "evidence weight").

**Theorem 1 (box-constrained budget allocation).**
P1: min sum_i J_i(alpha_i) s.t. sum_i alpha_i <= A, l_i <= alpha_i <= h_i (0 < l_i < h_i < 1).
P1 is strictly convex. Its unique solution is
alpha_i* = clip(a_i / (cF_i + nu*), l_i, h_i),
where nu* = 0 if sum_i clip(a_i/cF_i, l_i, h_i) <= A, else nu* > 0 is the unique root of
g(nu) = sum_i clip(a_i/(cF_i + nu), l_i, h_i) = A (g is continuous and non-increasing;
strictly decreasing where some coordinate is interior). Computable by bisection or exactly by
sorting breakpoints in O(N log N). Proof: KKT; d/d alpha of J_i = cF_i - a_i/alpha; strict
convexity of -log.
Feasibility requires sum l_i <= A.

**Corollary 1 (no budget, or slack budget).** alpha_i* = a_i/cF_i: the alarm threshold
log(1/alpha*) = log(gamma_i cF_i / (cD_i pi_i)) is a price of evidence.

**Proposition 1 (value of optimal allocation = weighted KL divergence).** If cF_i = c for all
i, the budget binds and no box constraint binds, then
J(uniform alpha_i = A/N) - J(alpha*) = S * KL(p || u),
S = sum a_i, p_i = a_i/S, u_i = 1/N. The gain is zero iff all a_i are equal and grows with
heterogeneity. (Direct substitution: alpha_i* = A p_i.) General case: numerical.

**Proposition 2 (human-centric advisory tier).** With u_i = 1/w_i, review cost cR_i per
advisory and soft-mitigation value cE_i per epoch earlier, the advisory design
min sum_i cR_i u_i + cE_i pi_i (log(1/u_i) + kappa_i)/gamma_i s.t. sum u_i <= H (operator
capacity: expected false advisories over the horizon), alpha_i <= u_i <= 1
is an instance of P1 and is solved by Theorem 1. Ville guarantees the false-advisory workload
bound for any dependence.

**Proposition 3 (budget over re-commissioning cycles).** An asset re-commissioned at the start
of cycles k = 0..K-1 (after maintenance), lifetime budget alpha_tot = sum_k alpha_k, discount
factor delta in (0,1], per-cycle cost delta^k (cF alpha_k + a log(1/alpha_k)):
alpha_k* = delta^k a/(delta^k cF + nu*). If cF << nu*, alpha_k* is approximately geometric,
proportional to delta^k; if delta = 1, alpha_k* = alpha_tot/K (equal shares). For K -> inf
with delta < 1 the solution exists (the series converges); with delta = 1 no positive
summable sequence has finite cost. Compare with the harmonic rule 6 alpha/(pi^2 k^2).

**Proposition 4 (carbon-cost Pareto frontier).** With money and CO2 both of the form of J,
every point of the (money, CO2) Pareto frontier of the allocation problem is obtained by the
weighted sum with some carbon price rho >= 0 (convexity), so sweeping rho traces the frontier;
an epsilon-constraint on total CO2 is equivalent to a particular rho.

## 4. Estimating the inputs

- gamma_i: max over the bet grid of E_post[log(1 + lambda (X - mu_i))], estimated by Monte
  Carlo from post-fault scores (digital twin, or historical failures; in the case study, from
  training engines).
- pi_i: Weibull CDF over the horizon, class-specific shape/scale.
- kappa_i: log|Lambda| + B (deficit ignored; stated).
- Validate empirically that realised mean delay is approximately linear in log(1/alpha) with
  slope close to 1/gamma (E1).

## 5. Experiments

Scores: healthy Z ~ N(0,1); post-fault Z ~ N(Delta_i, 1) (abrupt) or ramp; X = min(Z^+/c, 1),
c = 3; mu_0 = E[min(Z^+/c,1)] exact by numerical integration. Bet grid: 12 values
geometrically spaced in [0.05, 0.9/mu_0]. Daily epochs.

- **E1 Delay model.** Delta in {0.5, 0.75, 1.0, 1.5}, alpha in {1e-1 ... 1e-4}, 2,000 runs
  each. Fit mean delay vs log(1/alpha): report slope vs 1/gamma and the bound vs realised.
- **E2 Fleet allocation.** N = 60 assets in 4 classes (pump, motor, compressor, conveyor) with
  class-specific Weibull (pi over 5 years), shift Delta, costs (money, CO2). Fleet budget A =
  1 expected false inspection over 5 years (and sweep A in {0.25, 0.5, 1, 2, 4}). Policies:
  uniform (A/N), pi-proportional, cost-proportional, optimal (Theorem 1); plus current practice:
  per-asset Shewhart chart and CUSUM each calibrated so that P(false alarm within 1 year) =
  A/N (they then exceed it over 5 years). 1,000 fleet replications, horizon 5 years (1,825
  epochs). Report: realised false alarms (fleet total, mean and 95% interval), detection rate,
  mean delay, total cost, CO2, and gain predicted by Proposition 1 vs realised.
- **E3 Robustness.** Inputs gamma_i, pi_i, cD_i misestimated by lognormal factors with sigma in
  {0.25, 0.5, 1.0}; regret of the plug-in optimal allocation vs uniform.
- **E4 Advisory tier.** Operator capacity H in {1, 2, 5, 10, 20} expected false advisories over
  5 years; lead time of advisory over alarm; realised false-advisory counts vs Ville bound.
- **E5 Re-commissioning schedule.** K = 10 cycles, delta in {1, 0.95, 0.9, 0.8}: optimal vs
  equal vs harmonic vs Bonferroni; total discounted cost.
- **E6 Case study, C-MAPSS FD001** (NASA, 100 run-to-failure engines). Health score from the
  sensors that trend with degradation; per-engine baseline from the first 30 cycles; assumed
  healthy region RUL > 150 (alarm there = false alarm, relative to that assumption; stated as
  an assumption). Engines 1-50 estimate gamma (and Delta), engines 51-100 evaluate. Three
  criticality classes with illustrative costs. Report delay-vs-log(1/alpha) on real data and
  the allocation comparison. Data are downloaded by script, not redistributed.

## 6. Paper outline (T&F article, ~8,000-10,000 words)

1. Introduction: Industry 5.0 (human-centric, sustainable, resilient), alarm fatigue,
   continuous monitoring makes per-test error control meaningless, gap: no rule for how to
   spend a lifetime false-alarm budget across a fleet, operators and time.
2. Background: SPC/CUSUM/ARL; anytime-valid inference (e-values, Ville); maintenance
   optimisation and condition-based maintenance; resource allocation (water-filling).
3. Model: monitoring, cost model with carbon, Lemmas 1-2.
4. Optimisation: Theorem 1, Corollary 1, Propositions 1-4, algorithm.
5. Numerical study: E1-E5.
6. Case study: C-MAPSS (E6).
7. Managerial implications: budget as a contract, operator capacity, re-commissioning
   policy, carbon pricing.
8. Limitations and conclusion.
Appendix: proofs, implementation details, parameters.

## 7. Revision v2 (after the first implementation run)

Findings of the first run and the design changes they require.

**7.1 Deficit.** A single e-process running from commissioning loses wealth during the healthy
period, so realised delays (about 100 days) far exceed the bound (19-49 days). Change the asset
monitor to the start-time mixture: a new component every R = 90 epochs with weights
pi_k = 1/((k+1)(k+2)); W^R = sum_k pi_k W^{(k)} keeps Ville's bound. Lemma 2 becomes
E[(T - tau)^+] <= (log(1/alpha) + kappa_i)/gamma_i with
kappa_i = log|Lambda| + B_i + E[log(1/pi_{k*})] + d_i, where k* is the last start before the fault
and d_i = eta_i * R/2 is the expected deficit of that component (eta_i = -E_null log(1+lambda(X-mu)) >= 0).
Key point for the paper: kappa_i does not enter the optimal allocation (it is additive and
independent of alpha), so Theorem 1 and Proposition 1 are unchanged; kappa only shifts the
predicted cost level.

**7.2 Detector-agnostic allocation.** For a CUSUM with threshold h over a known horizon H,
P(false alarm within H) is approximately H e^{-h} and the delay approximately h/KL, so with
alpha = H e^{-h}: delay is approximately (log(1/alpha) + log H)/KL, the same form as Lemma 2
(gamma = KL, kappa = log H). Theorem 1 therefore allocates thresholds for horizon-calibrated
CUSUM too (an approximation, not a guarantee). Comparators in E2:
(a) current practice: Shewhart and CUSUM calibrated per asset for one year at A/N (they exceed
the 5-year budget), (b) horizon-calibrated oracle CUSUM: uniform A/N over the full 5 years
(Monte Carlo calibration), (c) CUSUM with Theorem-1 allocation (thresholds by Monte Carlo for
each allocated alpha), (d) e-process uniform, (e) e-process optimal. The e-process keeps its
guarantee beyond any horizon; CUSUM needs the horizon and the healthy distribution. Report
both honestly.

**7.3 Carbon.** With carbon priced at 0.1 USD/kg the carbon terms are negligible. Present the
sustainability trade-off as a bi-objective problem: money objective M(alpha) and emissions
objective E(alpha), both of the J-form. Frontier by the normalised weighted sum
c(w) = (1-w) M/M0 + w E/E0, w in [0,1] (M0, E0 = values at the uniform allocation); by
Proposition 4 this traces the whole frontier. Use emission parameters that make the trade-off
visible but defensible: mobilisation emissions 150-600 kg (vehicle and lift equipment),
degradation energy penalty 20-300 kWh/day (degraded compressors and pumps are energy-heavy),
grid 0.5 kg/kWh. Report the frontier and the implied carbon price at each w.

**7.4 C-MAPSS.** Use FD001 and FD003 (two fault modes; 100 + 100 engines) to give real
heterogeneity in gamma. Score scale c = 6 to avoid saturation. Start-time mixture monitor.
"Early alarm" = alarm with RUL > 150 relative to that assumed healthy region, with sensitivity
at RUL > 125 and RUL > 200. Half the engines of each subset estimate gamma per fault mode; the
other half evaluate. Report delay versus log(1/alpha) (slope vs 1/gamma) and the allocation
comparison; state plainly if the gain is small.

**7.5 Revision v3 (after independent review).** Clarifications and corrections that do not change
the model:
- Unstarted components are not counted: W^R_t sums only components started by epoch t, so the weight
  sum_{k > floor(t/R)} pi_k of not-yet-started components is dropped. This is conservative; the
  Ville bound still holds.
- Lemma 2 for the start-time monitor: kappa = log|Lambda| + B + E[log(1/pi_{k*})] + deficit, where for
  a fixed fault epoch m the deficit is eta (m - k* R) with k* = floor(m/R); for uniform fault times
  the deficit is eta R/2 (as in 7.1).
- The horizon CUSUM table extrapolation below alpha = 1e-4 is reported as the measured fraction of
  allocated alphas that falls below the grid (not assumed to be negligible).
- C-MAPSS: sensor set and signs use estimation engines only; the delay model (gamma_eff, kappa_eff) is
  fitted on the evaluation window definition, and the theoretical gamma/kappa are reported alongside.
- E3 covers the CUSUM Theorem 1 allocation as well as the e-process allocation.

## 8. Revision v4 (after the literature review, December 2026)

See `literature/SYNTHESIS_AND_GAP.md`. The headline comparison is no longer CUSUM. Changes:

**8.1 Comparators (all PFA-valid splits of the same fleet budget A, same start-time e-process
monitor, common random numbers).**
- `uniform`: alpha_i = A/N (e-Bonferroni; Dandapanthula & Ramdas 2025).
- `spending_mix(zeta)`: Spertus et al. (2026)-type allowance with risk weights and no graph:
  alpha_i = A[(1-zeta)/N + zeta * pi_i / sum pi], zeta in {0.5, 0.8} (their simulations use 0.8).
- `fixed_sample_weights`: Roeder-Wasserman / Dobriban-type optimal weights transplanted to
  monitoring: maximise sum_i pi_i * Phi(sqrt(n0) Delta_i - z_{1-alpha_i}) s.t. sum alpha_i = A,
  n0 = 90 epochs (nominal window), solved numerically.
- `risk_prop` (alpha proportional to pi_i) and `cost_prop` (proportional to cD_i pi_i).
- `optimal`: Theorem 1. `optimal_shrunk(tau)`: (1-tau) alpha* + tau A/N, tau in {0.25, 0.5}.
- CUSUM/Shewhart move to an appendix experiment (horizon-calibrated charts lose control beyond the
  calibration horizon); not in the headline tables.

**8.2 Joint asset x time schedule (link to spending schedules).** Split the lifetime budget over
cells (asset i, year y): component started at the beginning of year y for asset i receives
alpha_{iy}; validity holds because each cell's component contributes at most alpha_{iy} (a joint
spending schedule in the sense of Spertus et al., Def. 2). Optimal static schedule = Theorem 1 over
cells with a_{iy} = cD_i * pi_{iy} / gamma_i (pi_{iy} = probability the fault starts in year y,
Weibull) and discount delta^y. Adaptive variant `optimal_adaptive`: at the start of each year
re-solve Theorem 1 over the future cells with the unspent budget A - sum of past cells, using
conditional fault probabilities given the observed history (an asset detected and repaired is
renewed: its hazard restarts at age 0). Predictable, hence valid.

**8.3 New experiments.**
- E7 heterogeneity: a_i = abar * exp(s * eps_i), eps_i ~ N(0,1), s in {0, 0.25, 0.5, 1, 1.5, 2};
  realised gain of optimal over uniform vs S x KL(p||u); gain in % of cost. Shows when optimisation
  pays off.
- E8 adaptive: static optimal vs optimal_adaptive vs uniform vs spending_mix over 5 years with
  renewals.
- E3 extended: robustness of optimal vs optimal_shrunk vs spending_mix under misestimation.
- E6 C-MAPSS: rerun with the new comparator set.
