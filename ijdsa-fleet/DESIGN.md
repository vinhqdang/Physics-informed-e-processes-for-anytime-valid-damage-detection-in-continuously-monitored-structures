# IJDSA application paper: design (draft v2, December 2026)

Target: International Journal of Data Science and Analytics, "Applications" collection, Application paper.
Format: Springer Nature LaTeX template, [iicol], numbered citations, abstract 150-250 words, 4-6 keywords,
"Statements and Declarations", figures Fig1.eps ... (84 mm wide), no subfolders in the source.

## 1. Gap (from literature/A_anytime_valid_applications.md and literature/B_datasets.md)

1. No e-process / anytime-valid monitor has been applied to a real fleet of physical assets; real-data
   applications are software canaries, e-scooter traces, forecast calibration, ML monitoring, wastewater.
2. No real-data test of splitting a fleet-level false-alarm budget across heterogeneous groups
   (Spertus et al. 2026 use 13 public-health sites and a heuristic split).
3. Hard-drive failure-prediction work reports per-day precision/recall/AUC or a detection rate at a
   fixed false-alarm rate (Hughes et al. 2002, Murray et al. 2005); none controls the probability that a
   healthy drive is ever flagged over an open-ended service life, and none checks the realised
   false-alarm rate per drive model against a nominal level under drift.
4. No allocation method handles a fleet with arrivals and retirements.
5. Closest (unverified, deposit only): Promjiraprawat et al. 2026, Learn-then-Test calibration of
   alarm episodes per machine-month on three fleets incl. Backblaze (fixed horizon, no allocation).

## 2. Research questions

- RQ1 (validity on real data): does an e-process monitor with a per-drive level alpha keep the realised
  proportion of healthy drives that are ever flagged below alpha, per drive model, over two years of
  prospective monitoring with model turnover and drift?
- RQ2 (value of allocation): does splitting a fleet budget across drive models by the water-filling rule
  (failure rate, detectability, cost) lower cost relative to the uniform split, on drives not used to
  estimate the inputs? How much of the gain survives estimation error (shrinkage towards uniform)?
- RQ3 (comparison with practice): how do horizon-calibrated rules (fixed-threshold SMART rules,
  a gradient-boosting classifier and a Learn-then-Test style calibration, each tuned to the same budget
  on the calibration year) behave when monitoring continues beyond the calibration horizon?
- RQ4 (open fleet): with drives entering every quarter, does a quarterly re-solve from a budget reserve
  keep the fleet guarantee and the cost advantage?

## 3. Data

Backblaze Drive Stats, 2023 Q1 - 2025 Q4 (about 12 GB zipped), processed quarter by quarter; raw ZIPs
are not redistributed (download script + derived per-drive tables only; cite Backblaze as source).
Columns: date, serial_number, model, capacity_bytes, failure, smart_5_raw, smart_187_raw, smart_188_raw,
smart_197_raw, smart_198_raw, smart_9_raw (power-on hours), smart_194_raw (temperature), smart_199_raw.
Groups: drive models with at least ~1,000 drives (about 20-30 models).

Time-ordered split:
- Calibration (2023): per-model null mean of the score (upper confidence bound from drives healthy
  through the whole study), detectability (log-wealth growth before failure), failure rate.
- Monitoring (2024-2025): prospective; validity measured on drives that did not fail by the end of
  2025 (healthy population), detection on failures.

Known issues to state: failure = removal from service, including proactive pulls triggered by SMART
5/187/197/198, so part of the detection re-finds Backblaze's own policy (we report lead time before the
recorded failure, and a variant without these attributes); survivorship (drives enter aged); missing
days; vendor-specific SMART semantics.

## 4. Method

- Score per drive-day: X_t = min(1, sum_k w_k * Delta_k / c), Delta_k = increase of critical raw counter
  k since the last reported day (bounded, mostly zero for healthy drives).
- Null: E[X_t | past] <= mu_m for a healthy drive of model m; mu_m from the calibration year with an
  upper confidence bound.
- Monitor: start-time mixture betting e-process (as in the AMMS paper), alarm at 1/alpha_i.
- Allocation: water-filling over models with weights n_m, a_m = cD_m pi_m / gamma_m; costs illustrative
  (cF = unnecessary pull/inspection, cD per day of an undetected failing drive), sensitivity analysis.
- Open fleet: quarterly re-solve for arriving drives from the uncommitted reserve (AMMS Proposition on
  the reserve supermartingale).

## 5. Comparators

uniform split; risk-proportional; shrunk optimum; fixed SMART threshold rule (any critical counter > 0,
Backblaze-style); per-day threshold calibrated to the budget on 2023 (Bonferroni over 365 days);
gradient boosting (daily classifier, threshold set to the budget on 2023); Learn-then-Test style
fixed-horizon calibration. CUSUM only if needed, in an appendix.

## 6. Metrics

per-model and fleet: proportion of healthy drives ever flagged (vs alpha), false alarms per 1,000
drive-years, detection rate of failures, lead time before recorded failure (median, IQR), cost; paired
bootstrap over drives for differences between policies.

## 7. Risks

- Score too weak for some models (few counter increments before failure) -> report detection by model.
- Label leakage -> variant without 5/187/197/198.
- Heavy processing -> quarter-by-quarter streaming, keep only needed columns (parquet).


## v2 changes (after the first real-data runs)

Finding from v1: a monitor with a model-level null mean mu_m (calibrated on the first year)
flags 2.0-3.2% of "healthy" Backblaze drives whatever alpha is (0.0001-0.2), and 0.3-0.9% of
Alibaba SSDs. The flagged drives have sustained counter growth (median 11 event days in
monitoring); 36% of drives with counter events in the calibration year are flagged. The pooled
null is wrong for a heterogeneous fleet, and the failure label misses degrading drives that are
kept in service.

Method (v2): per-drive exchangeability null. Under H0 the daily scores of one drive are
exchangeable (any drive-specific, possibly random, rate). Conservative conformal p-values
p_t = #{s<=t: X_s >= X_t}/(t+1) (p = 1 on zero days); predictable step calibrators
f_t(p) = 1 - delta_t + delta_t 1{p <= c_t}/c_t with c_t = (k_t+1)/(t+1), delta_t = min(rho c_t, 0.9)
(k_t = past events), mixture over rho in {1,...,300} and over start times every 90 observed days.
Validity: f_t non-increasing with integral one and predictable, so the product is dominated by a
test martingale of smoothed conformal p-values (Ville). Ranks use the drive's whole history; bets
start at the first monitoring day. Zero-day factors are deterministic, so computation is
event-driven. The calibration year is used only for the allocation inputs (pi_m, detectability).
Variants reported: pooled (v1), ctm (fixed step-calibrator grid), ctmr (adaptive, main).

Fleets: Backblaze HDD 2023-2025 (main; follow-up 2026 Q1-Q3), Alibaba SSD 2018-2019 (6 models,
475k drives, 16.3k failures; validity showcase, weak SMART precursors), SCANIA Component X
(scope test). CARE to Compare dropped: Zenodo refused downloads from the compute environment.

Comparators (RQ3): SMART first-increment rule; XGBoost daily classifier (Li et al. 2025 style) with
(i) quantile threshold and (ii) Learn-then-Test threshold (Angelopoulos et al. 2025), both
calibrated on one-year horizon and frozen for two years; fixed-grid conformal test martingale
(ctm, close to Vovk-style CTMs / Shaer et al. 2026); pooled-null e-process (v1).

Follow-up (RQ1b): drives flagged but not failed by 2025 are followed in 2026 Q1-Q3: relative risk
of failure (flagged vs unflagged) and false-alarm rate excluding flagged drives that fail later.

## v3: SCANIA scope test (code/exp_scania.py)

Trucks split 40/20/40 (train/calibration/monitor). XGBoost score P(repair within 48 units) on
readout-to-readout rates and histogram shares; per-vehicle ctmt monitor (burn-in 10, R = 10 readouts)
versus quantile/LTT thresholds on calibration trucks' max score over the full study or up to t = 100.
Result: per-vehicle monitor FA 24% at alpha = 0.01 (age-ranked score 14%); shuffled control 0.22%, so
the excess comes from serial dependence (median lag-1 autocorrelation 0.28). Matched-horizon thresholds
valid, short-horizon ones exceed the level about fivefold. CARE to Compare not added: Zenodo refused
downloads from the compute environment.
