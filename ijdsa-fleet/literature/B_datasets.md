# B. Candidate datasets for an anytime-valid fleet false-alarm budget study

Status: literature and dataset review as of 14 December 2026, for an IJDSA "Applications" paper.
Method context: e-process monitors that bound P(ever alarm | healthy asset) ≤ α_i, with a fleet budget Σ α_i ≤ A split across heterogeneous groups by water-filling (see `amms-budget/paper/main.tex`, abstract and Sec. 3).

How items were checked. Dataset facts come from the dataset pages themselves: the Backblaze Drive Stats page, Backblaze blog posts read through a fetch tool, the Backblaze schema CSV, the UCI API JSON and page for id 791, and the Europe PMC full text of the MetroPT Scientific Data paper. Bibliographic data (title, authors, year, venue, volume/pages, DOI) were checked against OpenAlex. arXiv ids were checked against the arXiv API. Citation counts are OpenAlex counts on 14 Dec 2026 and are only approximate.

Flags used below:
- **[BB-abs]**: OpenAlex's abstract index confirms the paper uses Backblaze data.
- **[BB-ft?]**: the abstract does not name the dataset. The paper is widely reported to use Backblaze data, but the full text was not checked here. Confirm before citing it as a Backblaze study.
- **UNVERIFIED**: I could not confirm the item.

---

## 1. Backblaze Drive Stats (hard drives)

### 1.1 Licence, attribution, redistribution

Source: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data, fetched 14 Dec 2026. Quoted verbatim:

> "The Drive Stats dataset is open source and available for you to download below, all we ask is is the following:
> Cite Backblaze as the source if you use the data,
> Accept that you are solely responsible for how you use the data,
> You may sell derivative works based on the data, but
> You can not sell the data itself to anyone; it is free."

What this means for the paper:
- The terms are custom. There is no standard licence (CC or ODbL), and the page names none.
- Attribution to Backblaze is required. Cite the Drive Stats page and the specific quarters used.
- Redistribution is not explicitly addressed. The only restriction is "can not sell the data itself". Non-commercial redistribution of raw or derived files therefore looks allowed, but the page never says so.
- Recommended practice: do not re-host the raw ZIPs (about 35 GB). Publish a download script that lists the exact quarters, plus small derived tables (per-model drive-days, failures, e-process stopping times). This keeps the paper reproducible without depending on an unstated redistribution right.

### 1.2 Facts: size, time span, labels

- **Unit of record.** "Every day at Backblaze data center, we take a snapshot of each operational drive… The daily snapshot of one drive is one record or row of data." There is one CSV per day (`YYYY-MM-DD.csv`).
- **Time span.** April 2013 to Q2 2026 is online: annual ZIPs for 2013–2015, quarterly ZIPs from 2016 Q1 to 2026 Q2. Q3 2026 had not been posted when the page was fetched.
- **Schema** (file `Drive_Stats_Schema_Current.csv`, "Last Updated Q2 2024", 196 fields):
  - `date, serial_number, model, capacity_bytes, failure`
  - since Q2 2024: `datacenter, cluster_id, vault_id, pod_id, pod_slot_num, is_legacy_format`
  - `smart_N_normalized` and `smart_N_raw` pairs.
  - The page warns: "schema changes from quarter to quarter do occur, so you should always check for such changes each quarter".
- **Failure label.** `failure` is 0 or 1 and is set on a drive's last reported day.
  - Backblaze's own definition (Q3 2025 report, "Rethinking failure"): "A failure in Drive Stats occurs when a drive vanishes out of the reporting population" and "It is considered 'failed' until it shows up again."
  - Failures are cross-checked against human-curated tables and replacement tickets: "If the drive serial number is the primary serial number in a drive replacement Jira ticket then it has failed."
  - Proactive removals count as failures. Backblaze replaces drives when SMART 5/187/188/197/198 cross thresholds (see 1.5), so many "failures" are pulls triggered by those same SMART counters. This is label leakage for any SMART-based detector, and the paper must address it.
- **Scale.** All figures are as stated by Backblaze:
  - Q2 2026 snapshot: 354,415 drives, 31,553,350 drive-days, 1,498 failures, quarterly AFR 1.73%.
  - Year 2025: 115,638,676 drive-days, 4,317 failures, AFR 1.36%.
  - "Lifetime" box on the dataset page: 558,148,607 drive-days, 21,609 failures, AFR 1.41%. The lifetime table in the 2025 report uses a different model filter and gives 557,699,373 drive-days, 19,890 failures, 1.30%.
  - Amer & Long (arXiv:2611.27122) count 504,624 data drives with usable power-on ages, 99 drive models, 2.0 M drive-years and 31,881 recorded failures for Apr 2013 to Jun 2026.
- **AFR definition** (Backblaze convention): AFR = failures / (drive-days/365) × 100%.

**Heterogeneity across groups.** From Backblaze's "Drive Stats for 2025" annual table, which includes models with more than 250 drives and more than 50,000 drive-days. Values were transcribed from the published table image `Q4-2025-Drive-Stats-Annual-1024x952.png`.

| Mfr | Model | TB | Drives | Avg age (mo) | Drive-days | Failures | AFR 2025 |
|---|---|---|---|---|---|---|---|
| HGST | HMS5C4040BLE640 | 4 | 4,121 | 103.3 | 375,277 | 5 | 0.49% |
| HGST | HUH728080ALE600 | 8 | 1,084 | 90.4 | 389,340 | 38 | 3.56% |
| HGST | HUH721212ALE600 | 12 | 2,623 | 72.5 | 951,081 | 17 | 0.65% |
| HGST | HUH721212ALE604 | 12 | 13,656 | 53.5 | 4,853,717 | 358 | 2.69% |
| HGST | HUH721212ALN604 | 12 | 10,195 | 78.0 | 3,628,418 | 393 | 3.95% |
| Seagate | ST8000DM002 | 8 | 9,078 | 109.9 | 3,276,650 | 156 | 1.74% |
| Seagate | ST8000NM0055 | 8 | 13,533 | 98.6 | 4,870,236 | 291 | 2.18% |
| Seagate | ST10000NM0086 | 10 | 1,044 | 95.2 | 367,460 | 57 | 5.66% |
| Seagate | ST12000NM0007 | 12 | 1,038 | 72.9 | 366,658 | 55 | 5.48% |
| Seagate | ST12000NM0008 | 12 | 19,145 | 67.7 | 6,877,112 | 486 | 2.58% |
| Seagate | ST12000NM000J | 12 | 1,075 | 16.4 | 347,582 | 4 | 0.42% |
| Seagate | ST12000NM001G | 12 | 13,347 | 57.8 | 4,817,914 | 127 | 0.96% |
| Seagate | ST14000NM000J | 14 | 421 | 14.2 | 117,113 | 7 | 2.18% |
| Seagate | ST14000NM001G | 14 | 10,668 | 57.3 | 3,849,616 | 142 | 1.35% |
| Seagate | ST14000NM0138 | 14 | 1,322 | 59.6 | 467,111 | 68 | 5.31% |
| Seagate | ST16000NM001G | 16 | 34,563 | 38.6 | 12,381,689 | 182 | 0.54% |
| Seagate | ST16000NM002J | 16 | 466 | 35.9 | 168,586 | 1 | 0.22% |
| Seagate | ST24000NM002H | 24 | 8,549 | 7.6 | 1,941,010 | 146 | 2.75% |
| Toshiba | MG07ACA14TA | 14 | 37,705 | 61.2 | 13,654,728 | 432 | 1.15% |
| Toshiba | MG07ACA14TEY | 14 | 1,015 | 37.1 | 324,488 | 20 | 2.25% |
| Toshiba | MG08ACA16TA | 16 | 40,411 | 27.8 | 14,623,715 | 362 | 0.90% |
| Toshiba | MG08ACA16TE | 16 | 6,324 | 46.3 | 2,188,375 | 79 | 1.32% |
| Toshiba | MG08ACA16TEY | 16 | 5,197 | 47.5 | 1,843,841 | 318 | 6.30% |
| Toshiba | MG09ACA16TE | 16 | 357 | 6.0 | 63,327 | 3 | 1.73% |
| Toshiba | MG10ACA20TE | 20 | 18,083 | 10.1 | 4,909,379 | 80 | 0.59% |
| Toshiba | MG11ACA24TE | 24 | 4,806 | 2.6 | 374,087 | 7 | 0.68% |
| WDC | WUH721414ALE6L4 | 14 | 8,707 | 58.3 | 3,141,290 | 70 | 0.81% |
| WDC | WUH721816ALE6L0 | 16 | 3,029 | 47.5 | 1,092,886 | 59 | 1.97% |
| WDC | WUH721816ALE6L4 | 16 | 26,856 | 31.9 | 9,671,421 | 176 | 0.66% |
| WDC | WUH722222ALE6L4 | 22 | 44,577 | 13.6 | 13,612,879 | 177 | 0.47% |
| WDC | WUH722626ALE6L4 | 26 | 1,201 | 2.5 | 91,690 | 1 | 0.40% |
| | **Total (30 models)** | | 344,196* | | 115,638,676 | 4,317 | 1.36% |

\*The drive total of 344,196 is from the report text. The report says 349,462 drives were monitored in all.

Points that matter for the allocation study:
- 2025 AFR spans roughly 0.22% to 6.30% across models, a 29-fold range.
- Group sizes span about 360 to 44,600 drives.
- Mean ages span 2.5 to 110 months.
- Some groups are hit by episodic events. Toshiba MG08ACA16TEY reached a Q3 2025 AFR of 16.95%, which Backblaze traced to a firmware issue, per secondary press coverage of the Q3 2025 report; the primary figure is not re-checked here. HGST HUH728080ALE600 reached a Q4 2025 AFR of 10.29% (Backblaze 2025 report text).

These are exactly the "failure risk" heterogeneity and non-stationarity that the water-filling split, its shrinkage towards uniform, and the adaptive reserve are designed for.

Lifetime per-model AFRs (2025 report lifetime table, 28 models) range from 0.40% (HMS5C4040BLE640) to 5.81% (ST14000NM0138).

### 1.3 Annotated bibliography: Backblaze, 2015 to Dec 2026

Order is roughly chronological; the most cited and the most recent are marked.

1. **Botezatu, M.M., Giurgiu, I., Bogojeska, J., Wiesmann, D. (2016).** Predicting disk replacement towards reliable data centers. *Proc. 22nd ACM SIGKDD*, pp. 39–48. doi:10.1145/2939672.2939699. Cited ~203 (OpenAlex); the most cited Backblaze-era paper. [BB-ft?]
   - Data: >30,000 disks from two manufacturers over 17 months.
   - Method: statistical selection of SMART features, then classifiers.
   - Claim: predicts replacement 10–15 days ahead with "98% accuracy".
   - Evaluation is per disk, with a fixed look-ahead window.
   - No formal false-alarm guarantee.

2. **Aussel, N., Jaulin, S., Gandon, G., Petetin, Y., Fazli, E., Chabridon, S. (2017).** Predictive models of hard drive failures based on operational data. *IEEE ICMLA 2017*, pp. 619–625. doi:10.1109/ICMLA.2017.00-92. [BB-abs]
   - Data: Backblaze, one year, 47,000 drives, 81 models, 5 manufacturers, 5000:1 imbalance.
   - Methods: SVM, RF, GBT.
   - Results: 95% precision and 67% recall, computed per sample on about 12 M records with 2,586 failures.
   - An early statement that heterogeneity breaks older models.

3. **Shen, J., Wan, J., Lim, S.-J., Yu, L. (2018).** Random-forest-based failure prediction for hard disk drives. *Int. J. Distributed Sensor Networks* 14(11). doi:10.1177/1550147718806480. Cited ~100. [BB-ft?]
   - Part-voting random forest on two datasets totalling 64,193 drives.
   - Reports FDR/FAR-style metrics per drive. The metric details are from the full text and not re-checked here.

4. **Xiao, J., Xiong, Z., Wu, S., Yi, Y., Jin, H., Hu, K. (2018).** Disk failure prediction in data centers via online learning. *Proc. 47th ICPP*, pp. 1–10. doi:10.1145/3225058.3225106. Cited ~124. [BB-ft?]
   - Online random forests that address "model aging", i.e. drift of the SMART distribution over time.
   - Relevant to non-stationarity of the healthy-drive baseline. That non-stationarity can break e-processes calibrated on a fixed null.

5. **Kadekodi, S., Rashmi, K.V., Ganger, G.R. (2019).** Cluster storage systems gotta have HeART: improving storage efficiency by exploiting disk-reliability heterogeneity. *17th USENIX FAST*, pp. 345–358 (no DOI). Cited ~89. [BB-ft?]
   - Uses per-make/model AFR heterogeneity to tune redundancy per disk group.
   - This is the closest conceptual analogue to a per-group budget split, but it allocates redundancy, not alarm budget.
   - Follow-up: Kadekodi et al., "PACEMAKER" (arXiv:2103.08191, 2021) [BB-abs].

6. **Han, S., Lee, P.P.C., Shen, Z., He, C., Liu, Y., Huang, T. (2020).** Toward adaptive disk failure prediction via stream mining. *IEEE ICDCS 2020*, pp. 628–638. doi:10.1109/ICDCS47774.2020.00044. [BB-abs]
   - StreamDFP: online labelling and concept-drift-aware training.
   - Documents concept drift on several disk models in the Backblaze and Alibaba data.

7. **Zhang, J., Zhou, K., Huang, P., He, X., et al. (2020).** Minority disk failure prediction based on transfer learning in large data centers of heterogeneous disk systems. *IEEE TPDS* 31(9), 2155–2169. doi:10.1109/TPDS.2020.2985346. [BB-ft?]
   - Transfer learning from majority to minority (small-population) disk models.
   - Relevant because small groups have weak detectability. That is the "detectability" input of the budget split.

8. **Yang, Q., Jia, X., Li, X., Feng, J., Li, W., Lee, J. (2021; online 2020).** Evaluating feature selection and anomaly detection methods of hard drive failure prediction. *IEEE Trans. Reliability* 70(2), 749–760. doi:10.1109/TR.2020.2995724. [BB-ft?]
   - Argues that model-to-model variation makes per-model selection of features and detectors necessary.
   - Supports treating drive models as separate groups with separate detectability.

9. **Züfle, M., Krupitzer, C., Erhard, F., Grohmann, J., Kounev, S. (2020).** To fail or not to fail: predicting hard disk drive failure time windows. *MMB 2020*, LNCS, pp. 19–36. doi:10.1007/978-3-030-43024-5_2. [BB-ft?]
   - Predicts the time-to-failure window, i.e. lead-time classes, rather than a binary label.

10. **Cahyadi, Forshaw, M. (2021).** Hard disk failure prediction on highly imbalanced data using LSTM network. *IEEE BigData 2021*, pp. 3985–3991. doi:10.1109/BigData52589.2021.9671555. [BB-abs]
    - LSTM on common SMART attributes only, MCC 0.71.
    - Compares imbalance-mitigation strategies.

11. **Pinciroli, R., Yang, L., Alter, J., Smirni, E. (2023; online 2021).** Lifespan and failures of SSDs and HDDs: similarities, differences, and prediction models. *IEEE TDSC* 20(1), 256–272. doi:10.1109/TDSC.2021.3131571. arXiv:2012.12373. [BB-abs]
    - Data: 100,000 Backblaze HDDs over six years, compared with Google SSDs.
    - Young and old HDD failures look alike.

12. **Ircio, J., Lojo, A., Lozano, J.A., Mori, U. (2022).** A multivariate time series streaming classifier for predicting hard drive failures [Application Notes]. *IEEE Computational Intelligence Magazine* 17(1), 102–114. doi:10.1109/MCI.2021.3129962. [BB-abs]
    - Sliding-window streaming classification.
    - Stresses that the onset of malfunction is unlabelled: only the breakdown day is known. This bears directly on how detection delay is defined.

13. **Ferraro, A., Galli, A., Moscato, V., Sperlì, G. (2023; online 2022).** Evaluating eXplainable artificial intelligence tools for hard disk drive predictive maintenance. *Artificial Intelligence Review* 56(7), 7279–7314. doi:10.1007/s10462-022-10354-7. Cited ~66. [BB-abs]
    - XAI (e.g. SHAP/LIME) on HDD failure models.

14. **Oakley, J.L., Forshaw, M., Philipson, P., Wilson, K.J. (2024; online Dec 2023).** Examining the impact of critical attributes on hard drive failure times: multi-state models for left-truncated and right-censored semi-competing risks data. *Applied Stochastic Models in Business and Industry* 40(3). doi:10.1002/asmb.2829.
    - Listed by Backblaze's own research blog.
    - Explicitly handles left truncation, i.e. drives already in service before the observation window. This is the survivorship issue in 1.5.

15. **Ahmed, J., Green, R.C. II (2023).** Cost aware LSTM model for predicting hard disk drive failures based on extremely imbalanced S.M.A.R.T. sensors data. *Engineering Applications of AI* 127, 107339. doi:10.1016/j.engappai.2023.107339. [BB-abs]
    - Cost-sensitive loss.
    - Earlier companion: Ahmed & Green (2022), "Predicting severely imbalanced data disk drive failures with machine learning models", *Machine Learning with Applications*, doi:10.1016/j.mlwa.2022.100361 [BB-abs].

16. **Mohapatra, R., Coursey, A., Sengupta, S. (2023).** Large-scale end-of-life prediction of hard disks in distributed datacenters. *IEEE SMARTCOMP 2023*, pp. 261–266. doi:10.1109/SMARTCOMP58114.2023.00069. arXiv:2303.08955. [BB-abs]
    - Encoder-decoder LSTM for remaining useful life (RUL).
    - Related: Mohapatra & Sengupta, "TFBEST" (arXiv:2309.02641, 2023), a transformer RUL model with a "confidence margin" on Backblaze Seagate drives.
    - Earlier work from the same group: Basak, Sengupta, Dubey (2019), *IEEE SMARTCOMP*, pp. 208–216, doi:10.1109/SMARTCOMP.2019.00055 [BB-abs].

17. **Ahmed, J., Green, R.C. II (2025; online Oct 2024).** Leveraging survival analysis in cost-aware deepnet for efficient hard drive failure prediction. *Neural Computing and Applications* 37(2), 1089–1104. doi:10.1007/s00521-024-10479-6. [BB-abs]
    - 1D-CNN with weighted and focal losses, plus survival analysis.

18. **Siemroth, C., Park, Y. (2026).** Are there manufacturer differences in hard-drive reliability? *IEEE Trans. Cloud Computing* 14(2), 1015–1024. doi:10.1109/TCC.2026.3679404. arXiv:2606.29078. [BB-abs] Recent.
    - Duration regression.
    - After controlling for age, capacity, form factor and temperature, HGST's hazard is about 41% of Seagate's and WD's about 52%.
    - Direct, peer-reviewed evidence for the group-level risk heterogeneity that the allocation exploits.

19. **Amer, A., Long, D.D.E. (2026).** Drive failure and lifetime simulation in the Backblaze Drive Statistics corpus, 2013–2026. arXiv:2611.27122 (20 Nov 2026), preprint. [BB-abs] The most recent entry. Key numbers from the abstract:
    - Data: 504,624 drives, 99 models, 31,881 failures.
    - Model-level effects matter more than lifetime-shape choices.
    - 95% intervals for per-model-year failure counts cover only 44% of observed counts, rising to 92% once shared good and bad years are allowed.
    - A SMART warning raises one-year AUC from 0.64 to 0.73.
    - Boosted trees over-predict failures by 19–22%.
    - Implication: plug-in AFR inputs to the allocation can be badly misestimated, which supports the paper's shrinkage towards uniform.

20. **Lyu, Y., Rajbahadur, G.K., Lin, D., Chen, B., et al. (2021).** Towards a consistent interpretation of AIOps models. *ACM TOSEM*. doi:10.1145/3488269. arXiv:2202.02298. Cited ~57. [BB-abs]
    - Uses Backblaze as an AIOps benchmark, together with the follow-ups on model-update strategies (Lyu et al. 2024, *TOSEM*, doi:10.1145/3664599).
    - Shows time-aware (out-of-time) evaluation as a standard.

Pre-2015 and non-Backblaze background on evaluation conventions (all verified):
- **Hughes, G.F., Murray, J.F., Kreutz-Delgado, K., Elkan, C. (2002).** Improved disk-drive failure warnings. *IEEE Trans. Reliability*. doi:10.1109/TR.2002.802886.
- **Murray, J.F., Hughes, G.F., Kreutz-Delgado, K. (2005).** Machine learning methods for predicting failures in hard drives: a multiple-instance application. *JMLR* 6 (no DOI).
- These two set the per-drive convention: failure detection rate (FDR) at a fixed false-alarm rate (FAR), with FAR held around 0.1–1% of good drives. Rank-sum hypothesis tests are used there, but the error control is per test, not anytime-valid.
- **Li, J., Stones, R.J., Wang, G., et al. (2016).** Being accurate is not enough: new metrics for disk failure prediction. *IEEE SRDS*, pp. 71–80. doi:10.1109/SRDS.2016.019. Proposes migration and mismigration rates, i.e. costs of true and false alarms. The dataset was not checked.
- **Lu, S., Luo, B., Patel, T., Yao, Y., Tiwari, D., Shi, W. (2020).** Making disk failure predictions SMARTer! *USENIX FAST*, pp. 151–167. Uses a large production dataset, not Backblaze.

Grey literature found via OpenAlex. These are Zenodo, figshare and OSF deposits, not peer-reviewed papers. Their existence is confirmed; their content was NOT checked, so treat them as UNVERIFIED claims.
- **Promjiraprawat, K., Setsirichok, D., Wongseree, W. (2026).** Code and derived results deposits for a manuscript titled "False-alarm budgets in alarm episodes per machine-month: calibrating predictive-maintenance alarms with Learn-then-Test on three fleets" (Kelmarsh, Penmanshiel and Backblaze). figshare doi:10.6084/m9.figshare.35144509 and 10.6084/m9.figshare.35144518.
  - **This is the closest competitor found.** It calibrates a false-alarm budget per machine-month with Learn-then-Test (fixed-horizon risk control), on Backblaze among other fleets.
  - From the title, it does not appear to be anytime-valid or to allocate a budget across groups, but that could not be checked. The manuscript itself was not found (UNVERIFIED).
- Other 2026 Backblaze deposits on budgeted replacement and warning evaluation, e.g. doi:10.5281/zenodo.24321250 and 10.5281/zenodo.23648576. Content not checked.

### 1.4 Evaluation conventions in the Backblaze literature

- **Per-drive and per-sample metrics are both common, and they are not comparable.**
  - Per drive: FDR (share of failed drives flagged within a look-ahead window, often 7–30 days) and FAR (share of healthy drives ever flagged in the test period).
  - Per sample (drive-day): precision, recall, F1, MCC and AUC. These are inflated or deflated by how many pre-failure days are labelled positive.
- **Lead time** is reported as a fixed prediction window ("fail within N days"), as an RUL regression, or as time-window classes.
- **Splits.** Random splits leak future information. Time-ordered train and test splits and online or stream evaluation are now preferred (Xiao 2018; Han 2020; Lyu 2021/2024).
- **Group scope.** Most studies restrict to one or a few models, most often Seagate ST4000DM000 or ST12000NM0007. Few report results per model.
- **Gap.** No verified Backblaze paper uses sequential tests with a formal "ever false alarm" (anytime-valid) guarantee. None allocates a false-alarm budget across drive models.
  - Closest: classic FAR-at-fixed-level (Hughes/Murray), cost-sensitive learning (Ahmed & Green), per-group redundancy (Kadekodi HeART), and an UNVERIFIED 2026 Learn-then-Test deposit.
  - The arXiv query `all:backblaze` returned no e-process or anytime-valid work, nor did OpenAlex searches combining "e-process"/"anytime-valid" with "disk" or "hard drive".

### 1.5 Practical feasibility and data issues

- **Download size.** Summing the sizes listed on the page:
  - 2014 to 2026 Q2: about 35 GB zipped, about 258 GB of CSV. 2013 adds 81 MB zipped.
  - 2023–2025 (12 quarters): about 12.2 GB zipped, about 122 GB of CSV.
  - One recent quarter: about 1–2 GB zipped, 11–12 GB of CSV.
  - Backblaze also hosts the data as an Apache Iceberg table (`drivestats-iceberg` bucket, public read-only keys published on the dataset page). DuckDB, Trino or Spark can query it without downloading every ZIP. Column-pruned reads of about 10 SMART columns plus the ID fields make a multi-year study feasible on a laptop.
- **Standard windows in the literature:**
  - 2013–2015 data: Botezatu-era work, ST4000DM000.
  - 2016–2019 data: many deep-learning papers, ST12000NM0007 and ST4000DM000.
  - Recent full-fleet work uses 2019–2025.
  - For a 2026 paper, a defensible choice is a time-ordered design: calibrate on 2023, run the monitor prospectively through 2024–2025, and optionally use 2026 Q1–Q2 as a holdout. The 2025 per-model table above then supplies the published AFRs.
- **Standard SMART attributes:**
  - Backblaze's own replacement indicators (blog "What SMART Stats Tell Us About Hard Drives"): "SMART 5: Reallocated Sectors Count, 187: Reported Uncorrectable Errors, 188: Command Timeout, 197: Current Pending Sector Count, 198: Uncorrectable Sector Count". "Failed drives with one or more of our five SMART stats greater than zero: 76.7%" vs "Operational drives… 4.2%".
  - Other attributes commonly added: 1 (read error rate), 7 (seek error rate), 9 (power-on hours, used for age), 12, 183, 184, 189, 190/194 (temperature), 193, 199, 240–242.
  - Raw values for 1, 7 and 195 on Seagate are vendor-packed and not comparable across makes.
- **Known issues:**
  1. **Label definition and leakage.** A "failure" means removal from service, including proactive pulls triggered by SMART 5/187/197/198 thresholds. Drives can "vanish" and reappear ("It is considered 'failed' until it shows up again"; Q3 2025 report), and late reappearances can produce cosmetic failures. A monitor built on those same counters partly re-detects Backblaze's own replacement policy. Mitigations: exclude the trigger attributes, or report results with and without them.
  2. **Survivorship and left truncation.** Drives enter the data already aged (e.g. 2013 cohorts). Healthy-drive calibration sets are biased towards survivors. Use power-on hours (SMART 9) and delayed-entry methods (Oakley 2024).
  3. **Missing days.** Drives can miss daily snapshots for hours or days, so an e-process must handle irregular sampling. Treat missing days as skipped updates, which keeps the supermartingale property if the decision to skip does not depend on the unobserved value.
  4. **Model and population change.** Models enter and retire, so cohorts are not stationary (Han 2020; Amer & Long 2026). Firmware events cause bursts, e.g. MG08ACA16TEY in Q3 2025. Schema changes include the Q2 2024 location fields and `is_legacy_format`. Not every vendor reports every SMART attribute ("not all drive manufacturers report both attributes" [197/198]).
  5. **Mixed populations.** The daily files contain every drive Backblaze snapshots. Amer & Long restrict to "data drives", and the Drive Stats reports apply drive-count and drive-day thresholds. Filtering to HDD data drives by model and capacity is required. Whether boot and SSD drives appear in the daily HDD files was not checked here; inspect it when building the data.
  6. **Imbalance.** About 4,317 failures among about 344k drives per year (AFR ~1.4%), so per-model failure counts can be under 10/year. Per-group detectability estimates will be noisy, which is the misestimation regime the paper studies.

---

## 2. MetroPT-3 (UCI id 791)

### 2.1 Licence, attribution, redistribution

Source: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset and the UCI API (`/api/dataset?id=791`), fetched 14 Dec 2026. Quoted verbatim:

> "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license. This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given."

- **Attribution required.** UCI asks: "If you used this dataset for your work, please cite the following papers": Davari et al. (2021, IEEE DSAA) and Veloso et al. (2022, *Scientific Data* 9:764). Also cite the dataset DOI 10.24432/C5VW3R.
- **Redistribution is allowed** under CC BY 4.0, with credit, a licence link, and an indication of changes.
- The Scientific Data article is itself CC BY 4.0, per the Europe PMC full text.

### 2.2 Facts: size, time span, labels

- **Asset.** One train: the compressor Air Production Unit (APU) of one Metro do Porto train. "multivariate time series data obtained from several analogue and digital sensors installed on the compressor of a train."
- **Size.**
  - 1,516,948 rows, 15 features: 7 analogue (TP2, TP3, H1, DV_pressure, Reservoirs, Oil_temperature, Motor_current) and 8 digital (COMP, DV_eletric, Towers, MPG, LPS, Pressure_switch, Oil_level, Caudal_impulses).
  - One CSV, `MetroPT3(AirCompressor).csv`, 208.2 MB.
- **Time span:** February to August 2020.
- **Sampling-rate inconsistency.** The UCI page says the data "were logged at 1Hz" in one place and "collected at 0.1Hz" in another. 1.52 M rows over about 7 months fits 0.1 Hz with gaps, not 1 Hz. Check the timestamps directly.
- **Labels.** "The dataset is unlabeled, but the failure reports provided by the company are available":

  | Nr (as printed) | Start | End | Failure | Severity | Report |
  |---|---|---|---|---|---|
  | #1 | 4/18/2020 0:00 | 4/18/2020 23:59 | Air leak | High stress | |
  | #1 | 5/29/2020 23:30 | 5/30/2020 6:00 | Air Leak | High stress | Maintenance on 30Apr at 12:00 |
  | #3 | 6/5/2020 10:00 | 6/7/2020 14:30 | Air Leak | High stress | Maintenance on 8Jun at 16:00 |
  | #4 | 7/15/2020 14:30 | 7/15/2020 19:00 | Air Leak | High stress | Maintenance on 16Jul at 00:00 |

  Four failure intervals, all air leaks, on one asset. The table as published contains a duplicated "#1" and a maintenance date ("30Apr") that comes before its failure (29 May). These look like errors in the UCI metadata.
- **Recommended split** (UCI): "The first month can be used for training the model, and the rest is for testing."
- **Caveat on the Scientific Data paper.** Veloso et al. (2022) describe a *different* MetroPT release.
  - It covers January to June 2022 at 1 Hz, with 10,979,547 points and GPS, on Zenodo (doi:10.5281/zenodo.6854240; "MetroPT2" record doi:10.5281/zenodo.6854239).
  - It has three failures: an air leak on clients (28 Feb to 1 Mar 2022), an air leak on the air dryer (23 Mar 2022), and an oil leak on the compressor (30 May to 2 Jun 2022).
  - UCI nonetheless lists this paper as a citation for MetroPT-3. Papers often mix the two releases, so check which one each study used.
- **Heterogeneity across groups: none.** There is one APU and one train, with at most about 4 events (MetroPT-3) or 3 (MetroPT 2022). A "fleet" can only be built artificially, for example by treating time segments, sensor channels or the two releases as pseudo-assets.

### 2.3 Annotated bibliography: MetroPT and MetroPT-3, 2020 to Dec 2026

Which release each paper used is noted where the abstract states it; otherwise it is marked "release?".

1. **Barros, M., Veloso, B., Pereira, P.M., Ribeiro, R.P., Gama, J. (2020).** Failure detection of an air production unit in operational context. In *IoT Streams for Data-Driven Predictive Maintenance* (ECML-PKDD workshop), CCIS, pp. 61–74. doi:10.1007/978-3-030-66770-2_5.
   - The first Metro do Porto APU study, cited in the Scientific Data paper. Release?

2. **Davari, N., Veloso, B., Ribeiro, R.P., Pereira, P.M., Gama, J. (2021).** Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry. *IEEE DSAA 2021*, pp. 1–10. doi:10.1109/DSAA53316.2021.9564181. Cited ~113. **Canonical MetroPT-3 paper**, cited by UCI.
   - Sparse autoencoder; a low-pass filter on the output and a run of abnormal points trigger an alarm.
   - Reports precision, recall and F1, and "considerably reduces the false alarm rate". No formal guarantee.

3. **Davari, N., Pashami, S., Veloso, B., Nowaczyk, S., et al. (2021).** A survey on data-driven predictive maintenance for the railway industry. *Sensors* 21(17), 5739. doi:10.3390/s21175739. Cited ~259. Domain context.

4. **Veloso, B., Ribeiro, R.P., Gama, J., Pereira, P.M. (2022).** The MetroPT dataset for predictive maintenance. *Scientific Data* 9, 764. doi:10.1038/s41597-022-01877-3. Cited ~110. arXiv:2207.05466.
   - Describes the 2022 release (see the caveat in 2.2).

5. **Meira, J., Veloso, B., Bolón-Canedo, V., Marreiros, G., Alonso-Betanzos, A., Gama, J. (2023).** Data-driven predictive maintenance framework for railway systems. *Intelligent Data Analysis* 27(4), 1087–1102. doi:10.3233/IDA-226811.
   - Streaming Half-Space Trees with one-class kNN; fewer type-I errors. Release?

6. **Silva, M., Veloso, B., Gama, J. (2023).** Predictive maintenance, adversarial autoencoders and explainability. ECML-PKDD 2023, LNCS, pp. 260–275. doi:10.1007/978-3-031-43430-3_16. Release?

7. **Gama, J., Ribeiro, R.P., Mastelini, S.M., Davari, N., Veloso, B. (2024).** From fault detection to anomaly explanation: a case study on predictive maintenance. *Journal of Web Semantics* 81, 100821. doi:10.1016/j.websem.2024.100821.
   - Online autoencoder with a reconstruction-error threshold alarm, plus online rule learning to explain alarms.

8. **Davari, N., Veloso, B., Ribeiro, R.P., Gama, J. (2024).** Detecting and explaining anomalies in the air production unit of a train. *Proc. ACM SAC 2024*, pp. 358–364. doi:10.1145/3605098.3635906.
   - Explicitly MetroPT3. LSTM-AE vs SAE, scored by F1, precision and recall, with SHAP explanations.

9. **Neamah, O.N., Bayır, R. (2024).** Revolutionizing fault prediction in MetroPT datasets: enhanced diagnosis and efficient failure prediction through innovative data refinement. *IEEE ICPC2T 2024*, pp. 310–315. doi:10.1109/ICPC2T60072.2024.10475088.
   - Supervised classifiers on MetroPT and MetroPT-3 with cross-validation.
   - An example of the leakage-prone random-split practice.

10. **García-Méndez, S., de Arriba-Pérez, F., Leal, F., Veloso, B., Malheiro, B., Burguillo, J.C. (2025).** An explainable machine learning framework for railway predictive maintenance using data streams from the metro operator of Portugal. *Scientific Reports* 15, 27495. doi:10.1038/s41598-025-08084-1. arXiv:2508.05388. Cited ~39.
    - Incremental classifiers; F-measure >98%, accuracy >99%, scored per sample. Release: "MetroPT".

11. **Forbicini, F., Pinciroli Vago, N.O., Fraternali, P. (2025).** Time series analysis in compressor-based machines: a survey. *Neural Computing and Applications* 37(17), 11001–11038. doi:10.1007/s00521-025-11065-0. Survey that places MetroPT among compressor datasets.

12. **Dintén, R., Zorrilla, M.E., Veloso, B., Gama, J. (2025).** Building of transformer-based RUL predictors supported by explainability techniques: application on real industrial datasets. *Information Fusion* 127, 103892. doi:10.1016/j.inffus.2025.103892.
    - RUL on "two under-explored datasets". Whether MetroPT is one of them is not stated in the abstract.

13. **Giannoulidis, A., Gounaris, A., Naskos, A., Nikolaidis, N., Caljouw, D. (2025).** Leveraging feedback and causality-enriched multimodal context for predictive maintenance. *IEEE Access* 13, 132269–132286. doi:10.1109/ACCESS.2025.3592775.
    - Prunes false-positive alarms using context and feedback; false-positive rates drop by up to 7 times.
    - Which datasets are used is not stated in the abstract (it cites MetroPT).

14. **Toribio, L., Veloso, B., Gama, J., Zafra, A. (2025).** A two-stage framework for early failure detection in predictive maintenance: a case study on metro trains. *Neurocomputing* 670, 132506. doi:10.1016/j.neucom.2025.132506.
    - Forecasts 1, 3 and 6 hours ahead, then runs 12 anomaly detectors on the forecasts.
    - One of the few papers to evaluate lead time explicitly.

15. **Papadopoulos, A., Giannoulidis, A., Gounaris, A., Paparrizos, J. (2026).** The power of anomaly detection in predictive maintenance [Experiments & Analysis]. *Proc. ACM on Management of Data (SIGMOD)* 4(3), 1–33. doi:10.1145/3802119. Recent.
    - Large benchmark of online time-series anomaly detection (TSAD) for predictive maintenance, with statistical tests, across several public datasets that cite MetroPT.

16. **Jakobs, M., Veloso, B., Gama, J. (2026).** Interpretable rules for online failure prediction: a case study on Metro do Porto datasets. *International Journal of Data Science and Analytics* 22(1), 59. doi:10.1007/s41060-026-01039-3. Recent, **same target journal (IJDSA)**.
    - Online rule learning on two Metro do Porto datasets.

17. **Chikane, S.K. (2026).** Can anomaly scores provide credible early warning of compressor failures? Evidence from a chronological MetroPT-3 evaluation. *Interdisciplinary Journal of AI, Machine Learning & Data Science* 1(3), e016. doi:10.66261/xgvkgv45. Recent; low-profile venue.
    - Chronological split with test months containing only two failures. Every method warned before both failures but produced 3.67–7.17 unrelated alarm episodes per day.
    - Circularly shifted alarm sequences also "caught" both failures 86–93% of the time.
    - This is direct evidence that MetroPT-3 has too few events to separate methods on detection.

### 2.4 Evaluation conventions in the MetroPT literature

- Scoring is mostly point-wise (per timestamp or window): precision, recall, F1, AUROC/AUPRC, often after a low-pass or persistence filter turns points into alarm episodes.
- Some studies report false alarms as unrelated episodes per day (Chikane 2026) or as reductions in false-positive rate (Giannoulidis 2025).
- Lead time is assessed explicitly in only a few works (Toribio 2025: 1/3/6-hour horizons).
- No verified MetroPT study uses anytime-valid or e-process monitoring or any formal false-alarm guarantee, and none allocates an alarm budget across groups. With a single asset there is nothing to allocate across.

### 2.5 Practical feasibility and data issues

- Download: 208 MB, CC BY 4.0, available through `ucimlrepo` (`fetch_ucirepo(id=791)`). Trivial to handle.
- Issues:
  1. A single asset with 4 events gives negligible statistical power for fleet-level claims.
  2. The failure table has errors (duplicated numbering, an inconsistent maintenance date).
  3. The stated sampling rates contradict each other (1 Hz vs 0.1 Hz), and gaps are implied.
  4. Failure intervals are coarse (whole day for #1).
  5. The healthy baseline is short: the UCI recommendation is one month of training, which risks calibrating on a non-representative regime.
  6. MetroPT-3 (2020) is often confused with MetroPT/MetroPT2 (2022).

---

## 3. Recommendation

**Use Backblaze Drive Stats as the primary real-data case study.** MetroPT-3 can serve at most as a secondary single-asset illustration of the e-process monitor, not of the allocation.

Why Backblaze fits a fleet false-alarm budget allocation study:
1. **A real fleet with natural groups.** About 30 drive models per year, each with hundreds to tens of thousands of drives. The paper's allocation units (groups i with N_i assets) map one-to-one onto drive models, or onto model × datacenter after 2024.
2. **Measured heterogeneity in failure risk.** 2025 AFR ranges from 0.22% to 6.30% across models (Backblaze), and peer-reviewed hazard differences exist across manufacturers (Siemroth & Park 2026). That is the setting where the water-filling split should beat uniform e-Bonferroni.
3. **Heterogeneity in detectability.** Per model, the share of failures preceded by nonzero SMART 5/187/188/197/198, or the e-process detection delay on held-out failures, gives the detectability input. Per-model AFR and replacement cost (proxied by capacity) give the risk and cost inputs.
4. **Measurable false alarms.** Failure counts are large (about 4,300 a year) and so are healthy-drive counts (about 340k), so the empirical "ever alarmed" rate on healthy drives can be estimated per group and compared with α_i. MetroPT-3, with one asset and 4 events, cannot do this (Chikane 2026).
5. **Non-stationarity and misestimation are built in.** Firmware bursts, model retirements, and Amer & Long's finding that naive count intervals cover only 44% of outcomes give a realistic test of the paper's shrinkage and adaptive-reserve results.
6. **There is a gap to fill.** No verified Backblaze paper offers anytime-valid guarantees or budget allocation. The nearest work is an UNVERIFIED 2026 Learn-then-Test deposit (fixed-horizon, per machine-month), which should be monitored and cited if it appears formally.
7. **Licensing is permissive enough.** Attribution is required and selling the raw data is banned. Ship scripts and derived tables, not raw ZIPs.

Risks to manage when writing up:
- **Label leakage.** Backblaze pulls drives on the same SMART counters a monitor would use. Report results with and without attributes 5/187/197/198.
- **Survivorship and left truncation.** Use power-on hours and calibrate on drives observed from installation where possible.
- **Irregular sampling.** Handle missing days explicitly.
- **Delay definition.** The onset of degradation is unobserved, so define delay relative to the removal date (lead time before the `failure` = 1 day).
- **Compute.** Pick a bounded window, e.g. 2023–2025 (about 12 GB zipped). Querying the Iceberg table is an alternative.

---

## 4. Verification log (sources consulted)

- Backblaze dataset page (terms, sizes, snapshot): https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data, fetched 2026-12-14.
- Backblaze schema CSV: https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/Drive_Stats_Schema_Current.csv
- "Backblaze Drive Stats for 2025": https://www.backblaze.com/blog/backblaze-drive-stats-for-2025/ (annual and lifetime tables transcribed from images `Q4-2025-Drive-Stats-Annual-1024x952.png` and `Q4-2025-Drive-Stats-Lifetime-1024x881.png`).
- "Backblaze Drive Stats for Q3 2025" (failure definition): https://www.backblaze.com/blog/backblaze-drive-stats-for-q3-2025/
- "What SMART Stats Tell Us About Hard Drives": https://www.backblaze.com/blog/what-smart-stats-indicate-hard-drive-failures/
- Backblaze research round-up: https://www.backblaze.com/blog/backblaze-drive-stats-academic-ai-ml-research/ ("More than 227 papers and articles have cited Drive Stats as a primary dataset since 2018").
- UCI MetroPT-3: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset and https://archive.ics.uci.edu/api/dataset?id=791
- MetroPT Scientific Data full text: Europe PMC PMC9747912.
- OpenAlex works API (searches, `cites:` filters on W4311822533 and W3205510019, metadata for every DOI listed) and arXiv API (ids 2611.27122, 2606.29078, 2309.02641, 2303.08955, 2012.12373, 2103.08191, 2207.05466, 2508.05388).
- Not verified: the Toshiba MG08ACA16TEY Q3 2025 AFR (16.95%) is from secondary press coverage. The flagged [BB-ft?] entries need a full-text check that they use Backblaze data. The grey-literature deposits were not opened.
