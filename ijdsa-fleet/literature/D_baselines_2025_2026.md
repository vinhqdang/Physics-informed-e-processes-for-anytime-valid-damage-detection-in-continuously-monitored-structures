# D. Baseline methods published in 2025-2026 for the Backblaze fleet-monitoring paper

Status: searched 14 December 2026, for the IJDSA application paper (DESIGN.md, Section 5 "Comparators").

How items were checked:
- Bibliographic data (authors, title, venue, volume/pages, DOI) come from the OpenAlex API (`/works?search=`, `/works/{id}`).
- arXiv ids, first-submission dates and journal/acceptance notes come from the arXiv API (`export.arxiv.org/api/query?id_list=`).
- Semantic Scholar was used only to confirm the DBLP venue key for three Elsevier papers whose abstracts OpenAlex does not carry.
- Code links come from the arXiv HTML full text (`arxiv.org/html/<id>`), PyPI JSON, CRAN pages, or the arXiv comment field. If no link was found, the entry says "no public code found". That is not proof that no code exists.
- "Abstract read" means the abstract was read through OpenAlex or arXiv. No full texts were read, so the implementation notes rest on the abstracts plus standard knowledge of the method class. Re-check each detail against the full text before writing the methods section.
- Entries reused from A_anytime_valid_applications.md and B_datasets.md are marked [A#n] / [B#n].

Hour estimates assume the following already exist: the derived per-drive parquet tables, the bounded score X_t, the 2023 calibration / 2024-2025 monitoring split, and the metric code (ever-flagged proportion per model, FA per 1,000 drive-years, detection rate, lead time, cost).

Common protocol for every comparator. A baseline is tuned on 2023 (calibration) so that the proportion of healthy drives flagged within the calibration horizon is at most alpha_m per model (or the fleet alpha). It is then frozen and run on 2024-2025. This answers RQ3: what happens to a horizon-calibrated rule after its horizon ends.

---

## Family A. Hard-drive / SSD failure prediction models, 2025-2026

### A1. Li, Zhou, Radhakrishnan & Kamarthi (2025): XGBoost on explainable SMART time-series features
- **Citation.** Li, W., Zhou, H., Radhakrishnan, S., & Kamarthi, S. V. (2025). Explainable time series features for hard disk drive failure prediction. *Engineering Applications of Artificial Intelligence*, 152, 110674. https://doi.org/10.1016/j.engappai.2025.110674. OpenAlex W4409365925. Abstract read.
- **What it does.** Extracts interpretable statistics from SMART time-series windows, trains XGBoost, and explains the model with SHAP.
- **Reported result.** On Backblaze 2022 Q1-Q2 training data, Q3 2022 test: failure detection rate (FDR) 74.7% at a false alarm rate (FAR) of 0.73%. The abstract also covers signal length and lead time.
- **Code.** No public code found.
- **Implementation note.**
  - Features: rolling-window statistics of the critical counters plus power-on hours and temperature, e.g. last value, difference, slope, max, count of increments over 7/14/30 days.
  - Model: one XGBoost per drive model, or pooled with model as a feature. Label: failure within the next N days, with N = their lead time.
  - Threshold: set on 2023 so that the share of healthy drives ever flagged in 2023 is at most alpha_m.
  - Directly comparable: it is a Backblaze paper that reports per-drive FDR/FAR, the closest to our metric.
  - Effort: 10-14 h, including rolling-feature engineering on about 120 GB of CSV and tuning.
  - Faithfulness risk: the exact feature list needs the full text.

### A2. Ahmed & Green (2025; online Oct 2024): cost-aware 1D-CNN with survival analysis
- **Citation.** Ahmed, J., & Green, R. C. II (2025). Leveraging survival analysis in cost-aware deepnet for efficient hard drive failure prediction. *Neural Computing and Applications*, 37(2), 1089-1104. https://doi.org/10.1007/s00521-024-10479-6. OpenAlex W4403474955 (OpenAlex records publication date 2024-10-16; the journal issue is 2025). [B#17]. Abstract read.
- **What it does.** On Backblaze, a 1D-CNN over SMART sequences trained with weighted cross-entropy or modified focal loss, compared with SMOTE and weighted logistic regression. A survival analysis covers drive longevity. Best result: G-mean 0.692.
- **Code.** No public code found.
- **Implementation note.**
  - Input: a 1D-CNN (2-3 conv layers, dropout, early stopping) on 30-day windows of the selected SMART raw values, trained with weighted BCE.
  - The output probability is the alarm score; its threshold is set on 2023 as in A1.
  - Effort: 8-12 h on CPU or one Colab GPU. Simple and therefore faithful.
  - Gives the "deep" comparator that reviewers expect.
  - Caveat: online date is 2024. If a strictly 2025-dated deep model is required, use A3 or A4 instead.

### A3. Han, Wang, Hai, Yang & Peng (2025): ALAE, adversarial LSTM-autoencoder domain generalisation for newly deployed HDD models
- **Citation.** Han, G., Wang, Y., Hai, Q., Yang, Z., & Peng, S. (2025). Adversarial domain generalization network for new enabled hard disk drive failure prediction. *IEEE Transactions on Magnetics* (early access, 2025). https://doi.org/10.1109/TMAG.2025.3544584. OpenAlex W4407901498 (OpenAlex has no volume or pages yet). Abstract read.
- **What it does.** An LSTM-autoencoder whose latent features are aligned across disk models with maximum mean discrepancy (MMD) and regularised by an adversarial prior. Aim: predict failures for new disk models with little data. Validated on Backblaze.
- **Code.** No public code found.
- **Implementation note.**
  - Relevant to RQ4: drives and models entering the fleet.
  - Train on the 2023 models, apply to models that appear in 2024-2025. The threshold has to be set on source-model healthy drives, which is itself a weak point worth showing.
  - Effort: 16-24 h. MMD and adversarial terms add tuning; faithfulness is moderate without code.
- **Related, same group.** Hai, Q., Jin, Y., Wang, Y., Peng, S., et al. (2025). FE-GRN neural network in hard disk failure to optimize detection for enhanced reliability. *IEEE Trans. Magnetics*, 61(7), 1-13. https://doi.org/10.1109/TMAG.2025.3568587. OpenAlex W4410226796. Title and metadata only.

### A4. Han, Lv, Liu, Huang, et al. (2025): DiskAdapt, a pretrain/fine-tune transformer across drive models
- **Citation.** Han, R., Lv, K., Liu, P., Huang, Y., Dou, Q., Yin, T., Wang, H., & Song, Y. (2025). DiskAdapt: Hard disk failure prediction based on pre-training and fine-tuning. *Proceedings of the ACM on Measurement and Analysis of Computing Systems (POMACS)*, 9(2), 1-25. https://doi.org/10.1145/3727113. OpenAlex W4411027770. Also appears as a SIGMETRICS 2025 abstract: *ACM SIGMETRICS Perf. Eval. Rev.*, https://doi.org/10.1145/3744970.3727283. Abstract read.
- **What it does.** An AdaptFormer-based transformer, pretrained on many drive models and fine-tuned with feature alignment. Targets fleets with multiple manufacturers and models and frequent replacement. "Multiple public datasets"; that Backblaze is among them is likely but has to be confirmed in the full text.
- **Code.** No public code found (GitHub search on "DiskAdapt" returned nothing).
- **Implementation note.**
  - The strongest "transformer/foundation-style" HDD model at a top systems venue in 2025.
  - A faithful reimplementation (adapter modules, pretraining schedule, alignment loss) takes about 3-5 days plus GPU. That is too costly and too risky for faithfulness given no code.
  - Cite it as state of the art; implement only if a reviewer insists.

### A5. Lyu, Li, Li & Hassan (2026): model-selection mechanisms over historical (retrained) models under drift
- **Citation.** Lyu, Y., Li, H., Li, H., & Hassan, A. E. (2026). Can we recycle our old models? An empirical evaluation of model selection mechanisms for AIOps solutions. *Empirical Software Engineering*, 31(4), 89. https://doi.org/10.1007/s10664-026-10834-2. OpenAlex W7134853503. Preprint arXiv:2505.02961 (returned by the arXiv query `all:backblaze`). Abstract read.
- **What it does.** Compares periodic retraining with dynamic selection among the pool of past models, for AIOps tasks under concept drift, including Backblaze disk-failure prediction.
- **Code.** Public: https://github.com/EmpyreanKnight/suppmaterial-25-yingzhe-AIOpsSelection.
- **Implementation note.**
  - Gives an "online/incremental" practice baseline: retrain the A1 classifier each quarter (or select among quarterly models) and re-set the threshold each quarter.
  - Tests whether re-calibration rescues the horizon-calibrated rule. Re-calibration does not restore a lifetime guarantee, because there is no union bound over quarters.
  - Effort: 6-8 h on top of A1, reusing their selection code.

### A6. Siemroth & Park (2026): duration (survival) regression for HDD reliability
- **Citation.** Siemroth, C., & Park, Y. (2026). Are there manufacturer differences in hard-drive reliability? *IEEE Transactions on Cloud Computing*, 14(2), 1015-1024. https://doi.org/10.1109/TCC.2026.3679404. arXiv:2606.29078. OpenAlex W7147588669. [B#18]. Abstract read.
- **What it does.** Backblaze duration regression. After controlling for age, capacity, form factor and temperature, HGST's hazard is about 41% of Seagate's.
- **Code.** No public code found.
- **Implementation note.**
  - This is a reliability-analysis paper, not an alarm method.
  - Use: (i) as the source of the per-model failure-rate input pi_m (a hazard-model alternative to plug-in AFR) for the water-filling rule; (ii) as a "survival-score" baseline. For (ii), fit a time-varying Cox model with SMART covariates on 2023 and alarm when the predicted daily hazard exceeds a 2023-calibrated threshold.
  - Effort: 4-6 h with `lifelines`.

### Other 2025-2026 HDD/SSD prediction papers found (verified metadata; not recommended as comparators)
- Wei, S., Lu, X., Yang, H., Tu, C., et al. (2025). DFPoLD: A hard disk failure prediction on low-quality datasets. *Informatics*, 12(3), 73. https://doi.org/10.3390/informatics12030073. Backblaze with simulated data loss. Uses the absolute sum of first differences (ASFD) feature, close to our increment score. Abstract read.
- Jing, Z., Yang, H., & Guo, J. (2026). HDFPM: A heterogeneous disk failure prediction method based on time series features. *Computers, Materials & Continua*, 86(2). https://doi.org/10.32604/cmc.2025.067759. Generalises across heterogeneous drive models. Abstract read.
- Qiang, H., Li, Y., Yang, H., Wang, P., Tu, Y., & Yang, S. (2025). 2PADMS: Two-stage prediction and data migration strategy based on hard disk failure time. *Expert Systems with Applications*, 298, 129696. https://doi.org/10.1016/j.eswa.2025.129696. Title and metadata only.
- Xia, B., Yuan, Y., Cao, J., Li, J., & Sun, G. (2026). PawsPro: A proactive Paw-shaped framework for predictive modeling and optimal decision in hard drive failure prevention. *Future Generation Computer Systems*, 185, 108665. https://doi.org/10.1016/j.future.2026.108665. Title and metadata only; no abstract available. Possibly relevant to family C (it pairs prediction with "optimal decision"); read before submission.
- Xiao, Q., Gao, M., & Rao, C. (2026). Considering mixed-frequency data and multiple interactions for hard disk drive failure prediction: An integrated grey system framework. *Information Sciences*, 756, 123881. https://doi.org/10.1016/j.ins.2026.123881. Title and metadata only.
- Song, Y., Liang, Y., Liu, J., & Shi, L. (2025). Prophet: SSD failure analysis and prediction guided by flash reliability characteristics in data centers. *IEEE Transactions on Computers*, 74(8), 2529-2541. https://doi.org/10.1109/TC.2025.3566871. SSD, private data. Abstract read.
- Jiang, Y., Zhou, S., Lu, R., Li, Q., Shen, Z., & Zhang, Y. (2026). Collaborative data completing for robust SSD failure prediction. *ACM TACO*, 23(3), 1-25. https://doi.org/10.1145/3816697. NVMe SSDs, leakage-free protocol. Abstract read.
- Survey to cite for the state of the art: Chakraborttii, C., & Tiwari, D. (2026). Failure prediction in cloud-based storage systems: A survey. *ACM Transactions on Storage*, 22(4), 1-78. https://doi.org/10.1145/3794843. Abstract read.
- Grey literature, not peer reviewed, not used: Rajendran, A. (2026), Zenodo doi:10.5281/zenodo.24991159 and 10.5281/zenodo.24992521, a time-split per-drive Backblaze benchmark from a SMART rule to LightGBM, with GitHub code `dev-ab-next/hard-drive-failure-prediction`. Content not checked; UNVERIFIED.
- No peer-reviewed LLM-based HDD failure predictor from 2025-2026 was found. The hits in low-profile venues (e.g. "LLM-explainable consumer SSD health scoring", *J. Advanced Computing Systems* 2026) were not considered credible comparators.

---

## Family B. Alarm calibration and false-alarm control methods, 2025-2026

### B1. Learn-then-Test (Angelopoulos, Bates, Candès, Jordan & Lei, 2025)
- **Citation.** Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2025). Learn then test: Calibrating predictive algorithms to achieve risk control. *The Annals of Applied Statistics*, 19(2), 1641-1662. https://doi.org/10.1214/24-AOAS1998. OpenAlex W4410803261. arXiv:2110.01052. Abstract read.
- **What it does.** Recasts the choice of a model's decision threshold as multiple testing over a grid of thresholds. Gives finite-sample, distribution-free control of any bounded risk with probability at least 1 - delta. Peer-reviewed in 2025.
- **Code.** Public: https://github.com/aangelopoulos/ltt.
- **Implementation note.**
  - Risk: the 0/1 indicator "healthy drive is flagged at least once within the 365-day calibration horizon", computed per drive on 2023 healthy drives.
  - Thresholds: a grid on the A1 score (and on our X_t's running max or CUSUM). Use fixed-sequence testing with Hoeffding-Bentkus p-values, at risk alpha_m and delta = 0.1.
  - This is the formal version of the "Learn-then-Test style" comparator already planned in DESIGN.md §5. It is the strongest horizon-calibrated rival, because its guarantee holds exactly over the calibration horizon and only there.
  - Effort: 4-6 h once A1 scores exist.
  - Note: the UNVERIFIED Promjiraprawat et al. 2026 deposit (B_datasets.md) applies LTT to Backblaze alarm episodes. If that manuscript appears, it is the natural citation for the setting.

### B2. Conformal anomaly detection with calibrated p-values and FDR control: nonconform (Hennhöfer, Kirsch & Preisach, 2026)
- **Citation.** Hennhöfer, O., Kirsch, M., & Preisach, C. (2026). Conformal anomaly detection in Python: Moving beyond heuristic thresholds with nonconform. *Proceedings of Machine Learning Research*, pp. 613-632. arXiv:2605.13642. OpenAlex W7161181895. Abstract read.
- **Companion analysis.** Hennhöfer, O., & Preisach, C. (2026). Beyond validity: Statistical power limits in the joint discovery process of conformal anomaly detection. arXiv:2603.23205 (preprint).
- **What it does.** Turns any anomaly score into conformal p-values against a healthy calibration set, with split, jackknife+ and weighted (shift-aware) variants, then applies BH/FDR selection across test points.
- **Code.** Public: https://github.com/OliverHennhoefer/nonconform (PyPI `nonconform` 2.3.0) and https://github.com/OliverHennhoefer/nonconform-paper.
- **Implementation note.**
  - Calibration set: drive-day scores (A1 score, or our X_t / 30-day sum of X_t) from 2023 healthy drives.
  - Each monitoring day: compute conformal p-values for all active drives and flag by BH at level q (per-day FDR), or flag p < alpha/365 (Bonferroni over days).
  - Shows the contrast between per-time FDR/FPR guarantees and a lifetime per-drive guarantee.
  - Effort: 4-6 h with the package.
- **Applied PdM precedent to cite alongside.** Kundačina, O., Vincan, V., Gojić, G., Ninković, V., & Mišković, D. (2025). Conformal anomaly detection for predictive maintenance in thermal power plants. *IEEE Access*, 13, 39738-39752. https://doi.org/10.1109/ACCESS.2025.3546451. [A#12]. Uses calibration-conditional p-value adjustment to control the per-test FPR. No public code found.

### B3. Conditional conformal test martingales (Shaer, Bar, Prinster & Romano, ICML 2026)
- **Citation.** Shaer, S., Bar, Y., Prinster, D., & Romano, Y. (2026). Testing for distribution shifts with conditional conformal test martingales. *Proceedings of the 43rd International Conference on Machine Learning (ICML 2026)*, PMLR, pp. 109447-109469. arXiv:2602.13848. OpenAlex W7129328222. Abstract read.
- **What it does.** An anytime-valid sequential shift test. Each new observation is compared with a fixed null reference set, not a growing one, which avoids post-change contamination. The martingale stays valid conditional on the reference set.
- **Code.** Public: https://github.com/shaersh/cctm.
- **Implementation note.**
  - The nonparametric anytime-valid rival to our parametric-free betting e-process.
  - Setup: per drive, one CCTM with the reference set = 2023 healthy drive-day scores of the same model, and alarm at 1/alpha_i, so the per-drive guarantee has the same form as ours.
  - Differences to expect: the CCTM tests full distributional change (it needs randomised tie-breaking, because X_t is zero on most days and ties are massive), while ours tests the mean of a bounded score. Expect weaker power from ties.
  - Cost: running it for about 300k drives x 730 days is heavy. Run it on a stratified sample of drives per model.
  - Effort: 8-12 h.
- **Related 2025-2026 conformal-martingale detectors (verified; cite, do not implement).**
  - Bhattacharyya, S., & Ramdas, A. (2026). Optimal distribution-free sequential change detection with conformal martingales. arXiv:2609.27179 (preprint).
  - Eliades, C., & Papadopoulos, H. (2026). Multivariate change-point detection using feature-based inductive conformal martingales. *PMLR*, pp. 633-651. OpenAlex W7238645249, no DOI.
  - Zhang, Y., Zhou, P., Zhang, R., & Lu, S., et al. (2025). Semi-supervised concept drift detection and adaptation based on conformal martingale framework. *J. Process Control*, 147, 103374. https://doi.org/10.1016/j.jprocont.2025.103374. [A#11].
  - Ding, Y., Wei, L., Zhu, X., & Dai, W. (2026). Reference-null calibrated thresholds for e-processes with applications to conformal martingales. arXiv:2609.32678 (preprint). Sharper-than-1/alpha thresholds from null samples; relevant to the threshold choice.

### B4. Multi-stream e-detectors with e-Bonferroni / e-BH (Dandapanthula & Ramdas, 2025)
- **Citation.** Dandapanthula, S., & Ramdas, A. (2025). Multiple testing in multi-stream sequential change detection. arXiv:2501.04130 (v5). **arXiv preprint; no peer-reviewed version found in OpenAlex on 14 Dec 2026.** OpenAlex W4406230941. Abstract read.
- **What it does.** Shows that any procedure with finite ARL has worst-case FDR and FWER equal to 1. Introduces error-over-patience (EOP) metrics and combines per-stream e-detectors (Shiryaev-Roberts/CUSUM generalisations) with e-BH or e-Bonferroni. With e-processes instead of e-detectors it controls FDR and per-family error at stopping times.
- **Code.** No public code found.
- **Implementation note.**
  - The most direct statistical comparator for the allocation step.
  - (i) e-Bonferroni with uniform weights = our "uniform split" over drives, already planned.
  - (ii) e-BH across the drives of a model, applied to our per-drive e-processes. This gives FDR, not FWER: a different error target, so report its ever-false-alarm rate to show what is traded.
  - (iii) A Shiryaev-Roberts e-detector variant of our per-drive monitor (ARL control), to contrast ARL with PFA.
  - Effort: 6-8 h, since it reuses our e-processes.
- **Peer-reviewed companions (2025-2026; cite for the anytime-valid multiple-testing step).**
  - Wang, H.-J., Dandapanthula, S., & Ramdas, A. (2025). Anytime-valid FDR control with the stopped e-BH procedure. *Statistics & Probability Letters*, 226, 110512. https://doi.org/10.1016/j.spl.2025.110512. OpenAlex W4412984223. Metadata only.
  - Tavyrikov, Y., Goeman, J. J., & de Heide, R. (2026). Carefree multiple testing with e-processes. *Electronic Journal of Statistics*, 20(2), 3178-3189. https://doi.org/10.1214/26-EJS2546. OpenAlex W4407091870. Abstract read. Shows that e-BH on suprema of e-processes need not control FDR, and gives adjusters. Important if we report e-BH on running maxima.

### B5. Nonparametric e-detectors for bounded means (Ram & Ramdas, 2026) and e-detector software
- **Citation.** Ram, A., & Ramdas, A. (2026). Asymptotically optimal sequential change detection for bounded means. arXiv:2602.05272. **Preprint.** Abstract read.
- **What it does.** Gives a sharp lower bound on detection delay, log(gamma)/KL_inf(Q, P), for ARL-calibrated detectors with composite pre- and post-change bounded-mean classes, and constructions that achieve it.
- **Implementation note.**
  - The theoretical neighbour of our per-drive monitor, since our score is bounded and the null is a mean bound.
  - Use as an ARL-calibrated CUSUM-type betting e-detector per drive. Our start-time mixture is the PFA analogue, so the contrast is CUSUM restarts (ARL) vs start-time mixture (PFA).
  - Effort: 4-6 h. The algorithm can be taken from the paper; no code was found.
- **Related.** Saha, A., & Ramdas, A. (2026). Non-partitioned e-detectors for nonparametric sequential change detection. arXiv:2607.28322 (preprint).
- **Software (not 2025-2026 methods, but usable implementations of e-detectors).**
  - R package `stcpR6` (Shin; CRAN; https://github.com/shinjaehyeok/stcpR6), for Shin, Ramdas & Rinaldo (2024), E-detectors, NEJSDS, doi:10.51387/23-NEJSDS51.
  - R package `edetect` (Wanderley, Ospina & Ferraz, 2026; CRAN; doi:10.32614/cran.package.edetect), e-detector control charts for bounded observations.

### B6. Continuous monitoring of risk violations by betting (Timans, Verma, Nalisnick & Naesseth, UAI 2025)
- **Citation.** Timans, A., Verma, R., Nalisnick, E., & Naesseth, C. A. (2025). On continuous monitoring of risk violations under unknown shift. *Proceedings of the 41st Conference on Uncertainty in Artificial Intelligence (UAI 2025)*, PMLR, pp. 4204-4215. arXiv:2506.16416. OpenAlex W4417538457. Abstract read.
- **What it does.** A testing-by-betting sequential test that detects when the bounded risk of a deployed, risk-controlled model (e.g. a conformally calibrated outlier detector) exceeds its target under shift, with false-alarm control.
- **Code.** Public: https://github.com/alextimans/risk-monitor.
- **Implementation note.**
  - A natural "safety net" for B1/B2: monitor each model's realised false-alarm risk of the LTT-calibrated classifier during 2024-2025, and raise a "re-calibrate" alarm.
  - It is not a per-drive failure detector, so it is a complement more than a head-to-head comparator.
  - Effort: 4-6 h.

### B7. Model-assisted spending for multistream detection (Spertus, Rémillard, Lyu & Nasri, 2026). Also family C.
- **Citation.** Spertus, J., Rémillard, B., Lyu, Y., & Nasri, B. (2026). Model-assisted betting for multistream sequential change-point detection and localization. arXiv:2612.02016 (1 Dec 2026). **Preprint.** [A#13]. Abstract read.
- **What it does.** Test supermartingales per stream, combined through a "spending process": a data-adaptive probability distribution over streams that controls global ARL or PFA whatever the model behind the spending. Applied to wastewater surveillance at 13 sites.
- **Code.** No public code found.
- **Implementation note.**
  - The closest rival to the water-filling split. Implement a predictable spending process over drive models, with weights updated quarterly in proportion to each model's recent failure rate, and compare its cost with our convex-optimal static split and with the shrunk optimum.
  - Effort: 6-10 h.

### Other 2025-2026 family-B items (verified; context only)
- Martinez Gil, N., O'Donncha, F., Gifford, W. M., Zhou, N., Patel, D., & Vaculín, R. (2026). Adaptive conformal anomaly detection with time series foundation models for signal monitoring. *ICLR 2026*. arXiv:2604.20122. Code: https://github.com/ibm-granite/granite-tsfm (notebook `adaptive_conformal_tsad`). Per-time false-alarm control under shift. A possible alternative to B2 if a foundation-model score is wanted. Effort: about 1 day.
- Farran, T. (2026). When your model stops working: anytime-valid calibration monitoring. arXiv:2603.13156. Code: https://github.com/tristan-farran/pitmon. [A#8]. Preprint.
- Yuan, S., Li, J., Wang, C., & Zhang, X. (2026). Conformal machine learning for reliable anomaly detection in industrial cyber-physical systems. *Reliability Engineering & System Safety*, 274, 112417. https://doi.org/10.1016/j.ress.2026.112417. Metadata only; no abstract available.
- Hore, R., & Ramdas, A. (2026). Conformal changepoint localization. *Biometrika*, asag074. https://doi.org/10.1093/biomet/asag074. Offline localization. Useful for estimating onset and lead time after an alarm, not as a detector.
- Huang, Y., & Veeravalli, V. V. (2026). Finite-horizon quickest change detection balancing latency with false alarm probability. *Sequential Analysis*, 45(4). https://doi.org/10.1080/07474946.2026.2636106. [A#19]. A classical, horizon-bound PFA detector. A theoretical foil.

---

## Family C. Fleet-level alarm budget / maintenance alarm allocation, 2025-2026

Little was found. No peer-reviewed 2025-2026 paper allocates a false-alarm budget across asset groups. The verified related items are listed below.

### C1. Spertus et al. (2026): spending process over streams
See B7. The only method that explicitly distributes a global anytime-valid error budget across streams. Preprint.

### C2. Safe, always-valid alpha-investing for doubly sequential inference (Yao, Sun & Gang, JASA 2026)
- **Citation.** Yao, Z., Sun, W., & Gang, B. (2026). Safe, always-valid alpha-investing rules for doubly sequential online inference. *Journal of the American Statistical Association*, 1-13 (online). https://doi.org/10.1080/01621459.2026.2700401. OpenAlex W4417448194. Abstract read.
- **What it does.** SAVA: tasks (hypotheses) arrive over time while each task's data stream continues. Combines always-valid p-values / e-processes with alpha-investing, avoids "alpha-death", and controls the false selection rate at all decision points.
- **Code.** No public code found.
- **Implementation note.**
  - The natural comparator for RQ4 (open fleet: drives arriving each quarter). SAVA's alpha-wealth plays the role of our budget reserve.
  - Error target: FSR (FDR-type), not a per-drive or family-wise ever-false-alarm bound. Report both.
  - Effort: 10-14 h.

### C3. Data-driven condition-based maintenance threshold optimisation (Cai, de Jonge & Teunter, EJOR 2025)
- **Citation.** Cai, Y., de Jonge, B., & Teunter, R. H. (2025). Data-driven condition-based maintenance optimization given limited data. *European Journal of Operational Research*, 324(1), 324-334. https://doi.org/10.1016/j.ejor.2025.01.010. OpenAlex W4406660668. Abstract read.
- **What it does.** Penalised logistic regression of failure probability on deterioration level, then a cost-optimal preventive-maintenance threshold, with limited run-to-failure data.
- **Code.** No public code found.
- **Implementation note.**
  - Cost-optimal per-model thresholds on the running max (or cumulative sum) of X_t, using our c_F / c_D costs. This is the OR-style "cost-optimal, no error guarantee" counterpart to the water-filling split.
  - Effort: 4-6 h.

### Other family-C items
- Kim, T., Kadekodi, S., Merchant, A., Nema, P., Menon, J. P., Rashmi, K. V., & Ganger, G. R. (2026). TCO-driven storage provisioning for exascale data centers. *EuroSys 2026*, pp. 1005-1022. https://doi.org/10.1145/3767295.3803599. Group-level cost optimisation in storage fleets. Context for the cost model; not an alarm method.
- Xia et al. (2026) PawsPro, *FGCS* (see Family A, "Other"): prediction plus "optimal decision" for HDDs. Abstract unavailable; check the full text.
- Bose, S., & Bartroff, J. L. (2025). Weighted asymptotically optimal sequential testing. arXiv:2511.07588 (preprint). Prior-weighted sequential multiple testing with FWER control: weights play the role of our allocation. Theory only.
- Grey literature, UNVERIFIED (existence confirmed in OpenAlex, content not read, excluded):
  - Muñoz Guerrero, L. E. (2026). Out-of-sample comparison of budgeted disk replacement by risk density and age on one operator's 2019 drive statistics. Zenodo doi:10.5281/zenodo.24321250.
  - Serebriakov, I. (2026). Separating prediction and scheduling effects in disk-failure warning evaluation. Zenodo doi:10.5281/zenodo.23648576.
  - Promjiraprawat et al. (2026), figshare (see B_datasets.md).

---

## Excluded as UNVERIFIABLE or not credible
- All Zenodo/figshare deposits listed above (content not checked).
- "GTST-HDD: A graph-temporal survival transformer for hard drive failure prediction" (Khaleel, 2026, *Int. J. Informatics and Data Science Research*): no DOI in OpenAlex, venue not established.
- Low-profile-venue LLM/SSD scoring papers returned by OpenAlex searches.

---

## Recommended comparator set (7 methods)

Selection criteria: published 2025-2026; at least 2 from family A and 2 from family B; implementable faithfully in a few days (about 50-65 h in total); each answers a distinct reviewer question.

| # | Method (citation) | Family | Role in the paper | Code | Est. hours |
|---|---|---|---|---|---|
| 1 | XGBoost on explainable SMART time-series features (Li et al., EAAI 2025, doi:10.1016/j.engappai.2025.110674) | A | SOTA tree model on Backblaze with per-drive FDR/FAR; threshold set to the budget on 2023 | none found | 10-14 |
| 2 | Cost-aware 1D-CNN (Ahmed & Green, Neural Comput. Appl. 37(2), 2025, doi:10.1007/s00521-024-10479-6) | A | Deep sequence model on Backblaze, same calibration | none found | 8-12 |
| 3 | Quarterly retraining / model selection (Lyu et al., Empir. Softw. Eng. 31(4):89, 2026, doi:10.1007/s10664-026-10834-2) applied to #1 | A (online) | Does periodic re-calibration fix horizon-bound rules under drift? | public | 6-8 |
| 4 | Learn-then-Test (Angelopoulos et al., Ann. Appl. Stat. 19(2), 2025, doi:10.1214/24-AOAS1998) on #1's score | B | Strongest fixed-horizon guarantee: P(healthy drive flagged in the year) <= alpha | public | 4-6 |
| 5 | Conformal anomaly detection + BH (Hennhöfer et al., PMLR 2026, arXiv:2605.13642; with Kundačina et al., IEEE Access 2025) on X_t | B | Per-day FPR/FDR guarantee vs lifetime guarantee | public (`nonconform`) | 4-6 |
| 6 | Conditional conformal test martingale per drive (Shaer et al., ICML 2026, arXiv:2602.13848) | B | Nonparametric anytime-valid rival at the same 1/alpha_i threshold | public | 8-12 |
| 7 | Allocation rivals: e-Bonferroni (uniform) / e-BH multistream (Dandapanthula & Ramdas 2025, arXiv:2501.04130) and adaptive spending (Spertus et al. 2026, arXiv:2612.02016) | B/C | Is water-filling better than uniform and than data-adaptive spending? | none found | 10-14 |

Notes on the set:
- #7 rests on two arXiv preprints (clearly marked). Its uniform e-Bonferroni arm is already in DESIGN.md, and both are the canonical, most recent references for the step being compared.
- If only peer-reviewed work is wanted for #7, cite Wang, Dandapanthula & Ramdas (2025, SPL) for e-BH and Tavyrikov et al. (2026, EJS) for e-processes in multiple testing, and keep the same implementation.
- Optional add-ons, each worth one sentence and an appendix row:
  - Yao, Sun & Gang (JASA 2026) SAVA, for RQ4 (open fleet).
  - Ram & Ramdas (2026, arXiv) bounded-mean e-detector (ARL vs PFA).
  - Cai, de Jonge & Teunter (EJOR 2025), cost-optimal thresholds with no guarantee.
- DiskAdapt (POMACS 2025) should be cited as the 2025 transformer state of the art and the reason for not reimplementing it stated (no public code; pretraining across models needs days of GPU time). Implementing it unfaithfully would draw more criticism than leaving it out.
