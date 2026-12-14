# A. Anytime-valid monitoring on real data, multi-stream false-alarm control, and false-alarm reporting in fleet predictive maintenance

Searched 14 December 2026. Sources: OpenAlex API (`/works?search=`, plus a source filter on IJDSA, OpenAlex id S4210195017),
arXiv API (`export.arxiv.org/api/query`; the API was heavily rate-limited during the session, so most arXiv records were
checked through their arXiv DOI `10.48550/arxiv.<id>` in OpenAlex). Every entry below resolved to a record with the stated title,
authors, year and venue. "Abstract read" means the OpenAlex abstract was read; full texts were NOT read. Items marked
"abstract not available" were verified on title/authors/venue only and must be read before they are cited for a specific claim.

Scope: works that are NOT already in `amms-budget/literature/A_*.md`, `B_*.md` and `amms-budget/paper/refs.bib`, except
where a cross-reference is needed (marked "[prior bib]"). Theory papers (e-detectors, e-BH, testing by betting, Ville) are
assumed known from that bibliography.

---

## 1. Anytime-valid (e-process / confidence-sequence / betting) methods applied to real operational data

1. **Lindon, M., Sanden, C., & Shirikian, V. (2022).** Rapid regression detection in software deployments through sequential
   testing. *Proc. ACM SIGKDD (KDD '22)*, 3336-3346. https://doi.org/10.1145/3534678.3539099. OpenAlex W4281768203. Abstract read.
   - Sequential tests of stochastic order / equality in distribution used to monitor canary deployments continuously at Netflix,
     with strict false-detection control. *Relation:* the clearest production (IT-operations) deployment of anytime-valid
     monitoring; one stream (one canary vs. baseline) per test, no fleet-level budget split.

2. **Lindon, M., & Malek, A. (2022).** Anytime-valid inference for multinomial count data. *NeurIPS 2022*.
   https://doi.org/10.52202/068431-0204 (arXiv 2011.03567). OpenAlex W7133242314.
   - Conjugate-mixture e-processes / confidence sequences for count data, motivated by and applied to software canary testing.
     *Relation:* count-type (alarm/error-count) e-process usable for SMART error counters; single test.

3. **Lindon, M., & Kallus, N. (2025).** Anytime-valid A/B testing of counting processes. *AISTATS 2025*, PMLR 258, 3529-3537.
   https://proceedings.mlr.press/v258/lindon25a.html. OpenAlex W7238691431. Abstract read.
   - Closed-form e-process and confidence process for the rates of continuous-time counting processes (crash events, support
     calls). *Relation:* directly reusable for failure/event-rate streams (e.g., drive-failure counts per model); two-arm, not fleet.

4. **Sun, S. H., Sankararaman, A., & Narayanaswamy, B. M. (2024).** Online adaptive anomaly thresholding with confidence
   sequences. *ICML 2024*, PMLR 235, 47105-47132. https://proceedings.mlr.press/v235/sun24h.html. OpenAlex W7238651522. Abstract read.
   - Sets anomaly thresholds online via confidence sequences, with distribution-free guarantees on false-positive/negative rates
     under shift; motivated by infrastructure monitoring; synthetic and real datasets. *Relation:* the closest "anytime-valid
     threshold for an operational anomaly score" paper; per-stream rate guarantee, not a lifetime fleet guarantee.

5. **Capuccini, M., Pai, R. R., & Carlsson, L. (2025).** Testing by betting for anomaly detection in rental e-scooter GNSS traces.
   *Proceedings of Machine Learning Research*, 266, 633- (conference name to confirm on the PMLR page). https://proceedings.mlr.press/v266/capuccini25a.html. OpenAlex W7205657953. Abstract read.
   - Testing-by-betting on turning-angle sequences from a commercial e-scooter fleet (Voi), with formal false-positive control
     and low on-board compute "for deployment across large vehicle fleets". *Relation:* one of very few real-fleet betting
     applications; per-trip test, no allocation of a budget across vehicles.

6. **Arnold, S., Henzi, A., & Ziegel, J. F. (2023).** Sequentially valid tests for forecast calibration. *Annals of Applied
   Statistics*, 17(3), 1909-1935. https://doi.org/10.1214/22-aoas1697. OpenAlex W3204673088.
   - E-value tests of probabilistic-forecast calibration applied to real operational weather forecasts. *Relation:* shows how
     an applied journal accepts e-processes on real monitoring data; template for "monitor a deployed failure-probability model".

7. **Podkopaev, A., & Ramdas, A. (2022).** Tracking the risk of a deployed model and detecting harmful distribution shifts.
   *ICLR 2022*. https://doi.org/10.48550/arxiv.2110.06177. OpenAlex W3205339689. Abstract read.
   - Confidence-sequence tests that fire only when a deployed model's risk increases, valid under continuous monitoring.
     *Relation:* "harmful vs benign" alarms mirrors "failure vs benign SMART drift"; single model.

8. **Farran, T. (2026).** When your model stops working: anytime-valid calibration monitoring. arXiv 2603.13156.
   OpenAlex W7136236446. Abstract read.
   - Mixture e-process on PIT values ("PITMonitor") controlling Type I error over an unbounded horizon; evaluated only on a
     synthetic drift benchmark (river FriedmanDrift); notes longer delay under local drift. *Relation:* states the "any fixed
     test repeated forever eventually false-alarms" motivation in applied language; no real fleet data.

9. **Zhou, S., Ouyang, J., Xia, F., & Subbaswamy, A. (2026).** Learning to detect shifts in unstructured data streams via
   monitoring-by-betting. arXiv 2610.17399. OpenAlex W7221793667. Abstract read.
   - Betting-based changepoint detection with an adaptively learned witness function, keeping false-alarm validity.
     *Relation:* adaptive witness = learned anomaly score; supports using an ML score inside an e-detector on SMART features.

10. **Ortega-Fernandez, I., Kowalczyk, M., & Warr, K. (2026).** Anytime-valid detection of LLM weight exfiltration.
    arXiv 2610.11843. OpenAlex W7221179015. Abstract read.
    - Prompt-level e-process calibrated on benign traffic, controlling "the probability of any false alarm over an unbounded
      monitoring horizon" for inference servers. *Relation:* same guarantee as ours, in IT operations; per-server, calibration-
      transfer assumption made explicit (a useful template for null calibration on healthy drives).

11. **Zhang, Y., Zhou, P., Zhang, R., Lu, S., & Chai, T. (2025).** Semi-supervised concept drift detection and adaptation based
    on conformal martingale framework. *Journal of Process Control*, 147, 103374. https://doi.org/10.1016/j.jprocont.2025.103374.
    OpenAlex W4406825997. Abstract not available.
    - Conformal test martingales for drift detection in industrial process data. *Relation:* industrial conformal-martingale
      monitoring; must be read to confirm the data source and the error criterion.

12. **Kundačina, O., Vincan, V., Gojić, G., Ninković, V., et al. (2025).** Conformal anomaly detection for predictive maintenance
    in thermal power plants. *IEEE Access*, 13, 39738-. https://doi.org/10.1109/access.2025.3546451. OpenAlex W4408017345. Abstract read.
    - Conformal p-values with calibration-conditional adjustments to control the false-positive rate of PdM alarms on real
      plant data, under many dependent tests. *Relation:* the nearest PdM paper with a formal error guarantee; it is a per-time
      FPR (fixed-sample conformal), not an ever-false-alarm guarantee, and no fleet allocation.

13. **Spertus, J., Rémillard, B., Lyu, Y., & Nasri, B. (2026).** Model-assisted betting for multistream sequential change-point
    detection and localization. arXiv 2612.02016. OpenAlex W7242092139. [prior bib]
    - Only real-data multi-stream e-process application found (wastewater surveillance, 13 sites), with a predictable spending
      process over streams. *Relation:* the concurrent work; real data are public-health, not assets, and the spending is heuristic.

---

## 2. Multi-stream sequential detection with explicit false-alarm control across streams

14. **Chen, Y., & Li, X. (2023).** Compound sequential change-point detection in parallel data streams. *Statistica Sinica*.
    https://doi.org/10.5705/ss.202020.0508. OpenAlex W3178908987. Abstract read.
    - Each stream has its own change point and is deactivated after detection; controls the expected proportion of post-change
      streams among active streams at all times (Bayesian compound decision). *Relation:* a "fleet with removals" error
      criterion (like drives being replaced); numerical examples only, Bayesian not anytime-valid.

15. **Gong, T., Kipnis, A., & Xie, Y. (2024).** Higher-criticism for sparse multi-stream change-point detection. arXiv 2409.15597.
    OpenAlex W4403786389. Abstract read.
    - Combines per-stream change tests with higher criticism and identifies affected streams; delay lower bound. *Relation:*
      global (any-stream) detection with sparse changes; ARL-type calibration, theory and simulation.

16. **Halme, T., & Koivunen, V. (2026).** Multi-stream quickest change detection: foundations and recent advances. *Entropy*,
    28(5), 566. https://doi.org/10.3390/e28050566. OpenAlex W7161823694. Abstract read.
    - Survey of high-dimensional/multi-sensor QCD, sampling constraints and multiple detections (FDR-type criteria). *Relation:*
      recent survey to cite for the multi-stream landscape; real fleet applications are not its focus.

17. **Du, L., & Wen, M. (2023).** False discovery rate approach to dynamic change detection. *Journal of Multivariate Analysis*,
    105224. https://doi.org/10.1016/j.jmva.2023.105224. OpenAlex W4385454431.
    - FDR control for change detection across many streams over time. *Relation:* FDR-over-streams alternative to our FWER-type
      lifetime budget; asymptotic, not anytime-valid.

18. **Krönert, E., Célisse, A., & Hattab, D. (2023).** FDR control for online anomaly detection. arXiv 2312.01969.
    OpenAlex W4389330938. Abstract read.
    - Online multiple-testing procedure for anomaly detection controlling FDR via local mFDR control. *Relation:* online FDR over
      time points of one series; contrasts with our ever-false-alarm (FWER over time and assets) criterion.

19. **Huang, Y., & Veeravalli, V. V. (2026).** Finite-horizon quickest change detection balancing latency with false alarm
    probability. *Sequential Analysis*, 45(4), 561-. https://doi.org/10.1080/07474946.2026.2636106. OpenAlex W7140293334. Abstract read.
    - Uses the probability of a false alarm before a finite horizon (PFA) as the error metric and derives order-optimal detectors.
      *Relation:* closest classical analogue of a lifetime PFA; but horizon-bound, which is exactly what anytime validity removes.

20. **Frittoli, L., Carrera, D., & Boracchi, G. (2021).** Change detection in multivariate datastreams controlling false alarms.
    *ECML PKDD 2021*, LNCS. https://doi.org/10.1007/978-3-030-86486-6_26. OpenAlex W3200043934.
    - Nonparametric multivariate change detection with ARL-calibrated thresholds (QuantTree-type). *Relation:* data-mining-venue
      precedent for "controlled false alarms" in streams; ARL not lifetime probability.

---

## 3. How fleet predictive-maintenance / failure-prediction papers on real data handle false alarms

### 3a. Hard drives (SMART / Backblaze)

21. **Hughes, G. F., Murray, J. F., Kreutz-Delgado, K., & Elkan, C. (2002).** Improved disk-drive failure warnings.
    *IEEE Transactions on Reliability*, 51(3), 350-357. https://doi.org/10.1109/tr.2002.802886. OpenAlex W2114739461. Abstract read.
    - Replaces SMART threshold warnings by distribution-free rank-sum hypothesis tests; states the operational requirement that
      the false-alarm rate be about 0.2% of drives per year (else ~20% of returns are good drives at ~1% AFR). *Relation:* the
      canonical "false alarms per drive-year" budget; a fixed-sample test repeated over time, so the per-year rate is not a
      lifetime guarantee. Key motivation and baseline for the Backblaze study.

22. **Murray, J. F., Hughes, G. F., & Kreutz-Delgado, K. (2005).** Machine learning methods for predicting failures in hard
    drives: a multiple-instance application. *Journal of Machine Learning Research*, 6, 783-816. OpenAlex W2119381450.
    - Compares rank-sum tests, SVMs and multiple-instance naive Bayes; reports detection at fixed low false-alarm rates.
      *Relation:* establishes FAR-at-detection reporting in the HDD literature.

23. **Botezatu, M. M., Giurgiu, I., Bogojeska, J., & Wiesmann, D. (2016).** Predicting disk replacement towards reliable data
    centers. *KDD 2016*, 39-48. https://doi.org/10.1145/2939672.2939699. OpenAlex W2509298940. Abstract read.
    - SMART-based pipeline on >30,000 disks (17 months) predicting replacement 10-15 days ahead with ~98% accuracy.
      *Relation:* typical accuracy-centred reporting; false alarms per fleet-year not controlled.

24. **Lu, S., Luo, B., Patel, T., Yao, Y., Tiwari, D., & Shi, W. (2020).** Making disk failure predictions SMARTer.
    *USENIX FAST 2020*, 151-167. https://www.usenix.org/system/files/fast20-lu.pdf. OpenAlex W3005434125. Abstract not available.
    - Large production study adding performance and location signals to SMART for failure prediction. *Relation:* production-
      scale fleet evidence; reports precision/recall/FPR, no sequential error control.

25. **Han, S., Lee, P. P. C., Shen, Z., He, C., Liu, Y., & Huang, T. (2022).** StreamDFP: a general stream mining framework for
    adaptive disk failure prediction. *IEEE Transactions on Computers*, 72(2), 520-. https://doi.org/10.1109/tc.2022.3160365.
    OpenAlex W4226329490. Abstract read.
    - Online disk failure prediction with concept-drift adaptation, after measuring drift on production disk models.
      *Relation:* shows SMART streams drift, so a null calibrated once can break; motivates robust/nonparametric e-processes.

26. **Ircio, J., Lojo, A., Lozano, J. A., & Mori, U. (2022).** A multivariate time series streaming classifier for predicting
    hard drive failures. *IEEE Computational Intelligence Magazine*, 17(1), 102-. https://doi.org/10.1109/mci.2021.3129962.
    OpenAlex W4206669279. Abstract read.
    - Streaming SMART classifier detecting the onset of malfunction (Backblaze), addressing scarce, late-labelled failures.
      *Relation:* streaming framing close to ours; no false-alarm guarantee.

27. **Ahmed, J., & Green, R. C. (2023).** Cost aware LSTM model for predicting hard disk drive failures based on extremely
    imbalanced S.M.A.R.T. sensors data. *Engineering Applications of Artificial Intelligence*, 127, 107339.
    https://doi.org/10.1016/j.engappai.2023.107339. OpenAlex W4388259584. Abstract not available.
    - Cost-sensitive LSTM on Backblaze. *Relation:* cost of false vs missed alarms enters training loss, not a budget.

28. **Amer, A., & Long, D. D. E. (2026).** Drive failure and lifetime simulation in the Backblaze drive statistics corpus,
    2013-2026. arXiv 2611.27122. OpenAlex W7238751304. Abstract read.
    - 504,624 drives, 99 models, 2.0 million drive-years, 31,881 failures (Apr 2013-Jun 2026); model-specific hazards matter
      much more than lifetime-shape choices. *Relation:* up-to-date descriptive statistics of the dataset and evidence of strong
      between-model heterogeneity, i.e., the heterogeneity that makes a non-uniform budget split worthwhile.

### 3b. MetroPT / Metro do Porto (air production unit)

29. **Veloso, B., Ribeiro, R. P., Gama, J., & Pereira, P. M. (2022).** The MetroPT dataset for predictive maintenance.
    *Scientific Data*, 9, 764. https://doi.org/10.1038/s41597-022-01877-3. OpenAlex W4311822533. Abstract read.
    - Data descriptor: analog/digital/GPS signals from Metro do Porto trains collected in 2022 for online anomaly detection and
      failure prediction. *Relation:* dataset citation; MetroPT-3 is a single APU, so it provides few independent assets.

30. **Davari, N., Veloso, B., Ribeiro, R. P., & Gama, J. (2024).** Detecting and explaining anomalies in the air production unit
    of a train. *Proc. ACM SAC 2024*, 358-. https://doi.org/10.1145/3605098.3635906. OpenAlex W4398186476. Abstract read.
    - LSTM autoencoder on MetroPT-3, claimed to reduce false alarms; reported via F1/precision/recall, with SHAP explanations.
      *Relation:* false alarms are a stated goal but reported only as point-wise precision; no rate per operating time.

31. **Gama, J., Ribeiro, R. P., Mastelini, S. M., Davari, N., & Veloso, B. (2024).** From fault detection to anomaly explanation:
    a case study on predictive maintenance. *Journal of Web Semantics*, 81, 100821. https://doi.org/10.1016/j.websem.2024.100821.
    OpenAlex W4396919242.
    - Online fault detection plus explanation on Metro do Porto data. *Relation:* same group's reference pipeline; uses
      alarm-level smoothing rules rather than error guarantees.

32. **García-Méndez, S., de Arriba-Pérez, F., Leal, F., Veloso, B., et al. (2025).** An explainable machine learning framework for
    railway predictive maintenance using data streams from the metro operator of Portugal. *Scientific Reports*, 15, 27495.
    https://doi.org/10.1038/s41598-025-08084-1. OpenAlex W4412704758. Abstract read.
    - Online feature construction, incremental classification and natural-language explanations on MetroPT. *Relation:*
      supervised, classification metrics; no false-alarm budget.

33. **Toribio, L., Veloso, B., Gama, J., & Zafra, A. (2025).** A two-stage framework for early failure detection in predictive
    maintenance: a case study on metro trains. *Neurocomputing*, 670, 132506. https://doi.org/10.1016/j.neucom.2025.132506.
    OpenAlex W7117579762. Abstract read.
    - Forecast sensor signals, then run anomaly detectors on the forecasts to gain lead time. *Relation:* lead-time vs false-
      alarm trade-off is tuned empirically; candidate comparator on MetroPT.

34. **Jakobs, M., Veloso, B., & Gama, J. (2026).** Interpretable rules for online failure prediction: a case study on Metro do
    Porto datasets. *International Journal of Data Science and Analytics*, 22(1), 59-. https://doi.org/10.1007/s41060-026-01039-3.
    OpenAlex W7128384663. Abstract read.
    - Online rule learning producing short, high-support rules covering detected failures; compared with AMRules on two
      Metro do Porto datasets. *Relation:* IJDSA precedent on the same data; interpretability-focused, no error control. Key
      journal-fit reference.

### 3c. Other fleets, benchmarks and IJDSA precedents

35. **Chu, R., Chik, L., Song, Y., & Chan, J. (2025).** Real-time fuel leakage detection via online change point detection.
    *International Journal of Data Science and Analytics*, 20(7), 6583-. https://doi.org/10.1007/s41060-025-00841-9.
    OpenAlex W4412961742. Abstract read.
    - Memory-based online change-point detection (MOCPD) with adaptive threshold for underground fuel tanks at service
      stations; evaluated by recall and precision. *Relation:* IJDSA precedent for online change detection on real multi-site
      data; thresholds adaptive but without a false-alarm guarantee or budget across sites.

36. **Lukats, D., Zielinski, O., Hahn, A., & Stahl, F. (2024).** A benchmark and survey of fully unsupervised concept drift
    detectors on real-world data streams. *International Journal of Data Science and Analytics*, 19(1), 1-.
    https://doi.org/10.1007/s41060-024-00620-y. OpenAlex W4401898187. Abstract read.
    - Benchmarks ten label-free drift detectors on real streams. *Relation:* IJDSA precedent for benchmarking detectors on real
      streams; the detectors are calibrated heuristically, none anytime-valid.

37. **Papadopoulos, A., Giannoulidis, A., Gounaris, A., & Paparrizos, J. (2026).** The power of anomaly detection in predictive
    maintenance [Experiments & Analysis]. *Proc. ACM on Management of Data*, 4(3). https://doi.org/10.1145/3802119.
    OpenAlex W7161592845. Abstract read.
    - Large experimental study of time-series anomaly detectors for PdM on public datasets with statistical analysis and
      online applicability. *Relation:* the most recent PdM benchmark; evaluation via PdM-specific accuracy metrics, not a
      false-alarm guarantee; useful for choosing the score fed to the e-process.

38. **Gück, C., Roelofs, C. M. A., & Faulstich, S. (2024).** CARE to Compare: a real-world benchmark dataset for early fault
    detection in wind turbine data. *Data*, 9(12), 138. https://doi.org/10.3390/data9120138. OpenAlex W4404700659. Abstract read.
    - 36 turbines, 3 farms, 89 turbine-years, 44 labelled pre-fault windows and 51 normal series, with a score that rewards
      coverage, accuracy, reliability (few false alarms on normal series) and earliness. *Relation:* a second multi-asset real
      dataset with explicit false-alarm-aware scoring; strong candidate for a robustness study.

39. **Nogueira, W. F., Michalski, M. A. C., Melani, A. H. A., Custodio, L. D. R. S., et al. (2026).** Anomaly detection in wind
    turbines: persistence-based alarm confirmation for false-alarm mitigation and detection-latency trade-offs. *Sensors*, 26(12),
    3896. https://doi.org/10.3390/s26123896. OpenAlex W7165131621. Abstract read.
    - Shows that alarm behaviour depends on the confirmation (persistence) rule more than on the anomaly model; quantifies the
      false-alarm/latency trade-off. *Relation:* industrial practice controls false alarms by ad hoc persistence rules; an
      e-process gives the same trade-off with a stated guarantee.

40. **Fan, Y., Nowaczyk, S., & Rögnvaldsson, T. (2015).** Evaluation of self-organized approach for predicting compressor faults
    in a city bus fleet. *Procedia Computer Science*, 53, 447-. https://doi.org/10.1016/j.procs.2015.07.322. OpenAlex W2249699048.
    Abstract read. See also Rögnvaldsson, Nowaczyk, Byttner, Prytz & Svensson (2018), Self-monitoring for maintenance of vehicle
    fleets, *Data Mining and Knowledge Discovery*, 32(2), 344-384, https://doi.org/10.1007/s10618-017-0538-6 (OpenAlex W2750352083).
    - COSMO: compares each bus's air-pressure signal histogram with the rest of the fleet (19 buses, 3 years) and flags
      deviations, matched to workshop records; detects compressor failures before road failure. *Relation:* the fleet-consensus
      precedent (air compressors, like MetroPT); deviation scores are p-value-like per bus but with no fleet-level error control.

41. **Hundman, K., Constantinou, V., Laporte, C., Colwell, I., & Söderström, T. (2018).** Detecting spacecraft anomalies using
    LSTMs and nonparametric dynamic thresholding. *KDD 2018*, 387-395. https://doi.org/10.1145/3219819.3219845. OpenAlex W2786827964.
    Abstract read.
    - Multi-channel telemetry (SMAP, MSL) with nonparametric thresholds and explicit false-positive mitigation to reduce operator
      burden. *Relation:* widely cited multi-stream operational system where false alarms are handled by pruning heuristics.

(41 numbered entries; entry 40 bundles two papers by the same group. Entry 13 is a cross-reference to the prior bibliography.)

---

## What is missing (gaps, as of 14 December 2026)

1. **No anytime-valid (e-process) monitoring of a real multi-asset maintenance fleet.** Real-data e-process applications found are
   in software deployment (Netflix canaries, entries 1-3), e-scooter trips (5), forecast calibration (6), ML/LLM monitoring (7-10)
   and wastewater surveillance (13). None uses hard drives, railway compressors, wind turbines or any physical asset fleet. Searches
   combining "anytime-valid", "e-process", "e-value" or "testing by betting" with "predictive maintenance", "hard drive",
   "Backblaze", "MetroPT" or "fleet" returned no relevant result in OpenAlex or arXiv.

2. **No real-data test of how to split a fleet-level false-alarm budget across heterogeneous streams.** Multi-stream methods with
   cross-stream error control (14-20; Dandapanthula & Ramdas 2025 and Spertus et al. 2026 in the prior bibliography) are evaluated
   by simulation, or (Spertus et al.) on 13 public-health sites with a heuristic spending process. No paper estimates per-asset
   detectability (KL) and failure risk from real data, plugs them into an optimal allocation, and checks out-of-sample whether the
   realised fleet false-alarm count stays within budget and whether detection lead time improves over uniform splitting.

3. **False alarms in fleet PdM are reported as point-wise precision, F1 or per-window FPR, not as false alarms per asset-year with a
   guarantee.** MetroPT papers (30-34) and HDD papers (23-27) optimise accuracy; Hughes et al. (21) is the only source that states an
   operational budget (about 0.2% of drives per year), and their rank-sum test is a fixed-sample test repeated over time, so the
   per-year rate is not controlled over an open-ended service life. Industrial practice uses persistence rules (39), consensus
   deviations (40) or threshold pruning (41) without a stated error probability. A gap exists for an evaluation protocol in
   operational units (false alarms per 1,000 asset-years, alarms per week against operator capacity, median lead time before failure)
   paired with a provable bound.

4. **Real data violate the assumptions that guarantees rely on, and this has not been measured.** SMART streams drift over time and
   across drive models (25, 28); MetroPT has a single APU with few failures (29). Whether a null calibrated on healthy history keeps
   the anytime-valid bound in practice (calibration-transfer, cf. 10), and how much validity is lost when it does not, has not been
   measured on a real fleet. A study that reports the empirical ever-false-alarm frequency on healthy drives against the nominal alpha,
   for each allocation rule, would fill this gap.

5. **Fleet churn (assets entering and leaving) is not handled in the anytime-valid allocation literature.** Backblaze drives are
   added and retired continuously; Chen & Li (14) treat deactivation after detection in a Bayesian framework but not entry of new
   streams or budget recycling. Allocating budget to assets that arrive later (an open fleet) while keeping a fleet-lifetime
   guarantee is open.

6. **Journal-fit gap in IJDSA.** IJDSA has recent real-data PdM and online change-detection applications (34, 35, 36) but none with a
   formal false-alarm guarantee; anytime-valid inference does not appear in IJDSA search results. An Applications paper bringing
   e-detectors and budget allocation to Backblaze (main study: many heterogeneous assets) with MetroPT-3 (or CARE wind turbines, 38)
   as a secondary case would sit in an empty spot of that journal.

### Suggested comparators for the applied paper (from this search)
- Per-asset fixed thresholds tuned to a target FAR per drive-year (Hughes et al. 2002 style rank-sum / SMART thresholds).
- Persistence/confirmation rules on an ML anomaly score (Nogueira et al. 2026; Davari et al. 2024 LSTM-AE score).
- Confidence-sequence adaptive thresholds (Sun et al. 2024).
- Uniform e-Bonferroni split (prior bib) and Spertus-type spending (prior bib) vs. the water-filling optimum.

### Caveats
- arXiv API access was rate-limited; arXiv entries were verified through their arXiv DOIs in OpenAlex (and the arXiv API for
  2110.06177-era and MetroPT queries where it responded). Entries 8-10, 15, 18 and 28 are preprints.
- Entries 11, 24 and 27 were verified on title/authors/venue only (no abstract available); read before citing for specific claims.
- Page ranges given as "N-" have only a first page in OpenAlex.
