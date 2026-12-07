# Strand B bibliography: fleet / multi-stream monitoring (3) and maintenance optimisation with alarm thresholds and budgets (4)

Compiled 2026-12-07. Every entry below was resolved in OpenAlex (record ID given) and, where marked, in the arXiv API. DOIs are the DOIs stored in the OpenAlex record. Crossref not used. Characterisations ("solves / leaves open") come from titles and abstracts retrieved from OpenAlex/arXiv; where no abstract could be retrieved this is stated ("title-only").
Gray-zone items were excluded (e.g. banking inspection paper Kim & Xu 2023, Management Science, is not asset maintenance; various Zenodo/IJISRT/predatory-venue items were not used).

Notes on bibliographic discrepancies found during verification:
- Liu/Zhang/Mei "Scalable SUM-Shrinkage" is stored in OpenAlex as 2018, author order Mei, Liu, Zhang; the journal issue is Statistica Sinica vol. 29 (2019). Check the final BibTeX against the journal page.
- Woodall 1986 "Weaknesses of the economic design of control charts" is stored in OpenAlex with authors Woodall, Lorenzen, Vance (it is the Technometrics paper plus the Lorenzen-Vance reply as one record). Cite as Woodall (1986) with the DOI.
- de Jonge & Scarf is stored as 2019 (online); print is EJOR vol. 285 (2020).
- OpenAlex gives Shin, Ramdas, Rinaldo (E-detectors) as 2023 (NEJSDS online); the volume year is 2024.

------------------------------------------------------------------------

## STRAND 3. Fleet / multi-unit monitoring and multi-stream change detection

1. Mei, Y. (2010). Efficient scalable schemes for monitoring a large number of data streams. Biometrika. DOI 10.1093/biomet/asq010. Verified: OpenAlex W1971084072.
   Solves: sum-of-local-CUSUM scheme, first-order optimal delay for every affected subset under one GLOBAL false-alarm constraint. Open: the global constraint is a single threshold on the sum; no per-stream lifetime budgets, no design of how the budget is divided across heterogeneous streams.

2. Xie, Y. and Siegmund, D. (2013). Sequential multi-sensor change-point detection. The Annals of Statistics. DOI 10.1214/13-aos1094. Verified: OpenAlex W2761707930.
   Solves: mixture/GLR detection when an unknown subset of sensors changes, with ARL approximations. Open: allocation across sensors is implicit through a common mixing parameter; no cost- or budget-driven asymmetric allocation.

3. Wang, Y. and Mei, Y. (2015). Large-scale multi-stream quickest change detection via shrinkage post-change estimation. IEEE Transactions on Information Theory. DOI 10.1109/tit.2015.2495361. Verified: OpenAlex W2103912032.
   Solves: shrinkage-based detectors for large numbers of streams with unknown post-change parameters. Open: single global ARL constraint, exchangeable streams.

4. Liu, K., Mei, Y. and Shi, J. (2014). An adaptive sampling strategy for online high-dimensional process monitoring. Technometrics. DOI 10.1080/00401706.2014.947005. Verified: OpenAlex W2045067839.
   Solves: top-R/adaptive sampling when only a subset of streams can be observed per time step (a sampling-budget constraint). Open: the budget is on observations, not on false alarms, and is not allocated by closed form.

5. Liu, K., Zhang, R. and Mei, Y. (2019 [OpenAlex: 2018]). Scalable SUM-shrinkage schemes for distributed monitoring large-scale data streams. Statistica Sinica. DOI 10.5705/ss.202015.0316. Verified: OpenAlex W2963178863.
   Solves: SUM-shrinkage statistic that is communication-light and asymptotically optimal. Open: global ARL again; no differentiated per-unit risk weights.

6. Chan, H. P. (2017). Optimal sequential detection in multi-stream data. The Annals of Statistics. DOI 10.1214/17-aos1546. Verified: OpenAlex W2273759851.
   Solves: sparsity-adaptive optimal detection when the number of affected streams is unknown. Open: homogeneous streams; no allocation problem.

7. Fellouris, G. and Sokolov, G. (2016). Second-order asymptotic optimality in multisensor sequential change detection. IEEE Transactions on Information Theory. DOI 10.1109/tit.2016.2549042. Verified: OpenAlex W2268537548.
   Solves: second-order optimality of sum-CUSUM-type multichannel rules. Open: same global-constraint structure; no budget optimisation across units.

8. Fellouris, G. and Tartakovsky, A. G. (2017). Multichannel sequential detection, Part I: non-i.i.d. data. IEEE Transactions on Information Theory. DOI 10.1109/tit.2017.2689785. Verified: OpenAlex W2233212058.
   Solves: first-order optimality for multichannel detection with general dependence. Open: detection/testing only, no decision-theoretic cost or budget allocation.

9. Song, Y. and Fellouris, G. (2019). Sequential multiple testing with generalized error control: an asymptotic optimality theory. The Annals of Statistics. DOI 10.1214/18-aos1737. Verified: OpenAlex W2513551071.
   Solves: sequential testing of many hypotheses under generalised familywise/FDR-type error control with optimal expected sample size. Open: terminal decisions per hypothesis, not continuous anytime-valid alarming with re-commissioning; no per-asset weights for the error budget.

10. Gandy, A. and Lau, F. D.-H. (2013). Non-restarting cumulative sum charts and control of the false discovery rate. Biometrika. DOI 10.1093/biomet/ass066. Verified: OpenAlex W2122581186.
    Solves: FDR control across many CUSUM charts (via non-restarting charts and BH-type thresholding). Open: FDR is a rate criterion, not a lifetime false-alarm budget per unit; no cost-weighted allocation.

11. Dandapanthula, S. and Ramdas, A. (2025). Multiple testing in multi-stream sequential change detection. arXiv:2501.04130. Verified: arXiv 2501.04130 (v5) and OpenAlex W4406230941; DOI 10.48550/arxiv.2501.04130.
    Solves: shows any finite-ARL procedure has worst-case FDR/FWER 1; introduces "error over patience" and controls it with e-detectors plus e-BH / e-Bonferroni. Open: error is controlled but not optimally apportioned across heterogeneous units; no closed-form allocation or delay-gain formula. VERY CLOSE ANCESTOR of our framework.

12. Spertus, J., Remillard, B., Lyu, Y. and Nasri, B. (2026). Model-assisted betting for multistream sequential change-point detection and localization. arXiv:2612.02016. Verified: arXiv 2612.02016v1 (2026-12-01) and OpenAlex W7242092139; DOI 10.48550/arxiv.2612.02016.
    Solves: a "spending process" (a user-chosen probability distribution over streams) splits the global ARL/PFA budget across streams via test supermartingales; informative spending beats uniform Bonferroni. Open: weights are modelled/learned heuristically (proximity graph), not derived as the optimum of a convex programme; no operator tiers, no re-commissioning, no weighted-KL gain law. CLOSEST single competitor; read in full before submission.

13. Lee, S., Chen, Y. and Li, X. (2026). Sequential change-point detection with FDR control in reconfigurable sensor networks. IEEE Transactions on Information Theory. DOI 10.1109/tit.2026.3669453. Verified: OpenAlex W7133225791.
    Solves: e-value detectors with time-uniform FDR control when the active sensor set changes. Open: FDR not a budget, no cost-weighted allocation across assets.

14. Shin, J., Ramdas, A. and Rinaldo, A. (2023/2024). E-detectors: a nonparametric framework for sequential change detection. The New England Journal of Statistics in Data Science. DOI 10.51387/23-nejsds51. Verified: OpenAlex W4389226123.
    Solves: e-process-based change detection with ARL control, nonparametric. Open: single stream; fleet allocation not addressed.

15. Xu, Z. and Ramdas, A. (2024). Online multiple testing with e-values. AISTATS 2024 (PMLR). arXiv:2311.06412; DOI 10.48550/arxiv.2311.06412. Verified: arXiv 2311.06412 and OpenAlex W4388684564.
    Solves: online FDR with e-values under arbitrary dependence (e-LOND). Open: hypotheses are a stream of tests, not a fixed fleet of continuously monitored units with per-unit lifetime budgets.

16. Xie, L., Zou, S., Xie, Y. and Veeravalli, V. V. (2021). Sequential (quickest) change detection: classical results and new directions. IEEE Journal on Selected Areas in Information Theory. DOI 10.1109/jsait.2021.3072962. Verified: OpenAlex W3152994159.
    Solves: survey of QCD including multi-stream, sparse and decentralised settings. Open: not a source of fleet-level budget allocation; use as the general reference.

17. Halme, T. and Koivunen, V. (2026). Multi-stream quickest change detection: foundations and recent advances. Entropy 28(5):566. DOI 10.3390/e28050566. Verified: OpenAlex W7161823694.
    Solves: 2026 overview of high-dimensional multi-sensor QCD, sparsity, sampling constraints, multiple detections. Open: confirms literature gap on cost-aware per-stream error-budget allocation (no such section in the abstract).

18. Halme, T., Veeravalli, V. V. and Koivunen, V. (2025). Quickest change detection for multiple data streams using the James-Stein estimator. IEEE Transactions on Information Theory. DOI 10.1109/tit.2025.3588661. Verified: OpenAlex W4412404349.
    Solves: shrinkage QCD for many streams. Open: single global false-alarm constraint.

19. Zhao, X., Hu, J., Mei, Y. and Yan, H. (2022). Adaptive partially observed sequential change detection and isolation. Technometrics. DOI 10.1080/00401706.2022.2124307. Verified: OpenAlex W4295693667.
    Solves: detection and isolation when only some streams can be observed. Open: resource constraint is sensing, not alarm budget.

20. Lepore, A., Palumbo, B. and Sposito, G. (2022). Neural network based control charting for multiple stream processes with an application to HVAC systems in passenger railway vehicles. Applied Stochastic Models in Business and Industry. DOI 10.1002/asmb.2702. Verified: OpenAlex W4283767544.
    Solves: multiple-stream control charting on a rail fleet application. Open: per-stream charts, no explicit global false-alarm budget design.

21. Basora, L., Bry, P., Olive, X. and Freeman, F. C. (2021). Aircraft fleet health monitoring with anomaly detection techniques. Aerospace 8(4):103. DOI 10.3390/aerospace8040103. Verified: OpenAlex W3156011565.
    Solves: fleet-level anomaly detection for aircraft health with operational data. Open: thresholds tuned empirically; no lifetime false-alarm guarantee across the fleet.

22. Rognvaldsson, T., Nowaczyk, S., Byttner, S., Prytz, R. et al. (2017 online; DMKD 2018). Self-monitoring for maintenance of vehicle fleets. Data Mining and Knowledge Discovery. DOI 10.1007/s10618-017-0538-6. Verified: OpenAlex W2750352083.
    Solves: fleet-comparison (peer-unit) self-monitoring for truck/bus fleets. Open: peer-based deviation scores, no formal error-rate budget.

23. Jenkel, L., Jonas, S. and Meyer, A. (2023). Privacy-preserving fleet-wide learning of wind turbine conditions with federated learning. Energies 16(17):6377. DOI 10.3390/en16176377. Verified: OpenAlex W4386410429.
    Solves: information sharing across turbines for condition models. Open: modelling transfer, no alarm calibration or budget.

24. Bull, L. A., Di Francesco, D., Dhada, M., Steinert, O. et al. (2023 [OpenAlex: 2022]). Hierarchical Bayesian modeling for knowledge transfer across engineering fleets via multitask learning. Computer-Aided Civil and Infrastructure Engineering. DOI 10.1111/mice.12901. Verified: OpenAlex W4290731936.
    Solves: partial pooling across units of a fleet (e.g. wind turbines). Open: predictive modelling; no sequential false-alarm control.

25. Gardner, P. A., Bull, L. A., Dervilis, N. and Worden, K. (2021). On the application of kernelised Bayesian transfer learning to population-based structural health monitoring. Mechanical Systems and Signal Processing. DOI 10.1016/j.ymssp.2021.108519. Verified: OpenAlex W3213676168.
    Solves: transfer of labelled health states across structures in a population. Open: classification, no anytime-valid alarm design; population-based SHM link for our structural setting.

26. Worden, K., Bull, L. A., Gardner, P., Gosliga, J. et al. (2020). A brief introduction to recent developments in population-based structural health monitoring. Frontiers in Built Environment. DOI 10.3389/fbuil.2020.00146. Verified: OpenAlex W3083946283.
    Solves: framing of population-based SHM. Open: no statistical alarm budgeting.

27. Hartwell, A., Montana, F. J., Jacobs, W. R., Kadirkamanathan, V. et al. (2024). Distributed digital twins for health monitoring: resource constrained aero-engine fleet management. The Aeronautical Journal. DOI 10.1017/aer.2024.23. Verified: OpenAlex W4394816852.
    Solves: fleet monitoring under compute/communication constraints. Open: resource model is computational, not inspection/false-alarm.

(27 entries; entries 26-27 are optional "context" entries and can be dropped to meet 25.)

Related methodological analogues (multiple testing, optimal weights) cited in the overlap section below: Dobriban et al. 2015 (W1462541646), Heller-Krieger-Rosset 2022 (W3145988652).

------------------------------------------------------------------------

## STRAND 4. Maintenance optimisation, alarm/inspection budgets, thresholds as decision variables

1. Duncan, A. J. (1956). The economic design of X-bar charts used to maintain current control of a process. Journal of the American Statistical Association 51(274). DOI 10.1080/01621459.1956.10501322. Verified: OpenAlex W2029591120.
   Solves: foundational cost model choosing sample size, interval and limits. Open: single chart; false-alarm cost is a per-chart parameter, no fleet-level budget coupling.

2. Lorenzen, T. J. and Vance, L. C. (1986). The economic design of control charts: a unified approach. Technometrics 28(1). DOI 10.1080/00401706.1986.10488092. Verified: OpenAlex W4236980956.
   Solves: unified cost function for chart design. Open: single process; no joint design across many charts under a common budget.

3. Woodall, W. H. (1986). Weaknesses of the economic design of control charts. Technometrics 28(4). DOI 10.1080/00401706.1986.10488171. Verified: OpenAlex W2079193663 (record lists Woodall, Lorenzen, Vance).
   Solves: shows economic designs give high false-alarm rates; motivates economic-statistical design with false-alarm constraints. Open: motivates our explicit false-alarm budget.

4. Celano, G. (2011). On the constrained economic design of control charts: a literature review. Production 21(2). DOI 10.1590/s0103-65132011005000014. Verified: OpenAlex W2151215702.
   Solves: review of statistical-constraint (ARL) economic designs. Open: constraints are per chart.

5. Haridy, S., Maged, A., Alherimi, N., Shamsuzzaman, M. et al. (2024). Optimization design of control charts: a systematic review. Quality and Reliability Engineering International. DOI 10.1002/qre.3490. Verified: OpenAlex W4391718668.
   Solves: recent systematic review of economic / statistical / economic-statistical designs. Open: no treatment of fleets of charts under a shared false-alarm budget (confirm by reading the full text).

6. Ahmadi Javid, A. and Ebadi, M. (2020). Economic design of memory-type control charts: the fallacy of the formula proposed by Lorenzen and Vance (1986). Computational Statistics. DOI 10.1007/s00180-020-01019-6. Verified: OpenAlex W2745495281.
   Solves: corrects the L-V cost formula for memory charts. Open: single chart; useful to avoid propagating the known error.

7. Alaswad, S. and Xiang, Y. (2017 [OpenAlex: 2016]). A review on condition-based maintenance optimization models for stochastically deteriorating system. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2016.08.009. Verified: OpenAlex W2516153342.
   Solves: authoritative CBM review including control-limit (threshold) policies. Open: thresholds are on degradation state, not on detector false-alarm budgets.

8. de Jonge, B. and Scarf, P. A. (2020 [OpenAlex: 2019]). A review on maintenance optimization. European Journal of Operational Research. DOI 10.1016/j.ejor.2019.09.047. Verified: OpenAlex W2975677389.
   Solves: broad review of maintenance optimisation. Open: general background.

9. Zhao, X., Chen, P. and Tang, L. C. (2025). Condition-based maintenance via Markov decision processes: a review. Frontiers of Engineering Management. DOI 10.1007/s42524-024-4130-7. Verified: OpenAlex W4406711938.
   Solves: MDP/POMDP CBM review, structural results for control-limit policies. Open: detector false-alarm rate rarely a decision variable.

10. Pinciroli, L., Baraldi, P. and Zio, E. (2023). Maintenance optimization in industry 4.0. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2023.109204. Verified: OpenAlex W4322505825.
    Solves: current-state review incl. PHM-based decision making. Open: background.

11. de Pater, I., Reijns, A. and Mitici, M. (2022). Alarm-based predictive maintenance scheduling for aircraft engines with imperfect remaining useful life prognostics. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2022.108341. Verified: OpenAlex W4210516747.
    Solves: fleet scheduling in which prognostic alarms trigger maintenance, with a safety factor. Open: alarm rule is fixed, not optimised against a fleet-wide false-alarm budget.

12. Kamariotis, A., Tatsis, K., Chatzi, E., Goebel, K. et al. (2023). A metric for assessing and optimizing data-driven prognostic algorithms for predictive maintenance. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2023.109723. Verified: OpenAlex W4387492920.
    Solves: decision-theoretic (cost) metric to tune prognostic algorithms for maintenance. Open: single asset/algorithm; no joint multi-unit threshold allocation.

13. Lee, J. and Mitici, M. (2023 [OpenAlex: 2022]). Deep reinforcement learning for predictive aircraft maintenance using probabilistic remaining-useful-life prognostics. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2022.108908. Verified: OpenAlex W4307290295.
    Solves: RL for fleet maintenance scheduling from probabilistic RUL. Open: no closed-form allocation, no false-alarm guarantee.

14. Bai, Y., Yang, J., Zhang, C., Zhang, Y. et al. (2026). Optimal predictive maintenance policy of aircraft component with false alarm rate and missing alarm rate. Computers & Industrial Engineering. DOI 10.1016/j.cie.2026.112500. Verified: OpenAlex W7225415878 (title-only; no abstract retrievable).
    Solves (per title): a PM policy that takes false- and missed-alarm rates of the predictor as inputs and optimises the policy. Open (to verify): single component; rates are given, not allocated across a fleet under a total budget. Obtain full text before citing a contrast.

15. Lee, G. J., Park, D., Jeong, S.-H. and Kim, J. H. (2025). Flight-state-driven threshold optimization framework for rotorcraft HUMS. Aerospace 12(12):1110. DOI 10.3390/aerospace12121110. Verified: OpenAlex W4417360738.
    Solves: data-driven threshold re-estimation reducing background alarm rate on in-service rotorcraft. Open: per-indicator empirical thresholds; no lifetime budget or optimality result.

16. Nogueira, W. F. et al. (2026). Anomaly detection in wind turbines: persistence-based alarm confirmation for false-alarm mitigation and detection-latency trade-offs. Sensors 26(12):3896. DOI 10.3390/s26123896. Verified: OpenAlex W7165131621.
    Solves: false-alarm versus latency trade-off from alarm persistence rules. Open: empirical, single-turbine-model evaluation, no budget allocation.

17. Heydari, V. and Nyarko, K. (2026). Alarm-budgeted event-level evaluation of ICS anomaly detection: lessons from SWaT and WaDi. IEEE Access. DOI 10.1109/access.2026.3659034. Verified: OpenAlex W7125953790.
    Solves: calibrates detectors to a target alarm-event rate under limited operator capacity, then evaluates delay and misses. Open: an evaluation protocol with one detector per stream, not an optimal split of the alarm budget across units; supports the human-centric argument.

18. Mancuso, A., Compare, M., Salo, A. and Zio, E. (2021). Optimal prognostics and health management-driven inspection and maintenance strategies for industrial systems. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2021.107536. Verified: OpenAlex W3130682076.
    Solves: MILP choosing inspection/maintenance for PHM-equipped systems under budget and chance constraints. Open: monetary budget, not false-alarm budget; detector performance enters as given.

19. Demirci, E. Z., Arts, J. and van Houtum, G.-J. (2024). A restless bandit approach for capacitated condition based maintenance scheduling. Flexible Services and Manufacturing Journal. DOI 10.1007/s10696-024-09544-y. Verified: OpenAlex W4399601099.
    Solves: Whittle-index policy for many deteriorating machines with a limited number of maintenance workers. Open: state observed/assumed; monitoring false alarms not modelled.

20. Zhu, Y., Li, D., Hu, S., Xia, T. et al. (2026). Index policy for condition-based maintenance scheduling of aircraft fleet with limited technicians. European Journal of Operational Research. DOI 10.1016/j.ejor.2026.07.020. Verified: OpenAlex W7169549154 (title-only).
    Solves (per title): fleet CBM scheduling under a technician (crew) constraint. Open (to verify): alarm calibration not the decision variable.

21. Tseremoglou, I., van Kessel, P. J. and Santos, B. F. (2023). A comparative study of optimization models for condition-based maintenance scheduling of an aircraft fleet. Aerospace 10(2):120. DOI 10.3390/aerospace10020120. Verified: OpenAlex W4318473096.
    Solves: compares MILP/heuristics for fleet CBM scheduling with capacity limits. Open: prognostic uncertainty enters as given.

22. Shi, Y., Zhu, W., Xiang, Y. and Feng, Q. (2020). Condition-based maintenance optimization for multi-component systems subject to a system reliability requirement. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2020.107042. Verified: OpenAlex W3029002268.
    Solves: multi-component CBM with a system-level reliability constraint (a system budget). Open: constraint on reliability, not on false alarms.

23. Eggertsson, R., Eruguz, A. S., Basten, R. and Maillart, L. M. (2024). Maintenance optimization for multi-component systems with a single sensor. European Journal of Operational Research. DOI 10.1016/j.ejor.2024.08.016. Verified: OpenAlex W4401739407.
    Solves: partially observed multi-component maintenance with a shared sensor. Open: sensor information structure, not alarm thresholds.

24. Andriotis, C. P. and Papakonstantinou, K. G. (2021). Deep reinforcement learning driven inspection and maintenance planning under incomplete information and constraints. Reliability Engineering & System Safety. DOI 10.1016/j.ress.2021.107551. Verified: OpenAlex W3134861104.
    Solves: large-system I&M planning with budget/risk constraints via DRL. Open: no closed-form allocation, no statistical alarm guarantees.

25. Khatab, A., Diallo, C., Venkatadri, U., Liu, Z. et al. (2018). Optimization of the joint selective maintenance and repairperson assignment problem under imperfect maintenance. Computers & Industrial Engineering. DOI 10.1016/j.cie.2018.09.012. Verified: OpenAlex W2891261272.
    Solves: selective maintenance with limited repairpersons. Open: crew/resource side only.

26. Nicolai, R. P. and Dekker, R. (2008). Optimal maintenance of multi-component systems: a review. In Complex System Maintenance Handbook, Springer. DOI 10.1007/978-1-84800-011-7_11. Verified: OpenAlex W2105118077.
    Solves: classic review of economic/structural dependence. Open: foundational background.

(26 entries; drop 6 or 26 to reach 25 if needed.)

------------------------------------------------------------------------

## Closest prior art: honest overlap assessment

Our contribution: (i) allocate lifetime (anytime-valid, e-process based) false-alarm budgets across the assets of a fleet by a closed-form convex programme; (ii) operator alarm tiers; (iii) re-commissioning cycles; (iv) the gain over uniform allocation equals a weighted KL divergence.

I searched OpenAlex and arXiv for: optimal allocation of false-alarm rate/ARL/type-I error across streams under a total budget, alarm budgets, weighted Bonferroni in sequential detection, optimal weights in multiple testing, threshold optimisation across multiple units under limited inspection capacity, and e-process fleet monitoring. No paper found does what we do. Verdict: PARTIAL, adjacent overlap; no direct anticipation found.

Ranked by closeness:

A. Spertus, Remillard, Lyu, Nasri (arXiv 2612.02016, 1 Dec 2026). Closest. A "spending process" is a probability distribution over streams that splits the global ARL/PFA budget; accurate spending beats uniform Bonferroni in delay. Overlap: the idea that non-uniform allocation of a global false-alarm budget across streams reduces delay vs uniform Bonferroni, with e-process/supermartingale validity. Not covered (from the abstract): a convex optimisation with closed-form optimal allocation, an exact gain expressed as weighted KL divergence, operator tiers, re-commissioning cycles, maintenance/sustainability framing. Their weights are model-assisted and may be adaptive. Action: read the full text; position our result as the optimal (closed-form) choice of the allocation that this paper leaves to modelling, and cite it as concurrent work (posted days ago).

B. Dandapanthula and Ramdas (arXiv 2501.04130). Defines "error over patience", uses e-detectors with e-BH/e-Bonferroni; guarantees hold uniformly over changepoints. Overlap: e-detector fleet-level error control and the conflict between ARL and FDR. Not covered: optimal division of the budget across heterogeneous units; delay-gain formula. Must be cited as the framework we specialise.

C. Mei (2010), Fellouris-Sokolov (2016), Fellouris-Tartakovsky (2017), Chan (2017), Wang-Mei (2015), Liu-Zhang-Mei (2019): one global false-alarm constraint with asymptotically optimal delay; allocation across streams is implicit (identical thresholds / sum statistic). Our weighted-KL gain is the natural per-stream refinement of their delay formulas (delay ~ log(1/budget)/KL).

D. Song-Fellouris (2019), Gandy-Lau (2013), Lee-Chen-Li (2026), Xu-Ramdas (2024): error-rate control across many hypotheses/streams (FWER, FDR, generalised error). Overlap: multiple-testing control across a fleet. Different error notion (rate, not per-unit lifetime budget); no cost-driven allocation.

E. Optimal weights in multiple testing (Dobriban, Fortney, Kim, Owen 2015, Biometrika, DOI 10.1093/biomet/asv050, OpenAlex W1462541646; Heller, Krieger, Rosset 2022, Biometrics, DOI 10.1111/biom.13726, W3145988652): choose weights/thresholds to maximise power under a type-I budget. Methodological analogue in fixed-sample testing, not in continuous monitoring with lifetime budgets.

F. Maintenance side: Bai et al. 2026 (false alarm and missing alarm rates inside an aircraft-component PM policy), de Pater et al. 2022 (alarm-based fleet scheduling), Demirci et al. 2024 and Zhu et al. 2026 (limited workers/technicians), Mancuso et al. 2021 (budget-constrained inspection), Heydari-Nyarko 2026 (alarm budget as operator capacity). None treat the false-alarm budget itself as a fleet-allocation variable with an anytime-valid guarantee. Bai 2026 and Zhu 2026 were verified by title only; read before final claims.

G. Economic design (Duncan 1956; Lorenzen-Vance 1986; Woodall 1986; Celano 2011; Haridy et al. 2024): thresholds as cost-minimising decision variables, per chart. Our allocation is the fleet-level, anytime-valid analogue where false-alarm cost is replaced by a shared lifetime budget.

Gap statement supported by the searches: no located work (2015-Dec 2026) jointly optimises per-unit false-alarm budgets under a total budget for continuously monitored fleets with closed-form solution plus alarm tiers plus re-commissioning. The nearest threat is a one-week-old arXiv preprint (A), so novelty claims should be phrased relative to it.

------------------------------------------------------------------------

## AMMS journal-fit papers (American Journal of Mathematical and Management Sciences; Taylor & Francis, ISSN 0196-6324; OpenAlex source S2764795639)

All found by OpenAlex search restricted to the journal source; DOI prefix 10.1080/01966324.

1. Tucker, G. R., Woodall, W. H. and Tsui, K.-L. (2002). A control chart method for ordinal data. AMMS. DOI 10.1080/01966324.2002.10737574. OpenAlex W2038622927. (SPC in AMMS; Woodall is also author of the economic-design critique.)
2. Wu, Q. and Zhang, J. (2013). A bivariate replacement policy for a cold standby system under Poisson shocks. AMMS. DOI 10.1080/01966324.2013.852489. OpenAlex W2067387890. (Replacement-policy optimisation.)
3. Quddoos, A., Ali, I. and Khalid, M. M. (2015). Bi-objective fuzzy selective maintenance allocation problem. AMMS. DOI 10.1080/01966324.2015.1040177. OpenAlex W1801641940. (Maintenance allocation, directly relevant to allocation framing.)
4. Dickman, B., Wilamowsky, Y. and Epstein, S. (1990). Modeling deterministic opportunistic replacement as an integer programming problem. AMMS. DOI 10.1080/01966324.1990.10737288. OpenAlex W2031973346.
5. Aissani, A., Lounis, F., Hamadouche, D. and Taleb, S. (2018). Analysis of customers' impatience in a repairable retrial queue under postponed preventive actions. AMMS. DOI 10.1080/01966324.2018.1486763. OpenAlex W2901494210.
6. Gursoy, K. and Katehakis, M. N. (2003). On maximizing the availability of two component series systems in discrete time. AMMS. DOI 10.1080/01966324.2003.10737604. OpenAlex W2332622299.
7. Tian, H., Yu, S. and Luo, W. (2019). Parallel machine scheduling on jobs and partial maintenance activities due to job-dependent machine deteriorations. AMMS. DOI 10.1080/01966324.2018.1519474. OpenAlex W2909165933.
8. Gong, J. and Luo, W. (2016). Scheduling variable maintenances and jobs on unrelated parallel machines to minimize the total completion time. AMMS. DOI 10.1080/01966324.2016.1203849. OpenAlex W2505545142.
9. Usha, M. and Balamurali, S. (2021). Economic design of quick switching sampling system for resubmitted lots under Gamma-Poisson distribution. AMMS. DOI 10.1080/01966324.2021.1903369. OpenAlex W3152757909. (Economic design in AMMS.)
10. Kannan, G., Jeyadurga, P. and Balamurali, S. (2024). Economic design of generalized multiple dependent state sampling plan under exponentiated half logistic distribution. AMMS. DOI 10.1080/01966324.2024.2412517. OpenAlex W4403509462.
11. Gu, M. G., Lai, T. L. and Lan, K. K. G. (1991). Rank tests based on censored data and their sequential analogues. AMMS. DOI 10.1080/01966324.1991.10737302. OpenAlex W2069602987. (Sequential methodology in AMMS.)
12. Kumar, M. D., Shabeer, A. M. and Sankaran, P. G. (2025). Reliability properties and applications of autorelevated Weibull distribution. AMMS. DOI 10.1080/01966324.2026.2665479. OpenAlex W7162201707. (Recent reliability, shows journal is active in 2026.)

Fit assessment: AMMS regularly publishes reliability, replacement/maintenance policies, sampling-plan economic design, and a limited number of SPC and sequential papers; closed-form optimisation results of the kind we present fit its mathematical-plus-management profile. The journal has few fleet-level or e-process papers, so the paper should foreground the optimisation theorem and the management interpretation (alarm tiers, re-commissioning, sustainability) over e-process technicalities. Note: OpenAlex search on "false alarm" and "CUSUM" within the journal returned nothing, suggesting no direct precedent in AMMS on anytime-valid monitoring.
