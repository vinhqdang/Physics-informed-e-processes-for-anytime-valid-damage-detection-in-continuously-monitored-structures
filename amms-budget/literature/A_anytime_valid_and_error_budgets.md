# Strand A bibliography: anytime-valid change detection and error-budget allocation

Verification: every entry was returned by OpenAlex (record id Wxxxx; DOI as given by OpenAlex) and, where marked [arXiv-API], also confirmed through the arXiv API (id, title, authors, date). Searched 2026-12-07. Gray-zone items excluded.
"Our contribution" = closed-form convex lifetime false-alarm budget allocation across assets, operator alarm tiers, re-commissioning cycles; gain over uniform = weighted KL divergence.

## Strand 1: Anytime-valid inference and e-processes for sequential change detection

1. Shin, J., Ramdas, A., & Rinaldo, A. (2023). E-detectors: A nonparametric framework for sequential change detection. *New England Journal of Statistics in Data Science*. https://doi.org/10.51387/23-nejsds51 ; arXiv 2203.03532 [arXiv-API]. OpenAlex W4389226123.
   Solves: nonparametric change detection from e-processes (e-SR, e-CUSUM), with ARL guarantees and no parametric post-change model. Open: one stream, one error level; says nothing about how to split a lifetime false-alarm budget across many assets.

2. Ramdas, A., Grünwald, P., Vovk, V., & Shafer, G. (2023). Game-theoretic statistics and safe anytime-valid inference. *Statistical Science*. https://doi.org/10.1214/23-sts894. OpenAlex W4388461534.
   Solves: unified foundation (e-processes, test supermartingales, Ville, confidence sequences). Open: no multi-stream resource allocation.

3. Ramdas, A., & Wang, R. (2025). Hypothesis testing with e-values. *Foundations and Trends in Statistics*. https://doi.org/10.1561/3600000002. OpenAlex W4414092373.
   Solves: monograph on e-values, e-processes, e-BH, merging, sequential testing. Open: allocation of alpha to optimise detection performance not treated as a design problem.

4. Grünwald, P., de Heide, R., & Koolen, W. M. (2024). Safe testing. *JRSS-B*. https://doi.org/10.1093/jrsssb/qkae011. OpenAlex W4392613287.
   Solves: GROW/log-optimal e-variables; optimality criterion for test design (growth rate = KL-type quantity). Open: single hypothesis; budget is fixed, not allocated. Relevant to the KL/growth-rate link in our gain.

5. Waudby-Smith, I., & Ramdas, A. (2024). Estimating means of bounded random variables by betting. *JRSS-B*, 86(1). https://doi.org/10.1093/jrsssb/qkad009. OpenAlex W3126216366.
   Solves: betting-based confidence sequences/tests, nonparametric. Open: no multi-asset error budgeting or change detection.

6. Shafer, G. (2021). Testing by betting: A strategy for statistical and scientific communication. *JRSS-A*. https://doi.org/10.1111/rssa.12647. OpenAlex W3159808052.
   Solves: conceptual foundation for betting/e-values as evidence. Open: foundational, no allocation theory.

7. Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). Time-uniform, nonparametric, nonasymptotic confidence sequences. *Annals of Statistics*. https://doi.org/10.1214/20-aos1991. OpenAlex W3030671780.
   Solves: time-uniform concentration for continuous monitoring. Open: single-stream.

8. Ramdas, A., Ruf, J., Larsson, M., & Koolen, W. M. (2020/2022). Admissible anytime-valid sequential inference must rely on nonnegative martingales. arXiv:2009.03167. OpenAlex W3083492456.
   Solves: justifies e-processes/nonnegative martingales as the only admissible anytime-valid objects. Open: justifies per-asset tool, not allocation.

9. Koolen, W. M., & Grünwald, P. (2022). Log-optimal anytime-valid e-values. *Int. J. Approximate Reasoning*. https://doi.org/10.1016/j.ijar.2021.09.010. OpenAlex W3203933637.
   Solves: log-optimal (growth-rate-optimal) e-values; links optimality to relative entropy. Open: no cross-stream budget.

10. Shekhar, S., & Ramdas, A. (2023). Reducing sequential change detection to sequential estimation. ICML 2024. https://doi.org/10.48550/arxiv.2309.09111. OpenAlex W4386875324.
    Solves: reduces change detection to confidence sequences; ARL control. Open: single stream.

11. Shekhar, S., & Ramdas, A. (2023). Sequential change detection via backward confidence sequences. ICML 2023. https://doi.org/10.48550/arxiv.2302.02544. OpenAlex W4319453157.
    Solves: nonparametric change detection with delay bounds. Open: single stream, no budget allocation.

12. Saha, A., & Ramdas, A. (2026). Non-partitioned e-detectors for nonparametric sequential change detection. arXiv:2607.28322 (https://doi.org/10.48550/arxiv.2607.28322) [arXiv-API]. OpenAlex W7171934915.
    Solves: e-detectors without pre/post partition, ARL and PFA control, first-order optimal delay. Open: the aggregation weights are over changepoints, not over assets; no fleet budget.

13. Ram, A., & Ramdas, A. (2026). Asymptotically optimal sequential change detection for bounded means. arXiv:2602.05272 (https://doi.org/10.48550/arxiv.2602.05272). OpenAlex W7127921010.
    Solves: first-order optimal delay for bounded-mean change detection via e-methods. Open: delay-vs-ARL tradeoff for one stream; supplies the delay ~ log(1/alpha)/KL law our allocation would exploit.

14. Bhattacharyya, S., & Ramdas, A. (2026). Optimal distribution-free sequential change detection with conformal martingales. arXiv:2609.27179 (https://doi.org/10.48550/arxiv.2609.27179). OpenAlex W7214218254.
    Solves: distribution-free change detection with optimality. Open: per-stream.

15. Saha, A., & Ramdas, A. (2026). Post-detection inference for sequential changepoint localization. *JRSS-B*. https://doi.org/10.1093/jrsssb/qkag069. OpenAlex W4407386387.
    Solves: localisation/inference after an alarm (useful for re-commissioning after alarm). Open: no allocation across streams or cycles.

16. Xie, L., Zou, S., Xie, Y., & Veeravalli, V. V. (2021). Sequential (quickest) change detection: Classical results and new directions. *IEEE JSAIT*. https://doi.org/10.1109/jsait.2021.3072962. OpenAlex W3152994159.
    Solves: survey of CUSUM/SR/Lorden/Pollak, ARL-delay tradeoff. Open: per-stream design; no lifetime budget split across heterogeneous assets.

17. Vovk, V., Petej, I., Nouretdinov, I., & Ahlberg, E. (2021). Retrain or not retrain: Conformal test martingales for change-point detection. PMLR (COPA). https://doi.org/10.48550/arxiv.2102.10439. OpenAlex W3132686874.
    Solves: martingale-based change detection with false-alarm control for deployed ML. Open: single stream.

18. Maharaj, A. V., Sinha, R., Arbour, D. T., & Waudby-Smith, I. (2023). Anytime-valid confidence sequences in an enterprise A/B testing platform. *WWW '23*. https://doi.org/10.1145/3543873.3584635. OpenAlex W4321471897.
    Application: industry A/B. Open: no multi-stream budgeting.

19. ter Schure, J., Pérez-Ortiz, M. F., Ly, A., & Grünwald, P. (2024). The anytime-valid logrank test: error control under continuous monitoring with unlimited horizon. *NEJSDS*. https://doi.org/10.51387/24-nejsds65 (OpenAlex W4399130382).
    Application: health/clinical continuous monitoring. Open: single trial.

20. Sokolova, A., & Sokolov, V. (2026). E-values for adaptive clinical trials: anytime-valid monitoring in practice. arXiv:2602.06379 (https://doi.org/10.48550/arxiv.2602.06379). OpenAlex W7128362552.
    Application: health. Open: no fleet/allocation.

21. Ly, A., Boehm, U., Grünwald, P., & Ramdas, A. (2024). A tutorial on safe anytime-valid inference: practical maximally flexible sampling designs for experiments based on e-values. PsyArXiv. OpenAlex W4407394566 (preprint record).
    Tutorial/application reference; no allocation.

22. Spertus, J., Rémillard, B., Lyu, Y., & Nasri, B. (2026). Model-assisted betting for multistream sequential change-point detection and localization. arXiv:2612.02016 (https://doi.org/10.48550/arxiv.2612.02016) [arXiv-API]. OpenAlex W7242092139.
    Solves: multistream test-supermartingale detectors with a "spending process" (distribution over streams, can adapt to data). Shows an accurate spending model reduces delay vs uniform Bonferroni; global ARL/PFA control holds regardless. Application: wastewater network monitoring. See "Closest prior art" below.

## Strand 2: Error-budget allocation across many tests/streams

1. Foster, D. P., & Stine, R. A. (2008). α-Investing: a procedure for sequential control of expected false discoveries. *JRSS-B*, 70(2). https://doi.org/10.1111/j.1467-9868.2007.00643.x. OpenAlex W1995692164 (DOI lookup).
   Solves: wealth-based online error control; budget earned/spent per test. Open: allocation rule heuristic, not optimised for detection delay; no lifetime budget over assets.

2. Javanmard, A., & Montanari, A. (2018). Online rules for control of false discovery rate and false discovery exceedance. *Annals of Statistics*. https://doi.org/10.1214/17-aos1559. OpenAlex W2317297514. (LORD/LOND, generalised alpha-investing.)
   Solves: online FDR/FDX via spending sequences. Open: spending sequence chosen by rule of thumb; no optimality in delay.

3. Ramdas, A., Yang, F., Wainwright, M. J., & Jordan, M. I. (2017). Online control of the false discovery rate with decaying memory. NeurIPS. https://doi.org/10.48550/arxiv.1710.00499. OpenAlex W2761626342.
   Solves: LORD++ with decaying memory and weights. Open: same.

4. Ramdas, A., Zrnic, T., Wainwright, M., & Jordan, M. (2018). SAFFRON: an adaptive algorithm for online control of the false discovery rate. ICML. https://doi.org/10.48550/arxiv.1802.09098 (OpenAlex W2788588750).
   Solves: adaptive online FDR. Open: none for allocation.

5. Tian, J., & Ramdas, A. (2019). ADDIS: an adaptive discarding algorithm for online FDR control with conservative nulls. NeurIPS. https://doi.org/10.48550/arxiv.1905.11465. OpenAlex W2946874807.
   Solves: improved power with conservative nulls. Open: as above.

6. Tian, J., & Ramdas, A. (2021). Online control of the familywise error rate. *Statistical Methods in Medical Research*. https://doi.org/10.1177/0962280220983381. OpenAlex W3120054632.
   Solves: online FWER via alpha-spending sequences (Bonferroni-type, decreasing sequences). Open: budget split rule fixed/heuristic; closest classical analogue of a lifetime FWER budget.

7. Robertson, D. S., Wason, J. M. S., & Ramdas, A. (2023). Online multiple hypothesis testing. *Statistical Science*. https://doi.org/10.1214/23-sts901. OpenAlex W4388461311.
   Solves: review of online FDR/FWER, alpha-investing, LORD, SAFFRON. Open: allocation optimality not addressed in terms of delay.

8. Xu, Z., & Ramdas, A. (2024). Online multiple testing with e-values (e-LOND). AISTATS. https://doi.org/10.48550/arxiv.2311.06412. OpenAlex W4388684564.
   Solves: e-LOND with arbitrary dependence; weights gamma_i summing to 1 over time. Open: gamma_i chosen by user; no optimisation for detection.

9. Fischer, L., Xu, Z., & Ramdas, A. (2024). An online generalization of the (e-)Benjamini-Hochberg procedure. arXiv:2407.20683 (https://doi.org/10.48550/arxiv.2407.20683; OpenAlex W4401203100).
   Solves: online e-BH. Open: as above.

10. Zhang, Y., et al. (2025). e-GAI: e-value-based generalized α-investing for online FDR control. ICML. https://doi.org/10.48550/arxiv.2506.01452. OpenAlex W4417152724.
    Solves: e-value generalized alpha-investing. Open: no delay optimisation.

11. Wang, R., & Ramdas, A. (2022). False discovery rate control with e-values. *JRSS-B*. https://doi.org/10.1111/rssb.12489. OpenAlex W4205987659.
    Solves: e-BH under arbitrary dependence. Open: weights not optimised for power or delay.

12. Vovk, V., & Wang, R. (2021). E-values: calibration, combination and applications. *Annals of Statistics*. https://doi.org/10.1214/20-aos2020. OpenAlex W3087003407.
    Solves: merging e-values, p-e calibration. Open: no allocation.

13. Vovk, V., & Wang, R. (2024). Merging sequential e-values via martingales. *EJS*. https://doi.org/10.1214/24-ejs2228. OpenAlex W4392741924.
    Solves: merging sequential e-values across streams. Open: no allocation optimisation.

14. Wang, R. (2025). The only admissible way of merging arbitrary e-values. *Biometrika*. https://doi.org/10.1093/biomet/asaf020. OpenAlex W4408656146.
    Solves: arithmetic mean (weighted) is the admissible merge; relevant to weighted Bonferroni-type e-allocation. Open: weights not optimised.

15. Ignatiadis, N., Wang, R., & Ramdas, A. (2023). E-values as unnormalized weights in multiple testing. *Biometrika*. https://doi.org/10.1093/biomet/asad057. OpenAlex W4386793875.
    Solves: e-values as weights in p-value procedures. Open: not a lifetime allocation.

16. Genovese, C. R., Roeder, K., & Wasserman, L. (2006). False discovery control with p-value weighting. *Biometrika*. https://doi.org/10.1093/biomet/93.3.509. OpenAlex W2010348162.
    Solves: weighted p-values with prior information, FDR control, power consequences. Open: fixed-sample, not sequential; weights from prior, no closed-form KL optimum for delay.

17. Roeder, K., & Wasserman, L. (2009). Genome-wide significance levels and weighted hypothesis testing. *Statistical Science*. https://doi.org/10.1214/09-sts289. OpenAlex W2073491661.
    Solves: weighted Bonferroni with weights chosen from prior linkage/effect information; power gain. Open: fixed-sample genomics; no anytime-valid or delay objective.

18. Dobriban, E., Fortney, K., Kim, S. K., & Owen, A. B. (2015). Optimal multiple testing under a Gaussian prior on the effect sizes. *Biometrika*. https://doi.org/10.1093/biomet/asv050. OpenAlex W1462541646.
    Solves: optimal weights (and thresholds) for weighted Bonferroni/FWER-style tests maximising expected power under a Gaussian effect prior. Open: fixed-sample Gaussian; not sequential, no e-processes, no detection delay.

19. Roquain, E., & van de Wiel, M. A. (2009). Optimal weighting for false discovery rate control. *EJS*. https://doi.org/10.1214/09-ejs430. OpenAlex W2147325075.
    Solves: optimal p-value weights for FDR (maximal power in a Gaussian model). Open: fixed-sample.

20. Xi, D., & Chen, Y. (2023). Optimal weighted Bonferroni tests and their graphical extensions. *Statistics in Medicine*. https://doi.org/10.1002/sim.9958. OpenAlex W4389565001.
    Solves: optimal weights for weighted Bonferroni maximising a power criterion (clinical trials). Open: fixed-sample, not sequential.

21. Heller, R., Krieger, A. M., & Rosset, S. (2022). Optimal multiple testing and design in clinical trials. *Biometrics*. https://doi.org/10.1111/biom.13726. OpenAlex W3145988652.
    Solves: optimal rejection/ error allocation across hypotheses and sample sizes. Open: fixed design.

22. Lan, K. K. G., & DeMets, D. L. (1983). Discrete sequential boundaries for clinical trials. *Biometrika*, 70(3). https://doi.org/10.1093/biomet/70.3.659. OpenAlex W1990639292 (DOI lookup).
    Solves: alpha-spending over time in group sequential trials. Open: spending across analysis times for one test, not across assets.

23. Dandapanthula, S., & Ramdas, A. (2025). Multiple testing in multi-stream sequential change detection. arXiv:2501.04130 (https://doi.org/10.48550/arxiv.2501.04130) [arXiv-API v5]. OpenAlex W4406230941.
    Solves: shows finite ARL forces worst-case FDR/FWER = 1; introduces error-over-patience (EOP); e-detectors + e-BH/e-Bonferroni; power/delay bounds, first-order minimax. Open: allocation across streams is uniform or user-chosen; no optimised closed-form split; relevant to our need to define lifetime budget (ARL vs patience).

24. Dubey, P., & Huo, X. (2026). BOOST: Power-optimal strong-FWER testing for block-structured multiplicity. arXiv:2605.27664 [arXiv-API]. OpenAlex W7162632910.
    Solves: assigns an error budget per block, maximises expected fraction of true rejections, heterogeneous budget allocation reduced to scalar bisection. Open: fixed-sample/fixed-horizon, product-model, no continuous monitoring or detection delay, no e-detectors, no KL-divergence closed form.

25. Dubey, P., & Huo, X. (2026). Pooling sequential evidence across hypotheses: rate-optimal multiple testing at a fixed horizon. arXiv:2609.27465 [arXiv-API]. OpenAlex W7214406009.
    Solves: sequential FWER with pooled evidence, growth-rate optimal at fixed horizon. Open: fixed horizon and fixed family, not lifetime budgets or change detection.

26. Pérez-Ortiz, M. F., Castro, R. M., & Stoepker, I. V. (2025). Anytime-valid tests for sparse anomalies. arXiv:2506.22588 [arXiv-API]. OpenAlex W4416504252.
    Solves: sequential detection of sparse anomalies among many streams with AV tests, shortest possible sample sizes. Open: test construction, not budget allocation across heterogeneous streams.

27. Song, Y., & Fellouris, G. (2019). Sequential multiple testing with generalized error control: an asymptotic optimality theory. *Annals of Statistics*. https://doi.org/10.1214/18-aos1737. OpenAlex W2513551071.
    Solves: asymptotically optimal sequential multiple testing (sample size) under FWER/FDR-type constraints. Open: classical likelihood-based, not anytime-valid/e-process, no heterogeneous budget optimisation.

28. Mei, Y. (2010). Efficient scalable schemes for monitoring a large number of data streams. *Biometrika*. https://doi.org/10.1093/biomet/asq010. OpenAlex W1971084072.
    Solves: SUM-CUSUM for many streams with ARL control. Open: no weighting by asset.

29. Chan, H. P. (2017). Optimal sequential detection in multi-stream data. *Annals of Statistics*. https://doi.org/10.1214/17-aos1546. OpenAlex W2273759851.
    Solves: optimal multistream detection under sparse signal. Open: no per-asset budget optimisation.

30. Rebjock, Q., Kurt, B., Januschowski, T., & Callot, L. (2021). Online false discovery rate control for anomaly detection in time series. NeurIPS. https://doi.org/10.48550/arxiv.2112.03196. OpenAlex W3211689061.
    Solves: online FDR applied to time-series anomaly detection. Open: no optimisation of allocation, not e-detectors.

31. Cui, X., Geng, H., Ren, H., & Wang, Z. (2025). Online multiple changepoint detection with false discovery rate control. *IEEE Trans. Inf. Theory*. https://doi.org/10.1109/tit.2025.3610613. OpenAlex W4414265817.
    Solves: FDR control across many changepoint monitors. Open: no allocation optimisation.

32. Hao, Q., Zhou, K., Kong, F., & Wei, H. (2026). A regret perspective on online multiple testing. arXiv:2605.13916 (https://doi.org/10.48550/arxiv.2605.13916). OpenAlex W7161256486.
    Solves: regret-based view of online alpha allocation. Open: online FDR power regret, not detection delay/KL closed form. (Only OpenAlex abstract-level check; read before citing.)

## Closest prior art to optimal budget allocation

Searches run (OpenAlex + arXiv): "optimal alpha allocation", "optimal weights multiple testing power", "sequential multiple testing detection delay allocation", "error budget allocation streams", "weighted Bonferroni optimal weights e-values", plus title/DOI lookups. Three clusters touch the idea; none does what we plan.

1. Fixed-sample optimal weights (Dobriban et al. 2015; Roquain & van de Wiel 2009; Genovese-Roeder-Wasserman 2006; Roeder & Wasserman 2009; Xi & Chen 2023). They optimise weights/thresholds for weighted Bonferroni/BH to maximise expected power or rejections under a Gaussian/effect-size prior. This is the same conceptual move (allocate alpha by expected signal strength). They are fixed-sample, p-value based, Gaussian-specific, with no anytime validity, no delay objective, no lifetime budget.

2. Power-optimal budget allocation (BOOST, Dubey & Huo 2026). Assigns an error budget per block and maximises expected true-rejection fraction; heterogeneous allocation is solved by scalar bisection. This is the nearest explicit "optimise the budget across units for power" result. It is fixed-horizon, product-model strong FWER; no streaming/continuous monitoring, no detection delay, no e-detectors, no closed form tied to KL divergence, no tiers or re-commissioning cycles. Its sibling (Dubey & Huo, pooling sequential evidence) is sequential but fixed horizon.

3. Multistream sequential detection with e-processes (Dandapanthula & Ramdas 2025; Spertus et al. 2026). Dandapanthula-Ramdas gives the right error notion (EOP relative to patience, since finite ARL implies FWER=1) and e-Bonferroni/e-BH combination, but uses uniform or user-chosen weights. Spertus et al. 2026 (arXiv 2612.02016) is the closest on the sequential side: a "spending process" over streams, and the authors explicitly show that a good model of which stream is likely to change reduces delay relative to uniform Bonferroni, while validity is robust to a wrong model. It is heuristic and model/graph-based; there is no optimisation problem, no closed-form allocation, no characterisation of the gain over uniform (weighted KL), no lifetime budget or re-commissioning cycles, no tiers. Note: the date of that preprint (1 Dec 2026) is very recent; read it in full and check for updated versions before submission.

Classical background supporting the intended mechanism: first-order delay of e-detector/SR/CUSUM ~ log(1/alpha)/KL (Shin et al.; Saha & Ramdas; Ram & Ramdas; Song & Fellouris asymptotic optimality), which is what makes the allocation problem convex with a KL-weighted gain. No single source found that states this allocation result.

Verdict: partial, conceptual overlap only. Nobody found has (a) a lifetime false-alarm budget across a fleet, (b) a convex program with closed-form optimum minimising total delay/cost with detection delay as objective, (c) gain over uniform expressed as weighted KL, (d) tiers and re-commissioning cycles. Novelty claim is defensible if scoped as: "closed-form delay-optimal budget split for anytime-valid multistream monitoring". Must cite and differentiate explicitly from Spertus et al. 2026, Dandapanthula & Ramdas 2025, BOOST, and Dobriban et al. 2015. Caveats: OpenAlex search coverage of Dec-2026 preprints is incomplete; a final arXiv sweep just before submission is advised; arXiv API rate-limited (429) during this session, so several 2026 items were verified only via OpenAlex.

All previously truncated DOIs were re-fetched and resolved in OpenAlex.
