# Literature synthesis and research gap (December 2026)

Scope: narrative/integrative review, searched 7 December 2026 (OpenAlex, arXiv API, web search).
Annotated bibliographies with verification ids: `A_anytime_valid_and_error_budgets.md` (54 entries),
`B_multistream_SPC_and_maintenance.md` (53 + 12 AMMS papers), `C_industry50_alarms_sustainability.md` (55).
Every entry resolved in OpenAlex or arXiv; items marked "title only" or "unverified" there must be
read before they are cited for a specific claim.

## 1. What the literature already provides

**Anytime-valid change detection for one stream.** E-detectors (Shin, Ramdas & Rinaldo 2023/24,
NEJSDS 10.51387/23-nejsds51) and their successors (Saha & Ramdas 2026, non-partitioned
e-detectors, arXiv 2607.28322) give first-order optimal delay of order log(1/alpha)/KL. Testing by
betting and safe testing (Ramdas et al. 2023, Stat. Sci. 10.1214/23-sts894; Grünwald et al. 2024,
JRSSB 10.1093/jrsssb/qkae011) supply the growth-rate (KL) theory. *Settled:* the delay form
log(1/alpha)/gamma that our cost model rests on. We must not present it as ours.

**Anytime-valid error control across many streams.** Dandapanthula & Ramdas (2025, arXiv
2501.04130) combine e-detectors with e-Bonferroni / e-BH and show that a finite ARL forces
worst-case FDR/FWER to one ("error over patience"). Spertus, Rémillard, Lyu & Nasri (2026, arXiv
2612.02016, posted 1 December 2026) split a global PFA/ARL budget across streams and time by a
predictable "spending process", valid whatever the spending model, and show by simulation that an
accurate model shortens total delay relative to uniform Bonferroni; their allowance is a heuristic
mixture of Bonferroni and graph proximity, adaptive to the alarm history (wastewater surveillance,
13 sites). Pérez-Ortiz et al. (2025, arXiv 2506.22588) test sparse anomalies across many streams.
*Settled:* fleet-level validity of any predictable non-uniform split. *Open:* how the split should
be chosen.

**Optimal allocation of error budgets in multiple testing.** Weighted Bonferroni and optimal
weights (Genovese, Roeder & Wasserman 2006, 10.1093/biomet/93.3.509; Roeder & Wasserman 2009,
10.1214/09-sts289; Dobriban, Fortney, Kim & Owen 2015, 10.1093/biomet/asv050) and BOOST
(Dubey & Huo 2026, arXiv 2605.27664: per-block budgets maximising expected rejections, solved by
scalar bisection) optimise power at a fixed sample size. Online FDR and alpha-investing (Foster &
Stine 2008, 10.1111/j.1467-9868.2007.00643.x; Javanmard & Montanari 2018, 10.1214/17-aos1559;
e-LOND, Xu & Ramdas 2024, arXiv 2311.06412) spend a budget over a sequence of hypotheses.
*Settled:* optimising a budget split is a known idea, and the Lagrangian/bisection solution form
is standard. *Open:* the sequential-monitoring objective (delay and cost, not power) and its
closed form.

**Multi-stream SPC and quickest detection.** Mei (2010, 10.1093/biomet/asq010), Xie & Siegmund
(2013, 10.1214/13-aos1094), Song & Fellouris (2019, 10.1214/18-aos1737) and Lee, Chen & Li (2026,
IEEE TIT 10.1109/tit.2026.3669453, FDR in sensor networks) control a single global ARL or FDR; the
per-stream allocation is implicit or uniform, and the guarantees are ARL-type, not lifetime
probabilities.

**Maintenance decisions with alarms.** Economic design of control charts (Duncan 1956,
10.1080/01621459.1956.10501322; Lorenzen & Vance 1986, 10.1080/00401706.1986.10488092) chooses
one chart's limits by cost. Fleet maintenance with alarms or limited resources (de Pater, Reijns &
Mitici 2022, RESS 10.1016/j.ress.2022.108341; Demirci, Arts & van Houtum 2024,
10.1007/s10696-024-09544-y; Mancuso et al. 2021, RESS 10.1016/j.ress.2021.107536; Bai et al. 2026,
CAIE 10.1016/j.cie.2026.112500, title only) takes detector false/missed-alarm rates as given
inputs. Heydari & Nyarko (2026, IEEE Access 10.1109/access.2026.3659034) evaluate detectors under
an alarm budget reflecting operator capacity.

**Industry 5.0 and alarm management.** Human-centric, resilient, sustainable framing (Breque et al.
2021, EC report 10.2777/308407; Xu et al. 2021; Leng et al. 2022; Ivanov 2023); alarm management
research (Wang, Yang, Chen & Shah 2016, IEEE TASE overview) and standards (ANSI/ISA-18.2, IEC 62682,
EEMUA 191; primary texts not read) express operator capacity as alarm-rate targets (secondary
sources: about 150/day "very likely acceptable", about 300/day "maximum manageable"). None gives a
probabilistic, horizon-free bound on false alarms.

**Sustainable maintenance.** Reviews and cost-emission maintenance models (Franciosi et al. 2018,
2020; Van Horenbeek 2014; Jiang 2018; Liu 2026) and energy losses of degraded equipment (Saidur 2010,
2012; Holmberg & Erdemir 2017: about 23% of world energy in tribological contacts; DOE: compressed-air
leaks 20-30% of output) motivate an emissions term for detection delay and for inspection trips.

## 2. Research gap

No work found (to 7 December 2026) chooses how a fleet-level, horizon-free false-alarm budget is
divided among heterogeneous assets, between operator alarm tiers and across re-commissioning
cycles so as to minimise maintenance cost and emissions, with a solution in closed form. The
closest work (Spertus et al. 2026) shows that non-uniform spending helps and keeps validity, but
chooses the spending heuristically and has no cost model, tiers or time schedule; Dandapanthula &
Ramdas (2025) provide the fleet-level error framework but allocate uniformly; optimal-weight results
(Dobriban et al. 2015; Dubey & Huo 2026) optimise fixed-sample power, not sequential delay and cost;
the maintenance literature treats detector error rates as inputs rather than decision variables.

## 3. Repositioning of the planned contribution

What is NOT new and must be credited: the delay form log(1/alpha)/gamma (e-detector and
growth-rate theory); validity of non-uniform splits (Spertus et al.; e-Bonferroni); the
Lagrangian water-filling form of a budget split (optimal-weights literature).

What is new, and should lead the paper:
1. A decision model that makes the anytime-valid false-alarm budget a maintenance decision variable
   (cost of false inspections, cost and emissions of delayed detection), for one fleet, with the
   lifetime guarantee kept for any split (Lemma 1).
2. The closed-form optimal split (Theorem 1) and its value: gain over uniform = S x KL(p||u)
   (Proposition 1), a diagnostic that tells a manager in advance whether optimising is worth it.
3. The same structure for the human tier (advisory level under an operator-capacity constraint
   tied to alarm-management targets) and for re-commissioning cycles (geometric under discounting,
   compared with alpha-spending style and harmonic schedules).
4. A sustainability layer: the cost-emission frontier of the allocation.

Comparators the experiments must use (replacing CUSUM as the main baseline):
- uniform e-Bonferroni split (Dandapanthula & Ramdas 2025) - the default;
- a Spertus-type spending allowance (mixture of Bonferroni and a model weight, e.g. proportional to
  risk), as the concurrent heuristic;
- fixed-sample optimal weights transplanted to monitoring (Roeder-Wasserman / Dobriban-type weights
  based on power at a nominal horizon);
- risk-proportional and cost-proportional heuristics.
CUSUM/Shewhart become context only (an appendix showing that horizon-calibrated charts lose their
guarantee beyond the horizon), not the headline comparison.

## 4. Risks to the claim

- Theorem 1 is mathematically elementary (KKT); a reviewer may call it incremental. The paper must
  lead with the formulation, the KL value-of-optimisation law, the tiers/time results and the
  empirical evidence, not with the KKT proof.
- The realised gain in our first simulations was small (about 2-3% of cost) for a moderately
  heterogeneous fleet; the paper must show how the gain scales with heterogeneity (KL), and say when
  optimisation is not worth it.
- Misestimated inputs (sigma = 1 on the log scale) made the plug-in allocation worse than uniform;
  this must be reported, and a shrinkage-towards-uniform rule should be studied.
- Spertus et al. adapt the split to the alarm history; a static optimum may lose to an adaptive
  heuristic in some settings. Consider an adaptive extension (re-solving Theorem 1 as assets fail,
  are repaired or retire) and test it.
- Spertus et al. was read only partly (about 30% verbatim); read the full text before submission,
  and run a final arXiv sweep in June 2027.

## 5. Journal fit

AMMS has published maintenance allocation, replacement policy, economic design and control-chart
papers (12 found, e.g. 10.1080/01966324.2015.1040177; 10.1080/01966324.2021.1903369), but none on
anytime-valid monitoring or false-alarm budgets. Lead with the optimisation model and its managerial
interpretation; keep the e-process technicalities in one section and the appendix.
