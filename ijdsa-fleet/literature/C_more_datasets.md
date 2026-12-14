# C. Additional real multi-asset datasets (beyond Backblaze and MetroPT-3)

Status: review as of 14 December 2026, for the IJDSA fleet false-alarm budget paper (see `../DESIGN.md`, `B_datasets.md`).
Goal: 2-3 real datasets that add a second (and third) fleet with several asset groups, recorded failure/fault dates, and monitoring signals at daily or finer resolution, so that RQ1 (per-group validity of "ever flagged") and RQ2 (value of a non-uniform budget split) can be replicated outside hard drives.

How items were checked:
- Dataset facts come from the dataset pages and READMEs themselves: Zenodo REST API records, GitHub raw READMEs (`raw.githubusercontent.com`), the Swedish National Data Service catalogue (researchdata.se) and DataCite, the USENIX PDFs of FAST'21 and ATC'22, the author copy of the DSN'21 paper, and Europe PMC full text of the SCANIA Scientific Data paper.
- Where possible I counted assets and failures myself from small label files. Downloaded: the Alibaba FAST'21 failure-tag and 2019-12-31 snapshot files (27 MB), the SCANIA `train_tte.csv` and `train_specifications.csv` (1.4 MB), the CARE `README.md` and three `event_info.csv` files read by HTTP range requests from inside the 5.5 GB ZIP, and one Kelmarsh status file read the same way. In total about 35 MB, all in the session scratchpad. Nothing was added to the repository except this file.
- Bibliographic data were checked against OpenAlex (https://api.openalex.org). Citation counts are OpenAlex counts on 14 Dec 2026 and only approximate.
- Flags: **[ft?]**: the paper cites the dataset paper and its abstract is consistent with using the data, but the abstract does not name the dataset and I did not read the full text. **UNVERIFIED**: I could not confirm the item.

---

## Summary table

| | Alibaba SSD SMART logs (DSN'21) | SCANIA Component X | CARE to Compare | Kelmarsh + Penmanshiel |
|---|---|---|---|---|
| Domain | data-centre SSDs | heavy trucks (one engine component) | wind turbines (3 farms) | wind turbines (2 farms) |
| Assets | ~500K SSDs | 23,550 train + 5,046 validation + ~5,000 test vehicles | 36 turbines, 95 datasets | 6 + 14 = 20 turbines |
| Groups | 6 drive models / 3 vendors | 8 anonymised specification variables (2-29 categories each) | 3 wind farms (A onshore PT; B, C offshore DE) | 2 farms = 2 turbine types (MM92, MM82) |
| Failure labels | trouble tickets with timestamp | `in_study_repair` + time to repair (train set) | 45 labelled anomaly events with start and end (fault) time | none curated; status/alarm log (e.g. "Forced outage" stops) |
| Events | ~7K tickets in the time-series release; 18,387 tickets over 11 models in FAST'21 release | 2,272 repairs (train) | 45 anomaly + 50 normal windows | hundreds of stop events per turbine-year |
| Sampling | daily | irregular readouts, median ~48 per vehicle, anonymised time unit | 10 min | 10 min (plus event log) |
| Span | 2018-01-01 to 2019-12-31 | not disclosed (relative time) | ~89 turbine-years, timestamps anonymised | 2016 to end 2024 |
| Licence | GitHub repo: Apache-2.0. Tianchi copy: licence not visible (UNVERIFIED) | CC BY 4.0 | CC BY-SA 4.0 | CC BY 4.0 |
| Redistribution | Yes for GitHub files (Apache-2.0); Tianchi files unclear | Yes, with attribution | Yes, share-alike (derived data must be CC BY-SA) | Yes, with attribution |
| Download from here | GitHub files: yes. Daily SMART time series is only on Tianchi: needs an account (not tested, see 1.6) | yes, direct HTTPS, range requests work | yes (Zenodo, range requests work) | yes (Zenodo) |
| Fit to fleet-budget paper | **high** (closest analogue of Backblaze) | **high** (large fleet, many groups, open) | **medium** (labels excellent, fleet tiny) | low (no failure labels, 2 groups) |

---

## 1. Alibaba SSD failure data (alibaba-edu/dcbrain)

### 1.1 What exists (two related releases plus one NVMe release)

The `alibaba-edu/dcbrain` GitHub repository (README fetched from `https://raw.githubusercontent.com/alibaba-edu/dcbrain/master/README.md`) lists:

1. **`ssd_smart_logs/`, the time-series release (DSN 2021).** From `ssd_smart_logs/readme.md`: "The dataset includes daily SMART data and failures of six different SSD models ranging from 20180101 to 20191231."
   - Table 1: one file per day, `yyyymmdd.csv`, unzipped from `smartlog2018ssd.zip` (4.33 GB) and `smartlog2019ssd.zip` (4.37 GB). There are 105 columns: `disk_id`, `ds`, `model`, `n_i`, `r_i`.
   - Table 2: `ssd_failure_label.csv` (`model`, `disk_id`, `failure_time`), from a 140 KB ZIP.
   - "Researchers can download data from https://tianchi.aliyun.com/dataset/dataDetail?dataId=95044". The daily files are not in the GitHub repository: a raw-GitHub HEAD on `ssd_smart_logs/ssd_failure_label.csv.zip` returns 404.
2. **`ssd_open_data/`, the FAST 2021 release.** "nearly one million SSDs of 11 drive models from three vendors ... SMART logs, trouble tickets, locations, and applications over a two-year span (from January 2018 to December 2019)." It holds only a one-day SMART snapshot (`smart_log_20191231.csv.zip`, 26.8 MB), `ssd_failure_tag.csv.zip` (0.6 MB: failed SSDs with SMART values, ticket time, app, room, rack, node), and `location_info_of_ssd.csv.zip` (4.8 MB). The README says: "we do not release all time-series SMART logs over the span of two years currently."
   - Mapping between releases, quoted from the readme: MA1=A3, MA2=A2, MB1=B3, MB2=B2, MC1=C1, MC2=C2. "the serial number for an SSD in both datasets is identical". So the FAST'21 location table (node, rack) can be joined to the DSN'21 time series.
3. **NVMe release (ATC 2022, Tianchi dataId=128972).** The artifact appendix of Lu et al. reads: "SMART logs and failure tickets of around 700K NVMe SSDs of 11 drive families from three vendors during a one-year span". But Table 1 of the paper gives only "∼1.8M" SMART log entries for 2019-11-04 to 2020-11-14. That is about 2-3 records per drive, so it is **not** a daily monitoring series. It is unsuitable for sequential monitoring (see 1.7).

### 1.2 Licence (quote)

- The GitHub repository carries a `LICENSE` file that is the Apache License 2.0. Quoted: "Grant of Copyright License ... each Contributor hereby grants to You a perpetual, worldwide, non-exclusive, no-charge, royalty-free, irrevocable copyright license to reproduce, prepare Derivative Works of, publicly display, publicly perform, sublicense, and distribute the Work and such Derivative Works". Redistribution is subject to section 4: give a copy of the licence, mark changed files, and keep notices.
- Citation request from `ssd_smart_logs/readme.md`: "To acknowledge the use of the dataset in publications, please cite the following paper: ... General Feature Selection for Failure Prediction in Large-scale SSD Deployment ... Proc. of IEEE/IFIP DSN ... 2021".
- **Tianchi copy (the daily time series): licence UNVERIFIED.** The Tianchi page is a JavaScript app, and a fetch returned only the title "Large-scale SSD Failure Prediction Dataset (大型SSD故障预测数据集)". Some other Tianchi dataset pages show a CC BY-SA 4.0 notice, so the licence may well be displayed after login, but I could not confirm it. Safe practice: treat the Apache-2.0 grant as covering the GitHub files only. For the Tianchi files, publish scripts and derived per-drive tables rather than raw files, as planned for Backblaze.

### 1.3 Facts: assets, groups, failures (verified)

Per-model statistics. AFR and share columns are from DSN'21 Table II (author copy, `https://www.cse.cuhk.edu.hk/~pclee/www/pubs/dsn21.pdf`) and FAST'21 Table 3. Counts are my own tallies of the downloaded FAST'21 files.

| DSN'21 model (FAST'21 name) | Flash | Share of SSDs (DSN) | Share of failures (DSN) | AFR | Alive on 2019-12-31 (FAST snapshot) | Failure tickets 2018-19 (FAST tags) |
|---|---|---|---|---|---|---|
| MA1 (A3) | MLC 20 nm, 480 GB | 10.0% | 20.9% | 2.36% | 16,774 | 1,370 |
| MA2 (A2) | MLC 20 nm, 800 GB | 25.7% | 8.5% | 0.46% | 54,816 | 883 |
| MB1 (B3) | MLC 24 nm, 1920 GB | 8.9% | 15.7% | 2.52% | 38,564 | 1,807 |
| MB2 (B2) | MLC 19 nm, 1920 GB | 10.4% | 6.0% | 0.71% | 43,443 | 604 |
| MC1 (C1) | 3D-TLC, 1920 GB | 40.4% | 37.8% | 3.29% | 167,879 | 10,510 |
| MC2 (C2) | 3D-TLC, 960 GB | 4.6% | 11.2% | 3.92% | 19,776 | 1,131 |

- **Totals.** DSN'21 reports "nearly 500 K SSDs of six drive models from three vendors", from "five SSD-based data centers", with "7 K trouble tickets". The FAST'21 tag file has 18,387 tickets over all 11 models, with timestamps from 2018-01-02 to 2019-12-31. Its snapshot lists 706,182 SSDs alive on 2019-12-31. The DSN'21 time-series release is therefore a subset of the FAST'21 population (five data centres), so per-model counts in the time series are smaller than the FAST column. Using DSN shares × ~7K gives roughly MA1 ≈1,450, MA2 ≈600, MB1 ≈1,100, MB2 ≈420, MC1 ≈2,650 and MC2 ≈780 failures. These are estimates: recount from `ssd_failure_label.csv` after download.
- **Heterogeneity.** AFR spans 0.46%-3.92% across the six models, an 8.5× ratio. That is larger than the spread across Backblaze's large models, and it is the condition under which water-filling should beat a uniform split.
- **Label definition.** From FAST'21 §2.1: "The maintenance system applies rule-based detection, defined by administrators, to detect and report any failure behavior in the form of trouble tickets ... Administrators further manually validate each trouble ticket". Two failure types are covered: whole-drive failures and partial-drive failures (data inaccessible or unrecoverable).
- **Signals.** Daily SMART: 22 attributes in total, raw and normalised. Examples are reallocated sectors (S5), program/erase failures (S171/S181, S172/S182), uncorrectable errors, CRC errors, media wear-out (MWI) and power-on hours (S9). The available attributes differ by vendor (DSN'21 Table I).
- **Sampling.** Daily, with gaps. FAST'21 §2.3: "our dataset indeed contains incomplete SMART data over time in both failed and healthy SSDs ... network failures, software maintenance or upgrades, system crashes".

### 1.4 Known issues

1. **Access.** The daily series sits behind Tianchi (an Alibaba Cloud account is needed for the download; see 1.6). Only the FAST'21 snapshot and failure tags can be downloaded anonymously from GitHub.
2. **Label leakage.** Tickets come from administrator rules on the same telemetry, so detection partly re-finds the rule. This is the same issue as Backblaze's SMART-triggered pulls.
3. **Correlated failures.** FAST'21's main finding is a non-negligible fraction of intra-node and intra-rack failures within short windows. That breaks independence across assets. It does not break the per-asset guarantee, but it matters for fleet-level counts and for the variance of the realised false-alarm proportion. Report node-clustered bootstrap intervals.
4. **Missing days and vendor-specific SMART semantics.** These are as in Backblaze.
5. **Left truncation.** Drives enter the window aged (average power-on 1.4-5.5 years, FAST'21 Table 3).
6. **Count mismatch between releases** (7K vs 18K tickets), explained by the five-data-centre subset. State which release is used.

### 1.5 Canonical paper and key papers (verified on OpenAlex unless stated)

Canonical (requested by the data owners):
- Xu F., Han S., Lee P.P.C., Liu Y., He C., Liu J. (2021). General Feature Selection for Failure Prediction in Large-scale SSD Deployment. *Proc. IEEE/IFIP DSN 2021*. doi:10.1109/DSN48987.2021.00039. OpenAlex W3189653494, 40 citations.

Companion and key papers:
- Han S., Lee P.P.C., Xu F., Liu Y., He C., Liu J. (2021). An In-Depth Study of Correlated Failures in Production SSD-Based Data Centers. *USENIX FAST '21*, pp. 417-429. No DOI (USENIX open access: https://www.usenix.org/conference/fast21/presentation/han). OpenAlex W3132695706, 57 citations. PDF read.
- Lu R., Xu E., Zhang Y., Zhu Z., Wang M., Zhu Z., Xue G., Li M., Wu J. (2022). NVMe SSD Failures in the Field: the Fail-Stop and the Fail-Slow. *USENIX ATC '22*, pp. 1005-1020. This is the NVMe release. Verified from the USENIX PDF. I did not find it in OpenAlex.
- Luković V., Jovanović Ž., Đurašević S., Pešović U., Đorđević B. (2025). Solid-State Drive Failure Prediction Using Anomaly Detection. *Electronics* 14(7):1433. doi:10.3390/electronics14071433. Full text checked: it uses the Alibaba SSD SMART logs, model MC1 only, 2018. That gives 1,962 failed and 4,308 sampled healthy drives. Results are recall 64% and precision 96%. There is no false-alarm-rate target.
- Han S., Lee P.P.C., Shen Z., He C., Liu Y. (2023). StreamDFP: A General Stream Mining Framework for Adaptive Disk Failure Prediction. *IEEE Trans. Computers* 72(2):520-534. doi:10.1109/TC.2022.3160365. [ft?]
- Gu J., Wang Y., Wang G. (2022). Multi-Instance Adversarial Learning Domain Adaptation Network for Failure Prediction of Unlabeled Solid State Drives. *IEEE Trans. Instrum. Meas.* doi:10.1109/TIM.2022.3227983. The abstract discusses cross-model distribution shift. [ft?]
- Song Y., Liang Y., Liu J., Shi L. (2025). Prophet: SSD Failure Analysis and Prediction Guided by Flash Reliability Characteristics in Data Centers. *IEEE Trans. Computers* 74(8):2529-2541. doi:10.1109/TC.2025.3566871. The abstract stresses "timeliness (time duration between predicted failure and real failure)". [ft?]

### 1.6 Downloadability test

- `curl -I` on raw GitHub returned HTTP 200 for:
  - `ssd_open_data/ssd_failure_tag.csv.zip` (603,396 B)
  - `smart_log_20191231.csv.zip` (26,798,292 B)
  - `location_info_of_ssd.csv.zip` (4,800,724 B)

  The first two were downloaded and parsed (numbers above).
- `github.com` HTML and the GitHub API are blocked for this repository in this container (403 from the session's GitHub policy). Raw files work.
- Tianchi: `https://tianchi.aliyun.com/dataset/95044` returns only a JS shell. The file listing and the download need an Alibaba Cloud (Taobao/Aliyun) login, and I did not try to work around it. Consequence: someone with an account has to download the two ZIPs (8.7 GB) by hand, or with an authenticated session, and place them in the container. **Downloading this from the container without credentials: not possible (UNVERIFIED whether an anonymous route exists).**

### 1.7 Sequential tests or alarm budgets on this data?

None found. The literature uses offline classification. The usual setup is "predict whether an SSD will fail within the next 30 days" (DSN'21 §II-B), scored with precision, recall, F0.5 and AUC on time-split test months. OpenAlex searches ("sequential test SSD failure false alarm", "anytime-valid predictive maintenance", "e-process fleet monitoring") returned nothing relevant.

---

## 2. SCANIA Component X (Scania trucks; Swedish National Data Service)

Not on the original candidate list. It is a real fleet with tens of thousands of assets and open licensing, and it matches the brief well.

### 2.1 Source, DOI, licence

- Dataset: Lindgren T., Steinert O., Andersson Reyna O., Kharazian Z., Magnússon S. (2024). *SCANIA Component X Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance*. Swedish National Data Service. Version 2 is doi:10.5878/jvb5-d390 (landing page https://researchdata.se/en/catalogue/dataset/2024-34/2, marked "deprecated"). Version 3 (2025-04-09) lists doi:10.5878/bnh5-ka77, with the same data files and an updated documentation PDF. Cite v3.
- Licence, from DataCite metadata: "Creative Commons Attribution 4.0 International" (`cc-by-4.0`, https://creativecommons.org/licenses/by/4.0/legalcode). Access rights: "info:eu-repo/semantics/openAccess". **Redistribution is allowed with attribution.**
- Size: 1.54 GiB (DataCite). The files are:
  - `train_operational_readouts.csv`: 1,219,209,878 B
  - `validation_operational_readouts.csv`: 215,593,159 B
  - `test_operational_readouts.csv`: 214,897,259 B
  - small `*_specifications.csv`, `train_tte.csv`, `validation_labels.csv` and `test_labels.csv` files
  - documentation PDFs

### 2.2 Facts (verified from Europe PMC full text PMC11933314 and my own counts)

- **Assets.** Training: "1'122'452 observations ... from 23'550 unique vehicles and 107 columns". Validation: "196'227 observations ... from 5046 vehicles". The test set is of similar size (~5,000; its file sizes equal the validation files).
- **Failure label.** `train_tte.csv` has columns `length_of_study_time_step` and `in_study_repair`. Quoted: "The latter is the class label, where it's set to 1 if Component X was repaired at the time equal to its corresponding length_of_study_time_step". Otherwise the vehicle is right-censored. **My count: 2,272 repairs among 23,550 training vehicles (9.6%).** Validation and test sets carry only a 5-class label (time-to-failure window) at a randomly chosen last readout. For lead-time work, use the training set and split it by vehicle.
- **Signals.** 105 anonymised operational variables: 14 numerical counters and histograms with several bins each, all cumulative ECU readouts. Increments between readouts are natural bounded scores, much as the Backblaze design uses counter increments.
- **Sampling.** Irregular readouts. "vehicles do not necessarily follow the same sampling frequency in the time_step column". In a 400 KB sample: median 29-48 readouts per vehicle, median gap 3 time units (10th-90th percentile 0.4-12.4). The time unit is anonymised. "relative times are reported instead of the original timestamps ... Repair frequencies and readout frequencies may have been modified".
- **Groups.** `train_specifications.csv` holds 8 categorical features (Spec_0 ... Spec_7) with up to 29 categories, e.g. engine type and wheel configuration (anonymised as Cat0...Cat28). These are the natural allocation groups. My counts give repairs per 1,000 time-steps of exposure:
  - **Spec_3:** Cat0 0.41 (14,438 vehicles, 1,435 repairs), Cat1 0.49 (5,083 / 608), Cat2 0.29 (2,158 / 152), Cat3 0.17 (1,871 / 77). That is a 2.9× spread across four groups.
  - **Spec_7:** 0.12-0.69 across seven categories with ≥ 500 vehicles (e.g. Cat5 892 vehicles / 19 repairs; Cat6 1,112 / 140).
  - **Spec_2:** Cat0 0.22 (3,255 / 186) to Cat5 0.92 (545 / 108).
- **Time span.** Not disclosed (anonymised).

### 2.3 Known issues

1. Anonymised time unit and possibly altered readout/repair frequencies. Lead time can only be reported in dataset time units.
2. Irregular, sparse sampling (tens of readouts per vehicle, not daily). The e-process must be indexed by readout, and "ever flagged" is over each vehicle's observed history.
3. Right censoring. A non-repaired vehicle is "healthy so far", not healthy for life, which is the same issue as Backblaze survivors.
4. Population restricted to vehicles with full service history in Scania workshops (selection).
5. A single anonymised component. The meaning of the variables is unknown, so no physics-based scoring is possible.
6. Validation/test labels are windowed classes at a random cut, not event times.

### 2.4 Canonical paper and key papers

Canonical:
- Kharazian Z., Lindgren T., Magnússon S., Steinert O., Andersson Reyna O. (2025). SCANIA Component X dataset: a real-world multivariate time series dataset for predictive maintenance. *Scientific Data* 12:493. doi:10.1038/s41597-025-04802-6. OpenAlex W4408782300, 57 citations. Full text read via Europe PMC.

Key papers using it:
- Parton M., Fois A., Vegliò M., Metta C., Gregnanin M. (2024). Predicting the Failure of Component X in the Scania Dataset with Graph Neural Networks. *IDA 2024*, LNCS, pp. 251-259. doi:10.1007/978-3-031-58553-1_20.
- Carpentier L., De Temmerman A., Verbeke M. (2024). Towards Contextual, Cost-Efficient Predictive Maintenance in Heavy-Duty Trucks. *IDA 2024*, LNCS, pp. 260-267. doi:10.1007/978-3-031-58553-1_21.
- Zhong J., Wang Z. (2024). Implementing Deep Learning Models for Imminent Component X Failures Prediction in Heavy-Duty Scania Trucks. *IDA 2024*, LNCS. doi:10.1007/978-3-031-58553-1_22.
- Yang Y., Iqbal M.Z. (2025). Cost-Optimised Machine Learning Model Comparison for Predictive Maintenance. *Electronics* 14(12):2497. doi:10.3390/electronics14122497. The abstract confirms SCANIA Component X and the Scania misclassification cost matrix.
- Dimidov V., Jafarnejad S., Frank R. (2025). An Empirical Study on Predictive Maintenance for Component X in Heavy-Duty Scania Trucks. *IEEE ICPHM 2025*. doi:10.1109/ICPHM65385.2025.11061822.
- Rahat M., Kharazian Z. (2024). SurvLoss: A New Survival Loss Function for Neural Networks to Process Censored Data. *PHM Society European Conf.* 8. doi:10.36001/phme.2024.v8i1.4052. [ft?]

### 2.5 Downloadability test

- `curl -I -L` on `https://api.researchdata.se/dataset/2024-34/2/file/data/train_operational_readouts.csv` returns HTTP 200 with `content-length: 1219209878`. The request goes through a 302 redirect, so `-L` is needed.
- A range request `-r 0-400000` returned HTTP 206 and parsed correctly.
- `train_tte.csv` and `train_specifications.csv` were downloaded in full (HTTP 200).
- No login is required.

### 2.6 Sequential tests or alarm budgets on this data?

None found. The benchmark is a cost-weighted 5-class classification at a random cut (IDA 2024 challenge cost matrix), plus survival analysis. No paper applies a sequential test with formal false-alarm control or an alarm budget (OpenAlex search "Scania Component X conformal" etc.).

---

## 3. CARE to Compare (wind turbines; Fraunhofer IEE)

### 3.1 Source, DOI, licence

- Zenodo: "Wind Turbine SCADA Data For Early Fault Detection", Gück C., Roelofs C. Latest version is doi:10.5281/zenodo.15846963 (2025-07-09). The concept DOI is 10.5281/zenodo.10958774.
- One file: `CARE_To_Compare.zip`, 5,503,439,673 B (5.5 GB zipped; the CSVs are ~36 MB (farm A) to ~90 MB (farm B) each uncompressed).
- Licence: Zenodo metadata `cc-by-sa-4.0`. The Data paper states: "CC BY-SA 4.0 International" for the dataset.
- Citation request, quoted from Zenodo: "When referring to this dataset, please cite the paper mentioned in the related work section."
- **Redistribution:** allowed under share-alike. Any redistributed derived data (e.g. per-turbine score tables) must also be CC BY-SA 4.0.

### 3.2 Facts (verified from Zenodo description, the README inside the ZIP, the event files, and the Data paper)

- **Assets and groups.** Quoted: "95 datasets, containing 89 years of SCADA time series distributed across 36 different wind turbines from the three wind farms A, B and C". By farm:
  - Farm A: 5 turbines, onshore Portugal, from EDP open data, 86 features.
  - Farm B: 9 turbines, offshore Germany, 257 features.
  - Farm C: 22 turbines, offshore Germany, 957 features.
- **Labels.** Each dataset is one turbine with about 1 year of training data and a prediction window of 4-98 days. The window contains either one anomaly event "leading up to a turbine fault" or normal behaviour. `event_info.csv` gives `event_start`, `event_end` (end = fault start) and often a free-text root cause, e.g. "Generator bearing failure", "Gearbox failure", "Hydraulic group", "high temperature in transformer cell", "Rotor Bearing 2 - Damage", or pitch and converter failures.
- **Pointwise labels.** `status_type_id` (0 normal, 1 derated, 2 idling, 3 service, 4 downtime, 5 other).
- **My count from the v6 event files.** Anomaly/normal windows per farm: A 12/10, B 6/9, C 27/31, for a total of **45 anomaly and 50 normal**. The Zenodo text agrees (45/50). The README inside the ZIP and the 2024 paper still say 44/51 (A 11/11): one farm-A event (id 51, "Gearbox bearings damaged") was relabelled in a later version. State the version.
- **Fault frequency by group** (anomaly windows per turbine): A 2.4, B 0.67, C 1.2. This is a curated selection, not a natural incidence rate.
- **Sampling.** 10-minute averages (some sensors also have min, max and standard deviation).
- **Time.** "Time stamps have been anonymized". All event dates appear in 2022-2024 after shifting. Windows of the same turbine can be linked through `asset_id`.

### 3.3 Known issues (quoted from Zenodo "Known Data Issues" and the paper)

1. "Implausible values in Min, Max and Std are present across all wind farms". For farm B the recommendation is to "Use Avg signals only ... Treat all Min, Max and Std statistics as unreliable".
2. Farm A event starts are estimated from a fault logbook that only gives fault start times. For B and C, starts are "unlikely to be too early and could be earlier than defined" (paper). This affects lead-time measurement.
3. Farm A `status_type_id` is derived from the logbook (14 days before each fault are marked status 4). Quoted: "can be ignored while evaluating prediction time frames".
4. It is a benchmark of windows, not a continuous fleet record. There are only 50 healthy windows (and 36 turbines), so the estimated "ever flagged" rate per farm has very wide confidence intervals: with 10 normal windows in farm A, the 95% upper bound with 0 alarms is about 26%.
5. Anonymised power scaling and timestamps.
6. CARE score detail. Its event-level alarm rule is a heuristic criticality counter with threshold t_c = 72 (about 12 h). That is a persistence rule with no false-alarm guarantee, so it is a natural comparator.

### 3.4 Canonical paper and key papers

Canonical:
- Gück C., Roelofs C.M.A., Faulstich S. (2024). CARE to Compare: A Real-World Benchmark Dataset for Early Fault Detection in Wind Turbine Data. *Data* 9(12):138. doi:10.3390/data9120138. OpenAlex W4404700659, 79 citations.

Key papers using it (the abstract names CARE unless flagged):
- Haneef Z., Umar M.I., Saleem F., Ullah I., Aqeel K. (2026). Uncertainty-Calibrated Residual Conformal Monitoring of Wind Turbine SCADA Data for Cross-Asset Anomaly Detection Under Distribution Shift. *Information* 17(9):930. doi:10.3390/info17090930. Uses CARE v6, 95 cases, leave-one-turbine-out, conformal alarm calibration and a "reflected cumulative criticality". Reports "alarms in 18 normal cases" out of 50.
- Liu J.-H., Chen J.-C., Wang C.-C. (2026). Chronologically calibrated PCA for wind-turbine SCADA health monitoring: a leakage-controlled CARE v6 benchmark. *Wind Energy Science Discussions*, doi:10.5194/wes-2026-145 (preprint, not peer reviewed). Uses a conformal PCA threshold with α = 0.005 and locked-test turbines. False-positive events drop from 17 to 4, but only 5/18 anomaly events are detected.
- Raszka L., Grycz O., Vilamová Š. (2026). Code and results for "How far do distribution-free false-alarm statements hold in SCADA temperature monitoring? A metrological audit of conformal virtual sensors for wind turbines". Zenodo, doi:10.5281/zenodo.25012216 (v2.0.0). The deposit says the article was resubmitted to *Measurement*, and the journal article itself is UNVERIFIED. It audits record- and event-level false-alarm rates of conformal thresholds on all 95 CARE datasets.
- Song S.B. (2026). Reproducibility package for "Detection without discrimination: a blinded, pre-registered test of pre-fault signals in public wind-turbine SCADA data". Zenodo, doi:10.5281/zenodo.23902231. It uses CARE, Kelmarsh/Penmanshiel, Hill of Towie and Fuhrländer FL2500. The manuscript is UNVERIFIED.
- Wang S., Vidal Y., Pozo F. (2025). Recent advances in wind turbine condition monitoring using SCADA data: A state-of-the-art review. *Reliability Engineering & System Safety* 267:111838. doi:10.1016/j.ress.2025.111838. This is a review citing CARE.

### 3.5 Downloadability test

- `curl -I -L` on `https://zenodo.org/api/records/15846963/files/CARE_To_Compare.zip/content` returned HTTP 200 with `content-length: 5503439673`.
- `-r 0-1023` returned HTTP 206.
- The ZIP central directory (110 entries) and four small members (`README.md` and three `event_info.csv`) were read with range requests, which proves partial extraction works. Single farm-A datasets are ~7 MB compressed.

### 3.6 Sequential tests or alarm budgets on this data?

There is partial prior work: conformal (fixed-level) thresholds with an empirical audit of false alarms (Haneef et al. 2026; Liu et al. 2026; Raszka et al. deposit). None uses e-processes or anytime-valid guarantees of the form P(ever alarm | healthy) ≤ α, and none allocates a budget across farms. These works are the closest comparators and must be cited and contrasted.

---

## 4. Kelmarsh and Penmanshiel wind farm data (Cubico)

### 4.1 Source, licence, size

- Kelmarsh: Zenodo concept doi:10.5281/zenodo.5841833, latest record 10.5281/zenodo.16807551 (2025-08-12). 6 Senvion MM92 turbines, 10-min SCADA and events 2016 to end 2024, 15 files, 3.84 GB.
- Penmanshiel: concept doi:10.5281/zenodo.5946807, latest 10.5281/zenodo.16807304 (2025-08-13). 14 Senvion MM82 turbines ("there is no turbine WT03"), 2016 to end 2024, 26 files, 7.49 GB.
- Licence, quoted (both records): "The dataset has been released by Cubico Sustainable Investments Ltd under a CC-BY-4.0 open data license and is provided as is." **Redistribution is allowed with attribution.**
- There is no data paper. Cite the Zenodo records. Creators listed: Plumley C., Takeuchi R. (and others).

### 4.2 Labels

There are no curated failure labels. Each yearly ZIP holds `Turbine_Data_*` (10-min) and `Status_*` event logs exported from Greenbyte. I read `Status_Kelmarsh_1_2022` by range request:
- 11,385 rows with columns: Timestamp start/end, Duration, Status, Code, Message, IEC category, and others.
- Stop events for that turbine in 2022: 85 "Forced outage", 79 "Technical Standby" and 34 "Scheduled Maintenance".
- Most common stop messages: "Anemometer defect" (63), "Battery test" (51), manual stops.

A failure definition (e.g. a forced outage longer than X hours) would be researcher-made, and most stops are not component failures.

### 4.3 Known issues

There is a 2026 provenance audit: Park A., Yin L., Lee C., "Structural defects in the Kelmarsh open SCADA dataset: a provenance audit with file reconstruction and downstream consequences", *Wind Energy Science Discussions*, doi:10.5194/wes-2026-166 (preprint). It reports export defects in the 2023-2024 files and provides reconstructed files at doi:10.5281/zenodo.23171808. Penmanshiel 2023 is split into irregular monthly and quarterly files.

### 4.4 Usage and sequential work

The data are mostly used for power forecasting. Condition-monitoring uses include:
- Grataloup A., Jonas S., Meyer A. (2025). Wind Turbine Condition Monitoring Based on Intra- and Inter-Farm Federated Learning. *IEEE Access* 13:146617-146629. doi:10.1109/ACCESS.2025.3599360. [ft?]
- Effenberger N., Ludwig N. (2022). A collection and categorization of open-source wind and wind power datasets. *Wind Energy* 25(10):1659-1683. doi:10.1002/we.2766. This is a catalogue.

I found no sequential test with formal false-alarm control on these data.

### 4.5 Download

Zenodo HEAD on `Kelmarsh_SCADA_2022_4457.zip` returned a content-length of 485,620,228. A range read of the central directory and of one status file succeeded.

**Verdict:** there are only two groups and 20 turbines, and no failure labels. It is not recommended as a main case study. It could be a secondary "forced-outage" illustration, but CARE is better for labelled faults.

---

## 5. Other candidates considered (brief)

| Dataset | Why not (or not first) |
|---|---|
| Alibaba NVMe SSD (ATC'22, Tianchi 128972) | ~700K drives and 11 families, but only ~1.8M SMART entries over a year (2-3 per drive), so it is not a monitoring series. It is also on Tianchi with login. |
| Alibaba HDD, PAKDD 2020 AIOps (Tianchi 70251; `dcbrain/diskdata`) | 200K+ HDDs with daily SMART from 2017-07-31 to 2018-12-31 and fault tags with 7 subtypes. Only a couple of models from one anonymised manufacturer (few groups). Tianchi login needed. Canonical citation: He C. et al. (eds.) (2020). *Large-Scale Disk Failure Prediction: PAKDD 2020 Competition and Workshop, AI Ops 2020*. CCIS. doi:10.1007/978-981-15-7749-9. Usable as a robustness check if Tianchi access is obtained. |
| Alibaba DRAM mcelog (SRDS'22, `dcbrain/dramdata`) | 250K servers over 8 months with trouble tickets. Event logs rather than regular signals, and groups would be DIMM vendors. Not checked in detail. |
| Hill of Towie (RES; Zenodo concept doi:10.5281/zenodo.14870021, v2.2.0 2026-12-09, CC BY 4.0, 29.7 GB) | 21 Siemens SWT-2.3-VS-82 turbines (one type, one farm), 10-min SCADA plus alarm log 2016-2026, and a `ShutdownDuration` table. There are no curated failure labels and only one group. |
| EDP open data (wind farm A in CARE) | 5 turbines; already contained in CARE. |
| Fuhrländer FL2500 | Only a handful of turbines. Not checked. |

---

## 6. Ranked recommendation

1. **Alibaba SSD SMART logs (DSN'21; ~500K SSDs, 6 models, daily, 2018-2019) — add as the second fleet, if Tianchi access can be arranged.**
   - It is the closest analogue to Backblaze: daily SMART counters, drive-model groups, and dated failure tickets.
   - Group heterogeneity is stronger (AFR 0.46%-3.92%).
   - It allows a clean replication of RQ1-RQ3 on a different vendor mix, on SSDs rather than HDDs, and in a different operator's ticketing process.
   - The FAST'21 location join (node, rack) lets the paper show that correlated failures inflate the variance but not the per-drive guarantee.
   - Risks: a manual Tianchi download (8.7 GB, account needed), an unverified licence on the Tianchi copy (ship scripts and derived tables only), and ticket-rule leakage.
   - Fallback without Tianchi access: the anonymously downloadable FAST'21 files (Apache-2.0) still give the per-model failure counts and populations needed to estimate allocation inputs, but no time series.
2. **SCANIA Component X (23,550 + ~10,000 trucks, 2,272 dated repairs, CC BY 4.0) — add as the cross-domain fleet.**
   - It is fully open and downloadable here (1.65 GB) with a redistributable licence.
   - It has many assets and natural categorical groups with 2-5× differences in repair rate (e.g. Spec_3: 0.17-0.49 repairs per 1,000 time steps).
   - Its cumulative counters and histograms give bounded increments that suit the paper's score.
   - It shows that the allocation result is not specific to storage.
   - Limits to state: irregular readouts (index the e-process by readout), an anonymised time unit (lead time in dataset units), right censoring, and repair as the event.
3. **CARE to Compare (36 turbines, 3 farms, 45 labelled faults, CC BY-SA 4.0) — add as a small, high-quality-label illustration, not as a validity test.**
   - Fault onsets and root causes are expert-labelled, sampling is 10 min, and the three farms differ strongly in fault frequency and sensor count (natural allocation groups).
   - Recent conformal/false-alarm-audit papers (2026) provide direct comparators, which strengthens the novelty claim for anytime validity and budget allocation.
   - But there are only 50 healthy windows, so group-level ever-alarm rates cannot be estimated precisely. The share-alike licence also applies to any redistributed derived tables.

Not recommended as main cases: Kelmarsh + Penmanshiel (no failure labels, 2 groups, 20 turbines), Hill of Towie (1 group, alarms only), Alibaba NVMe (not a time series).

If only two datasets can be added, choose **Alibaba SSD + SCANIA** when Tianchi access is feasible. Otherwise choose **SCANIA + CARE**: both download in full from this container today.

---

## 7. Verification log

- GitHub raw: `alibaba-edu/dcbrain` `README.md`, `LICENSE`, `ssd_smart_logs/readme.md`, `ssd_open_data/readme.md`, `diskdata/readme.md`. HEAD and GET on the `ssd_open_data` ZIPs.
- USENIX FAST'21 PDF (`files.usenix.org/s3fs-public/cdn/fast21-han.pdf`), §2 and Table 3. USENIX ATC'22 PDF (`usenix.org/system/files/atc22-lu.pdf`), Table 1 and the artifact appendix. DSN'21 author PDF (`cse.cuhk.edu.hk/~pclee/www/pubs/dsn21.pdf`), §II and Table II.
- Tianchi pages 95044 (JS shell only, title retrieved).
- Zenodo API: records 15846963 (CARE), 16807551 (Kelmarsh), 16807304 (Penmanshiel), 25017004 (Hill of Towie), 25012216, 23196733, 23902231, 22090144. Range reads of the CARE ZIP and the Kelmarsh 2022 ZIP.
- MDPI Data 9(12):138 page (CARE paper). MDPI Electronics 14(7):1433 page (full-text check).
- researchdata.se catalogue 2024-34/2 and 2024-34/3. DataCite API for 10.5878/jvb5-d390. Europe PMC full text PMC11933314. HTTP 200/206 tests on `api.researchdata.se` files.
- OpenAlex: metadata and `cites:` lists for W3189653494, W3132695706, W4404700659 and W4408782300. Abstracts of every listed citing paper. Keyword searches for sequential, anytime-valid, e-process and conformal work on these datasets (no e-process work found).
- Not verified:
  - the Tianchi licence and login flow
  - per-model failure counts inside the DSN'21 time-series release (estimated from shares)
  - the SCANIA test-set vehicle count (inferred from file size)
  - journal versions of the Raszka et al. and Song deposits
  - full texts of the papers marked [ft?]
