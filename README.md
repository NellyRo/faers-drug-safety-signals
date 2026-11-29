# Drug Safety Signal Detection in FDA FAERS: Four Disproportionality Methods Benchmarked (SQL + Python)

## At a glance

| | |
|---|---|
| **Question** | How well do the standard pharmacovigilance signal-detection methods find known adverse drug reactions in FDA's spontaneous reports, and what do they show for GLP-1 receptor agonists? |
| **Data** | FDA Adverse Event Reporting System (FAERS), 8 quarters (2024 Q4–2026 Q3): 3,269,380 report versions → **2,881,294 deduplicated cases**. Benchmark: the OMOP reference set (**161 positive and 227 negative controls** evaluable). |
| **Methods** | Deduplication, drug normalisation (RxNorm via RxNav) and 2×2 counts in **SQL (DuckDB)**; PRR, ROR, BCPNN information component and MGPS/EBGM in **Python**, with the EBGM implementation cross-checked against the openEBGM R package. |
| **Key result** | Lower-bound scores discriminate known reactions from negative controls with AUC **0.74 (0.69–0.79)** (IC025 and EB05) vs 0.70 for PRR; acute myocardial infarction is not detectable (AUC ≈ 0.5). |
| **Engineering** | 22 pytest tests (SQL on fixtures, statistics vs hand calculations and openEBGM, data integrity, README-vs-results sync), SHA-256 pinned data, Docker. |

![Signal detection vs the OMOP reference set](reports/roc_reference_set.png)

A reproducible, CPU-only **pharmacovigilance** pipeline. It turns FDA's raw quarterly FAERS extracts into a deduplicated case database, computes the four disproportionality statistics used by regulators (FDA, EMA, WHO-UMC), measures how well each one separates known adverse drug reactions from negative controls, and applies them to a current safety question: GLP-1 receptor agonists. The pipeline:

1. downloads eight FAERS quarters and the OMOP reference set and pins each with SHA-256;
2. maps every suspect-drug ingredient string to its **RxNorm ingredient** with the NLM RxNav API (salts and biosimilars collapse to one ingredient);
3. in **SQL**: loads the `$`-delimited files with row-level reject tracking, keeps the **latest version of each case**, removes FDA-deleted cases, splits combination products and builds case-level drug–event counts;
4. computes **PRR, ROR, IC (BCPNN) and EBGM (MGPS)** with confidence/credibility bounds and the published signal thresholds;
5. scores all four against the **OMOP reference set** (AUC with bootstrap CIs, sensitivity and specificity at standard thresholds);
6. screens five **GLP-1 receptor agonists** against seven events from labels and recent safety reviews.

Every number and chart below comes from a real end-to-end run on the downloaded data.

> **Read this first: what disproportionality can and cannot say.** FAERS holds voluntary reports, not a population with known exposure. A signal means an event is reported **more often than expected relative to other drugs**, not that the drug causes it or how often. Reporting is distorted by media attention and litigation (notoriety bias), by the indication itself, and by duplicate or low-quality reports. Signals are hypotheses for clinical review, not risk estimates.

---

## 1. Data engineering (SQL, [`sql/`](sql/))

| Step | File | What it does |
|---|---|---|
| Load | [`01_load.sql`](sql/01_load.sql) | Reads `DEMO`, `DRUG`, `REAC`, `OUTC` for all quarters with one `read_csv` glob each (`$`-delimited, no quoting). Malformed rows go to DuckDB reject tables instead of being dropped silently: **0 rejected rows** of 31.7 million. |
| Deduplicate | [`02_cases.sql`](sql/02_cases.sql) | A case is re-submitted as follow-up versions, within and across quarters. `row_number() OVER (PARTITION BY caseid ORDER BY caseversion DESC, fda_dt DESC, primaryid DESC)` keeps the latest; 40,657 caseids on FDA's deleted lists are removed. Age is converted to years from six unit codes. |
| Drugs and events | [`03_drugs_events.sql`](sql/03_drugs_events.sql) | Keeps **primary and secondary suspect** drugs only (not concomitants), splits multi-ingredient products on `\`, joins the RxNav ingredient map (98.7% of suspect-drug rows map to RxNorm), and lists each case's MedDRA preferred terms. |
| Counts | [`04_contingency.sql`](sql/04_contingency.sql) | Case-level counts for every drug–event pair (n₁₁, n₁., n.₁, N) and for grouped outcomes, where a case counts once even if it reports several terms of the group. |

| | Count |
|---|---:|
| Report versions loaded (8 quarters) | 3,269,380 |
| Distinct cases | 2,893,356 |
| Cases after deduplication and deletions | 2,881,294 |
| Suspect-drug ingredients / MedDRA preferred terms | 5,080 / 18,856 |
| Drug–event pairs with ≥ 1 case | 1,551,505 |

---

## 2. Statistics ([`src/signals.py`](src/signals.py))

For each drug D and event E, with a = cases reporting both, b = D without E, c = E without D, d = neither, and expected count E = n₁.·n.₁/N:

| Method | Statistic | Signal rule used |
|---|---|---|
| **PRR** (Evans 2001) | [a/(a+b)] / [c/(c+d)], 95% CI, Yates χ² | PRR ≥ 2, χ² ≥ 4, a ≥ 3 |
| **ROR** | ad / bc, 95% CI | lower 95% bound > 1, a ≥ 3 |
| **IC / BCPNN** (Norén 2006, 2013) | log₂[(a + 0.5)/(E + 0.5)], closed-form IC025 | IC025 > 0 |
| **EBGM / MGPS** (DuMouchel 1999) | geometric mean of the posterior of λ = μ/E under a two-gamma mixture prior fitted by maximum likelihood (zero-truncated, N* = 1); EB05 = 5th posterior percentile | EB05 ≥ 2 |

**EBGM validation.** The MGPS code is checked against the **openEBGM** R package (version 0.11.0, [`validation/openebgm_reference.R`](validation/openebgm_reference.R)) on 3,000 real FAERS pairs: EBGM agrees to a relative error below 10⁻⁶ and EB05/EB95 below 10⁻⁴ at fixed priors, and the fitted prior reaches at least openEBGM's maximum likelihood. Fitting uses openEBGM-style data squashing (1.55 million pairs → 455,976 weighted points), which a test shows does not change the scores.

**A boundary solution, reported as found.** On this FAERS extract the maximum-likelihood prior puts the first component at its boundary (α₁ → 0, P → 1), so that component behaves like a log-series distribution for n ≥ 1. openEBGM's `autoHyper` reaches the same boundary on the validation sample. EBGM and EB05 are still well defined, but openEBGM's posterior functions would by default move such a prior into a "plausible" region (each parameter in [0.25, 10]); this repository keeps the unconstrained maximum-likelihood prior and says so ([`reports/mgps_prior.json`](reports/mgps_prior.json)).

---

## 3. Benchmark: the OMOP reference set

The **OMOP reference set** (Ryan et al., *Drug Safety* 2013; OHDSI MethodEvaluation, Apache-2.0) lists 399 drug–outcome pairs for four outcomes: 165 established adverse reactions (from labels and literature) and 234 negative controls. Outcomes are defined as groups of MedDRA preferred terms close to the narrow Standardised MedDRA Queries ([`src/outcomes.py`](src/outcomes.py)). Five reference drugs no longer appear in FAERS as suspects (for example valdecoxib, withdrawn in 2005), leaving **161 positive and 227 negative controls**. 162 of the 388 pairs have **zero reports** in the two-year window: ratio statistics are undefined for them and they are ranked lowest, which produces the straight segments of the ROC curves.

### Discrimination (AUC, 95% bootstrap CI; [`reports/results.json`](reports/results.json))

| Score | All outcomes | Acute liver injury | Acute kidney injury | Acute MI | Upper GI bleeding |
|---|---|---|---|---|---|
| PRR | 0.70 (0.64–0.75) | 0.77 | 0.69 | 0.49 | 0.76 |
| ROR lower 95% | 0.70 (0.65–0.76) | 0.80 | 0.70 | 0.50 | 0.76 |
| IC025 | 0.74 (0.69–0.79) | 0.83 | 0.74 | 0.56 | 0.80 |
| EB05 | 0.74 (0.69–0.79) | 0.83 | 0.74 | 0.56 | 0.80 |
| *Controls (+ / −)* | *161 / 227* | *79 / 36* | *24 / 62* | *35 / 64* | *23 / 65* |

![AUC by outcome](reports/auc_by_outcome.png)

### At the published thresholds

| Rule | Sensitivity | Specificity | PPV | Signals among all 1.55 M pairs |
|---|---:|---:|---:|---:|
| PRR ≥ 2, χ² ≥ 4, n ≥ 3 | 0.51 | 0.89 | 0.77 | 406,836 |
| ROR lower 95% > 1, n ≥ 3 | 0.55 | 0.85 | 0.72 | 436,968 |
| IC025 > 0 | 0.52 | 0.88 | 0.75 | 387,952 |
| EB05 ≥ 2 | 0.39 | 0.94 | 0.83 | 352,983 |

### Interpretation

* **Shrinkage helps.** The Bayesian lower bounds (IC025, EB05) rank pairs better than the frequentist point estimates, mainly because they remain defined and sensible when there are few or no reports.
* **The thresholds trade sensitivity for specificity.** EB05 ≥ 2 is the most conservative (94% specificity, 39% sensitivity); ROR is the most permissive.
* **Acute myocardial infarction is not detectable** by any method (AUC 0.49–0.56). MI is common in the population that takes the drugs, so reports reflect indication and background risk rather than drug effects, a known weakness of spontaneous-report methods.

---

## 4. Case study: GLP-1 receptor agonists

![GLP-1 RA reporting odds ratios](reports/glp1_signals.png)

Seven events from product labels, regulatory reviews or recent safety communications, for semaglutide, tirzepatide, liraglutide, dulaglutide and exenatide ([`reports/glp1_signals.csv`](reports/glp1_signals.csv) also gives PRR, IC025, EBGM and EB05).

* **Gastrointestinal events** (impaired gastric emptying, intestinal obstruction/ileus, pancreatitis, gallbladder disease) are disproportionately reported for every agent with enough reports, consistent with their labels. Semaglutide and impaired gastric emptying: ROR 91.2 (86.8–95.9), 4,151 cases.
* **NAION** (optic ischaemic neuropathy): semaglutide ROR 125.6 (112.6–140.2), 1,092 cases. The size of this ratio reflects real concern and heavy stimulated reporting after published studies in 2024; EMA's safety committee concluded in 2025 that NAION is a very rare side effect of semaglutide.
* **Suicidal ideation / behaviour**: no disproportionality for any agent (ROR 0.4–1.0), in line with FDA's and EMA's 2024 reviews, which found no evidence of a causal link.
* **Thyroid cancer**: disproportionate for all four main agents. The labels carry a boxed warning based on rodent studies, which also drives screening and reporting; this is a classic setting for notoriety and detection bias.
* **Tirzepatide's ratios are consistently lower.** It has 125,259 cases, many describing dosing errors and injection-site problems ("Incorrect dose administered" is its most frequent term). This inflates its denominator and dilutes every clinical event, which shows why comparisons between drugs in FAERS are fragile.

---

## 5. Repository layout

```
.
├── Dockerfile                    # download → RxNav → SQL build → signals → pytest (CPU only)
├── requirements.txt              # pinned versions
├── pytest.ini
├── README.md
├── src/
│   ├── download_data.py          # 8 FAERS quarters + OMOP reference set, SHA-256 manifest
│   ├── normalize_drugs.py        # RxNav ingredient mapping (cached, pinned)
│   ├── build_database.py         # runs sql/01-04 in DuckDB, writes processing_summary.json
│   ├── outcomes.py               # MedDRA PT groups, reference-set outcome mapping, GLP-1 lists
│   ├── signals.py                # PRR, ROR, IC, MGPS fit (with squashing), EBGM, EB05
│   └── analysis.py               # reference-set benchmark, GLP-1 case study, figures
├── sql/                          # 01_load, 02_cases, 03_drugs_events, 04_contingency
├── validation/
│   └── openebgm_reference.R      # builds the openEBGM reference values used by the tests
├── tests/                        # 22 tests (+ fixtures: 3,000 FAERS pairs, openEBGM outputs)
├── reports/                      # tracked outputs of the real run
└── data/                         # git-ignored: raw quarters, RxNav cache, faers.duckdb
```

## 6. Running it

### Locally (Python 3.13, CPU)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
python src/download_data.py
```

```bash
python src/normalize_drugs.py
```

```bash
python src/build_database.py
```

```bash
python src/analysis.py
```

```bash
python -m pytest -v
```

The download is about 530 MB (2.8 GB unpacked). RxNav normalisation takes about 15 minutes on the first run (rate-limited to 15 requests per second) and is cached afterwards; the SQL build takes under a minute and the analysis about 7 minutes, mostly fitting the MGPS prior (`--reuse-prior` skips the fit when only re-drawing). If FDA re-issues a quarter or RxNav changes a mapping, the scripts stop and name the changed file; `--accept-new-version` accepts it.

### Docker

```bash
docker build -t faers-drug-safety-signals .
```

```bash
docker run --rm -v "$PWD/reports:/app/reports" faers-drug-safety-signals
```

If Docker Hub rate-limits the base image, add `--build-arg BASE_IMAGE=mirror.gcr.io/library/python:3.13-slim` to the build.

## 7. Tests

`python -m pytest -v` runs 22 tests:

* **SQL on fixtures (5):** latest-version deduplication across quarters, deleted cases removed, age-unit conversion, suspect-only drugs with combination products split, case-level and grouped-outcome counts.
* **Statistics (11):** PRR and ROR against hand calculations; undefined ratios with zero reports; IC shrinkage; MGPS recovers a known prior from simulated data and never stops at a worse optimum than the truth; EBGM/EB05/EB95 match openEBGM; the fitted prior matches openEBGM's likelihood; squashing does not change scores; signal flags follow the published rules.
* **Real data and results (6):** SHA-256 manifest; every raw row loaded (row counts equal the FDA file line counts, 0 rejects); one row per case, latest version kept; consistent 2×2 tables; valid AUC intervals with every method above chance; **the README numbers match `results.json`**.

## 8. Limitations

* **Two years of reports.** Older drugs in the reference set are rarely reported now (162 of 388 pairs have no reports), which lowers sensitivity; a longer window would raise it.
* **No stratification.** EBGM is computed on crude expected counts; FDA's production MGPS stratifies by age, sex and report year, which reduces confounding by these factors.
* **Reference-set age.** The OMOP reference set was built in 2011–2012 from labels and literature; some "negative controls" may have gained evidence since.
* **Outcome definitions** are hand-built groups of MedDRA preferred terms, not licensed Standardised MedDRA Queries.
* **Drug mapping.** 1.3% of suspect-drug rows (mostly brand or misspelt names) are not resolved to RxNorm and are kept as written, so they count as separate drugs.

## Data, references & licences

* **FAERS Quarterly Data Extract Files**, US FDA: <https://fis.fda.gov/extensions/FPD-QDE-FAERS/FPD-QDE-FAERS.html>. Public domain.
* **OMOP reference set**: Ryan PB et al. Defining a reference set to support methodological research in drug safety. *Drug Saf* 2013;36(Suppl 1):S33–47. Distributed in OHDSI MethodEvaluation (Apache-2.0).
* **RxNorm / RxNav**, US National Library of Medicine: <https://lhncbc.nlm.nih.gov/RxNav/>.
* Evans SJW et al. *Pharmacoepidemiol Drug Saf* 2001;10:483–6 (PRR). Norén GN et al. *Stat Methods Med Res* 2013;22:57–69 (IC). DuMouchel W. *Am Stat* 1999;53:177–90 (MGPS). Canida T, Ihrie J. openEBGM. *R Journal* 2017;9:499–519.
* MedDRA® is a registered trademark of ICH; FAERS publishes the preferred-term text of each report, which is all this repository uses.

The raw data are not redistributed here; `src/download_data.py` fetches them from FDA and OHDSI.

## License

Code in this repository is released under the [MIT License](LICENSE).
