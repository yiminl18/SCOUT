# Datasets (used in experiments)

The six datasets actually used in the SCOUT experiments — one per folder under `data/`.
For each: a description, all extraction queries, the average number of tokens per
document, and a source link (or *missing* if none is available).

> Average tokens/doc = cl100k_base tokens over the plain text in `data/<ds>/text/`,
> estimated on a 60-document random sample of the labeled corpus.

| Dataset | Folder | Docs (experiment) | Queries | Avg tokens/doc | Link |
|---|---|---:|---:|---:|---|
| Court | `data/court` | 294 | 13 | ~11,760 | CourtListener (source) |
| FinanceBench | `data/financebench` | 100 | 12 | ~60,539 | github.com/patronus-ai/financebench |
| NoPV | `data/nopv` | 242 | 12 | ~3,293 | PHMSA enforcement (source) |
| OfficeQA | `data/officeqa` | 200 | 16 | ~110,604 | Databricks OfficeQA blog |
| Product (EPAR) | `data/product` | 200 | 13 | ~34,970 | EMA medicines (source) |
| Tropic (NHC TCR) | `data/tropic` | 200 | 14 | ~9,789 | NHC Tropical Cyclone Reports |

> **Docs (experiment)** = the labeled corpus each strategy is evaluated over (for the
> grid SCOUT runs: 20 sampled for rule-learning + the rest held-out). FinanceBench's grid
> uses an 86-doc subset of the 100 (14 filings lack reconstructed JSON).

---

## 1. Court (`data/court`)

**Description:** U.S. federal court appeal opinions (born-digital legal PDFs). Extraction
targets case-identification metadata, the judges/panel, procedural details, and the
final disposition of the appeal.

**Documents (experiment):** 294

**Avg tokens/doc:** ~11,760

**Link:** CourtListener — https://www.courtlistener.com (SCOUT-curated from public opinions; no standalone dataset release)

**Queries (13):**
1. What is/are the Court of Appeals docket number(s) for this case?
2. What is/are the originating district court docket number(s) ("D.C. No.")?
3. From which U.S. District Court(s) did this appeal originate?
4. Which district judge(s) presided over the case below?
5. On what date was the case argued or submitted on the briefs?
6. In what city was the case argued or submitted?
7. On what date was this opinion filed?
8. Who were the judges on the panel that decided this case?
9. Which judge authored the majority opinion?
10. What legal subject matter does the court staff SUMMARY identify as the topic of this opinion?
11. Who is the first-listed attorney representing the appellant(s)?
12. Who is the first-listed attorney representing the appellee(s)?
13. What was the panel's final disposition of the appeal?

---

## 2. FinanceBench (`data/financebench`)

**Description:** SEC financial filings (10-K / 10-Q) from major publicly traded companies.
Extraction targets company registration details, listing/identification facts, and
audited financial-statement figures.

**Documents (experiment):** 100 (grid uses an 86-doc subset; 14 lack reconstructed JSON)

**Avg tokens/doc:** ~60,539

**Link:** FinanceBench benchmark — https://github.com/patronus-ai/financebench (filings sourced from SEC EDGAR, https://www.sec.gov/edgar)

**Queries (12):**
1. What stock exchange is the company's primary common stock listed on?
2. What is the reporting period covered by this document (e.g. fiscal year ended, quarter ended, or event date)?
3. What is the exact name of the company (registrant) this document relates to?
4. What is the company's principal executive offices address (city and state/country) as stated in this document?
5. What document type or SEC form is this (e.g. 10-K, 10-Q, 8-K, earnings release, annual report)?
6. List one material agreement or other exhibit number explicitly identified in the Exhibit Index (e.g., "Exhibit 10.1: Credit Agreement")—or record "none listed" if no material agreements are identified.
7. What is/are the trading symbol(s) and listing exchange(s)?
8. What is long-term debt at year-end (0 if none)?
9. What is the registrant's exact name?
10. What is the address of principal executive offices and ZIP code?
11. What is the registrant's telephone number?
12. What is the state (or other jurisdiction) of incorporation and the IRS Employer Identification Number?

---

## 3. NoPV (`data/nopv`)

**Description:** PHMSA (Pipeline and Hazardous Materials Safety Administration) Notices of
Probable Violation — pipeline-safety enforcement notices. Extraction targets operator
details, case info, regulatory (49 CFR) citations, and corrective-action requirements.

**Documents (experiment):** 242

**Avg tokens/doc:** ~3,293

**Link:** PHMSA Pipeline Safety enforcement — https://primis.phmsa.dot.gov/comm/reports/enforce/ (SCOUT-curated; no standalone dataset release)

**Queries (12):**
1. What is the legal name of the pipeline operator to whom this Notice is addressed?
2. What is the CPF case number assigned to this enforcement action?
3. Which PHMSA Region office (e.g., Eastern, Southern, Central, Western, Southwest) issued this Notice?
4. On what date was this Notice of Probable Violation issued?
5. On what date or date range did PHMSA conduct the inspection that gave rise to this Notice?
6. In which U.S. state (or states) is the pipeline facility addressed in this Notice physically located?
7. Under which 49 CFR Part is the operator's regulated activity covered (e.g., Part 192, Part 195, Part 199)?
8. How many distinct alleged violations are enumerated in the body of this Notice?
9. List all 49 CFR section numbers cited as the basis for alleged violations in this Notice.
10. How many distinct corrective action items are listed in the Proposed Compliance Order section?
11. What is the longest deadline (in days, measured from the Final Order's issuance) specified in the Proposed Compliance Order for completion of any corrective action item?
12. Who signed this Notice on behalf of PHMSA (Regional Director or Director of the issuing office)?

---

## 4. OfficeQA (`data/officeqa`)

**Description:** U.S. Treasury Bulletins — periodic (large) macroeconomic and fiscal
reports. Extraction targets macro indicators, federal budget/receipts, debt metrics,
and currency/exchange figures.

**Documents (experiment):** 200

**Avg tokens/doc:** ~110,604 (largest-document dataset)

**Link:** OfficeQA benchmark — https://www.databricks.com/blog/introducing-officeqa-benchmark-end-to-end-grounded-reasoning (source: U.S. Treasury Bulletin, https://fiscal.treasury.gov/reports-statements/treasury-bulletin/)

**Queries (16):**
1. What quarter and year does this Treasury Bulletin cover?
2. What was the annualized real GDP growth rate for the most recent quarter reported?
3. What was the unemployment rate at the most recent month reported?
4. What was the average monthly nonfarm payroll job growth so far in the current calendar year?
5. What was the University of Michigan / Reuters consumer sentiment index at the most recent reading?
6. What was the federal budget deficit for the most recent completed fiscal year, as a percentage of GDP?
7. What were total federal receipts for the fiscal year to date, in millions of dollars?
8. What was the total surplus or deficit for the fiscal year to date, in millions of dollars?
9. What were net individual income tax receipts for the most recent quarter reported, in billions of dollars?
10. What was the total gross federal debt outstanding at the end of the most recent fiscal year, in millions of dollars?
11. What was the total federal debt held by the public at the end of the most recent fiscal year, in millions of dollars?
12. Is the statutory debt limit currently suspended or set at a specific dollar amount?
13. What was the average length in months of marketable interest-bearing public debt held by private investors at end of the most recent fiscal year?
14. What was the per capita amount of currency and coin in circulation at the most recent reporting date, in dollars?
15. What was the Exchange Stabilization Fund total assets, in thousands of dollars?
16. What was the most recent weekly exchange rate of Canadian dollars per U.S. dollar reported?

---

## 5. Product / EPAR (`data/product`)

**Description:** EMA EPAR Product Information (Annex I / Summary of Product Characteristics)
for centrally-authorised EU medicines — native PDFs with a legally-mandated numbered-section
structure. Extraction targets the medicine's identity, composition, clinical, and
administrative details.

**Documents (experiment):** 200

**Avg tokens/doc:** ~34,970

**Link:** EMA medicines (EPAR / Product Information) — https://www.ema.europa.eu/en/medicines (SCOUT-curated; no standalone dataset release)

**Queries (13):**
1. Is the product subject to additional monitoring (the black inverted triangle statement)?
2. What is the name of the medicinal product, including its strength and pharmaceutical form?
3. What is the active substance of the product?
4. What is the pharmaceutical form of the product?
5. What disease or therapeutic area is named in the first therapeutic indication?
6. What is the recommended dose for the first posology setting described?
7. What is the first contraindication listed?
8. What is the pharmacotherapeutic group of the product?
9. What is the ATC code of the product?
10. What is the elimination or terminal half-life of the active substance?
11. How should the product be stored?
12. Who is the Marketing Authorisation Holder?
13. What is the date of first authorisation of the product?

---

## 6. Tropic / NHC TCR (`data/tropic`)

**Description:** Post-storm Tropical Cyclone Reports published by the U.S. National Hurricane
Center, one per Atlantic/Eastern-Pacific cyclone — born-digital PDFs with a consistent
template (cover block → Synoptic History → Meteorological Statistics → Casualty & Damage →
Forecast Critique). Extraction targets storm identity, intensity/track metrics, casualties/
damage, and forecast-critique outcomes.

**Documents (experiment):** 200 (of 354 total report files)

**Avg tokens/doc:** ~9,789

**Link:** NHC Tropical Cyclone Reports — https://www.nhc.noaa.gov/data/tcr/ (SCOUT-curated; no standalone dataset release)

**Queries (14):**
1. What is the name of the tropical cyclone?
2. What is the official basin-year identifier of the cyclone (e.g., 'AL142024')?
3. On what date was this report issued?
4. Who is the lead (first-listed) author of the report?
5. On what date and time (UTC) is the cyclone estimated to have first become a tropical depression?
6. From which geographic feature or region did the precursor disturbance originate (e.g., a tropical wave off the coast of Africa)?
7. On what date did the cyclone make landfall or reach its closest approach?
8. What was the estimated minimum central pressure?
9. What was the estimated peak maximum sustained wind in knots?
10. What peak storm surge height is reported?
11. How many direct deaths are attributed to the cyclone?
12. What total damage estimate (in USD) is given for the cyclone?
13. How is the quality of the genesis (formation) forecast for this cyclone characterized?
14. Were the official intensity forecast errors larger or smaller than the mean errors of the previous 5-year period?
