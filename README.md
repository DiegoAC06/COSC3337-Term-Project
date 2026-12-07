# Predicting Felony Sentencing Outcomes in Harris County, Texas

COSC 3337 Data Science I, term project. Olajide, Aidan, Diego.

**Question.** Controlling for the offense charged, does the median family
income of a defendant's ZIP code predict how severe their sentence is?

## Data sources

1. **Harris County District Clerk**, Historical_Criminal_(2020-2024) bulk
   criminal file, from hcdistrictclerk.com > Public Datasets > Criminal.
   520,608 rows, 51 fields, tab-delimited.
2. **ACS 2024 5-Year Estimates** by ZIP Code Tabulation Area, from
   data.census.gov. 33,772 ZCTAs per table.
   - `B19113` median family income
   - `B19013` median household income
   - `B19083` Gini index of income inequality
   - `S1701` poverty status

The proposal specified census tract geography with ZIP as a fallback.
We used ZIP directly: the clerk's records carry a ZIP field, so no
geocoding step was needed, at the cost of coarser areas (about 130 ZIPs
covering Harris County against 1,115 census tracts).
## Files

| File | Rows | Description |
|---|---|---|
| `harris_felony_model_table_v2.csv` | 61,507 | the modeling dataset, four socioeconomic features |
| `harris_felony_model_table.csv` | 61,507 | earlier version, family income only |
| `harris_sentencing_cases.csv.gz` | 137,749 | all sentenced cases, incl. misdemeanors |
| `ACSDT5Y2024.B19113_*.zip` | 33,772 | median family income |
| `ACSDT5Y2024.B19013_*.zip` | 33,772 | median household income |
| `ACSDT5Y2024.B19083_*.zip` | 33,772 | Gini index |
| `ACSST5Y2024.S1701_*.zip` | 33,772 | poverty status |
| `Weekly_Hist Crim Rec Layout-*.xlsx` | | District Clerk field dictionary |

The 211 MB raw file is not committed. Re-download it from the clerk site.

## How the modeling table was built

| Step | Rows remaining |
|---|---|
| Raw rows in the archive | 520,608 |
| Deduplicated to one row per case (`cas`) | 477,822 |
| Has a sentence | 154,540 |
| Has a sentence and an address | 137,749 |
| Felonies only (level starts with F) | 64,814 |
| Valid 5-digit ZIP | 62,656 |
| ZIP matches an ACS record | 61,893 |
| Sentence within statutory maximum | 61,507 |

A case repeats once per charge in the raw file, so deduplication comes
first. 366 rows were dropped for impossible sentence lengths, such as
"98 YEARS HCJ" when county jail caps at one year. Defendant names and
street addresses were excluded.

## Columns in harris_felony_model_table_v2.csv

| Column | Description |
|---|---|
| `case_id` | clerk case number |
| `disp_date`, `disp_year` | disposition date |
| `court` | court number |
| `offense_desc` | offense description |
| `level` | F 1, F 2, F 3, F S (state jail), F, F C |
| `bond` | bond amount set |
| `race`, `ethnicity`, `sex` | defendant demographics as coded by the clerk |
| `age_at_offense` | computed from DOB and offense date |
| `counsel_group` | HIRED, APPOINTED, MAC_APPOINTED, PUBLIC_DEFENDER, OTHER |
| `zip` | defendant ZIP, the income join key |
| `zip_median_fam_inc` | ACS 2024 median family income for that ZIP |
| `log_zip_income` | natural log of the above |
| `zip_median_hh_inc` | ACS 2024 median household income for that ZIP |
| `log_zip_hh_inc` | natural log of the above |
| `zip_gini` | ACS 2024 Gini index for that ZIP, 0 to 1 |
| `zip_pct_poverty` | percent of that ZIP's population below the poverty line |
| `sentence_raw` | original sentence string |
| `sentence_type` | TDC (prison), HCJ (county jail), STATE_JAIL, PROBATION, FINE, CONFINEMENT |
| `sentence_days` | normalised length in days |
| `log_sentence_days` | natural log, for the regression target |
| `custodial` | 1 if jail or prison, else 0 |
| `severity3` | NONCUSTODIAL, JAIL, PRISON |

Split sentences such as "180 DAYS HCJ, 1 YEARS PROBATION" are resolved
to their most severe component. The raw string is preserved.

**Outcome balance:** PRISON 23,303, NONCUSTODIAL 19,281, JAIL 18,923.

## Loading

```python
import pandas as pd
df = pd.read_csv('harris_felony_model_table_v2.csv', dtype={'case_id': str,
                 'court': str, 'zip': str})
```

Keep `case_id`, `court` and `zip` as strings. They have leading zeros.

## Known limitations

- **The four socioeconomic features are highly collinear.** Log household
  income and log family income correlate at 0.949, and log family income
  correlates with percent in poverty at -0.860. Including all four in the
  logistic regression inflates standard errors and makes the coefficients
  uninterpretable. We use family income as the primary measure and treat
  the others as robustness checks.
- **ZIP income is a neighbourhood average, not the defendant's income.**
  Findings describe where someone lives, not what they earn.
- **No criminal history.** Prior convictions are the strongest legal
  predictor of sentence and are absent from these records, so some of any
  income effect is likely priors.
- **Counsel type is confounded with offense level.** MAC-appointed
  attorneys handle almost no cases that end in prison, which reflects
  caseload assignment rather than attorney performance.
- **ZIP areas are coarse.** Roughly 130 ZIPs cover Harris County against
  1,115 census tracts. Tract-level income would be finer but requires
  geocoding every address.

  ## Descriptive patterns

Prison rate falls monotonically as ZIP median family income rises:
40.0 percent in the poorest quartile to 35.4 percent in the richest.
Restricting to Felony 1 cases, which holds charge severity roughly
constant, the gap widens to 73.0 against 62.9 percent.

Sentence length shows no such gradient. Median prison term is 4.0 years
in every income quartile, and 10.0 years in every Felony 1 quartile.

Poverty behaves differently from income. By poverty quartile within
Felony 1, prison rates run 61.1, 70.5, 72.9 and 71.5 percent: a jump
between the first and second quartile, then flat.

## Reproducing the results

**1. Setup.** Python 3.12. From the repo root:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

**2. Data.** `data/raw/harris_felony_model_table_v2.csv` is already in the
repo and is the only input the notebooks read. The raw clerk file is only
needed to rebuild that table.

**3. Run order.** Run the notebooks in `notebooks/` top to bottom, in order:

| Notebook | What it does |
|---|---|
| `01_make_splits.ipynb` | builds the train/validation/test split and writes `data/processed/splits.csv` (re-running gives an identical file) |
| `02_traditional_models.ipynb` | tunes logistic regression and the decision tree |
| `03_mlp.ipynb` | tunes the MLP, the slowest step (a few minutes) |
| `04_final_evaluation.ipynb` | refits all models and scores them once on the test set |

**4. Fixed choices.**

- Random seed 3337 everywhere.
- 70/15/15 train/validation/test split, stratified on `severity3`, with
  5 cross-validation folds inside train. Every model uses the same split.
- Hyperparameters are tuned by 5-fold cross-validation on train, scored by
  macro-F1. The winners are stored in `bestParams` in `src/models.py`.
- The test set is read only in notebook 04, after all hyperparameters are
  fixed.
- Offense groups come from the ordered rules in `src/data.py`; the first
  matching rule wins.

**5. Departures from the proposal.**

- ZIP-level income instead of census tracts (see Data sources).
- The MLP uses an L2 penalty (`alpha`) plus early stopping instead of
  dropout, because scikit-learn's `MLPClassifier` has no dropout.
- The no-socioeconomic refit drops `counsel_group` and `log_zip_income` and
  reuses the hyperparameters tuned with all features.
