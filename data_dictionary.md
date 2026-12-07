# Indonesian Court Survival Study data dictionary

**Local replication deposit draft · Case-level files intended for restricted access**

This package contains all **405,370 unique first-instance filings** in the retained pooled study cohort, across 623 court type and name pairs. The unit is a filing. One underlying dispute can generate multiple filings. The case records come from Indonesia's court case-tracking system (SIPP) as captured in the study's accepted retrospective freeze.

This package preserves the exact analysis dates, court and case-classification labels, outcome and follow-up, frozen partitions, and process predictors used at positive checkpoints. Court, dates, classification and outcome can jointly identify individual filings. The package-specific keys support table linkage and preserve the original fitting order. Keep file access restricted pending a redistribution decision and disclosure review.

## Files and joins

| File | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `filings.parquet` | 405,370 | 2,892,823 | `76f842113a1cf4608e0e736e5628d9ed409710e97791c3d6cac6d9cebee9eb03` |
| `checkpoints.parquet` | 799,348 | 4,823,471 | `bec56abbac017670677e428bf0adfd00b08d10211b5a709a4d57d144f2b51c8f` |

Both tables are Zstandard-compressed Parquet. `filings.parquet` has one row per `case_id`. `checkpoints.parquet` has one row per `(case_id, origin_days)` and includes day 0 for every filing. Join on `case_id` with many-to-one validation. The files are sorted by `case_id` within each checkpoint, and checkpoints are stored in ascending day order. IDs are fixed-width synthetic strings assigned in the original fitting sort order. Original sources, source case identifiers, case numbers, party or judge names, case URLs, and the identity crosswalk are absent from the package. Current IDs identify records only within this package.

## Population and outcome

The retained records were registered between 2026-01-02 and 2026-10-07, inclusive. The study uses a partial-year 2026 freeze with an administrative observation cap of 14 October 2026 and an evidence freeze of 21 October 2026 at 00:00 UTC. The accepted day-zero cohort contains non-traffic PA, PN and MS filings with a validated first-instance filing clock, an accepted event or censoring bound, observed context and positive follow-up beyond the end of the registration day. Valid same-day judgments are outside this day-zero risk set.

Elapsed days use the Asia/Jakarta civil calendar. At checkpoint `s`, the filing has an admissible judgment or right-censoring bound strictly after the end of registration day plus `s`. The outcome is the first admissible recorded `Tanggal Putusan` (judgment date). For eligible censored filings, follow-up is limited by a qualified pending observation using the preceding complete Jakarta day, subject to the cap and reviewed adjudications. Event status is stable across checkpoints. The analysis uses retrospective written-date reconstruction. Actual first-publication times and external predictive validity were not established.

### Cohort totals before the represented-court evaluation filter

| Checkpoint day | Rows | Train | Validation | Test | Judgments | Right-censored |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 405,370 | 283,673 | 60,860 | 60,837 | 337,693 | 67,677 |
| 15 | 206,224 | 144,326 | 30,990 | 30,908 | 183,422 | 22,802 |
| 30 | 104,680 | 73,277 | 15,738 | 15,665 | 90,056 | 14,624 |
| 45 | 50,547 | 35,560 | 7,532 | 7,455 | 39,967 | 10,580 |
| 60 | 32,527 | 22,884 | 4,845 | 4,798 | 24,077 | 8,450 |

Positive checkpoint populations overlap. The context and context-plus-process arms use the same retained rows within each positive checkpoint. The validation scoring subset requires a court type/name pair represented in training at that checkpoint. The test scoring subset requires representation in development (training plus validation) at that checkpoint. The frozen partitions include all retained assignments, including the small number outside those scoring subsets.

## Filing columns

All filing columns are non-null.

| Column | Arrow type | Definition |
| --- | --- | --- |
| `case_id` | string | Package-specific filing key. Join and sorting only. |
| `court_type` | string | Context predictor and evaluation group. `PA` means Pengadilan Agama (religious court), `PN` means Pengadilan Negeri (general court), and `MS` means Mahkamah Syar’iyah (Aceh sharia court). |
| `court_name` | string | Context predictor. Recorded name of the filing institution. The pair `(court_type, court_name)` identifies the institution for scoring coverage and court clustering. |
| `case_classification` | string | Context predictor. Retained SIPP case subject label with original spelling and capitalization. |
| `province` | string | Context predictor. Province of the court using the study's reviewed corrections. |
| `court_class` | string | Context predictor. Recorded institutional administrative class. |
| `registration_date` | date32 | Exact registration date on the Jakarta calendar. Filing clock origin and descriptive field. |
| `partition` | string | Frozen allocation. `train` is training, `tune` is validation, and `test` is held out. Development refits use training and validation together. |
| `duration_days` | int32 | Positive elapsed days from registration to the recorded judgment or the accepted right-censoring bound. |
| `event` | bool | `true` for an observed admissible judgment and `false` for right censoring. |

## Checkpoint columns

The first four columns are non-null. Process predictors use floating-point storage to preserve the inputs to the study encoder. Counts and delays represent whole numbers. Ledger totals are in Indonesian rupiah before model transformations.

| Column | Arrow type | Definition |
| --- | --- | --- |
| `case_id` | string | Foreign key to `filings.parquet`. |
| `origin_days` | int16 | End-of-day landmark in days since registration. Allowed values are 0, 15, 30, 45 and 60. |
| `residual_days` | int32 | Positive elapsed days from the landmark to the observed endpoint or censoring bound, computed as `duration_days - origin_days`. Use `event` from the joined filing. |
| `retention_reason` | string | Cohort audit field. `observed` means required inputs were observed, with context alone required at day 0. `recovered_before_endpoint` means a judged filing had one or more stage values missing at the landmark, with each missing stage evidenced before judgment. `pending_unknown` means the accepted right-censored filing qualified with one or more missing stage values. |
| `history_event_count_to_date` | float64 | Count of qualifying dated history entries through the landmark. |
| `past_scheduled_hearing_day_count` | float64 | Number of distinct qualifying recorded hearing dates through the landmark. |
| `earliest_day_recorded_judge_count` | float64 | Number of seats in the earliest qualifying, coherent recorded judge roster. Treated as categorical by the fitted encoder. |
| `all_ledger_income_idr_to_date` | float64 | Total qualifying dated ledger receipts in rupiah, including deposits and top-ups. |
| `all_ledger_outflow_idr_to_date` | float64 | Total qualifying dated ledger disbursements in rupiah. Recorded refunds count once in this total. |
| `all_ledger_transaction_count_to_date` | float64 | Number of qualifying dated transaction rows, including observed zero-amount entries. |
| `past_scheduled_hearing_row_count` | float64 | Number of qualifying hearing schedule rows through the landmark. Distinct rows on one date each count. Both schedule measures describe recorded scheduling rather than completed attendance. |
| `first_hearing_setting_delay_days` | float64 | Days from registration to the earliest qualifying administrative setting of the first hearing. Zero is a same-day setting. The scheduled hearing occurrence itself is a separate date. |

All eight process fields are null at day 0 because the model uses filing context alone. At positive checkpoints, a zero is an observed value. A null represents an unknown stage measurement at that checkpoint. The six non-stage process predictors are observed for every retained positive-checkpoint row. For judged filings, later evidence strictly before judgment establishes eligibility for a missing stage value without filling it in. The two endpoint-bounded stage flags stay with the source preparation artifacts. During fitting, the study encodes missing judge counts as a category, uses the fitting median and a missingness indicator for setting delay, and applies fitting-only scaling. The two raw ledger amount columns receive `log1p` in the fitting encoder.

### Missing stage values at positive checkpoints

The first two columns of missing counts include filings with both stages missing.

| Checkpoint day | Setting delay null | Judge count null | Both null |
| ---: | ---: | ---: | ---: |
| 15 | 1,304 | 159 | 130 |
| 30 | 780 | 55 | 48 |
| 45 | 460 | 41 | 36 |
| 60 | 312 | 30 | 25 |

## Replication use

The export preserves the pooled modelling cohorts, splits, outcomes, and predictor inputs. Select an `origin_days` first. Fit on the original partition and choose the context or process columns using the study code. Exclude the key, partition, calendar date, follow-up, event status and retention reason from predictors. These prepared tables support new fits and scoring from the retained rows. The full study CLI's source rebuild and existing fit-verification commands also require their original input and provenance artifacts. The release keys change identity hashes relative to the original fit receipts.

```python
import pandas as pd

filings = pd.read_parquet("filings.parquet")
checkpoints = pd.read_parquet("checkpoints.parquet")
rows = checkpoints.merge(filings, on="case_id", validate="many_to_one")
registration = pd.to_datetime(rows["registration_date"])
rows["registration_date"] = registration.dt.strftime("%Y-%m-%d")
rows["registration_month"] = registration.dt.month.astype("int64")
rows["population_group"] = rows["court_type"] + "|first_instance"
rows["residual_event_observed"] = rows["event"]
rows["residual_duration_days"] = rows["residual_days"]
rows["landmark_eligible"] = True
rows = rows.sort_values(["case_id", "origin_days"], kind="stable").reset_index(drop=True)
```

With the software release's `code` directory on the Python import path, pass `rows`, a checkpoint day, and `expanded_config()` from `court_survival.pooled.training` to `pooled_frames` from `court_survival.pooled.dataset`. It returns the original split roles and recalculates the represented-court evaluation subsets.

The modelling code and pinned environment are archived in the [public software release](https://github.com/compounder26/indonesian-court-survival/releases/tag/v1.0.0).

## Provenance and verification

The local export used the existing expanded pooled configuration, the verified day 0/15/45 checkpoint projection and the prepared day 30/60 landmarks, the frozen split manifest, and the verified two-flag stage availability projection. Every retained split and evaluation membership identity, checkpoint court-type total, and retention reason count matched the saved fitted-cohort inventories before replacing source identifiers. Parquet readback verified both schemas, all retained rows, the join, the clocks, and the exported predictor values.

| Local source evidence | SHA-256 |
| --- | --- |
| `data/pooled_checkpoints.receipt.json` | `4d765224535b13386b88102711e72ba868754ae29916b10af7ee955c906600c6` |
| `data/predictor_availability.receipt.json` | `4b773f4c95b4564fef7f167530f6205ea5961510859cce825fb202c9813baf70` |
| `outputs/expanded_pooled/cohort_inventory.csv` | `86ca544b72226666ac095aa8870c44b48a346eeebe9582ff1890df7b5add5556` |
| `outputs/expanded_pooled/cohort_counts.csv` | `f682d76c525b74c0bb4ae4247ad8a28d5e97bee6f1e9cae14dddb52e095789dd` |
