# Indonesian Court Survival Study

Research code for modelling time from filing to first-instance judgment in Indonesia's general courts (PN), religious courts (PA), and Aceh sharia courts (MS). The retained cohort contains 405,370 unique filings at day 0. The positive checkpoints use overlapping subsets of the same filings.

The primary analysis compares Coxnet and random survival forests with Kaplan–Meier references at days 0, 15, 30, 45, and 60 after filing. Validation selects models separately by integrated Brier score over 30-, 60-, 90-, and 180-day residual windows. Exploratory notebooks cover feature availability, proportional-hazards diagnostics and extensions, parametric survival, and reduced Coxnet. The analysis is retrospective, with no external validation implied.

- [Code layout](code/README.md)
- [Notebook guide](code/notebooks/README.md)
- [Setup and execution](RUNNING.md)

## Data and reproducibility

The frozen modelling dataset consists of two public Parquet tables derived from the retained study cohort.

| File | Rows | Contents |
| --- | ---: | --- |
| [`filings.parquet`](filings.parquet) | 405,370 | One row per filing with context predictors, outcomes, follow-up, and frozen training, validation, and test assignments. |
| [`checkpoints.parquet`](checkpoints.parquet) | 799,348 | One row per retained filing and checkpoint, with residual follow-up, retention reasons, and procedural predictors. |

After cloning, install the pinned environment and run `python run.py prepare`.
It verifies both files and reports the frozen split and evaluation counts.
Start JupyterLab with that environment and open the notebooks in
`code/notebooks/`. The primary fitting command is `python run.py expanded run`.
[Installation and execution](RUNNING.md)

The two files join on the synthetic filing key. The dictionary documents the
schema, eligible cohorts, split rules and file hashes. [Data dictionary](data_dictionary.md)

The raw SIPP archive, source-preparation artifacts and original fitted results
are held in the research workspace. The bundled data are sufficient for new
fits and reports for the retained modelling cohort. Rebuilding the input from
raw observations requires the original preparation artifacts.

The [public cohort aggregates](https://github.com/compounder26/indonesian-court-survival/releases/tag/aggregate-data-v1.0.0) report filings and outcomes by court type and registration period, plus retained counts by court type at each checkpoint.

## Citation and license

Cite the GitHub release used in your work. [Citation metadata](CITATION.cff) describes this release. The repository's software is available under the [MIT License](LICENSE).
