# Indonesian Court Survival Study

Research code for modelling time from filing to first-instance judgment in Indonesia's general courts (PN), religious courts (PA), and Aceh sharia courts (MS). The retained cohort contains 405,370 unique filings at day 0. The positive checkpoints use overlapping subsets of the same filings.

The primary analysis compares Coxnet and random survival forests with Kaplan–Meier references at days 0, 15, 30, 45, and 60 after filing. Validation selects models separately by integrated Brier score over 30-, 60-, 90-, and 180-day residual windows. Exploratory notebooks cover feature availability, proportional-hazards diagnostics and extensions, parametric survival, and reduced Coxnet. The analysis is retrospective, with no external validation implied.

- [Code layout](code/README.md)
- [Notebook guide](code/notebooks/README.md)
- [Setup and execution](RUNNING.md)

## Data and reproducibility

This release contains analysis source, study settings, dependency pins, tests, and notebook source. The study's frozen SIPP data, per-filing model inputs, executed notebook outputs, and fitted results are held locally. Reproducing the reported estimates and running the data-dependent notebook cells requires the corresponding study inputs and artifacts. The command-line help and fixture-based tests can be used independently.

The [public cohort aggregates](aggregate-data/README.md) cover all 405,370 retained day-zero filings. They report filings and outcomes by court type and registration period, plus retained counts by court type at each checkpoint.

## Citation and license

Cite the GitHub release used in your work. [Citation metadata](CITATION.cff) describes this release. The repository's software is available under the [MIT License](LICENSE).
