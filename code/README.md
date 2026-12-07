# Study code

Run commands from the study root. [The notebook guide](notebooks/README.md) describes the analysis sequence and the settings each notebook exposes.

| Path | Responsibility |
| --- | --- |
| `court_survival/data/` and `court_survival/features/` | Filing eligibility, endpoints, partitions and checkpoint feature construction |
| `court_survival/pooled/` | Retained cohorts, Coxnet and survival forest fitting, Kaplan–Meier references and evaluation |
| `court_survival/ph/` and `court_survival/parametric/` | Exploratory Cox diagnostics and extensions, reduced Coxnet, and PH/AFT comparisons |
| `court_survival/uncertainty/` | Prediction uncertainty methods and supporting simulations |
| `court_survival/presentation/` and `court_survival/validation/` | Tables, figures, notebook previews and artifact checks |
| `notebooks/` | Authored notebooks using the same Python package |

[`run.py`](../run.py) is the main entry point. The scientific configurations, dependency specifications and tests live beside this directory at the study root.
