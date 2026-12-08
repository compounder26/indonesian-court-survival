# Running the study

## Clone and run from the replication Parquet files

Install Git, CPython 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).
From a terminal with access to the study's GitHub repository, run:

```sh
git clone https://github.com/compounder26/indonesian-court-survival.git
cd indonesian-court-survival
uv venv --python 3.12
uv pip sync --require-hashes requirements.lock
```

The GitHub checkout already includes both files at its root. The study
workspace keeps its matching copy in `data/zenodo/`. To use the files from
another location, set `COURTS_PARQUET_DIR` before running Python or starting
Jupyter. Use `$env:COURTS_PARQUET_DIR = 'D:\study data'` in PowerShell or
`export COURTS_PARQUET_DIR='/path/to/study data'` in a POSIX shell. The CLI
also accepts `--parquet-dir PATH` before the command.

| File | Contents | Rows |
| --- | --- | ---: |
| `filings.parquet` | Filing context, exact registration date, frozen train/tune/test assignment and judgment or censoring | 405,370 |
| `checkpoints.parquet` | Retained day 0/15/30/45/60 rows, residual days, observed process values and retention reason | 799,348 |

The loader checks both SHA-256 hashes before use. Synthetic filing keys preserve
linkage between the two files. Exact dates and court attributes remain in the
published tables. The source checkout needs no SIPP, GitHub API, or cloud-service
credentials at runtime.

From the checkout root on Windows:

```powershell
.\.venv\Scripts\python.exe run.py prepare
.\.venv\Scripts\python.exe run.py availability
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS or Linux, use `.venv/bin/python` in the same commands. Choose the
checkout's Python 3.12 kernel and open `code/notebooks/`. The setup commands
above install the locked numerical and Jupyter packages into that environment.
If Jupyter offers several kernels, check `sys.executable` in a notebook to
verify it is the checkout's interpreter.

`prepare` verifies the input pair, joins the tables and reports each split and
represented-court scoring cohort. `availability` writes a training-only HTML
report for days 15, 30, 45 and 60. Notebooks 00 and 01 show the retained filing
and checkpoint summaries. Notebook 02 runs descriptive survival, log-rank and
training diagnostics, and notebook 03 reports observed and missing predictors.
Notebooks 04–06 open their fit settings and training risk or split summaries.
Run the notebooks with the default flags to inspect the data before fitting.
Saved outputs in the authored notebooks record the original analysis.

To fit and score the primary models, run the following with the same virtual
environment's Python. This is the full four-window workload. The forest models
and intermediate encodings can use substantial memory and disk space. Keep the
same checkout and inputs to resume an interrupted run.

```powershell
.\.venv\Scripts\python.exe run.py expanded run
.\.venv\Scripts\python.exe run.py verify
.\.venv\Scripts\python.exe run.py expanded report
```

Results go to `outputs/expanded_pooled/` and the report to
`outputs/model_results_expanded.html`. Reopen notebook 02 to view the fitted
results. After the primary run, set `REFIT=True` in notebooks 04, 05 and 06 to
run their respective supplementary fits. Notebook 04 has a separate
`TIME_ONLY_REFIT` flag and notebook 06 has `BACKWARD_REFIT`. Restore the flags
to `False` to read the newly saved results. Run notebook 05 before viewing the
combined log-logistic comparisons in notebook 02. Saved fit receipts from the
original workspace use the original filing identifiers, while new replication
receipts bind the Parquet hashes and the release filing keys. Fit the Parquet
bundle in its own checkout if the original fit directory is present.

Source construction, full-population EDA, original evidence audits and the
intermediate five-day feature-availability series require the original
research inputs. The replication bundle carries the retained modelling cohort
at the five specified checkpoints.

## Tests and original research artifacts

Use the same environment to run the fixture suite from the checkout root.

```powershell
.\.venv\Scripts\python.exe -B -m pytest --basetemp .cache/pytest-public
```

`python run.py notebooks` exports HTML from the outputs saved in the authored
notebooks. To export a freshly executed notebook, save it in Jupyter first.

Source reconstruction with `prepare --rebuild` and the intermediate
five-day availability series use the original workspace's frozen SQLite,
adjudications, typed projections and provenance. These assets serve the
source-preparation audit. New fits and reports use the two bundled Parquet files.
