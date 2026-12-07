# Running the study code

Use Python 3.12. From the repository root, create a virtual environment and install the pinned requirements. The lock was prepared for Windows.

```powershell
py -3.12 -m venv .venv
& .venv/Scripts/python.exe -m pip install --require-hashes -r requirements.lock
& .venv/Scripts/python.exe -B run.py --help
```

For a data-free smoke test of the survival calculations and checkpoint logic, run the fixture tests:

```powershell
& .venv/Scripts/python.exe -B -m pytest tests/test_km.py tests/test_temporal.py tests/test_cohort_filter.py
```

The broader fixture suite also tests receipt paths. Its temporary directories need to be under the checkout. The frozen-map and original-configuration integration tests require local study artifacts, so omit them on a public checkout.

```powershell
& .venv/Scripts/python.exe -B -m pytest --basetemp .cache/pytest-public -k "not test_frozen_province_map_uses_current_study_input and not test_pruned_scope_keeps_cumulative_amounts_and_counts"
```

See the [notebook guide](code/notebooks/README.md) for the analysis order. Launch JupyterLab from the repository root with the same Python environment. The notebooks' data-loading and saved-result cells expect the original study inputs and artifacts. The `prepare`, `verify`, `availability`, and `expanded` commands use those local files. Use `python run.py --help` to inspect the command-line entry point.
