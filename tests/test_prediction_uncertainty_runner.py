from pathlib import Path
import hashlib
import json
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


def test_imported_fitter_change_invalidates_uncertainty_reuse(monkeypatch, tmp_path):
    from court_survival.uncertainty import runner
    names = ["runtime.py", "pooled/encoding.py", "pooled/diagnostics.py", "pooled/training.py",
             "pooled/cox.py", "parametric/models.py", "parametric/distributions.py", "uncertainty/runner.py"]
    for name in names:
        path = tmp_path / "code/court_survival" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original", encoding="utf-8")
    (tmp_path / "config").mkdir()
    (tmp_path / "config/uncertainty.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "__file__", str(tmp_path / "code/court_survival/uncertainty/runner.py"))
    manifest = runner.producer_manifest()
    assert set(manifest) == {"files", "versions"}
    assert manifest["files"]["config/uncertainty.json"] == runner.sha256(tmp_path / "config/uncertainty.json")
    assert runner.producer_hash() == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest = runner.producer_manifest()
    assert set(manifest) == {"files", "versions"}
    assert manifest["files"]["config/uncertainty.json"] == runner.sha256(tmp_path / "config/uncertainty.json")
    assert runner.producer_hash() == hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    before = runner.producer_hash()
    (tmp_path / "code/court_survival/pooled/cox.py").write_text("changed fitter", encoding="utf-8")
    assert runner.producer_hash() != before


def test_self_consistent_rebuilt_input_receipt_cannot_replace_frozen_input():
    from court_survival.uncertainty.runner import verify_input_pin
    catalog = {"source_sha256": {".cache/expanded-pooled/complete_case_30.parquet": "a"*64}}
    assert verify_input_pin(catalog, 30, "a"*64) == "a"*64
    with pytest.raises(ValueError, match="frozen"):
        verify_input_pin(catalog, 30, "b"*64)
    with pytest.raises(ValueError, match="pin"):
        verify_input_pin(catalog, 60, "a"*64)


def test_substantial_l1_worker_uses_positive_block_weights_and_sparse_backend(monkeypatch, tmp_path):
    from court_survival.uncertainty import runner, cox_weighted
    from court_survival.uncertainty.resampling import block_weights
    frame = pd.DataFrame(dict(event=[True, False, True], residual_days=[1., 2., 4.],
        court_type="PA", court_name="A", registration_date=["2024-01-01", "2024-01-09", "2024-01-17"]))
    x = sparse.csr_matrix([[0.], [1.], [2.]])
    fit = dict(coefficients=np.array([.2]), alpha=.01, l1_ratio=.5)
    descriptor = dict(family="cox", checkpoint=0)
    group = dict(id="cox_s0_test", descriptor=descriptor, near_ridge=False,
        source_sha256="input", fit_fingerprint="fit", point_models=[{"sha256":"point"}])
    monkeypatch.setattr(runner, "OUT", tmp_path)
    monkeypatch.setattr(runner, "producer_hash", lambda: "producer")
    monkeypatch.setattr(runner, "load_context", lambda *args: ({}, fit, x, frame, "input"))
    monkeypatch.setattr(runner, "fingerprint", lambda *args: "fit")
    monkeypatch.setattr(runner, "fit_draw", lambda *args: pytest.fail("Native reference bootstrap was called"))
    calls = []
    def weighted(point_fit, design, time, event, weights, times):
        calls.append((point_fit, design, np.asarray(weights)))
        return dict(coefficient=np.array([.3]), log_baseline=np.log([.1, .2, .4]), kkt_scaled_max=1e-8)
    monkeypatch.setattr(cox_weighted, "fit_one", weighted)
    runner.write_json(tmp_path / "inventory.json", {"producer_sha256":"producer", "groups":[group]})
    config = dict(windows=[3], seed=7, block_days=7, confidence_level=.95, conditioning=[],
        band_method="simultaneous_daily_grid", gaussian_replicates=1999)
    runner._worker(group["id"], 2, config)
    assert len(calls) == 1 and calls[0][0] is fit and calls[0][1] is x
    np.testing.assert_array_equal(calls[0][2], block_weights(frame, 2, 7, 7))
    state = joblib.load(tmp_path / "groups/cox_s0_test/draw_0002.joblib")
    assert state["band_method"] == "simultaneous_daily_grid"
    assert state["gaussian_replicates"] == 1999
    assert state["validated"] is False


def test_scheduler_admits_later_small_job_and_weighted_cox_needs_no_dense_reserve():
    from court_survival.uncertainty.runner import job_reserve, select_admissible
    gib = 2**30
    def group(name, family, **extra):
        return dict(id=name, descriptor={"family":family, "checkpoint":0}, near_ridge=False, **extra)
    weighted = group("cox", "cox")
    forest = group("forest", "rsf")
    km = group("km", "km")
    assert job_reserve(weighted) <= 2 * gib
    pending = [(forest, 0), (km, 0)]
    assert select_admissible(pending, set(), gib) == 1
    assert select_admissible(pending, {"km"}, gib) is None


def test_runner_never_admits_more_than_four_operator_workers():
    from court_survival.uncertainty.runner import worker_limit
    assert worker_limit({"cpu_threads":8}) == 4
    assert worker_limit({"cpu_threads":2}) == 2
    assert worker_limit({"cpu_threads":4}, workers=2) == 2
    assert worker_limit({"cpu_threads":2}, workers=4) == 2
    for invalid in (0, 5, 1.5, True):
        with pytest.raises(ValueError, match="workers"):
            worker_limit({"cpu_threads":4}, workers=invalid)
    with pytest.raises(ValueError, match="cpu_threads"):
        worker_limit({"cpu_threads":0})


@pytest.mark.parametrize("value", ["0", "-1", "nan", "1.5"])
def test_cli_rejects_nonpositive_or_noninteger_elapsed_limits(monkeypatch, capsys, value):
    from court_survival.uncertainty import runner
    monkeypatch.setattr(runner.sys, "argv", ["runner", "--seconds", value])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2
    assert "positive integer" in capsys.readouterr().err


def test_process_tree_peak_includes_controller_and_descendants_once(monkeypatch):
    from types import SimpleNamespace
    from court_survival.uncertainty import runner
    child = SimpleNamespace(pid=2, memory_info=lambda: SimpleNamespace(rss=80))
    controller = SimpleNamespace(pid=1, memory_info=lambda: SimpleNamespace(rss=20),
        children=lambda recursive: [child, child])
    monkeypatch.setattr(runner.psutil, "Process", lambda: controller)
    assert runner.process_tree_rss() == 100


def test_receipt_records_effective_worker_cap_and_sampled_tree_peak(monkeypatch, tmp_path):
    from court_survival.uncertainty import runner
    monkeypatch.setattr(runner, "OUT", tmp_path)
    samples = iter([100, 150])
    monkeypatch.setattr(runner, "process_tree_rss", lambda: next(samples))
    config = dict(pilot_limits=dict(elapsed_seconds=5, cpu_threads=4, memory_gib=16, additional_disk_gib=1),
        pilot_replicates=1)
    receipt = runner.run_jobs({"groups":[], "producer_sha256":"producer"}, config, workers=2)
    assert receipt["effective_workers"] == 2
    assert receipt["peak_process_tree_rss_bytes"] == 150
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="seconds"):
            runner.run_jobs({"groups":[]}, config, seconds=invalid)
