"""Small domain fixtures: no original datasets are changed or copied."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from court_survival.pooled.dataset import load_landmarks, task_frames


def domain_fixture():
    rows = [
        ("tr_a", "train", "PN", "A", "2026-07-01"),
        ("tu_a", "tune", "PN", "A", "2026-07-01"),
        ("tu_b", "tune", "PN", "B", "2026-07-01"),
        ("te_a", "test", "PN", "A", "2026-08-14"),
        ("te_equal", "test", "PN", "A", "2026-08-15"),
        ("te_b", "test", "PN", "B", "2026-07-01"),
        ("te_x", "test", "PN", "X", "2026-07-01"),
        ("te_collision", "test", "PA", "A", "2026-07-01"),
    ]
    frame = pd.DataFrame(rows, columns=["case_id", "partition", "court_type", "court_name", "registration_date"])
    frame["origin_days"] = 30
    frame["population_group"] = "PN|first_instance"
    frame["residual_days"], frame["event"] = 40, 1
    return frame, {"study_end": "2026-10-14", "metrics": {"primary_horizon": 30}}


def test_task_domains_keep_partitions_and_censored_late_filings():
    frame, cfg = domain_fixture()
    result = task_frames(frame, "PN", 30, cfg)
    assert set(result["train"].case_id) == {"tr_a"}
    assert set(result["tune_evaluation"].case_id) == {"tu_a"}
    assert set(result["development"].case_id) == {"tr_a", "tu_a", "tu_b"}
    assert set(result["test_evaluation"].case_id) == {"te_a", "te_equal", "te_b"}
    assert len(result["test"]) == 5
    assert result["test"].set_index("case_id").loc["te_equal", "calendar_supported"] == True
    assert not result["test"].set_index("case_id").loc["te_collision", "known_court"]
    assert result["inventory"].iloc[0].n_test_calendar_known == 3


def test_domains_do_not_depend_on_outcomes_or_row_order():
    frame, cfg = domain_fixture()
    original = task_frames(frame, "PN|first_instance", 30, cfg)
    changed = frame.sample(frac=1, random_state=3).assign(event=0, residual_days=2)
    revised = task_frames(changed, "PN", 30, cfg)
    assert original["test_evaluation"].case_id.tolist() == revised["test_evaluation"].case_id.tolist()
    assert original["inventory"].iloc[0].test_evaluation_identity_sha256 == revised["inventory"].iloc[0].test_evaluation_identity_sha256


def write_input(tmp_path):
    # The test runner directs tmp_path inside the temporary test workspace.
    source = tmp_path / "source"
    chunk = source / "data/analysis/0000"
    chunk.mkdir(parents=True)
    frame = pd.DataFrame({
        "case_id": ["a", "a", "b"], "origin_days": [30, 60, 30],
        "population_group": "PA|first_instance", "court_type": "PA",
        "court_name": "PENGADILAN AGAMA MIMIKA", "case_classification": "Pdt.G",
        "partition": ["train", "train", "test"], "registration_date": "2026-01-01",
        "registration_month": 1, "province": None, "court_class": "II",
        "event": [1, 1, 0], "residual_days": [70, 40, 50],
        "residual_event_observed": [1, 1, 0], "residual_duration_days": [70, 40, 50],
        "duration_days": [100, 100, 80], "landmark_eligible": True,
        "history_event_count_to_date": [0.0, 1.0, np.nan],
    })
    frame.to_parquet(chunk / "landmarks.parquet", index=False)
    manifest = frame[["case_id", "court_type", "court_name", "case_classification", "partition"]].drop_duplicates("case_id")
    (source / "data/splits").mkdir()
    manifest.to_parquet(source / "data/splits/partition_manifest.parquet", index=False)
    cfg = {
        "_source_root": str(source), "analysis_dir": "data/analysis",
        "partition_manifest": "data/splits/partition_manifest.parquet",
        "expected_landmarks": {"30": 2, "60": 1}, "origins_days": [30, 60],
        "features": {"context": ["court_name", "case_classification"], "process": ["history_event_count_to_date"],
                     "extended_context": ["province", "court_class"], "full_process": []},
        "province_overrides": {"PENGADILAN AGAMA MIMIKA": "Papua Tengah"},
    }
    return cfg, chunk / "landmarks.parquet", source / "data/splits/partition_manifest.parquet"


def test_load_checks_frozen_partition_and_keeps_missing_distinct_from_zero(tmp_path):
    cfg, parquet, _ = write_input(tmp_path)
    before = parquet.read_bytes()
    frame = load_landmarks(cfg)
    assert frame.province.eq("Papua Tengah").all()
    assert frame.loc[frame.case_id.eq("a") & frame.origin_days.eq(30), "history_event_count_to_date"].iloc[0] == 0
    assert frame.loc[frame.case_id.eq("b"), "history_event_count_to_date"].isna().all()
    assert parquet.read_bytes() == before


def test_load_rejects_partition_drift(tmp_path):
    cfg, _, manifest = write_input(tmp_path)
    changed = pd.read_parquet(manifest)
    changed.loc[changed.case_id.eq("a"), "partition"] = "test"
    changed.to_parquet(manifest, index=False)
    with pytest.raises(ValueError, match="frozen partition"):
        load_landmarks(cfg)


def test_load_rejects_duplicate_case_origin_and_nonpositive_residual(tmp_path):
    cfg, parquet, _ = write_input(tmp_path)
    original = pd.read_parquet(parquet)
    pd.concat([original, original.iloc[[0]]]).to_parquet(parquet, index=False)
    with pytest.raises(ValueError, match="Duplicate case-origin"):
        load_landmarks(cfg)
    original.loc[0, "residual_days"] = 0
    original.to_parquet(parquet, index=False)
    with pytest.raises(ValueError, match="positive residual"):
        load_landmarks(cfg)


def test_empty_task_has_complete_frames_and_inventory():
    frame, cfg = domain_fixture()
    result = task_frames(frame, "MS", 60, cfg)
    assert result["test_evaluation"].empty
    assert result["inventory"].iloc[0].n_test == 0
