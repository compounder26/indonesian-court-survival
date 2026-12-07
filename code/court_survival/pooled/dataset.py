"""Read existing prepared checkpoints and define the shared scoring cohorts.

Nothing in this module writes a source file or reconstructs an outcome. The
existing filing allocation, endpoint and date-filtered measurements are inputs.
The court and calendar masks adapt the original study's validation/support.py;
the new inventory records an exploratory revision, not a preperformance freeze.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


IDENTITY_COLUMNS = [
    "case_id", "court_name", "court_type", "case_classification",
    "population_group", "registration_date", "registration_month", "partition",
    "origin_days", "event", "residual_days", "duration_days",
    "residual_event_observed", "residual_duration_days", "landmark_eligible",
]
DEFAULT_FEATURES = [
    "province", "court_class", "history_event_count_to_date",
    "past_scheduled_hearing_day_count", "earliest_day_recorded_judge_count",
    "all_ledger_income_idr_to_date", "all_ledger_outflow_idr_to_date",
    "all_ledger_transaction_count_to_date", "past_scheduled_hearing_row_count",
    "first_hearing_setting_delay_days",
]
EXPECTED_LANDMARKS = {30: 185663, 60: 67744}


def _input_path(cfg, value):
    root = Path(cfg["_source_root"]).resolve()
    path = Path(value)
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Input path leaves the declared source study: {path}")
    return path


def _identity_hash(values):
    encoded = json.dumps(sorted(str(v) for v in values), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _check_landmarks(frame, cfg):
    if frame[["case_id", "origin_days"]].isna().any().any():
        raise ValueError("Missing case-origin identity")
    if frame.duplicated(["case_id", "origin_days"]).any():
        raise ValueError("Duplicate case-origin in prepared landmarks")
    if not frame.partition.isin(["train", "tune", "test"]).all():
        raise ValueError("Unknown prepared filing partition")
    if not frame.groupby("case_id").partition.nunique().le(1).all():
        raise ValueError("A filing changes partition between origins")
    duration = pd.to_numeric(frame.residual_days, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(duration).all() or np.any(duration <= 0):
        raise ValueError("Prepared landmarks require finite positive residual times")
    if frame.event.isna().any() or not frame.event.isin([0, 1, False, True]).all():
        raise ValueError("Prepared landmarks require known binary event labels")
    if not frame.landmark_eligible.eq(True).all():
        raise ValueError("Ineligible row in prepared landmark input")
    if not frame.event.eq(frame.residual_event_observed).all():
        raise ValueError("Prepared residual event aliases disagree")
    if not frame.residual_days.eq(frame.residual_duration_days).all():
        raise ValueError("Prepared residual duration aliases disagree")
    if not np.array_equal(duration, (frame.duration_days - frame.origin_days).to_numpy(dtype=float)):
        raise ValueError("Residual duration must equal total duration minus origin")
    if pd.to_datetime(frame.registration_date, errors="coerce").isna().any():
        raise ValueError("Unknown registration date in eligible landmarks")
    if frame[["court_type", "court_name", "population_group"]].isna().any().any():
        raise ValueError("Missing population or court identity")
    expected_population = frame.court_type.astype(str) + "|first_instance"
    if not frame.population_group.eq(expected_population).all():
        raise ValueError("Prepared population must preserve first-instance court type")
    expected = {int(k): int(v) for k, v in cfg.get("expected_landmarks", EXPECTED_LANDMARKS).items()}
    actual = {int(k): int(v) for k, v in frame.origin_days.value_counts().items()}
    if actual != expected:
        raise ValueError(f"Prepared landmark inventory changed: expected {expected}, found {actual}")
    stable = ["partition", "court_type", "court_name", "population_group", "registration_date", "case_classification"]
    if frame.groupby("case_id", sort=False)[stable].nunique(dropna=False).gt(1).any().any():
        raise ValueError("Filing identity metadata changes between origins")


def load_landmarks(cfg) -> pd.DataFrame:
    """Read projected columns from the original chunks, without a dataset copy.

    The expected full input is 253,407 unique case-checkpoints (185,663 at day30
    and 67,744 at day60). ``expected_landmarks`` can override these counts only
    for explicitly labelled fixture inputs. Missing numeric values remain NaN;
    an observed zero remains zero. Province corrections are an in-memory overlay.
    """
    analysis = _input_path(cfg, cfg.get("analysis_dir", "data/analysis"))
    files = sorted(analysis.glob("*/landmarks.parquet"))
    if not files:
        raise FileNotFoundError(f"No prepared landmark chunks below {analysis}")
    if any(not p.resolve().is_relative_to(analysis) for p in files):
        raise ValueError("A landmark chunk resolves outside the declared input directory")
    feature_spec = cfg.get("features")
    features = DEFAULT_FEATURES if feature_spec is None else [field for fields in feature_spec.values() for field in fields]
    columns = list(dict.fromkeys(IDENTITY_COLUMNS + features))
    frame = pd.concat([pd.read_parquet(path, columns=columns) for path in files], ignore_index=True)
    _check_landmarks(frame, cfg)

    manifest_value = cfg.get("partition_manifest", cfg.get("split", {}).get("manifest", "data/splits/partition_manifest.parquet"))
    metadata = ["case_id", "partition", "court_type", "court_name", "case_classification"]
    manifest = pd.read_parquet(_input_path(cfg, manifest_value), columns=metadata)
    if manifest.case_id.isna().any() or manifest.case_id.duplicated().any():
        raise ValueError("The frozen partition manifest requires unique filing identities")
    manifest = manifest.set_index("case_id")
    for column in metadata[1:]:
        expected = frame.case_id.map(manifest[column])
        equal = frame[column].eq(expected) | (frame[column].isna() & expected.isna())
        if not frame.case_id.isin(manifest.index).all() or not equal.all():
            raise ValueError(f"Prepared {column} differs from the frozen partition manifest")

    if "province" in frame:
        overlay = frame.court_name.map(cfg.get("province_overrides", {}))
        frame.loc[overlay.notna(), "province"] = overlay.loc[overlay.notna()]
    return frame.sort_values(["case_id", "origin_days"], kind="stable").reset_index(drop=True)


def _known_court(rows, fitting):
    """Court type is part of identity, even when a court name is repeated."""
    if rows[["court_type", "court_name"]].isna().any().any() or fitting[["court_type", "court_name"]].isna().any().any():
        raise ValueError("Known-court membership requires court type and name")
    represented = set(zip(fitting.court_type, fitting.court_name))
    return pd.Series([pair in represented for pair in zip(rows.court_type, rows.court_name)], index=rows.index, dtype=bool)


def _scoring_flags(rows, fitting, cfg):
    rows = rows.copy()
    rows["known_court"] = _known_court(rows, fitting)
    # Censored late filings remain eligible; no horizon-specific calendar exclusion.
    rows["calendar_supported"] = rows.residual_days.gt(0)
    rows["score_member"] = rows.known_court & rows.calendar_supported
    return rows


def task_frames(frame, population, origin, cfg) -> dict:
    """Return fixed fit frames, common score frames and a one-row inventory.

    Keys are train, tune, development, test, tune_evaluation, test_evaluation,
    inventory. All are DataFrames. Tuning courts must occur in eligible training
    rows; test courts must occur in eligible train+tune rows for this exact
    population and origin. Full held-out frames carry score-membership flags.
    """
    population = str(population)
    if "|" not in population:
        population += "|first_instance"
    selected = frame.loc[frame.population_group.eq(population) & frame.origin_days.eq(int(origin))].copy()
    if selected.case_id.duplicated().any():
        raise ValueError("Task requires one row per case-origin")
    selected = selected.sort_values("case_id", kind="stable").reset_index(drop=True)
    train = selected.loc[selected.partition.eq("train")].copy()
    development = selected.loc[selected.partition.isin(["train", "tune"])].copy()
    tune = _scoring_flags(selected.loc[selected.partition.eq("tune")], train, cfg)
    test = _scoring_flags(selected.loc[selected.partition.eq("test")], development, cfg)
    result = {
        "train": train, "tune": tune, "development": development, "test": test,
        "tune_evaluation": tune.loc[tune.score_member].copy(),
        "test_evaluation": test.loc[test.score_member].copy(),
    }
    record = {"population_group": population, "origin_days": int(origin)}
    for name, rows in result.items():
        record[f"n_{name}"] = len(rows)
        record[f"{name}_identity_sha256"] = _identity_hash(rows.case_id)
    for name, rows in (("tune", tune), ("test", test)):
        record[f"n_{name}_all"] = len(rows)
        record[f"n_{name}_known"] = int(rows.known_court.sum())
        record[f"n_{name}_calendar_known"] = int(rows.score_member.sum())
        record[f"{name}_unknown_court_excluded"] = int((~rows.known_court).sum())
        record[f"{name}_calendar_excluded_after_known"] = int((rows.known_court & ~rows.calendar_supported).sum())
    record["n_train_courts"] = len(train[["court_type", "court_name"]].drop_duplicates())
    record["n_development_courts"] = len(development[["court_type", "court_name"]].drop_duplicates())
    record["n_scored_test_courts"] = len(result["test_evaluation"][["court_type", "court_name"]].drop_duplicates())
    record["domain_definition"] = "same origin; represented fitting courts; positive observed residual follow-up; censoring retained"
    record["revision_status"] = "exploratory_internal_validation_after_previous_results"
    result["inventory"] = pd.DataFrame([record])
    return result


def pooled_frames(frame, origin, cfg):
    pooled = frame.loc[frame.court_type.isin(cfg['populations'])].copy()
    pooled['source_population_group'] = pooled.population_group
    pooled['population_group'] = 'POOLED|first_instance'
    return task_frames(pooled, 'POOLED', origin, cfg)

