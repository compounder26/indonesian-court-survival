"""Open the frozen, retained-cohort Parquet replication bundle."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from ..runtime import ROOT, sha256

BUNDLE_HASHES = {
    "filings.parquet": "76f842113a1cf4608e0e736e5628d9ed409710e97791c3d6cac6d9cebee9eb03",
    "checkpoints.parquet": "bec56abbac017670677e428bf0adfd00b08d10211b5a709a4d57d144f2b51c8f",
}
CHECKPOINT_COUNTS = {0: 405370, 15: 206224, 30: 104680, 45: 50547, 60: 32527}


def bundle_directory():
    configured = os.environ.get("COURTS_PARQUET_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    if any((ROOT / name).exists() for name in BUNDLE_HASHES):
        return ROOT
    return ROOT / "data/zenodo"


def use_replication_inputs():
    """Give an explicit bundle choice priority over local preparation artifacts."""
    if os.environ.get("COURTS_PARQUET_DIR"):
        return True
    return not ((ROOT / "data/accepted.sqlite").is_file()
                or any((ROOT / "data/analysis").glob("*/outcomes.parquet")))


def verify_bundle():
    """Verify the two files before consuming their frozen outcomes and split."""
    directory = bundle_directory()
    for name, digest in BUNDLE_HASHES.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Use the replication Parquet files shipped at the "
                "repository root, or set COURTS_PARQUET_DIR. See RUNNING.md."
            )
        if sha256(path) != digest:
            raise ValueError(f"{path} does not match the frozen replication bundle")
    return directory


def load_replication(cfg):
    """Return a verified filing table, model-ready checkpoint rows, and provenance."""
    directory = verify_bundle()
    filings = pd.read_parquet(directory / "filings.parquet")
    checkpoints = pd.read_parquet(directory / "checkpoints.parquet")
    if (filings.isna().any().any() or len(filings) != CHECKPOINT_COUNTS[0]
            or not filings.case_id.is_unique
            or not filings.court_type.isin(cfg["populations"]).all()):
        raise ValueError("Invalid retained filing inventory")
    if not filings.case_id.isin(checkpoints.loc[checkpoints.origin_days.eq(0), "case_id"]).all():
        raise ValueError("Each filing must have a day-zero checkpoint")
    registration = pd.to_datetime(filings.registration_date, errors="raise")
    filings["registration_date"] = registration.dt.strftime("%Y-%m-%d")
    filings["registration_month"] = registration.dt.month.astype("int64")
    filings["population_group"] = filings["court_type"] + "|first_instance"
    rows = checkpoints.merge(filings, on="case_id", validate="many_to_one", how="left")
    rows["residual_event_observed"] = rows["event"]
    rows["residual_duration_days"] = rows["residual_days"]
    rows["landmark_eligible"] = True
    rows = rows.sort_values(["case_id", "origin_days"], kind="stable").reset_index(drop=True)

    from ..pooled.cohort import STAGES
    from ..pooled.dataset import _check_landmarks

    _check_landmarks(rows, dict(cfg, expected_landmarks=CHECKPOINT_COUNTS))
    process = cfg["features"]["process"]
    later = rows.origin_days.gt(0)
    if (rows.loc[~later, process].notna().any().any()
            or rows.loc[later, [field for field in process if field not in STAGES]].isna().any().any()):
        raise ValueError("Checkpoint process availability differs from the retained cohort")
    missing_stage = later & rows[list(STAGES)].isna().any(axis=1)
    reason = rows["retention_reason"]
    if not (
        reason.eq("observed").eq(~missing_stage).all()
        and reason.eq("recovered_before_endpoint").eq(missing_stage & rows.event).all()
        and reason.eq("pending_unknown").eq(missing_stage & ~rows.event).all()
    ):
        raise ValueError("Invalid retained checkpoint reasons")

    receipt = {"input_format": "replication_parquet", "data_sha256": BUNDLE_HASHES.copy(),
               "filings": len(filings), "checkpoints": len(rows),
               "checkpoint_counts": CHECKPOINT_COUNTS.copy()}
    return filings, rows, receipt
