"""Notebook summaries available directly from the retained Parquet cohort."""
import json

import pandas as pd

from ..data.replication import load_replication
from ..pooled.training import OUT as FITS, expanded_config
from ..runtime import ROOT


def snapshot():
    return load_replication(expanded_config())


def fit_available(workflow="", *, instruction="Run `python run.py expanded run` first."):
    """Keep optional saved-result cells executable in a data-only checkout."""
    primary = FITS / "receipt.json"
    if primary.is_file():
        receipt = json.loads(primary.read_text("utf-8"))
        if (receipt.get("status") == "complete"
                and receipt.get("config", {}).get("input_format") == "replication_parquet"):
            if not workflow:
                return True
            path = FITS / workflow / "receipt.json"
            if path.is_file() and json.loads(path.read_text("utf-8")).get("status") == "complete":
                return True
    print(instruction.replace("`", ""))
    return False


def output_directory():
    """Keep replication descriptives separate in a checkout with original results."""
    primary = FITS / "receipt.json"
    if primary.is_file():
        receipt = json.loads(primary.read_text("utf-8"))
        if receipt.get("config", {}).get("input_format") != "replication_parquet":
            return ROOT / ".cache/replication"
    return ROOT / "outputs"


def checkpoint_inventory(rows):
    return rows.groupby(["origin_days", "partition"], sort=True).agg(
        filings=("case_id", "size"), judgments=("event", "sum")
    ).assign(censored=lambda table: table.filings - table.judgments)


def risk_inventory(rows, *, cuts=(30, 60, 90)):
    """Count training records and events in the predeclared follow-up bands."""
    training = rows.loc[rows.partition.eq("train")]
    bands = []
    for start, end in zip((0, *cuts[:-1]), cuts):
        at_risk = training.loc[training.residual_days.gt(start)].copy()
        at_risk["event_in_band"] = at_risk.event & at_risk.residual_days.le(end)
        counts = at_risk.groupby(["origin_days", "court_type"]).agg(
            at_risk=("case_id", "size"), judgments=("event_in_band", "sum")
        )
        bands.append(counts.assign(start_day=start, end_day=end).reset_index())
    return pd.concat(bands, ignore_index=True)


def availability(rows):
    cfg = expanded_config()
    fields = cfg["features"]["context"] + cfg["features"]["process"]
    train = rows.loc[rows.partition.eq("train") & rows.origin_days.gt(0), ["origin_days", "court_type", *fields]]
    groups = [train.origin_days, train.court_type]
    observed = train[fields].notna().groupby(groups).sum().stack().rename("observed")
    missing = train[fields].isna().groupby(groups).sum().stack().rename("missing")
    return pd.concat([observed, missing], axis=1).rename_axis(
        index=["checkpoint_day", "court_type", "predictor"]
    ).reset_index()


def build_availability_report():
    _, rows, receipt = snapshot()
    path = output_directory() / "feature_availability.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<title>Retained training feature availability</title>'
        '<h1>Retained training feature availability</h1>'
        '<p>Days 15, 30, 45 and 60 in the verified Parquet bundle. '
        'Counts use recorded values before fitting-only encoding.</p>'
        + availability(rows).to_html(index=False)
        + '<script type="application/json" id="provenance">' + json.dumps(receipt) + '</script></html>',
        encoding="utf-8",
    )
    return path
