"""Outcome-blind, filing-level traffic exclusion over verified frozen projections.

The accepted database and the completed inclusive run remain immutable. This
operation selects a strict subset of their filings and every linked evidence
row. It never changes an endpoint, pending bound, feature value or partition.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gc
import json
import re
import time
import unicodedata

import pandas as pd
import psutil

from court_survival.runtime import ROOT, numerical_output, sha256, write_json


def normalize_classification(value):
    if value is None or pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def traffic_mask(series):
    return series.map(normalize_classification).str.contains(r"(?:^| )lalu lintas(?: |$)", regex=True)


def assert_traffic_free(frame):
    if "case_classification" in frame and traffic_mask(frame.case_classification).any():
        raise ValueError("Excluded road-traffic classification found in the study population")


def select_filings(frame, retained_ids):
    """Keep all and only linked rows, preserving values, ordering and dtypes."""
    if "case_id" not in frame:
        raise ValueError("Every study evidence table must identify its filing")
    return frame.loc[frame.case_id.isin(retained_ids)].reset_index(drop=True)


