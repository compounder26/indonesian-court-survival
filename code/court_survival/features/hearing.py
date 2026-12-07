"""Append the authorized hearing-row count to the verified non-traffic construction."""
from pathlib import Path
from datetime import datetime, timezone
import gc
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import psutil

from court_survival.runtime import ROOT, sha256, write_json
from court_survival.data.cohort import assert_traffic_free

NEW = 'past_scheduled_hearing_row_count'
DAY = 'past_scheduled_hearing_day_count'


def add_hearing_entries(frame, cfg):
    """Reuse the counted selected/prior rows only when the complete history is valid."""
    result = frame.copy()
    known = result.landmark_eligible.fillna(False) & result[DAY].notna()
    values = pd.to_numeric(result.hearing_schedule_eligible_dated_rows, errors='raise')
    if (known & (values.isna() | values.lt(result[DAY]) | values.lt(0) | values.mod(1).ne(0))).any():
        raise ValueError('Hearing row/day count or complete-source guards disagree')
    result[NEW] = values.where(known)
    result['selected_process_features_observed'] = result[cfg['process_features']].notna().sum(axis=1)
    unchanged = [c for c in frame if c != 'selected_process_features_observed']
    pd.testing.assert_frame_equal(result[unchanged], frame[unchanged])
    return result


