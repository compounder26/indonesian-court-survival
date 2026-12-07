"""Conditional named-court fractional weights; no validated coverage claim.

Courts are fixed strata; absolute registration-day blocks share positive draws.
The saved retained cohort, encoding and selected settings remain conditioned on.
"""
import hashlib
import json

import numpy as np
import pandas as pd


def _blocks(frame, block_days):
    if not isinstance(block_days, (int, np.integer)) or block_days < 1:
        raise ValueError('Require positive integer block_days')
    fields = ['court_type', 'court_name', 'registration_date']
    if not len(frame) or not set(fields).issubset(frame) or frame[fields].isna().any().any():
        raise ValueError('Require observed court identities and registration dates')
    courts = frame[['court_type', 'court_name']].astype(str)
    if courts.apply(lambda v: v.str.strip().eq('')).any().any():
        raise ValueError('Require nonempty court identities')
    dates = pd.to_datetime(frame.registration_date, errors='coerce')
    if dates.isna().any():
        raise ValueError('Require valid registration dates')
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert('Asia/Jakarta').dt.tz_localize(None)
    day = np.asarray(dates.dt.date, dtype='datetime64[D]').astype(np.int64)
    keys = list(zip(courts.court_type, courts.court_name))
    strata, _ = pd.factorize(pd.MultiIndex.from_tuples(keys), sort=True)
    blocks = [(*court, int(day_number // block_days)) for court, day_number in zip(keys, day)]
    return keys, strata, blocks


def block_weights(frame, replicate, seed=20261106, block_days=7):
    """Return row-aligned weights; shared block draws survive checkpoint subsets.

    Normalization preserves each named court's filing count. A singleton block
    consequently receives unit weights; this is flagged by ``block_summary``.
    """
    if any(not isinstance(v, (int, np.integer)) or v < 0 for v in (seed, replicate)):
        raise ValueError('Require nonnegative integer seed and replicate')
    _, strata, blocks = _blocks(frame, block_days)
    draws = {}
    for key in set(blocks):
        payload = json.dumps([int(seed), int(replicate), *key], ensure_ascii=False, separators=(',', ':'))
        integer = int.from_bytes(hashlib.sha256(payload.encode('utf8')).digest()[:8], 'big')
        uniform = np.clip((integer + .5) / 2**64, np.finfo(float).tiny, np.nextafter(1., 0.))
        draws[key] = -np.log(uniform)
    raw = np.array([draws[key] for key in blocks])
    return raw * np.bincount(strata)[strata] / np.bincount(strata, weights=raw)[strata]


def block_summary(frame, block_days=7, min_blocks=8):
    """Export court counts and a few-block guard, never filing IDs or dates.

    Eight blocks is an explicit operational guard, not proof of robustness or
    nominal coverage. Method validation and release gating remain separate.
    """
    if not isinstance(min_blocks, (int, np.integer)) or min_blocks < 2:
        raise ValueError('Require min_blocks >= 2')
    keys, _, blocks = _blocks(frame, block_days)
    counts, distinct = {}, {}
    for key, block in zip(keys, blocks):
        counts[key] = counts.get(key, 0) + 1
        distinct.setdefault(key, set()).add(block[-1])
    rows = [dict(court_type=key[0], court_name=key[1], n=counts[key], n_blocks=len(distinct[key]),
        available=len(distinct[key]) >= min_blocks,
        reason=None if len(distinct[key]) >= min_blocks else 'insufficient_calendar_blocks')
        for key in sorted(counts)]
    return dict(block_days=int(block_days), min_blocks=int(min_blocks), courts=rows)
