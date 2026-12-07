"""Frozen metadata-only filing splits; no outcome or landmark allocation inputs."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

METHOD = "stratified_court_type_classification"
VERSION = "stratified-v1"
PARTITIONS = ("train", "tune", "test")
METADATA = ("case_id", "court_type", "court_name", "case_classification")
RATIOS = np.array([.70, .15, .15])
NUMERATORS = np.array([70, 15, 15])


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def stable_hash(role, *parts, seed=20261022):
    return hashlib.sha256(canonical([str(seed), VERSION, role, *parts]).encode("utf-8")).hexdigest()


def validate_split_config(split):
    expected = dict(method=METHOD, basis="filing_identity_and_baseline_metadata",
        ratios=dict(train=.7, tune=.15, test=.15), seed=20261022,
        algorithm_version=VERSION, stratification=["court_type", "case_classification"],
        rare_min_count=10, court_balance=["court_type", "court_name"], court_train_anchor=True,
        manifest="input/partition_manifest.parquet", known_court_policy="actual_fit_population_origin",
        claim="fixed_evidence_retrospective_internal_same_archive_known_court_validation")
    if {k:v for k,v in split.items() if k!="manifest"} != {k:v for k,v in expected.items() if k!="manifest"} or not split.get("manifest"):
        raise ValueError("Stratified split must match the reviewed metadata-only allocation contract")
    return split


def metadata_frame(cases):
    missing = set(METADATA) - set(cases)
    if missing:
        raise ValueError("Missing partition identity metadata: " + ",".join(sorted(missing)))
    frame = cases[list(METADATA)].copy().reset_index(drop=True)
    if frame.case_id.isna().any() or frame.case_id.duplicated().any():
        raise ValueError("Partition requires unique nonmissing filing identity")
    if frame[["court_type", "court_name"]].isna().any().any():
        raise ValueError("Represented-court partition requires known recorded court identity")
    for column in METADATA:
        if not frame[column].dropna().map(lambda x: isinstance(x, str)).all():
            raise ValueError("Partition identity metadata must be strings or tagged null classifications")
    frame["case_classification"] = frame.case_classification.where(frame.case_classification.notna(), None)
    return frame.sort_values("case_id", kind="stable").reset_index(drop=True)


def metadata_sha256(cases):
    frame = metadata_frame(cases)
    digest = hashlib.sha256()
    for row in frame.itertuples(index=False, name=None):
        digest.update((canonical(list(row)) + "\n").encode("utf-8"))
    return digest.hexdigest()


def assignment_sha256(manifest):
    digest = hashlib.sha256()
    for row in manifest.reset_index(drop=True).sort_values("case_id")[["case_id", "partition"]].itertuples(index=False, name=None):
        digest.update((canonical(list(row)) + "\n").encode("utf-8"))
    return digest.hexdigest()


def hamilton(n, stratum, seed=20261022):
    quotas = n * NUMERATORS // 100
    order = sorted(range(3), key=lambda p: (-(n * NUMERATORS[p] % 100),
        stable_hash("quota", *stratum, PARTITIONS[p], seed=seed)))
    for p in order[:n-int(quotas.sum())]:
        quotas[p] += 1
    return quotas


def allocate_filings(cases, split):
    """Return one manifest, its allocation summary and complete margin audits.

    Only METADATA are projected before any operation. Extra outcome/process
    columns passed by a caller cannot affect allocation or its hashes.
    """
    validate_split_config(split)
    frame = metadata_frame(cases)
    if frame.empty:
        raise ValueError("Cannot freeze an empty filing partition")
    seed = split["seed"]
    raw_keys = [(t, c) for t, c in zip(frame.court_type, frame.case_classification)]
    counts = pd.Series(raw_keys, dtype=object).value_counts().to_dict()
    keys = [(t, "pooled_rare") if counts[t, c] < split["rare_min_count"] else (t, "class", c)
        for t, c in raw_keys]
    courts = list(zip(frame.court_type, frame.court_name))
    frame["court_key"] = [canonical(list(k)) for k in courts]
    frame["split_stratum"] = [canonical(list(k)) for k in keys]
    frame["split_stratum_kind"] = [k[1] for k in keys]
    frame["raw_stratum_n"] = [counts[k] for k in raw_keys]
    case_hashes = [stable_hash("case", i, seed=seed) for i in frame.case_id]
    anchor_hashes = [stable_hash("anchor", t, c, i, seed=seed)
        for t, c, i in zip(frame.court_type, frame.court_name, frame.case_id)]
    court_indices, stratum_indices = {}, {}
    for i, (court, key) in enumerate(zip(courts, keys)):
        court_indices.setdefault(court, []).append(i)
        stratum_indices.setdefault(key, []).append(i)
    anchors = {min(ids, key=lambda i: (anchor_hashes[i], frame.at[i, "case_id"]))
        for ids in court_indices.values()}
    court_sizes = {court: len(ids) for court, ids in court_indices.items()}
    court_counts = {court: np.zeros(3, dtype=np.int64) for court in court_indices}
    assignments = np.full(len(frame), -1, dtype=np.int8)
    for i in anchors:
        assignments[i] = 0
        court_counts[courts[i]][0] += 1
    quota_rows, overrides = [], []
    groups = sorted(stratum_indices.items(), key=lambda x:
        (len(x[1]), stable_hash("stratum", *x[0], seed=seed), canonical(list(x[0]))))
    for key, ids in groups:
        n = len(ids)
        quotas = hamilton(n, key, seed)
        base = quotas.copy()
        anchor_n = sum(i in anchors for i in ids)
        while quotas[0] < anchor_n:
            p = min([p for p in (1, 2) if quotas[p] > 0], key=lambda p:
                (-(quotas[p] - RATIOS[p]*n), stable_hash("anchor_overflow", *key, PARTITIONS[p], seed=seed)))
            quotas[p] -= 1
            quotas[0] += 1
        row = dict(split_stratum=canonical(list(key)), court_type=key[0], split_stratum_kind=key[1],
            n=n, training_anchors=anchor_n, quota_override=bool(not np.array_equal(base, quotas)))
        for p, name in enumerate(PARTITIONS):
            row[name+"_nominal"] = float(RATIOS[p]*n)
            row[name+"_hamilton"] = int(base[p])
            row[name+"_quota"] = int(quotas[p])
        quota_rows.append(row)
        if row["quota_override"]:
            overrides.append(row)
        remaining = quotas.copy()
        remaining[0] -= anchor_n
        for i in sorted((i for i in ids if i not in anchors), key=lambda i: (case_hashes[i], frame.at[i, "case_id"])):
            court = courts[i]
            target = RATIOS * court_sizes[court]
            current = court_counts[court]
            costs = {int(p): float((2*(current[p]-target[p])+1)/target[p])
                for p in np.flatnonzero(remaining > 0)}
            minimum = min(costs.values())
            tied = [p for p, cost in costs.items() if abs(cost-minimum) <= 1e-12]
            p = min(tied, key=lambda p: stable_hash("partition_tie", frame.at[i, "case_id"], PARTITIONS[p], seed=seed))
            assignments[i] = p
            current[p] += 1
            remaining[p] -= 1
        if remaining.any():
            raise AssertionError("Unconsumed stratum quota")
    if (assignments < 0).any():
        raise AssertionError("Unassigned filing")
    frame["training_anchor"] = [i in anchors for i in range(len(frame))]
    frame["partition"] = [PARTITIONS[p] for p in assignments]
    validate_manifest(frame)
    raw_audit = _margin_audit(frame, ["court_type", "case_classification"])
    raw_audit["individually_stratified"] = raw_audit.n.ge(split["rare_min_count"])
    court_audit = _margin_audit(frame, ["court_type", "court_name"])
    type_audit = _margin_audit(frame, ["court_type"])
    audits = dict(partition_raw_strata=raw_audit, partition_courts=court_audit,
        partition_counts=type_audit, partition_split_strata=pd.DataFrame(quota_rows))
    summary = dict(algorithm_version=VERSION, method=METHOD, seed=seed, case_count=len(frame),
        assignment_inputs=list(METADATA), metadata_sha256=metadata_sha256(frame),
        assignment_sha256=assignment_sha256(frame), partitions=frame.partition.value_counts().to_dict(),
        court_count=len(court_sizes), training_anchors=len(anchors), split_strata=len(groups),
        raw_type_classification_strata=len(counts), rare_split_pools=sum(k[1]=="pooled_rare" for k in stratum_indices),
        rare_pool_filings=int(frame.split_stratum_kind.eq("pooled_rare").sum()), quota_overrides=overrides,
        no_outcome_process_eligibility_or_calendar_allocation_inputs=True,
        court_balance="greedy incremental Pearson-style margin objective using retained court N; no optimum guarantee")
    return frame, summary, audits


def _margin_audit(frame, dimensions):
    result = frame.groupby(dimensions, dropna=False, sort=True).size().rename("n").reset_index()
    for p, name in enumerate(PARTITIONS):
        counts = frame.loc[frame.partition.eq(name)].groupby(dimensions, dropna=False).size().rename(name+"_n").reset_index()
        result = result.merge(counts, on=dimensions, how="left", validate="one_to_one")
        result[name+"_n"] = result[name+"_n"].fillna(0).astype(int)
        result[name+"_target"] = RATIOS[p]*result.n
        result[name+"_deviation"] = result[name+"_n"]-result[name+"_target"]
        result[name+"_abs_deviation"] = result[name+"_deviation"].abs()
        result[name+"_proportion"] = result[name+"_n"]/result.n
    return result


def validate_manifest(manifest):
    metadata_frame(manifest)
    if "partition" not in manifest or not manifest.partition.isin(PARTITIONS).all():
        raise ValueError("Manifest has an invalid/unassigned partition")
    if "training_anchor" in manifest:
        anchors = manifest[manifest.training_anchor]
        if not anchors.partition.eq("train").all():
            raise ValueError("A retained-court anchor left training")
        expected = set(map(tuple, manifest[["court_type", "court_name"]].to_numpy()))
        observed = set(map(tuple, anchors[["court_type", "court_name"]].to_numpy()))
        if expected != observed or len(anchors) != len(expected):
            raise ValueError("Manifest does not have exactly one training anchor per recorded court")


def manifest_path(cfg):
    from court_survival.runtime import ROOT,artifact_path
    validate_split_config(cfg['split'])
    root=Path(cfg['output_path']).resolve()
    value=Path(cfg['split']['manifest'])
    path=value if value.is_absolute() else (ROOT/value if root==(ROOT/'outputs').resolve() and str(value).replace('\\','/').startswith('data/') else artifact_path(root,value))
    path=path.resolve()
    allowed=ROOT/'data/splits' if root==(ROOT/'outputs').resolve() else root
    if not path.is_relative_to(allowed.resolve()):raise ValueError('Partition manifest must stay within its own study data')
    return path


@lru_cache(maxsize=2)
def _cached_manifest(path, manifest_stamp, receipt_path, receipt_stamp, config_sha256):
    # File stamps invalidate this process cache; the bytes are checked on load.
    from court_survival.runtime import sha256
    receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    if receipt.get("status") != "frozen_before_model_performance" or receipt.get("config_sha256") != config_sha256:
        raise ValueError("Partition receipt is not frozen for this configuration")
    if sha256(path) != receipt["manifest_sha256"]:
        raise ValueError("Frozen partition manifest bytes changed")
    frame = pd.read_parquet(path)
    validate_manifest(frame)
    if len(frame) != receipt["case_count"] or metadata_sha256(frame) != receipt["metadata_sha256"]:
        raise ValueError("Frozen partition metadata identity changed")
    if assignment_sha256(frame) != receipt["assignment_sha256"]:
        raise ValueError("Frozen partition assignments changed")
    return frame.set_index("case_id", drop=False)


def load_frozen_manifest(cfg):
    path = manifest_path(cfg)
    from court_survival.runtime import artifact_path
    receipt = artifact_path(cfg,"partition_receipt.json")
    if not path.is_file() or not receipt.is_file():
        raise ValueError("Freeze the global filing partition manifest before constructing or fitting any chunk")
    pstat, rstat = path.stat(), receipt.stat()
    return _cached_manifest(str(path), (pstat.st_mtime_ns, pstat.st_size), str(receipt),
        (rstat.st_mtime_ns, rstat.st_size), cfg["config_sha256"]).copy()


def lookup_partitions(cases, cfg):
    """Validate a unique filing projection against the immutable global manifest."""
    metadata_frame(cases)
    manifest = load_frozen_manifest(cfg)
    wanted = cases.case_id
    if not wanted.isin(manifest.index).all():
        raise ValueError("Case identity missing from the frozen global partition manifest")
    selected = manifest.loc[wanted].reset_index(drop=True)
    expected = cases[list(METADATA)].reset_index(drop=True)
    for column in METADATA:
        equal = selected[column].eq(expected[column]) | (selected[column].isna() & expected[column].isna())
        if not equal.all():
            raise ValueError("Partition manifest metadata mismatch: " + column)
    return selected[["case_id", "partition"]].copy()


def replace_partition(frame, manifest):
    """Only change partition, preserving repeated-row order and all other values."""
    if "case_id" not in frame or "partition" not in frame:
        raise ValueError("Expanded rows require case identity and an inherited partition")
    indexed = manifest.set_index("case_id", drop=False) if manifest.index.name != "case_id" else manifest
    if indexed.index.duplicated().any() or frame.case_id.isna().any() or not frame.case_id.isin(indexed.index).all():
        raise ValueError("Unmatched/duplicated identity in partition join")
    selected = indexed.loc[frame.case_id].reset_index(drop=True)
    for column in METADATA[1:]:
        if column in frame:
            expected = frame[column].reset_index(drop=True)
            if not (selected[column].eq(expected) | (selected[column].isna() & expected.isna())).all():
                raise ValueError("Expanded-row manifest metadata mismatch: " + column)
    result = frame.copy()
    result["partition"] = selected.partition.to_numpy()
    pd.testing.assert_frame_equal(result.drop(columns="partition"), frame.drop(columns="partition"))
    return result
