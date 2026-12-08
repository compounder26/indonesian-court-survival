"""New pooled checkpoint rows from frozen typed projections; source files remain read-only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..runtime import ROOT, configure_environment, load_pooled_config as load_config, sha256, write_json
if __name__ == '__main__':
    configure_environment()

import numpy as np
import pandas as pd

from .dataset import IDENTITY_COLUMNS, _check_landmarks, load_landmarks
from .utils import signature as _digest

NEW_ORIGINS = (0, 15, 45)
ALL_ORIGINS = (0, 15, 30, 45, 60)
DATA = ROOT / 'data/pooled_checkpoints.parquet'

PROCESS_TABLES = ('cost_transactions', 'history_events', 'hearing_schedule',
    'judge_appointments', 'first_hearing_settings')








def validate_frozen_partitions(rows, manifest):
    if not manifest.case_id.is_unique or manifest.case_id.isna().any():
        raise ValueError('Frozen filing identities are not unique')
    indexed = manifest.set_index('case_id')
    if not rows.case_id.isin(indexed.index).all():
        raise ValueError('Filing identity absent from frozen partition manifest')
    for name in ('partition', 'court_type', 'court_name', 'case_classification'):
        expected = rows.case_id.map(indexed[name])
        equal = rows[name].eq(expected) | (rows[name].isna() & expected.isna())
        if not equal.all():
            raise ValueError(f'Filing {name} differs from frozen partition manifest')


def make_checkpoint_rows(outcomes, origins, *, process_features, study_end='2026-10-14'):
    """Reuse accepted outcomes; no reconstruction from day30 survivors or zero-time epsilon."""
    origins = tuple(origins)
    if any(int(s) != s or s < 0 for s in origins) or len(set(origins)) != len(origins):
        raise ValueError('Unique nonnegative integer checkpoints required')
    eligible = outcomes.loc[outcomes.model_eligible.eq(True) & outcomes.outcome_eligible.eq(True)]
    records = eligible.astype(object).where(eligible.notna(), None).to_dict('records')
    result = []
    for outcome in records:
        reg = pd.Timestamp(outcome['registration_date'])
        duration = float(outcome['duration_days'])
        if pd.isna(reg) or not np.isfinite(duration):
            raise ValueError('Invalid eligible registration clock')
        for origin in origins:
            day = reg + pd.Timedelta(days=origin)
            if duration <= origin or day >= pd.Timestamp(study_end):
                continue
            row = dict(outcome, origin_days=int(origin), origin_day=day.date().isoformat(),
                event=bool(outcome['event_observed']), residual_days=duration-origin,
                residual_event_observed=bool(outcome['event_observed']),
                residual_duration_days=duration-origin, landmark_eligible=True)
            row.update(process_features(outcome, origin))
            result.append(row)
    return pd.DataFrame(result)


def _original(cfg):
    source = Path(cfg['_source_root'])
    source_code = str(source / 'code')
    if source_code not in sys.path:
        sys.path.insert(0, source_code)
    from court_survival.data.construction import records, _by_case
    from court_survival.features.temporal import reconstruct_features
    original_cfg = json.loads((source / 'config/study.json').read_text('utf-8'))
    return source, original_cfg, records, _by_case, reconstruct_features


def _verified_sources(cfg):
    source, original_cfg, *_ = _original(cfg)
    analysis = source / cfg['analysis_dir']
    extracted = source / original_cfg['extraction_dir']
    bindings, chunks, verified = [], [], 0
    for directory in sorted(analysis.iterdir()):
        if not directory.is_dir() or not directory.name.isdigit():
            continue
        path = directory / 'receipt.json'
        receipt = json.loads(path.read_text('utf-8'))
        if receipt['snapshot_sha256'] != '52de60c3335e0d653fdd677a91cc4b4e060a879f447ecc1bfdf89334df5ca48d':
            raise ValueError('Unexpected frozen source snapshot identity')
        label = directory.name
        files = [(directory / name, f'constructed/{label}/{name}')
            for name in ('outcomes.parquet', 'source_manifest.parquet', 'landmarks.parquet')]
        files += [(extracted / label / (name+'.parquet'), f'extract/{label}/{name}.parquet')
            for name in ('source_status', *PROCESS_TABLES)]
        for actual, logical in files:
            if not actual.resolve().is_relative_to(source):
                raise ValueError('Frozen input resolves outside source study')
            digest = sha256(actual)
            if digest != receipt['hashes'][logical]:
                raise ValueError(f'Changed frozen construction artifact: {actual}')
            bindings.append((str(actual.relative_to(source)), digest))
            verified += 1
        chunks.append({'chunk':label, 'receipt_sha256':sha256(path)})
    if not chunks:
        raise FileNotFoundError('No frozen source chunks')
    manifest_path = source / cfg['partition_manifest']
    bindings.append((str(manifest_path.relative_to(source)), sha256(manifest_path)))
    code = {name:sha256(source/'code/court_survival'/name)
        for name in ('features/temporal.py','data/construction.py')}
    code['checkpoint_data.py'] = sha256(Path(__file__))
    signature = _digest({'inputs':bindings,'code':code,'origins':NEW_ORIGINS,
        'study_end':cfg['study_end'],'province_overrides':cfg.get('province_overrides',{})})
    return signature, chunks, code, verified


def load_new_checkpoints(cfg=None, *, allow_build=False):
    cfg = load_config() if cfg is None else cfg
    path = ROOT/'data/pooled_checkpoints.receipt.json'
    # The retained rows have a historical producer. Reading them verifies bytes
    # and identities; only an explicit rebuild binds them to today's source.
    if not allow_build:
        if not path.is_file():
            raise FileNotFoundError('Prepare the additional checkpoint rows first')
        receipt = json.loads(path.read_text('utf-8'))
        if receipt.get('status') != 'complete' or not DATA.is_file() or sha256(DATA) != receipt.get('data_sha256'):
            raise ValueError('Changed or incomplete checkpoint data')
        rows = pd.read_parquet(DATA)
        _check_landmarks(rows, dict(cfg, expected_landmarks=receipt['counts']))
        return rows, receipt
    signature, chunks, code, verified = _verified_sources(cfg)
    if path.exists():
        receipt = json.loads(path.read_text('utf-8'))
        if (receipt.get('status') == 'complete' and receipt.get('signature') == signature
                and DATA.is_file() and sha256(DATA) == receipt.get('data_sha256')):
            rows = pd.read_parquet(DATA)
            _check_landmarks(rows, dict(cfg, expected_landmarks=receipt['counts']))
            return rows, receipt
        if not allow_build:
            raise ValueError('New-checkpoint data missing/changed; rebuild before fitting')
    elif not allow_build:
        raise FileNotFoundError('New-checkpoint rows not constructed; run checkpoint_data --build')
    source, original_cfg, records, by_case, reconstruct = _original(cfg)
    manifest = pd.read_parquet(source/cfg['partition_manifest'],
        columns=['case_id','partition','court_type','court_name','case_classification'])
    features = list(dict.fromkeys(f for group in cfg['features'].values() for f in group))
    columns = list(dict.fromkeys(IDENTITY_COLUMNS + features + ['origin_day']))
    parts, reference_checks = [], 0
    for index, chunk in enumerate(chunks):
        label = chunk['chunk']
        directory = source/cfg['analysis_dir']/label
        raw = source/original_cfg['extraction_dir']/label
        outcomes = pd.read_parquet(directory/'outcomes.parquet')
        validate_frozen_partitions(outcomes, manifest)
        outcomes = outcomes.loc[outcomes.model_eligible.eq(True) & outcomes.duration_days.gt(0)].copy()
        if outcomes.empty:
            continue
        fixed = by_case({'manifest':pd.read_parquet(directory/'source_manifest.parquet')})['manifest']
        source_map = {r['source_id']:r for r in records(pd.read_parquet(raw/'source_status.parquet'))}
        grouped = by_case({name:pd.read_parquet(raw/(name+'.parquet')) for name in PROCESS_TABLES})
        selected_by_case = {}
        for outcome in records(outcomes):
            cid = outcome['case_id']
            chosen = {m['table']:source_map.get(m['source_id']) for m in fixed[cid]}
            selected = {name:[r for r in grouped[name][cid]
                if chosen[name] and r['source_id'] == chosen[name]['source_id']] for name in chosen}
            selected_by_case[cid] = chosen, selected
        def callback(outcome, origin):
            chosen, selected = selected_by_case[outcome['case_id']]
            return reconstruct(outcome['registration_date'], origin, selected, chosen,
                endpoint_date=outcome['endpoint_date'])
        built = make_checkpoint_rows(outcomes, NEW_ORIGINS, process_features=callback, study_end=cfg['study_end'])
        if len(built):
            parts.append(built.reindex(columns=columns))
        # Check the exact shared feature/source procedure against saved rows in
        # every chunk, at both old checkpoints, without rebuilding old datasets.
        reference = pd.read_parquet(directory/'landmarks.parquet', columns=['case_id','origin_days']+features)
        outcome_map = {r['case_id']:r for r in records(outcomes)}
        for origin in (30,60):
            old = reference.loc[reference.origin_days.eq(origin)]
            if old.empty:
                continue
            row = old.iloc[0]
            rebuilt = callback(outcome_map[row.case_id], origin)
            for feature in [f for f in features if f not in ('court_name','case_classification','province','court_class')]:
                observed, expected = rebuilt[feature], row[feature]
                equal = (pd.isna(observed) and pd.isna(expected)) or observed == expected
                if not equal:
                    raise ValueError(f'Original temporal feature reconstruction differs: {label}/{origin}/{feature}')
            reference_checks += 1
        if (index+1) % 25 == 0:
            print(f'Constructed new checkpoints: {index+1}/{len(chunks)} frozen chunks',flush=True)
    rows = pd.concat(parts,ignore_index=True)
    if 'province' in rows:
        overlay = rows.court_name.map(cfg.get('province_overrides',{}))
        rows.loc[overlay.notna(),'province'] = overlay.loc[overlay.notna()]
    rows = rows.sort_values(['case_id','origin_days'],kind='stable').reset_index(drop=True)
    counts = {int(k):int(v) for k,v in rows.origin_days.value_counts().items()}
    _check_landmarks(rows,dict(cfg,expected_landmarks=counts))
    validate_frozen_partitions(rows,manifest)
    DATA.parent.mkdir(parents=True,exist_ok=True)
    rows.to_parquet(DATA,index=False,compression='zstd')
    receipt = {'status':'complete','signature':signature,'completed_utc':pd.Timestamp.now(tz='UTC').isoformat(),
        'data':str(DATA.relative_to(ROOT)),'data_sha256':sha256(DATA),'counts':counts,
        'source_chunks':chunks,'source_artifacts_verified':verified,'code':code,
        'old_checkpoint_feature_checks':reference_checks,'new_origins':NEW_ORIGINS,
        'original_source_writes':False,'database_opened':False,'raw_bodies_read':False,
        'rule':'fixed selected sources; original end-of-day temporal helper; accepted outcomes; T>s; frozen filing partitions'}
    write_json(path,receipt)
    print(f'New checkpoints complete: {counts}; {reference_checks} old-row checks',flush=True)
    return rows,receipt


def load_checkpoint_rows(cfg=None, *, allow_build=False):
    cfg=load_config() if cfg is None else cfg
    if cfg.get("input_format") == "replication_parquet":
        from ..data.replication import load_replication
        _, rows, receipt = load_replication(cfg)
        return rows, receipt
    new,receipt=load_new_checkpoints(cfg,allow_build=allow_build)
    old=load_landmarks(cfg)
    columns=list(old.columns)
    new=new.reindex(columns=columns).copy()
    # Preserve nullable integer outcome aliases through concatenation and the
    # prediction Parquet roundtrip; object/bool inference otherwise changes
    # metadata dtypes and defeats the strict saved-prediction identity checks.
    for name in columns:
        new[name]=new[name].astype(old[name].dtype)
    rows=pd.concat([old,new],ignore_index=True)
    counts={**{int(k):int(v) for k,v in old.origin_days.value_counts().items()},
        **{int(k):int(v) for k,v in receipt['counts'].items()}}
    _check_landmarks(rows,dict(cfg,expected_landmarks=counts))
    rows = rows.sort_values(['case_id','origin_days'],kind='stable').reset_index(drop=True)
    if cfg.get('cohort_later'):
        from .cohort import attach_availability
        rows = attach_availability(rows, cfg)
    return rows,receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true')
    args=parser.parse_args()
    rows,receipt=load_new_checkpoints(allow_build=args.build)
    print(rows.groupby(['origin_days','court_type']).size().to_string())
