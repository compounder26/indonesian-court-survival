"""Single-reader, partitioned stage-3 projection and construction; no raw bodies."""
from court_survival.runtime import artifact_path
from pathlib import Path
from datetime import datetime, timezone
import json, sqlite3, time, gc
import numpy as np
import pandas as pd
import psutil
from court_survival.runtime import ROOT, write_json, sha256, case_partitions, numerical_output
from court_survival.data.construction import COLUMNS, prepare_outcomes, reconstruct_landmarks, source_manifest
from court_survival.features.temporal import as_instant

def load_constructed(run_dir, name, columns=None):
    files=sorted(artifact_path(run_dir,'constructed').glob('*/'+name+'.parquet'))
    if not files: raise FileNotFoundError(name)
    return pd.concat([pd.read_parquet(p,columns=columns) for p in files],ignore_index=True)

def extract_and_construct(cfg, limit_chunks=None):
    out=Path(cfg['output_path']); raw=artifact_path(out, 'extract'); derived=artifact_path(out, 'constructed')
    raw.mkdir(parents=True,exist_ok=True); derived.mkdir(parents=True,exist_ok=True)
    receipt_path=artifact_path(out, 'construction_receipt.json')
    code_hashes={name:sha256(ROOT/'code/court_survival'/name) for name in ('data/pipeline.py','data/construction.py','features/temporal.py','runtime.py')}
    started=time.monotonic(); freeze=as_instant(cfg['evidence_freeze_utc'])
    db=sqlite3.connect(Path(cfg['snapshot_database']).as_uri()+'?mode=ro&immutable=1',uri=True,timeout=5)
    db.row_factory=sqlite3.Row; db.execute('PRAGMA query_only=ON'); db.execute('PRAGMA cache_size=-32768')
    from court_survival.data.cohort import traffic_mask,assert_traffic_free
    from court_survival.data.partition import freeze_partition_manifest
    from court_survival.data.splitting import load_frozen_manifest,metadata_sha256
    from court_survival.data.adjudication import reviewed_additions,apply_pending_adjudications
    metadata=pd.read_sql_query('SELECT case_id,court_type,court_name,case_classification FROM cases_clean ORDER BY case_id',db)
    metadata=metadata.loc[~traffic_mask(metadata.case_classification)].reset_index(drop=True)
    assert_traffic_free(metadata)
    if len(metadata)!=cfg['expected_case_count'] or not metadata.case_id.is_unique:raise ValueError('Current retained metadata inventory differs')
    manifest_path=Path(cfg['split']['manifest'])
    if not manifest_path.is_absolute():manifest_path=artifact_path(cfg,manifest_path)
    if manifest_path.exists():
        existing=load_frozen_manifest(cfg)
        if set(existing.case_id)!=set(metadata.case_id):raise ValueError('Current source inventory differs from frozen allocation')
    else:
        freeze_partition_manifest(cfg,metadata,dict(snapshot_sha256=cfg['snapshot_sha256'],method='direct_current_preparation'))
    additions=reviewed_additions(cfg);applied=[];observations=[]
    receipt={'status':'running','started_utc':datetime.now(timezone.utc).isoformat(),'snapshot_sha256':cfg['snapshot_sha256'],
       'config_sha256':cfg['config_sha256'],'code_hashes':code_hashes,'scope':'all keyed cases; selected narrow columns and typed process evidence',
       'full_integrity_rescan':False,'raw_bodies_read':False,'chunks':[],'peak_rss_bytes':0}
    last=''; chunk_index=0
    try:
        while True:
            if time.monotonic()-started>cfg['resources']['extraction_total_seconds']:raise TimeoutError('Full analytical projection total budget')
            db.set_progress_handler(lambda:time.monotonic()-started>cfg['resources']['extraction_total_seconds'],10000)
            ids=metadata.case_id.iloc[chunk_index*cfg['resources']['chunk_cases']:(chunk_index+1)*cfg['resources']['chunk_cases']].tolist()
            db.set_progress_handler(None,0)
            if not ids:break
            label=f'{chunk_index:04d}'; chunk=raw/label; dest=derived/label
            chunk.mkdir(exist_ok=True); dest.mkdir(exist_ok=True)
            chunk_receipt_path=dest/'receipt.json'
            if chunk_receipt_path.exists() and not cfg.get('rebuild_current_data',False):
                saved=json.loads(chunk_receipt_path.read_text())
                if saved['config_sha256']!=cfg['config_sha256'] or saved['snapshot_sha256']!=cfg['snapshot_sha256'] or saved.get('code_hashes')!=code_hashes:raise ValueError('Chunk config/freeze/code changed')
                for rel,digest in saved['hashes'].items():
                    if sha256(ROOT/rel)!=digest:raise ValueError('Changed chunk artifact '+rel)
                receipt['chunks'].append(saved);last=ids[-1];chunk_index+=1
                if limit_chunks and chunk_index>=limit_chunks:break
                continue
            cstart=time.monotonic(); queries=[]; tables={}; excluded={}
            for table,names in COLUMNS.items():
                sql='SELECT '+','.join('"'+n+'"' for n in names)+' FROM "'+table+'" WHERE case_id IN ('+','.join('?' for _ in ids)+')'
                plans=[dict(r) for r in db.execute('EXPLAIN QUERY PLAN '+sql,ids)]
                if any('SCAN ' in p['detail'].upper() for p in plans):raise RuntimeError('Unexpected full table scan '+table)
                qstart=time.monotonic(); deadline=qstart+cfg['resources']['query_seconds']
                db.set_progress_handler(lambda:time.monotonic()>deadline,1000)
                rows=[dict(r) for r in db.execute(sql,ids)]; db.set_progress_handler(None,0)
                if len(rows)>cfg['resources']['max_chunk_table_rows']:raise MemoryError('Per-chunk row budget '+table)
                if 'observed_at' in names:
                    valid=[r for r in rows if not as_instant(r['observed_at']) or as_instant(r['observed_at'])<=freeze]
                    excluded[table]=len(rows)-len(valid);rows=valid
                frame=pd.DataFrame(rows,columns=names)
                if table=='cases_clean':
                    frame['casewide_evidence_under_freeze']=[bool(as_instant(r.get('detail_observed_utc')) and as_instant(r['detail_observed_utc'])<=freeze) for r in rows]
                frame.to_parquet(chunk/(table+'.parquet'),index=False,compression='zstd');tables[table]=frame
                queries.append({'table':table,'rows':len(frame),'seconds':round(time.monotonic()-qstart,3),'explain':plans})
            assert set(tables['cases_clean'].case_id)==set(ids)
            assert not tables['cases_clean'].case_id.duplicated().any() and not tables['cases'].case_id.duplicated().any()
            for table in COLUMNS:
                if not set(tables[table].case_id).issubset(ids):raise ValueError('Foreign case identity '+table)
                key='row_id' if 'row_id' in tables[table] else 'source_id' if table=='source_status' else None
                if key and tables[table][key].duplicated().any():raise ValueError('Duplicate primary row identity '+table)
            outcomes,candidates,pending=prepare_outcomes(tables,study_end=cfg['study_end'],pending_rules=cfg['pending_rules'],population_rules=cfg['population_rules'])
            outcomes['event']=outcomes.event_observed
            outcomes=outcomes.merge(tables['cases_clean'][['case_id','branch','court_class','province']],on='case_id',validate='one_to_one')
            outcomes['outcome_state']=np.where(outcomes.outcome_eligible,np.where(outcomes.event.fillna(-1).eq(1),'observed_event','justified_censor'),'unknown_or_conflicting')
            outcomes=outcomes.merge(case_partitions(tables['cases_clean'],cfg),on='case_id',validate='one_to_one')
            outcomes,pending,changed,seen=apply_pending_adjudications(outcomes,pending,additions,cfg)
            applied.extend(changed);observations.extend(seen)
            landmarks=reconstruct_landmarks(tables,outcomes,origins=cfg['origins_days'],study_end=cfg['study_end'],
                evidence_freeze_utc=cfg['evidence_freeze_utc'],require_model_eligible=True)
            landmarks['event']=landmarks.residual_event_observed;landmarks['residual_days']=landmarks.residual_duration_days
            landmarks['panel_status']=landmarks.get('earliest_roster_status')
            landmarks['extension_feature_quality']=landmarks.feature_quality
            landmarks['selected_process_features_observed']=landmarks[cfg['process_features']].notna().sum(axis=1)
            outputs={'outcomes':outcomes,'endpoint_candidates':candidates,'pending_evidence':pending,
                     'landmarks_all':landmarks,'landmarks':landmarks[landmarks.landmark_eligible].copy(),
                     'source_manifest':source_manifest(tables,evidence_freeze_utc=cfg['evidence_freeze_utc'])}
            for name,frame in outputs.items():frame.to_parquet(dest/(name+'.parquet'),index=False,compression='zstd')
            rss=psutil.Process().memory_info().rss
            receipt['peak_rss_bytes']=max(receipt['peak_rss_bytes'],rss)
            cr={'chunk':label,'case_count':len(ids),'first_id':ids[0],'last_id':ids[-1],
                'snapshot_sha256':cfg['snapshot_sha256'],'config_sha256':cfg['config_sha256'],'code_hashes':code_hashes,
                'after_freeze_excluded':excluded,'queries':queries,'seconds':round(time.monotonic()-cstart,3),
                'rows':{k:len(f) for k,f in outputs.items()},'rss_bytes':rss,
                'hashes':{p.relative_to(ROOT).as_posix():sha256(p) for p in sorted([*chunk.glob('*.parquet'),*dest.glob('*.parquet')])}}
            write_json(chunk_receipt_path,cr);receipt['chunks'].append(cr)
            print(f"Chunk {label}: {len(ids)} cases, {len(outputs['landmarks'])} eligible origins, {cr['seconds']} s, RSS {rss/1024**3:.2f} GiB",flush=True)
            if rss>cfg['resources']['max_rss_gib']*1024**3:raise MemoryError('Construction exceeded RSS ceiling')
            last=ids[-1];chunk_index+=1
            del tables,outputs,outcomes,candidates,pending,landmarks;gc.collect()
            if limit_chunks and chunk_index>=limit_chunks:break
        if not limit_chunks and len(applied)!=len(additions):raise ValueError('Current preparation did not apply exactly the approved pending cases')
        artifact_path(cfg,'input').mkdir(parents=True,exist_ok=True)
        pd.DataFrame(applied).to_csv(artifact_path(cfg,'input/applied_pending_adjudications.csv'),index=False)
        pd.DataFrame(observations).to_csv(artifact_path(cfg,'input/applied_listing_observations.csv'),index=False)
        if cfg.get('rebuild_current_data') and not limit_chunks:
            import shutil
            keep={record['chunk'] for record in receipt['chunks']}
            for directory in (raw,derived):
                for obsolete in directory.iterdir():
                    if obsolete.is_dir() and obsolete.name.isdigit() and obsolete.name not in keep:
                        if not obsolete.resolve().is_relative_to(directory.resolve()):raise ValueError('Chunk cleanup target escaped current data')
                        shutil.rmtree(obsolete)
        receipt['previous_run_dependencies']=False
        receipt['method']='Direct accepted snapshot, traffic rule, frozen filing allocation, shared temporal features, approved keyed pending decisions'
        receipt['case_count']=sum(c['case_count'] for c in receipt['chunks'])
        receipt['status']='pilot_passed' if limit_chunks else 'passed'
        if not limit_chunks and receipt['case_count']!=cfg['expected_case_count']:raise ValueError('Case count differs from merge receipt')
    except Exception as exc:
        receipt.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        db.close();receipt.update(seconds=round(time.monotonic()-started,3),finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(receipt_path,receipt)
    return receipt

def audit_full_construction(cfg):
    out=Path(cfg['output_path']);groups={}; quality=[]; source=[]; endpoints=[]; pending=[]; support=[]; flows=[]
    for chunk in sorted((artifact_path(out, 'constructed')).iterdir()):
        if not (chunk/'receipt.json').exists():continue
        raw=artifact_path(out, 'extract')/chunk.name
        cases=pd.read_parquet(raw/'cases_clean.parquet')
        outcomes=pd.read_parquet(chunk/'outcomes.parquet')
        lm=pd.read_parquet(chunk/'landmarks_all.parquet')
        for name,frame,dims in [
           ('population_inventory',cases,['court_type','court_level','case_number_category','case_classification','registration_month']),
           ('geography',cases,['court_type','province','court_name']),
           ('cohort_flow',outcomes,['court_type','court_level','outcome_state','model_eligible','exclusion_reason','pooling_exclusion_reason']),
           ('endpoint_resolution',outcomes,['court_type','endpoint_resolution','outcome_state']),
           ('observation_basis',outcomes,['court_type','observation_basis','outcome_state']),
           ('filing_period_flow',outcomes,['court_type','registration_month','outcome_state','model_eligible']),
           ('landmark_flow',lm,['court_type','population_group','origin_days','partition','landmark_eligible','landmark_exclusion_reason'])]:
            counts=frame.groupby(dims,dropna=False).size().rename('n').reset_index();groups.setdefault(name,[]).append(counts)
        valid=lm[lm.landmark_eligible]
        for (pop,s,part,month),g in valid.groupby(['population_group','origin_days','partition','registration_month'],dropna=False):
            for h in cfg['horizons_days']:
                support.append(dict(population_group=pop,origin_days=s,partition=part,registration_month=month,horizon_days=h,n=len(g),events=int((g.event.eq(1)&g.residual_days.le(h)).sum()),controls=int(g.residual_days.gt(h).sum()),censored_before_or_at_h=int((g.event.eq(0)&g.residual_days.le(h)).sum())))
        manifest=pd.read_parquet(chunk/'source_manifest.parquet')
        source.append(manifest.groupby(['kind','selection_status','typed_content_changed'],dropna=False).size().rename('n').reset_index())
        for f in cfg['process_features']:
            for (ct,s),g in valid.groupby(['court_type','origin_days']):quality.append(dict(court_type=ct,origin_days=s,feature=f,n=len(g),unknown=int(g[f].isna().sum()),observed_zero=int(g[f].eq(0).sum())))
        endpoints.append({'chunk':chunk.name,'cases':len(cases),'events':int(outcomes.event.eq(1).sum()),'censors':int(outcomes.event.eq(0).sum()),'unknown':int(outcomes.event.isna().sum()),
                         'model_eligible':int(outcomes.model_eligible.sum()),'zero_day_events':int(outcomes.zero_day_event.sum()),
                         'registration_min':str(cases.registration_date.min()),'registration_max':str(cases.registration_date.max()),
                         'origin_rows':len(valid)})
    def combine(parts,dims):return pd.concat(parts).groupby(dims,dropna=False)['n'].sum().reset_index()
    for name,parts in groups.items():
        frame=pd.concat(parts);dims=[c for c in frame if c!='n'];numerical_output(cfg,name,combine(parts,dims),'Full accepted freeze counts; eligibility and unknown states preserved')
    numerical_output(cfg,'source_selection',combine(source,['kind','selection_status','typed_content_changed']),'Fixed-version selection and content changes, all cases')
    q=pd.DataFrame(quality).groupby(['court_type','origin_days','feature'])[['n','unknown','observed_zero']].sum().reset_index()
    numerical_output(cfg,'selected_feature_coverage',q,'Eligible case-origins; missing and observed zero remain distinct')
    s=pd.DataFrame(support).groupby(['population_group','origin_days','partition','registration_month','horizon_days'],dropna=False)[['n','events','controls','censored_before_or_at_h']].sum().reset_index()
    numerical_output(cfg,'preperformance_support',s,'Preperformance eligibility and outcome-support counts by fixed filing partition and registration month; outcomes do not select allocation')
    summary=pd.DataFrame(endpoints);numerical_output(cfg,'construction_chunks',summary,'Full per-chunk construction denominators and filing bounds')
    write_json(artifact_path(out, 'preflight_receipt.json'),{'status':'complete_before_model_performance','cases':int(summary.cases.sum()),'events':int(summary.events.sum()),'censors':int(summary.censors.sum()),'unknown':int(summary.unknown.sum()),'model_eligible':int(summary.model_eligible.sum()),'zero_day_events':int(summary.zero_day_events.sum()),'eligible_origins':int(summary.origin_rows.sum()),'registration_min':summary.registration_min.min(),'registration_max':summary.registration_max.max(),'config_sha256':cfg['config_sha256'],'support_sha256':sha256(artifact_path(out, 'numerical/preperformance_support.csv'))})
    return s


def prepare_current(cfg,*,rebuild=False):
    """Validate retained current data, or explicitly rebuild the one current data tree."""
    path=artifact_path(cfg,'construction_receipt.json')
    if path.is_file() and not rebuild:
        from court_survival.data.adjudication import verify_current_adjudications
        result=verify_current_adjudications(cfg)
        result['preparation']='retained_current_data_verified'
        return result
    current=dict(cfg,rebuild_current_data=True)
    result=extract_and_construct(current)
    write_json(artifact_path(cfg,'extension_receipt.json'),dict(status='passed',context_features=cfg['context_features'],process_features=cfg['process_features'],current_direct_construction=True))
    return result
