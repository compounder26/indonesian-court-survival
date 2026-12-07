"""Configuration, case partitions and transparent numerical artifact writing."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding="utf-8")


STORAGE_FIELDS = {
    "database", "sample_ids", "output", "output_path", "stage3_output", "freeze_receipt",
    "base_run", "previous_report_run", "notebook_dir", "review_stem", "test_report",
    "pending_adjudications", "feature_comparison_decision", "mapping_additions_receipt",
    "config_path", "config_sha256", "config_file_sha256", "snapshot_database",
    "snapshot_sha256", "scientific_identity_sha256", "original_config_sha256",
    "original_configuration", "extraction_dir", "analysis_dir", "provenance_dir",
    "table_dir", "model_task_dir", "adjudication_source_root", "layout_version",
    "storage_migration", "feature_config", "source_migration", "source_identity_sha256", "scientific_config_sha256", "layout", "rebuild_current_data",
}


def scientific_configuration(config):
    """Separate scientific decisions from storage and implementation identities."""
    value = {k: v for k, v in config.items() if k not in STORAGE_FIELDS}
    if isinstance(value.get("split"), dict):
        value["split"] = {k: v for k, v in value["split"].items() if k != "manifest"}
    for role in ("pending_rules", "population_rules"):
        if isinstance(value.get(role),dict):
            value[role]={key:{k:v for k,v in rule.items() if k!="evidence"} for key,rule in value[role].items()}
    return value


def _study_path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def artifact_path(config_or_root, *parts):
    """Resolve one logical study artifact into the canonical physical layout.

    Small isolated test runs may supply their own output root; they remain
    self-contained and never write into the retained study.
    """
    cfg = config_or_root if isinstance(config_or_root, dict) else {}
    root = Path(cfg.get("output_path", ROOT / cfg.get("output", "outputs"))) if cfg else Path(config_or_root)
    root = root.resolve()
    relative = Path(*parts) if parts else Path()
    if relative.is_absolute():
        return relative
    if root != (ROOT / "outputs").resolve():
        return root / relative
    bits = relative.parts
    if not bits:
        return root
    first, tail = bits[0], bits[1:]
    if first in {"extract", "extracted"}:
        return _study_path(cfg.get("extraction_dir", "data/extracted")).joinpath(*tail)
    if first in {"constructed", "analysis"}:
        return _study_path(cfg.get("analysis_dir", "data/analysis")).joinpath(*tail)
    if first == "input" and tail == ("partition_manifest.parquet",):
        return ROOT / "data/splits/partition_manifest.parquet"
    if first == "input" and tail and Path(tail[-1]).suffix == ".csv":
        return ROOT / "data/adjudications" / tail[-1]
    if first in {"input", "provenance"}:
        return _study_path(cfg.get("provenance_dir", "outputs/provenance")).joinpath(*tail)
    if first in {"numerical", "tables"}:
        return _study_path(cfg.get("table_dir", "outputs/tables")).joinpath(*tail)
    if first in {"executed", "notebooks"}:
        return root.joinpath("notebooks", *tail)
    if first == "model_tasks":
        return _study_path(cfg.get("model_task_dir", "outputs/models/tasks")).joinpath(*tail)
    if first == "qa":
        return root.joinpath("provenance/qa", *tail)
    if first == "dictionary":
        if tail == ("explorer.html",):
            return root / "explorer.html"
        return root.joinpath("tables/dictionary", *tail)
    if len(bits) == 1 and relative.suffix == ".json":
        return root / "provenance" / relative
    if len(bits) == 1 and first == "report_claims.csv":
        return root / "provenance" / relative
    return root / relative




def _path_key(value):
    return os.path.normcase(os.path.normpath(str(value))).replace('\\','/')


from functools import lru_cache


@lru_cache(maxsize=2)
def _storage_path_lookup(filename,identity):
    record=json.loads(Path(filename).read_text(encoding='utf-8'))
    mappings=record.get('path_map',record.get('paths',{}))
    if isinstance(mappings,list):mappings={x.get('from',x.get('old_path')):x.get('to',x.get('new_path')) for x in mappings}
    project=ROOT.parents[2];result={}
    for old,new in mappings.items():
        if isinstance(new,dict):new=new.get('new_path',new.get('to',new.get('path')))
        if not old or not new:continue
        target=Path(new)
        if not target.is_absolute():target=(project/target) if str(new).replace('\\','/').startswith('research/') else ROOT/target
        result[_path_key(old)]=target
        if not Path(old).is_absolute():result[_path_key(project/old)]=target
    return result


def resolve_saved_path(value,config_or_root=None):
    """Resolve old model/table paths through a stat-bound, indexed migration map."""
    cfg=config_or_root if isinstance(config_or_root,dict) else {}
    root=Path(cfg.get('output_path',ROOT/cfg.get('output','outputs'))) if cfg else Path(config_or_root or ROOT/'outputs')
    path=Path(os.path.normpath(str(value)))
    if path.is_file():return path.resolve()
    migration=ROOT/'outputs/provenance/storage-migration.json'
    if migration.is_file():
        stat=migration.stat();lookup=_storage_path_lookup(str(migration),(stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
        target=lookup.get(_path_key(path))
        if target is not None:return target
    if path.is_absolute():
        normal=str(path).replace('\\','/');marker='/outputs/full-study/'
        if marker in normal:
            remainder=normal.split(marker,1)[1].split('/',1)
            if len(remainder)==2:return artifact_path(root,remainder[1])
        return path
    return artifact_path(root,path)


def load_config(path=None):
    path = Path(path or os.environ.get("COURTS_CONFIG", ROOT / "config/study.json")).resolve()
    cfg = json.loads(path.read_text(encoding="utf-8"))
    essential = ["mode", "run_scope", "database", "study_end", "evidence_freeze_utc", "origins_days", "horizons_days", "split", "seed", "resources", "output", "context_features", "process_features", "population_rules", "pending_rules", "models", "support", "metrics"]
    missing = [k for k in essential if cfg.get(k) in (None, "", [])]
    if missing:
        raise ValueError(f"Essential study decisions missing: {missing}")
    if cfg["mode"] != "final":
        raise ValueError("Final-source data must never be relabelled as pilot or synthetic")
    if cfg.get("historical_deployment_simulation"):
        raise ValueError("Historical deployment requires a separately validated fit-date truncation path")
    if cfg["construction"] != "retrospective_date_filtered_unverified":
        raise ValueError("Configuration contradicts the accepted retrospective construction")
    if cfg["study_end"] != "2026-10-14" or cfg["origin_boundary"] != "end_of_jakarta_day":
        raise ValueError("Study end/origin boundary contradicts the accepted protocol")
    if not all(isinstance(s, int) and s > 0 for s in cfg["origins_days"] + cfg["horizons_days"]):
        raise ValueError("Origins and horizons must be positive whole calendar days")
    from court_survival.data.splitting import validate_split_config
    if cfg["split"].get("method") == "stratified_court_type_classification":
        validate_split_config(cfg["split"])
    elif cfg["split"].get("method", "chronological") != "chronological":
        raise ValueError("Unsupported filing partition method")
    features = json.loads((ROOT / "config/features.json").read_text(encoding="utf-8"))
    manifest = features["selected_feature_manifest"]
    scope = features["feature_scope"]
    selected = cfg["context_features"] + cfg["process_features"]
    derived = cfg.get("derived_features", {})
    forbidden = set(scope["outcome_or_audit_not_automatic_predictors"] + scope["forecast_cutoff_not_automatic_predictor"])
    if forbidden.intersection(selected):
        raise ValueError("Outcome/status/cutoff leaked into predictors")
    excluded = set(features.get("predictor_exclusions", {}))
    if excluded.intersection(selected):
        raise ValueError(f"User-excluded predictors: {sorted(excluded.intersection(selected))}")
    calendar = [name for name in selected if name.endswith(("_date", "_month", "_weekday", "_day_of_week", "_year")) and not name.endswith("_to_date")]
    if calendar:
        raise ValueError(f"Calendar labels/raw dates are not predictors: {calendar}")
    for name, rule in derived.items():
        if name != "first_hearing_setting_delay_days" or rule.get("source_concept") != "first_hearing_setting_date" or rule.get("operation") != "elapsed_days_from_registration":
            raise ValueError("Unsupported derived predictor declaration")
    if not set(selected).issubset(set(scope["allowed_source_columns_in_order"]) | set(derived)):
        raise ValueError("Predictors exceed the semantic whitelist")
    if not set(cfg.get("immutable_context_features", [])).issubset(cfg["context_features"]):
        raise ValueError("Immutable-context predictors must be a subset of accepted context_features")
    if cfg.get("predictor_scope_revision") != manifest.get("predictor_scope_revision"):
        raise ValueError("Predictor scope revision must match the accepted selected-feature manifest")
    declared = {"context_features": {item["name"] for item in manifest["context_predictors"]}, "process_features": {item["name"] for item in manifest["dynamic_candidates"]}, "immutable_context_features": set(manifest["immutable_context_predictors"])}
    for role, names in declared.items():
        if not set(cfg.get(role, [])).issubset(names):
            raise ValueError(f"Predictors not declared for {role} in accepted selected-feature manifest")
    cfg["config_path"] = str(path)
    cfg["config_file_sha256"] = sha256(path)
    cfg["output_path"] = str(_study_path(cfg["output"]).resolve())
    if cfg["run_scope"] != "full_study" or cfg.get("stage") != 3:
        raise ValueError("Stage 3 full-study configuration is required")
    original_path = _study_path(cfg.get("original_configuration", "outputs/provenance/original-configuration.json"))
    original = json.loads(original_path.read_text(encoding="utf-8"))
    expected_identity = cfg.get("scientific_config_sha256", cfg.get("original_config_sha256", sha256(original_path)))
    if sha256(original_path) != expected_identity:
        raise ValueError("Historical original configuration bytes changed")
    science = scientific_configuration(cfg)
    original_science = scientific_configuration(original)
    if science != original_science:
        changed = sorted(k for k in set(science) | set(original_science) if science.get(k) != original_science.get(k))
        raise ValueError(f"Scientific configuration differs from retained original: {changed}")
    cfg["config_sha256"] = expected_identity
    cfg["scientific_identity_sha256"] = hashlib.sha256(json.dumps(science, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    freeze_path = _study_path(cfg.get("freeze_receipt", "outputs/provenance/freeze_receipt.json"))
    receipt = json.loads(freeze_path.read_text(encoding="utf-8"))
    snapshot = _study_path(cfg["database"])
    if receipt["status"] != "accepted" or not snapshot.is_file() or snapshot.stat().st_size != receipt["snapshot_bytes"]:
        raise ValueError("Accepted immutable SQLite snapshot unavailable")
    if receipt.get("snapshot_sha256") != "52de60c3335e0d653fdd677a91cc4b4e060a879f447ecc1bfdf89334df5ca48d":
        raise ValueError("Snapshot identity differs from accepted scientific input")
    cfg["snapshot_database"] = str(snapshot.resolve())
    cfg["snapshot_sha256"] = receipt["snapshot_sha256"]
    return cfg


def verify_extract_cache(directory):
    """Hash the small projected cache, never the 33.3 GB source database.

    The initial manifest records acquired typed artifacts, not cryptographic
    certification of the source. Later executions reject changed cached bytes.
    """
    directory = Path(directory)
    files = sorted(directory.glob("*.parquet"))
    if not files:
        return {}
    current = {p.name: sha256(p) for p in files}
    path = directory / "typed_cache_manifest.json"
    if path.exists():
        expected = json.loads(path.read_text(encoding="utf-8"))
        if current != expected["sha256_by_file"]:
            raise ValueError("Typed extract cache changed; re-establish its bounded extraction receipt before execution")
    else:
        write_json(path, {"scope": "small typed bounded extract only", "database_full_hash": None,
                          "extraction_receipt_sha256": sha256(directory / "extraction_receipt.json"), "sha256_by_file": current})
    return current


def case_partitions(cases, cfg):
    """Partition UNIQUE case IDs, before any landmark or period expansion."""
    method = cfg["split"].get("method", "chronological")
    if method == "stratified_court_type_classification":
        from court_survival.data.splitting import lookup_partitions
        return lookup_partitions(cases, cfg)
    if method != "chronological":
        raise ValueError("Unsupported filing partition method")
    if cases.case_id.duplicated().any():
        raise ValueError("case_id is not unique before splitting")
    dates = pd.to_datetime(cases.registration_date, errors="coerce")
    if dates.isna().any():
        raise ValueError("Invalid registration date before split")
    split = cfg["split"]
    result = cases[["case_id"]].copy()
    result["partition"] = np.select(
        [dates <= pd.Timestamp(split["train_end"]), dates <= pd.Timestamp(split["tune_end"]), dates <= pd.Timestamp(split["test_end"])],
        ["train", "tune", "test"], default="outside")
    return result










def numerical_output(cfg, name, frame, description):
    """Save table plus hash/meaning; development artifacts never become paper results."""
    directory = artifact_path(cfg, "numerical")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    frame.to_csv(path, index=False)
    write_json(directory / f"{name}.json", {
        "schema_version": 1, "stage": cfg.get('stage', 2), "scope": cfg["run_scope"], "input_mode": cfg["mode"],
        "final_findings": cfg['run_scope'] == 'full_study', "description": description, "file": path.name,
        "rows": len(frame), "columns": list(frame.columns), "sha256": sha256(path),
        "config_sha256": cfg["config_sha256"], "lock_sha256": sha256(ROOT / "requirements.lock")})
    return path


def configure_environment():
    """Keep runtime files here and prevent nested numerical thread pools."""
    locations = {
        "TMP": "tmp", "TEMP": "tmp", "TMPDIR": "tmp",
        "MPLCONFIGDIR": "matplotlib", "JUPYTER_CONFIG_DIR": "jupyter",
        "JUPYTER_DATA_DIR": "jupyter/data", "JUPYTER_RUNTIME_DIR": "jupyter/runtime",
        "IPYTHONDIR": "ipython", "XDG_CACHE_HOME": "cache",
    }
    for name, relative in locations.items():
        path = ROOT / ".cache" / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"



def load_pooled_config():
    cfg = json.loads((ROOT / "config/revised.json").read_text(encoding="utf-8"))
    cfg["_study_root"] = str(ROOT)
    cfg["_source_root"] = str((ROOT / cfg["source_study"]).resolve())
    return cfg

