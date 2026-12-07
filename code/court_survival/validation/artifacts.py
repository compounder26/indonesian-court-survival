"""Read-only verification of the one current study and honest migration evidence."""
from datetime import datetime, timezone
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from urllib.parse import unquote

from court_survival.runtime import ROOT, artifact_path, sha256, load_config


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        for name in ("href", "src"):
            value = attrs.get(name)
            if value and not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value):
                self.links.append(value)


def check_page_links(page):
    """Check each unique local target once while counting every occurrence."""
    parser=_Links();parser.feed(page.read_text(encoding="utf-8"))
    targets,errors={},[]
    for href in parser.links:
        name=unquote(href.split("#",1)[0].split("?",1)[0])
        if name:
            if name not in targets:targets[name]=(page.parent/name).exists()
            if not targets[name]:errors.append("Broken local link in "+page.name+": "+href)
    return len(parser.links),errors


def current_manifest_files():
    """Inventory current producer/reading artifacts without fitted-data copies."""
    migration=ROOT/"outputs/provenance/storage-migration.json"
    scientific=set(json.loads(migration.read_text(encoding="utf-8")).get("scientific_artifacts",{})) if migration.is_file() else set()
    for directory in (ROOT/"code", ROOT/"tests", ROOT/"notebooks", ROOT/"config", ROOT/"protocol", ROOT/"references", ROOT/"manuscript", ROOT/"outputs"):
        for path in directory.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                if path.name not in {"current-manifest.json", "storage-migration.json"} and path.relative_to(ROOT).as_posix() not in scientific:
                    yield path
    consolidation=ROOT/"outputs/provenance/consolidation.json"
    if consolidation.is_file():
        record=json.loads(consolidation.read_text(encoding="utf-8"))
        for relative in record.get("auxiliary_artifacts",{}):
            path=(ROOT/relative).resolve()
            if not path.is_relative_to(ROOT):
                raise ValueError("Consolidation artifact leaves the study root")
            yield path
    yield ROOT/"run.py"
    yield ROOT/"requirements.lock"


def write_current_manifest(cfg=None):
    """Explicit migration/finalization operation; never called by verification.

    This records a current producer/storage identity. It does not certify a new
    preperformance decision, refit, numerical reproduction, or reviewer clearance.
    """
    cfg = cfg or load_config()
    record = dict(schema_version=1, recorded_utc=datetime.now(timezone.utc).isoformat(),
                  scope="Current storage and source manifest after authorized consolidation; original scientific execution evidence remains historical",
                  original_config_sha256=cfg["config_sha256"], scientific_identity_sha256=cfg["scientific_identity_sha256"],
                  current_config_file_sha256=cfg["config_file_sha256"],
                  new_model_execution=False, new_preperformance_freeze=False,
                  files={p.relative_to(ROOT).as_posix():sha256(p) for p in sorted(set(current_manifest_files()))})
    target = artifact_path(cfg,"current-manifest.json")
    target.write_text(json.dumps(record,indent=2)+"\n",encoding="utf-8")
    return record


def verify_current(cfg=None, *, hash_database=False, check_claims=True, check_adjudications=True):
    cfg = cfg or load_config()
    errors, checked = [], 0
    migration_path = artifact_path(cfg,"storage-migration.json")
    migration = json.loads(migration_path.read_text(encoding="utf-8"))
    if migration.get("original_scientific_config_sha256") != cfg["config_sha256"]:
        errors.append("Storage migration does not bind the retained original configuration")
    for relative, expected in migration.get("scientific_artifacts",{}).items():
        path = ROOT/relative
        if not path.is_file() or sha256(path)!=expected:
            errors.append("Scientific artifact missing or changed: "+relative)
        checked += 1
    manifest_path = artifact_path(cfg,"current-manifest.json")
    source_files = 0
    if not manifest_path.is_file():
        errors.append("Current source/storage manifest has not been finalized")
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("scientific_identity_sha256") != cfg["scientific_identity_sha256"]:
            errors.append("Current source manifest scientific identity differs")
        for relative,expected in manifest["files"].items():
            path=ROOT/relative
            if not path.is_file() or sha256(path)!=expected:
                errors.append("Current artifact missing or changed: "+relative)
            source_files+=1
    database = Path(cfg["snapshot_database"])
    if database.stat().st_size!=migration.get("input_bytes"):
        errors.append("Canonical input size differs from storage migration")
    if hash_database and sha256(database)!=cfg["snapshot_sha256"]:
        errors.append("Canonical input hash differs from accepted scientific snapshot")
    pages = [Path(cfg["output_path"])/"report.html",Path(cfg["output_path"])/"explorer.html",
             *artifact_path(cfg,"executed").glob("*.html")]
    local_links = 0
    for page in pages:
        if not page.is_file():
            errors.append("Reading artifact missing: "+str(page));continue
        count,problems=check_page_links(page)
        local_links+=count;errors.extend(problems)
    claim_summary = None
    if check_claims:
        from court_survival.validation.claims import verify_report_claims
        receipt=verify_report_claims(cfg["output_path"],cfg["config_path"],write_receipt=False)
        claim_summary={k:receipt[k] for k in ("status","registered_claims","value_verified_claims","source_hashes_checked")}
        if receipt["status"]!="passed":
            errors.extend("Numeric claim: "+str(x) for x in [*receipt["problems"],*receipt["unresolved"]])
    adjudications=None
    if check_adjudications:
        from court_survival.data.adjudication import verify_current_adjudications
        try:adjudications=verify_current_adjudications(cfg)
        except Exception as exc:errors.append("Current adjudication check: "+str(exc))
    return dict(status="passed" if not errors else "failed",scientific_artifacts_checked=checked,
                current_artifacts_checked=source_files,local_links_checked=local_links,claim_summary=claim_summary,
                adjudications=adjudications,database_hash_recomputed=hash_database,errors=errors,
                read_only=True,previous_study_versions_read=False,new_preperformance_freeze=False)
