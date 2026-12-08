"""Export the authored notebooks using their saved outputs."""
from pathlib import Path
import nbformat
from nbconvert import HTMLExporter

from court_survival.runtime import ROOT
from .navigation import relocate_notebook_links


def load_verified_dictionary(run_dir, cfg, *, require_explorer=False):
    """Reuse a completed scan only after checking producer, input and output bytes.

    This lets a later plotting failure resume without profiling unchanged typed
    rows again. A historical passed status or matching file stamps is insufficient.
    """
    import json
    from court_survival.runtime import artifact_path, sha256
    run = Path(run_dir).resolve()
    directory = artifact_path(run, 'dictionary')
    manifest = json.loads((directory/'stats_manifest.json').read_text('utf-8'))
    code = {name:sha256(ROOT/'code/court_survival'/name)
            for name in ('presentation/dictionary.py','presentation/fields.py')}
    if (manifest.get('code_sha256') != code
            or manifest.get('provenance',{}).get('config_sha256') != cfg['config_sha256']):
        raise ValueError('Dictionary producer or configuration changed')
    construction_path = artifact_path(run, 'construction_receipt.json')
    extension_path = artifact_path(run, 'extension_receipt.json')
    if (manifest.get('construction_receipt_sha256') != sha256(construction_path)
            or manifest.get('extension_receipt_sha256') != sha256(extension_path)):
        raise ValueError('Dictionary construction/extension changed')
    construction = json.loads(construction_path.read_text('utf-8'))
    if construction.get('status') != 'passed':
        raise ValueError('Dictionary requires passed frozen construction')
    bindings = {artifact_path(run, relative).resolve():digest for chunk in construction['chunks']
                for relative,digest in chunk['hashes'].items()}
    study = Path(cfg.get('_source_root',run.parent)).resolve()
    sources = {Path(item['path']).resolve() for item in manifest.get('projected_inputs',[])}
    if not sources:
        raise ValueError('Dictionary lacks frozen projected-input bindings')
    for path in sources:
        if not path.is_relative_to(study) or path not in bindings or not path.is_file() or sha256(path) != bindings[path]:
            raise ValueError(f'Dictionary input changed: {path}')
    for name in ('dictionary.json','dictionary.md','explorer.html'):
        path = artifact_path(run, 'dictionary/'+name)
        expected = manifest.get('outputs',{}).get(name,{}).get('sha256')
        if not expected or not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Dictionary output changed: {name}')
    if require_explorer:
        explorer = json.loads((directory/'cohort_explorer_receipt.json').read_text('utf-8'))
        if (explorer.get('status') != 'passed'
                or explorer.get('code_sha256') != sha256(ROOT/'code/court_survival/presentation/explorer.py')
                or explorer.get('construction_receipt_sha256') != sha256(construction_path)
                or explorer.get('dictionary_sha256') != sha256(directory/'dictionary.json')
                or explorer.get('explorer_sha256') != sha256(artifact_path(run,'dictionary/explorer.html'))):
            raise ValueError('Cohort explorer producer or output changed')
    return directory


def build_previews():
    output = ROOT/'outputs/notebooks'
    output.mkdir(parents=True, exist_ok=True)
    notebooks = [ROOT/'code/notebooks'/name for name in (
        '00_inputs_and_cohort.ipynb','01_dictionary_and_eda.ipynb',
        '02_survival_analysis.ipynb','03_feature_availability.ipynb',
        '04_cox_ph_assumptions.ipynb','05_parametric_survival.ipynb')]
    for path in notebooks:
        book = nbformat.read(path, as_version=4)
        for cell in book.cells:
            if cell.cell_type == 'code':
                compile(cell.source, str(path), 'exec')
        preview = output/(path.stem+'.html')
        document, _ = HTMLExporter().from_notebook_node(book)
        preview.write_text(relocate_notebook_links(document, path, preview), encoding='utf-8')
    links = ''.join(f'<li><a href="{p.stem}.html">{p.stem}</a></li>' for p in notebooks)
    document = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Study notebooks</title></head>'
        f'<body><h1>{len(notebooks)} study notebooks</h1><p>Preparation, EDA, retained-cohort survival analysis and pooled results, feature availability, Cox proportional-hazards assumptions, and exploratory parametric survival comparison.</p>'
        '<p><a href="../model_results_expanded.html">Retained-cohort pooled results</a> · '
        '<a href="../feature_availability.html">Retained training availability</a></p><ul>'+links+'</ul></body></html>')
    (output/'index.html').write_text(document, encoding='utf-8')
    return output/'index.html'
