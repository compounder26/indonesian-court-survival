"""Navigation shared by the three retained study reading artifacts."""
import re
import html
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit

PAGES = (
    ('explorer.html', 'Feature and cohort explorer'),
    ('feature_availability.html', 'Training feature availability'),
    ('model_results_expanded.html', 'Expanded pooled results'),
)


def refresh_dictionary_reading_link(run_dir):
    """Resolve the generated guide's explorer link after canonical relocation."""
    import json
    from court_survival.runtime import artifact_path, sha256
    directory = artifact_path(run_dir, 'dictionary')
    target = artifact_path(run_dir, 'dictionary/explorer.html')
    relative = os.path.relpath(target, directory).replace('\\', '/')
    guide = directory/'dictionary.md'
    current = guide.read_text('utf-8')
    updated = current.replace('[explorer.html](explorer.html)', f'[explorer.html]({relative})')
    if updated != current:
        guide.write_text(updated, encoding='utf-8')
        path = directory/'stats_manifest.json'
        manifest = json.loads(path.read_text('utf-8'))
        manifest['outputs']['dictionary.md'] = dict(bytes=guide.stat().st_size, sha256=sha256(guide))
        manifest['reading_link_rendering'] = dict(producer_sha256=sha256(Path(__file__)),
                                                 explorer_target=relative)
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return guide


def add_reading_navigation(document, page):
    if 'id="study-reading-navigation"' in document:
        return document
    items = ' · '.join(
        f'<a href="{name}"'+(' aria-current="page"' if name == page else '')+f'>{label}</a>'
        for name, label in PAGES)
    scopes = {
        'explorer.html': 'Recorded features and preparation cohort. Pooled models use PA/PN/MS and retain eligible unknown stage predictors.',
        'feature_availability.html': 'Retained training cases · recorded-date missingness · days 5–60.',
        'model_results_expanded.html': 'Retained-cohort pooled experiment · checkpoints 0, 15, 30, 45 and 60.',
    }
    navigation = ('<style id="study-reading-layout">.table-grid>div{min-width:0}</style>'
        '<nav id="study-reading-navigation" aria-label="Study reading pages" '
        'style="position:relative;padding:12px 16px;background:#f1f5f9;color:#172033;'
        'font:14px/1.6 system-ui,sans-serif;border-bottom:1px solid #cbd5e1">'
        +items+'<div>'+scopes[page]+'</div></nav>')
    updated, count = re.subn(r'(<body\b[^>]*>)', lambda m: m.group(1)+navigation, document, count=1, flags=re.I)
    if count:
        return updated
    # The explorer uses legal HTML with an implicit body element.
    updated, count = re.subn(r'(?=<(?:header|main)\b)', lambda m: navigation, document, count=1, flags=re.I)
    return updated if count else document+navigation


def relocate_notebook_links(document, notebook, preview):
    """Resolve old saved-display URLs without changing saved notebook outputs."""
    from court_survival.runtime import ROOT, resolve_saved_path
    document = re.sub(r'id="([^"\n]+)"', lambda match: 'id="'+html.escape(unquote(match[1]), quote=True)+'"', document)

    def relocate(match):
        url = urlsplit(html.unescape(match[1]))
        if url.scheme and url.scheme != 'file':
            return match[0]
        if not url.path:
            return match[0]
        if url.scheme == 'file':
            path = unquote(url.path)
            if re.match(r'^/[A-Za-z]:', path):
                path = path[1:]
            target = Path(path)
        elif url.netloc or url.path.startswith('/'):
            return match[0]
        else:
            target = (notebook.parent/unquote(url.path)).resolve()
        fragment = unquote(url.fragment)
        if target.is_relative_to(ROOT/'code/outputs'):
            target = ROOT/'outputs'/target.relative_to(ROOT/'code/outputs')
        target = resolve_saved_path(target)
        if target.suffix == '.ipynb' and target.parent == ROOT/'code/notebooks':
            target = preview.parent/(target.stem+'.html')
        relative = os.path.relpath(target, preview.parent).replace('\\', '/')
        if fragment:
            relative += '#'+fragment
        return 'href="'+html.escape(relative, quote=True)+'"'

    return re.sub(r'href="([^"\n]+)"', relocate, document)
