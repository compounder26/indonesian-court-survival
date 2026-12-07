import json
from pathlib import Path

import pytest

from court_survival.runtime import ROOT, sha256


@pytest.mark.parametrize('damage', ['input', 'output', 'renderer'])
def test_verified_dictionary_reuses_only_matching_producer_inputs_and_outputs(tmp_path, damage):
    from court_survival.presentation.notebooks import load_verified_dictionary
    out = tmp_path/'outputs'
    directory = out/'dictionary'
    directory.mkdir(parents=True)
    source = out/'extract/0000/cases.parquet'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'original typed projection')
    construction = out/'construction_receipt.json'
    construction.write_text(json.dumps({'status':'passed','chunks':[{'hashes':{'extract/0000/cases.parquet':sha256(source)}}]}))
    extension = out/'extension_receipt.json'
    extension.write_text('{}')
    outputs = {}
    for name in ['dictionary.json','dictionary.md','explorer.html']:
        path = directory/name
        path.write_text('{}')
        outputs[name] = {'sha256':sha256(path)}
    manifest = dict(provenance={'config_sha256':'fixture'},
        code_sha256={name:sha256(ROOT/'code/court_survival'/name) for name in ['presentation/dictionary.py','presentation/fields.py']},
        construction_receipt_sha256=sha256(construction), extension_receipt_sha256=sha256(extension),
        projected_inputs=[{'path':str(source)}], outputs=outputs)
    (directory/'stats_manifest.json').write_text(json.dumps(manifest))
    explorer_receipt = directory/'cohort_explorer_receipt.json'
    explorer = dict(status='passed', code_sha256=sha256(ROOT/'code/court_survival/presentation/explorer.py'),
        construction_receipt_sha256=sha256(construction), dictionary_sha256=sha256(directory/'dictionary.json'),
        explorer_sha256=sha256(directory/'explorer.html'))
    explorer_receipt.write_text(json.dumps(explorer))
    cfg = {'output_path':str(out),'config_sha256':'fixture'}
    assert load_verified_dictionary(out,cfg,require_explorer=True) == directory
    if damage == 'input': source.write_bytes(b'changed typed projection')
    elif damage == 'output': (directory/'dictionary.json').write_text('{"changed":true}')
    else:
        explorer['code_sha256'] = 'old renderer'
        explorer_receipt.write_text(json.dumps(explorer))
    with pytest.raises(ValueError, match='changed'):
        load_verified_dictionary(out,cfg,require_explorer=True)
