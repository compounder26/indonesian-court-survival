import ast
from pathlib import Path

import nbformat


STUDY = Path(__file__).resolve().parents[1]
AUTHORED = [
    '00_inputs_and_cohort', '01_dictionary_and_eda', '02_survival_analysis',
    '03_feature_availability', '04_cox_ph_assumptions', '05_parametric_survival',
]


def test_previews_include_assumptions_and_exclude_unapproved_copies(tmp_path,monkeypatch):
    from court_survival.presentation import notebooks
    directory=tmp_path/'code/notebooks'
    directory.mkdir(parents=True)
    (tmp_path/'outputs').mkdir()
    names=AUTHORED
    for name in names:
        nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('value=1')]),directory/f'{name}.ipynb')
    nbformat.write(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('invalid python')]),directory/'02_survival_analysis copy.ipynb')
    monkeypatch.setattr(notebooks,'ROOT',tmp_path)
    index=notebooks.build_previews()
    document = index.read_text('utf8')
    assert '6 study notebooks' in document
    assert '04_cox_ph_assumptions.html' in document
    assert '05_parametric_survival.html' in document
    assert {p.stem for p in index.parent.glob('*.html')}==set(names+['index'])


def notebook_trees(name):
    notebook = nbformat.read(STUDY/'code/notebooks'/f'{name}.ipynb', as_version=4)
    return notebook, [ast.parse(cell.source) for cell in notebook.cells if cell.cell_type == 'code']


def test_main_analysis_no_longer_executes_relocated_ph_diagnostics():
    _, trees = notebook_trees('02_survival_analysis')
    calls = [node.func.id for tree in trees for node in ast.walk(tree)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
    assert 'notebook_permutation_importance' in calls
    assert 'notebook_proportional_hazards' not in calls
    assert 'notebook_predictor_ph' not in calls


def test_assumptions_notebook_imports_analysis_and_requires_deliberate_refit():
    notebook, trees = notebook_trees('04_cox_ph_assumptions')
    nodes = [node for tree in trees for node in ast.walk(tree)]
    assignments = {node.targets[0].id: node.value for node in nodes
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name)}
    settings = ast.literal_eval(assignments['SETTINGS'])
    assert settings['window'] == 90
    assert settings['cuts'] == [30, 60]
    assert settings['alphas'] == [0.0001, 0.001, 0.01]
    assert settings['bootstrap_replicates'] == 200
    assert ast.literal_eval(assignments['REFIT']) is False
    imports = {(node.module, alias.name) for node in nodes
               if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert {
        ('court_survival.ph.runner', 'run_study'),
        ('court_survival.ph.analysis', 'read_results'),
        ('court_survival.ph.report', 'display_results'),
        ('court_survival.presentation.proportional_hazards', 'notebook_proportional_hazards'),
        ('court_survival.presentation.predictor_ph', 'notebook_predictor_ph'),
    } <= imports
    guarded_calls = [node for tree in trees for statement in tree.body
                     if isinstance(statement, ast.If) and isinstance(statement.test, ast.Name)
                     and statement.test.id == 'REFIT' for node in ast.walk(statement)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                     and node.func.id == 'run_study']
    all_refits = [node for node in nodes if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == 'run_study']
    assert len(all_refits) == len(guarded_calls) == 1
    assert not any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in nodes)
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            compile(cell.source, '04_cox_ph_assumptions.ipynb', 'exec')
