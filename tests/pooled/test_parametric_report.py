"""Thin-notebook and figure/table integration checks without real study fitting."""
import ast
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd


def test_new_notebook_keeps_fitting_in_libraries_and_refit_deliberate():
    root = Path(__file__).resolve().parents[2]
    notebook = nbformat.read(root/'code/notebooks/05_parametric_survival.ipynb', as_version=4)
    nodes = [node for cell in notebook.cells if cell.cell_type == 'code'
             for node in ast.walk(ast.parse(cell.source))]
    assert not any(isinstance(n, (ast.FunctionDef, ast.ClassDef)) for n in nodes)
    assignments = {n.targets[0].id:n.value for n in nodes if isinstance(n, ast.Assign)
                   and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    assert ast.literal_eval(assignments['REFIT']) is False
    calls = [n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert 'run_study' in calls and 'read_results' in calls


def test_report_draws_selection_from_validation_and_preserves_fit_failures(tmp_path, monkeypatch):
    from court_survival.parametric import report
    scores = pd.DataFrame([
        dict(day=0, arm='context', window=90, family='weibull', structure='aft', alpha=.001,
             validation_ibs=.16, test_ibs=.18, status='complete', boundary_parameters='[]'),
        dict(day=0, arm='context', window=90, family='gamma', structure='ph', alpha=0.,
             validation_ibs=.17, test_ibs=.15, status='complete', boundary_parameters='[]')])
    result = dict(receipt=dict(status='complete', settings=dict(windows=[90]), execution=dict(seconds=10)),
        scores=scores, selection=scores.iloc[:1],
        benchmarks=pd.DataFrame([dict(day=0, arm='context', window=90, family='cox', test_ibs=.17),
                                dict(day=15, arm='process', window=90, family='cox', test_ibs=.18)]),
        candidates=pd.DataFrame([dict(family='gompertz', structure='aft', status='failed', error='failed <fit>')]),
        failures=pd.DataFrame(), distributions=pd.DataFrame(), contrasts=pd.DataFrame(), daily=pd.DataFrame(),
        calibration=pd.DataFrame(), coefficients=pd.DataFrame())
    monkeypatch.setattr(report, 'OUT', tmp_path)
    path = report.build_report(result)
    document = path.read_text('utf8')
    assert 'failed &lt;fit&gt;' in document
    assert 'weibull' in document and 'validation' in document.lower()
    assert 'working' in document.lower() and 'partial' in document.lower()
    assert len(list((tmp_path/'figures').glob('*.png'))) >= 1


def test_absolute_plot_orders_checkpoints_before_connecting_points(monkeypatch):
    from court_survival.parametric import report
    import matplotlib.pyplot as plt
    selected = pd.DataFrame([
        dict(day=15,arm='context',window=90,test_ibs=.2),
        dict(day=0,arm='context',window=90,test_ibs=.1)])
    benchmarks = pd.DataFrame([dict(day=0,arm='context',window=90,family='cox',test_ibs=.12)])
    monkeypatch.setattr(report,'_save',lambda figure,name:figure)
    figure = report._absolute(dict(selection=selected,benchmarks=benchmarks))
    try:
        line = figure.axes[0].lines[0]
        np.testing.assert_array_equal(line.get_xdata(),[0,1])
        np.testing.assert_array_equal(line.get_ydata(),[.1,.2])
    finally:
        plt.close(figure)


def test_loglogistic_display_uses_fixed_family_not_overall_winners():
    from court_survival.parametric.report import loglogistic_scores
    scores = pd.DataFrame([
        dict(day=0, arm='context', window=30, family='loglogistic', structure='aft', alpha=0., validation_ibs=.2, test_ibs=.3),
        dict(day=0, arm='context', window=30, family='gamma', structure='ph', alpha=.001, validation_ibs=.1, test_ibs=.1),
        dict(day=0, arm='context', window=90, family='loglogistic', structure='ph', alpha=.001, validation_ibs=.1, test_ibs=.1)])
    actual = loglogistic_scores(dict(scores=scores, selection=scores.iloc[[1]]))
    assert len(actual) == 1
    assert actual.iloc[0].test_ibs == .3


def test_ks_tables_keep_failures_support_and_bootstrap_resolution():
    from court_survival.parametric.report import distribution_html
    frame = pd.DataFrame([
        dict(day=0, group='POOLED', family='loglogistic', n=100, events=80, censored=20,
             ks_distance=.12, ks_p_working_iid=.01, ks_support_end=90,
             ks_bootstrap_success=99, ks_bootstrap_requested=99, ks_supported=True, status='complete'),
        dict(day=0, group='PA', family='gamma', n=40, status='failed', error='bad <fit>')])
    document = distribution_html(dict(distributions=frame))
    assert '0.010' in document and '99/99' in document
    assert 'bad &lt;fit&gt;' in document and 'unavailable' in document
    assert 'working-iid' in document and 'minimum' in document


def test_loglogistic_coefficients_show_time_ratios_and_baseline_separately():
    from court_survival.parametric.report import loglogistic_coefficients_html
    coefficients = pd.DataFrame([
        dict(day=0, arm='context', window=30, family='loglogistic', structure='aft', feature='baseline__log_shape', coefficient=np.log(2), effect_ratio=np.nan),
        dict(day=0, arm='context', window=30, family='loglogistic', structure='aft', feature='court_type=PN', coefficient=np.log(3), effect_ratio=3.)])
    scores = pd.DataFrame([dict(day=0, arm='context', window=30, family='loglogistic', structure='aft', alpha=.001)])
    document = loglogistic_coefficients_html(dict(coefficients=coefficients, scores=scores), encoders={})
    assert 'Time ratio' in document and '3.000000' in document
    assert 'Baseline parameters' in document and 'log_shape' in document
    assert 'Hazard ratio' not in document


def test_missing_indicator_time_ratio_states_its_fitted_scaling():
    from types import SimpleNamespace
    from court_survival.parametric.report import loglogistic_coefficients_html
    coefficients = pd.DataFrame([dict(day=15,arm='process',window=30,family='loglogistic',structure='aft',
        feature='missing__first_hearing_setting_delay_days',coefficient=np.log(2),effect_ratio=2.)])
    scores = pd.DataFrame([dict(day=15,arm='process',window=30,family='loglogistic',structure='aft',alpha=.001)])
    document = loglogistic_coefficients_html(dict(coefficients=coefficients,scores=scores),
        encoders={(15,'process'):SimpleNamespace()})
    assert 'One fitting SD of the missingness indicator' in document
    assert 'Missing versus observed' not in document
