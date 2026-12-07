"""Saved-result displays for the exploratory PH and functional-form study.

Production displays verify source inventories and referenced artifact hashes;
this module performs no fitting, selection or loading of model objects.
It writes six current figures and a source-bound stratum-support table inside
the PH result folder, updating the compact result receipt for that table.
"""
import html
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display

from ..runtime import ROOT


FORMS = ('ordinary', 'stratified', 'time_varying', 'combined')
LABELS = {
    'ordinary': 'Ordinary Cox', 'stratified': 'Court-type strata',
    'time_varying': 'Time-varying effects', 'combined': 'Strata + time-varying',
    'form_linear': 'Linear control', 'form_spline': 'Spline control',
    'saved_cox': 'Saved native Coxnet', 'saved_rsf': 'Saved forest', 'saved_km': 'Saved KM',
}
COLORS = dict(zip(FORMS, ('#345c9c', '#c47b20', '#29816b', '#974d8e')))
COLORS.update(form_linear='#64748b', form_spline='#167e9b',
              saved_cox='#6852a3', saved_rsf='#a44141', saved_km='#626262')


def preflight_results(results):
    """Reject added/deleted sources and altered reference artifacts before display.

    Unbound synthetic tables have no production dependencies. A production
    receipt must carry both complete maps; checking only its listed source
    hashes would miss an added landmark partition.
    """
    receipt = results.get('receipt', {})
    if 'inputs' not in receipt and 'references' not in receipt:
        return
    if not isinstance(receipt.get('inputs'), dict) or not isinstance(receipt.get('references'), dict):
        raise ValueError('Production PH results require input and reference bindings')
    from .analysis import input_bindings
    from ..pooled.training import fitted_config, checked_receipt
    from ..runtime import sha256
    if input_bindings(fitted_config()) != receipt['inputs']:
        raise ValueError('PH input inventory changed; regenerate sensitivity results')
    for relative, digest in receipt['references'].items():
        path = ROOT/relative
        if not path.is_file() or sha256(path) != digest:
            raise ValueError(f'Saved reference receipt changed: {relative}')
        if checked_receipt(path.parent) is None:
            raise ValueError(f'Saved reference artifacts are unavailable: {relative}')


def _frame(results, name):
    value = results.get(name)
    return value.copy() if isinstance(value, pd.DataFrame) else pd.DataFrame()


def stratum_counts(frame, *, day, partition):
    """Cohort support; remaining-after-cut uses strict follow-up > cut."""
    records = []
    court = 'court_id' if 'court_id' in frame else 'court_name'
    for group, subset in frame.groupby('court_type', observed=True):
        record = dict(day=day, partition=partition, court_type=group, cases=len(subset),
                      courts=subset[court].nunique(), events_all_followup=int(subset.event.sum()))
        for cut in (30, 60, 90):
            record[f'events_through_{cut}'] = int((subset.event & subset.residual_days.le(cut)).sum())
            record[f'remaining_after_{cut}'] = int(subset.residual_days.gt(cut).sum())
        records.append(record)
    return pd.DataFrame(records)


def _with_stratum_support(results):
    receipt = results.get('receipt', {})
    if not receipt.get('tasks') or not receipt.get('inputs'):
        return results
    from .analysis import OUT, fitted_config, load_checkpoint_rows, select_cohort, pooled_frames
    from ..runtime import sha256, write_json
    producer = sha256(Path(__file__))
    path = OUT/'stratum_support.csv'
    if (receipt.get('stratum_support_producer_sha256') == producer and path.is_file()
            and receipt.get('artifacts', {}).get(path.name) == sha256(path)):
        table = pd.read_csv(path)
    else:
        cfg = fitted_config()
        rows, _ = load_checkpoint_rows(cfg)
        tables = []
        for day in (0, 15, 30, 45, 60):
            frames = pooled_frames(select_cohort(rows, 'complete_case', day, cfg), day, cfg)
            for partition in ('train', 'tune_evaluation', 'development', 'test_evaluation'):
                tables.append(stratum_counts(frames[partition], day=day, partition=partition))
        table = pd.concat(tables, ignore_index=True)
        scores = _frame(results, 'scores')
        for day, group in scores.groupby('day'):
            for partition, column in (('development', 'n_cases'), ('test_evaluation', 'n')):
                actual = table.loc[table.day.eq(day) & table.partition.eq(partition), 'cases'].sum()
                if not group[column].eq(actual).all():
                    raise ValueError(f'Stratum support differs from fitted/scored cases at day {day}')
        root_path = OUT/'receipt.json'
        if json.loads(root_path.read_text('utf8')) != receipt:
            raise ValueError('PH results changed during display; reload results')
        table.to_csv(path, index=False)
        receipt = dict(receipt, artifacts=dict(receipt['artifacts'], **{path.name: sha256(path)}),
                       stratum_support_producer_sha256=producer)
        with NamedTemporaryFile(dir=OUT, prefix='.support-', suffix='.json', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            write_json(temporary, receipt)
            temporary.replace(root_path)
        finally:
            temporary.unlink(missing_ok=True)
    # Keep the notebook's results object current when just this display cell reruns.
    results.update(receipt=receipt, stratum_support=table)
    return results


def _supported(frame):
    if 'supported' not in frame:
        return pd.Series(True, index=frame.index)
    return frame.supported.astype(str).str.lower().isin(('true', '1', '1.0'))


def _style(ax, *, xlabel='Filing checkpoint (days)', ylabel=None, zero=False):
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if zero:
        ax.axhline(0, color='#88909b', linewidth=.8, zorder=0)
    ax.grid(alpha=.16)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=8, frameon=False)


def draw_contrast(ax, frame, *, label, color, offset=0.):
    """Show finite paired estimates; missing intervals are hollow, never zero.

    Percentile intervals need not contain the point estimate, so vertical ranges
    are drawn directly instead of constructing potentially negative error bars.
    """
    if frame.empty:
        return
    frame = frame.sort_values('day')
    finite = np.isfinite(pd.to_numeric(frame.delta_ibs, errors='coerce'))
    interval = finite & _supported(frame)
    interval &= np.isfinite(pd.to_numeric(frame.lower, errors='coerce'))
    interval &= np.isfinite(pd.to_numeric(frame.upper, errors='coerce'))
    good = frame.loc[interval]
    if len(good):
        x = good.day.to_numpy(float) + offset
        ax.vlines(x, good.lower, good.upper, color=color, linewidth=1.4, alpha=.8)
        ax.plot(x, good.delta_ibs, 'o', color=color, markersize=4, label=label)
    point_only = frame.loc[finite & ~interval]
    if len(point_only):
        ax.plot(point_only.day.to_numpy(float) + offset, point_only.delta_ibs, 'o',
                color=color, markerfacecolor='none', markersize=5,
                label=label + ' (CI unavailable)' if good.empty else None)


def _absolute_and_extensions(results):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    comparison, contrasts = _frame(results, 'comparison'), _frame(results, 'contrasts')
    for column, arm in enumerate(('context', 'process')):
        ax = axes[0, column]
        available = FORMS if arm == 'process' else FORMS[:2]
        selected = comparison.loc[comparison.arm.eq(arm)] if len(comparison) else comparison
        for form in (*available, 'saved_cox', 'saved_rsf', 'saved_km'):
            rows = selected.loc[selected.formulation.eq(form)].sort_values('day') if len(selected) else selected
            if form == 'saved_km' and arm == 'process' and len(comparison):
                rows = comparison.loc[comparison.arm.eq('context')
                                      & comparison.formulation.eq(form)
                                      & comparison.day.gt(0)].sort_values('day')
            if len(rows):
                ax.plot(rows.day, rows.ibs, marker='o', markersize=3,
                        linestyle='--' if form.startswith('saved_') else '-',
                        color=COLORS[form], label=LABELS[form])
        ax.set_title('Context only' if arm == 'context' else 'Context + process')
        _style(ax, ylabel='IBS over residual days 1–90 (lower better)')
        ax = axes[1, column]
        rows = contrasts.loc[contrasts.kind.eq('extension')] if len(contrasts) else contrasts
        for j, form in enumerate(FORMS[1:]):
            subset = rows.loc[rows.right.eq(f'{form} / {arm}')] if len(rows) else rows
            draw_contrast(ax, subset, label=LABELS[form], color=COLORS[form], offset=(j-1)*.7)
        _style(ax, ylabel='IBS(ordinary) − IBS(extension)', zero=True)
        ax.set_xticks((0, 15, 30, 45, 60))
    fig.suptitle('Matched 90-day prediction: absolute error and Cox extensions', fontsize=13)
    return fig


def _information(results):
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    frame = _frame(results, 'contrasts')
    frame = frame.loc[frame.kind.eq('information')] if len(frame) else frame
    for j, form in enumerate(FORMS):
        rows = frame.loc[frame.left.eq(f'{form} / context')] if len(frame) else frame
        draw_contrast(ax, rows, label=LABELS[form], color=COLORS[form], offset=(j-1.5)*.7)
    ax.set_title('Checkpoint information value: positive favors process information')
    ax.set_xticks((15, 30, 45, 60))
    _style(ax, ylabel='IBS(context) − IBS(context + process)', zero=True)
    return fig


def _functional_form(results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    frame = _frame(results, 'comparison')
    for form in ('form_linear', 'form_spline'):
        rows = frame.loc[frame.formulation.eq(form) & frame.arm.eq('process')].sort_values('day') if len(frame) else frame
        if len(rows):
            axes[0].plot(rows.day, rows.ibs, 'o-', color=COLORS[form], label=LABELS[form])
    axes[0].set_title('Independently validation-tuned ordinary Cox controls')
    _style(axes[0], ylabel='Held-out 1–90 IBS')
    frame = _frame(results, 'contrasts')
    frame = frame.loc[frame.kind.eq('functional_form')] if len(frame) else frame
    draw_contrast(axes[1], frame, label='Linear − spline', color=COLORS['form_spline'])
    axes[1].set_title('Positive favors the spline representation')
    _style(axes[1], ylabel='IBS(linear) − IBS(spline)', zero=True)
    for ax in axes:
        ax.set_xticks((15, 30, 45, 60))
    fig.suptitle('Explicit functional-form investigation: process arms', fontsize=13)
    return fig


def _time_effects(results):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True)
    frame = _frame(results, 'coefficients')
    targets = ('history_event_count_to_date', 'hearing_activity_joint')
    for column, day in enumerate((15, 30, 45, 60)):
        for row, feature in enumerate(targets):
            ax = axes[row, column]
            for form in ('time_varying', 'combined'):
                selected = frame.loc[frame.day.eq(day) & frame.arm.eq('process')
                                     & frame.formulation.eq(form)] if len(frame) else frame
                if selected.empty:
                    continue
                values = selected.set_index('feature').coefficient
                increments = [0.] + [values.get(f'tv__{feature}::period{k}', np.nan) for k in (1, 2)]
                ax.plot(range(3), increments, 'o-', color=COLORS[form], label=LABELS[form], markersize=3)
            ax.set_title(f'Checkpoint {day}: ' + ('history' if row == 0 else 'joint hearing'))
            ax.set_xticks(range(3), ('0–30', '30–60', '60+'))
            _style(ax, xlabel='Residual-time band',
                   ylabel='Change in log-hazard slope' if column == 0 else None, zero=True)
    fig.suptitle('Fitted time-interaction increments relative to the first band', fontsize=13)
    return fig


def _calibration(results):
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8), sharex=True, sharey=True)
    frame = _frame(results, 'calibration')
    for row, arm in enumerate(('context', 'process')):
        for column, horizon in enumerate((30, 60, 90)):
            ax = axes[row, column]
            ax.plot((0, 1), (0, 1), '--', color='#9ca3af', linewidth=.8)
            for form in (FORMS if arm == 'process' else FORMS[:2]):
                selected = frame.loc[frame.day.eq(30) & frame.arm.eq(arm)
                    & frame.formulation.eq(form) & frame.time.eq(horizon) & _supported(frame)] if len(frame) else frame
                if len(selected):
                    selected = selected.sort_values('predicted_risk')
                    ax.plot(selected.predicted_risk, selected.observed_km_risk, 'o-',
                            color=COLORS[form], markersize=3, label=LABELS[form])
                    ax.vlines(selected.predicted_risk, selected.lower, selected.upper,
                              color=COLORS[form], alpha=.22, linewidth=1)
            ax.set_title(f'{arm}: residual day {horizon}')
            ax.set(xlim=(0, 1), ylim=(0, 1))
            _style(ax, xlabel='Mean predicted judgment probability',
                   ylabel='Within-bin KM judgment probability' if column == 0 else None)
    fig.suptitle('Calibration at filing checkpoint 30; supported bins only', fontsize=13)
    return fig


def _daily(results):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), sharey=True)
    frame = _frame(results, 'daily')
    for ax, arm in zip(axes, ('context', 'process')):
        for form in (FORMS if arm == 'process' else FORMS[:2]):
            selected = frame.loc[frame.day.eq(30) & frame.arm.eq(arm) & frame.formulation.eq(form)].sort_values('time') if len(frame) else frame
            if len(selected):
                y = selected.brier.where(_supported(selected))
                ax.plot(selected.time, y, color=COLORS[form], label=LABELS[form])
        ax.set_title(f'Checkpoint 30: {arm}')
        _style(ax, xlabel='Residual follow-up day', ylabel='Daily IPCW Brier error')
    fig.suptitle('When prediction errors occur (point estimates)', fontsize=13)
    return fig


def _table(title, frame):
    if frame.empty:
        return f'<details><summary>{html.escape(title)}: no rows recorded</summary></details>'
    table = frame.to_html(index=False, escape=True, na_rep='—',
                          float_format=lambda value: f'{value:.5g}', border=0)
    return (f'<details><summary>{html.escape(title)} ({len(frame):,} rows)</summary>'
            f'<div style="overflow:auto;max-height:620px">{table}</div></details>')


CAPTIONS = (
    'Lower absolute IBS is better. Extension gains are IBS(ordinary) − IBS(extension); '
    'positive favors the extension. Context time-varying/combined fits alias ordinary/stratified; '
    'only the two distinct context curves appear above. Saved native Coxnet, forest and KM are '
    'additional benchmarks, not common-backend controls. KM is shared across information arms.',
    'Information gains are IBS(context) − IBS(context + process), paired within each checkpoint. '
    'There is no day-zero process arm. Bars are conditional paired whole-court bootstrap 95% '
    'intervals with evaluation censoring weights re-estimated. Hollow points have unavailable '
    'intervals; absent points are unavailable, never zero.',
    'IBS(linear) − IBS(spline) compares separately validation-tuned and development-refitted '
    'ordinary Cox controls on the same process-arm test cases. Positive favors splines. '
    'Linear uses the existing encoding, including log1p ledger amounts. '
    'The four PH formulations instead share the representation selected on validation. '
    'These post-examination shape checks are exploratory.',
    'These are time-interaction coefficient increments, not full hazard ratios or causal effects. '
    'The first band is zero by definition; later bands change the slope of the fitting-scaled '
    'checkpoint history or joint hearing direction. A spline baseline effect has no single '
    'constant hazard ratio. No coefficient uncertainty is estimated here. Base hearing predictors '
    'remain in the ridge design; the joint time direction cannot distinguish their individual effects.',
    'Calibration panels use checkpoint 30 and supported bins at residual days 30, 60 and 90. '
    'Vertical ranges are pointwise within-bin KM intervals, not model-uncertainty bands. '
    'All calibration rows, including unsupported-bin reasons, remain in the table below. '
    'The existing PH tests assess the saved original Coxnet models. These extension plots '
    'and calibration checks do not establish that all remaining PH departures are eliminated.',
    'Daily curves use checkpoint 30 and the shared exact 1–90 grid. Unsupported days remain '
    'gaps. Other checkpoints, support decisions and reasons remain in the full daily table. '
    'These curves have no confidence bands.',
)


def render_results(results):
    """Build six bounded current figures and all-result HTML from supplied tables."""
    preflight_results(results)
    results = _with_stratum_support(results)
    directory = ROOT/'outputs/expanded_pooled/ph_assumptions/figures'
    directory.mkdir(parents=True, exist_ok=True)
    plotters = (
        ('01_ibs_extensions', _absolute_and_extensions), ('02_process_information', _information),
        ('03_linear_spline', _functional_form), ('04_time_effects', _time_effects),
        ('05_calibration', _calibration), ('06_daily_brier', _daily),
    )
    paths = []
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False}):
        for name, plotter in plotters:
            fig = plotter(results)
            try:
                fig.tight_layout(rect=(0, 0, 1, .96))
                path = directory/(name+'.png')
                fig.savefig(path, dpi=145, facecolor='white')
                paths.append(path)
            finally:
                plt.close(fig)
    intro = ('<h2>Exploratory 90-day Cox specification and functional-form checks</h2>'
        '<p>All checkpoints and available information arms use matched held-out cases within '
        'each comparison. Validation selects settings; development fits and checkpoint values '
        'are frozen for test scoring. Differences across checkpoints concern different retained '
        'populations. This study follows examination of the same internal data and performance; '
        'it supplies no independent validation or causal attribution.</p>'
        '<p>Intervals condition on fitted models and omit development fitting/tuning uncertainty. '
        'No p-value selects predictors. Failure, missing support and exact context aliases remain visible.</p>'
        '<p>The small ridge grid is a bounded sensitivity experiment. An alpha at a configured '
        'grid edge is the best available candidate on that grid; it does not establish an optimal '
        'penalty. Edge selections are marked in the selected-settings table.</p>')
    details = '<h3>Complete numerical results, failures and provenance</h3>'
    for title, name in (
        ('Matched 90-day IBS and saved references', 'comparison'),
        ('Paired contrasts, support and bootstrap counts', 'contrasts'),
        ('Supporting endpoint discrimination', 'discrimination'),
        ('Selected specifications and convergence', 'scores'),
        ('Court-type support by split (shared information-arm cohorts)', 'stratum_support'),
        ('Every tuning candidate and failure', 'candidates'),
        ('Every fitted coefficient', 'coefficients'),
        ('Calibration bins and support', 'calibration'),
        ('Daily Brier errors and support', 'daily'),
    ):
        frame = _frame(results, name)
        grid = results.get('receipt', {}).get('settings', {}).get('alphas', [])
        if name == 'scores' and len(frame) and len(grid) and 'alpha' in frame:
            frame['alpha_grid_position'] = np.select(
                (frame.alpha.eq(min(grid)), frame.alpha.eq(max(grid))),
                ('configured minimum', 'configured maximum'), default='interior')
        details += _table(title, frame)
    receipt = json.dumps(results.get('receipt', {}), indent=2, ensure_ascii=False, default=str)
    details += ('<details><summary>Settings, producer bindings and provenance</summary><pre>'
                + html.escape(receipt) + '</pre></details>')
    details += ('<p>Remaining departures can reflect functional form, redundancy, recording practices, '
                'index compression or retrospective selection. Fresh temporal/external evaluation is '
                'required before treating a revised specification as confirmed.</p>')
    return dict(intro=intro, figures=paths, captions=CAPTIONS, details=details)


def display_results(results):
    """Verify bindings and embed saved-table analyses without fitting models."""
    rendered = render_results(results)
    display(HTML(rendered['intro']))
    for path, caption in zip(rendered['figures'], rendered['captions']):
        display(Image(filename=str(path), width=1200))
        display(HTML('<p>'+html.escape(caption)+'</p>'))
    display(HTML(rendered['details']))
