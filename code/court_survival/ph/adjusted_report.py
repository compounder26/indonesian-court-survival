"""Four compact figures and evidence tables for residual Cox time variation."""
import html

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..pooled.display import LABEL as SOURCE_LABELS

LABEL = dict(SOURCE_LABELS, hearing_activity_joint='Joint hearing activity (directional)')

MODELS = ('original_coxnet', 'spline_ordinary', 'spline_time_varying')
LABELS = dict(zip(MODELS, ('Original Coxnet', 'Spline only', 'Spline + time variation')))
COLORS = dict(zip(MODELS, ('#345c9c', '#167e9b', '#c66a16')))
CAPTIONS = (
    'Time-specific score calibration multipliers: ideal 1; equal across intervals means no detected additional global score time variation. Bars are pointwise 95% court-cluster intervals. These are not total hazard ratios. Context extensions use linear encodings and ordinary/time-varying are identical.',
    'Mean scaled score residuals in raw calibration-multiplier units, from a common-multiplier fit that respects each saved model’s changing risk score. Five-day bins; no confidence bands. Systematic trends indicate remaining score-level departures; amplitudes also depend on score definition.',
    'Remaining source-block time variation: the common supported linear/spline diagnostic basis adds corrections to each frozen model’s time-specific predictor. Stars denote BH q < .05, not predictor importance or effect size. Grey is unavailable. A nonsignificant test does not establish that the assumption holds.',
    'Within-band residual variation: separate contrasts compare 0–15 vs 15–30, 30–45 vs 45–60, and 60–75 vs 75–90. These check structure left within the model’s fitted 30-day coefficient bands. Corrections and q-values are not total hazard ratios; partial/directional blocks remain qualified.',
)


def render_adjusted(receipt, directory):
    """Render supplied evidence; numerical computation belongs to the helper."""
    directory.mkdir(parents=True, exist_ok=True)
    records = receipt['results']
    figures = []
    for kind, number in (('multipliers', 7), ('residuals', 8)):
        fig, axes = plt.subplots(5, 2, figsize=(15, 17), squeeze=False)
        axes[0, 1].axis('off')
        axes[0, 1].text(.5, .5, 'Day 0: context only\nContext extension curves coincide\n(linear encoding; no process time terms)',
                        ha='center', va='center', transform=axes[0, 1].transAxes)
        for record in records:
            ax = axes[(0,15,30,45,60).index(record['day']), ('context','process').index(record['arm'])]
            for model in record['models']:
                label = model['model']
                data = model['global']
                if data['status'] != 'estimable':
                    continue
                if kind == 'multipliers':
                    fits = data['fits']
                    x = np.array([(f['start']+f['end'])/2 for f in fits])
                    shift = (MODELS.index(label)-1)*1.2
                    value = np.array([f['multiplier'] for f in fits])
                    lower, upper = np.array([f['low'] for f in fits]), np.array([f['high'] for f in fits])
                    ax.errorbar(x+shift, value, yerr=[value-lower, upper-value], fmt='o-', markersize=3,
                                capsize=2, color=COLORS[label], label=LABELS[label])
                else:
                    bins = data['residual_bins']
                    ax.plot([b['day'] for b in bins], [b['mean'] for b in bins], 'o-', markersize=2.5,
                            color=COLORS[label], label=LABELS[label])
            ax.axhline(1 if kind == 'multipliers' else 0, color='gray', ls='--', lw=1)
            ax.set_xlim(0,90)
            ax.set_xticks([0,15,30,45,60,75,90])
            ax.set_xlabel('Residual days after checkpoint')
            ax.set_ylabel('Calibration multiplier (ideal 1)' if kind == 'multipliers' else 'Mean scaled score residual')
            qtext = ', '.join(f"{LABELS[m['model']]} {m['global']['test']['q']:.2g}" if 'q' in m['global']['test'] else
                              f"{LABELS[m['model']]} unavailable" for m in record['models'])
            ax.set_title(f"Day {record['day']} · {record['arm']} | {record['n_cases']:,} cases\nGlobal q: {qtext}", fontsize=8)
            ax.grid(alpha=.2)
        handles, labels = next((ax.get_legend_handles_labels() for ax in axes.flat if ax.get_legend_handles_labels()[0]), ([], []))
        fig.legend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(.5,.967))
        fig.suptitle('Remaining score calibration over time' if kind == 'multipliers' else 'Residual patterns after accounting for fitted time variation', fontsize=15)
        fig.tight_layout(rect=(0,0,1,.94))
        path = directory/f'{number:02}_adjusted_{kind}.png'
        fig.savefig(path, dpi=125, bbox_inches='tight')
        plt.close(fig)
        figures.append(path)
    fields = list(dict.fromkeys(t['source_feature'] for r in records for m in r['models'] for t in m['predictors']['tests']))
    fields = fields or ['__unsupported__']
    for prefix, number, title in (('', 9, 'Remaining predictor time variation across residual days 0–90'),
                                   ('within_band_', 10, 'Remaining predictor variation within fitted 30-day bands')):
        fig, axes = plt.subplots(1, 3, figsize=(22, max(6, .38*len(fields))), sharey=True)
        cmap = plt.get_cmap('YlOrRd').with_extremes(bad='#e5e7eb')
        for ax, label in zip(axes, MODELS):
            matrix = np.full((len(fields), len(records)), np.nan)
            for j, record in enumerate(records):
                model = next(m for m in record['models'] if m['model'] == label)
                for test in model['predictors']['tests']:
                    if test.get(prefix+'status') == 'estimable' and prefix+'q' in test:
                        matrix[fields.index(test['source_feature']), j] = test[prefix+'q']
            heat = ax.imshow(np.ma.masked_invalid(-np.log10(np.maximum(matrix, 1e-12))), vmin=0, vmax=8, cmap=cmap, aspect='auto')
            for i, j in zip(*np.where(np.isfinite(matrix))):
                ax.text(j, i, '*' if matrix[i,j] < .05 else '·', ha='center', va='center', fontsize=13,
                        color='white' if matrix[i,j] < 1e-4 else 'black')
            ax.set_xticks(range(len(records)), [f"Day {r['day']} {r['arm']}" for r in records], rotation=65, ha='right', fontsize=8)
            ax.set_yticks(range(len(fields)), [LABEL.get(f, f) for f in fields])
            ax.set_title(LABELS[label])
        fig.colorbar(heat, cax=fig.add_axes([.93,.25,.012,.56]), label='−log10(BH q); * q < .05')
        fig.suptitle(title+'\nCommon supported corrections; partial/directional blocks; grey = unavailable', fontsize=13)
        fig.subplots_adjust(left=.15,right=.91,bottom=.27,top=.85,wspace=.08)
        path = directory/(f'{number:02}_adjusted_predictors'+('_within_band.png' if prefix else '.png'))
        fig.savefig(path, dpi=135, bbox_inches='tight')
        plt.close(fig)
        figures.append(path)
    summary, unavailable = [], []
    magnitudes = []
    for record in records:
        for model in record['models']:
            tests = model['predictors']['tests']
            key = dict(day=record['day'], arm=record['arm'], model=LABELS[model['model']], context_alias=model['context_alias'])
            summary.append(dict(key, global_q=model['global']['test'].get('q', np.nan),
                                supported_blocks=sum(t.get('status') == 'estimable' for t in tests),
                                significant_blocks=sum(t.get('q', 1.) < .05 for t in tests),
                                supported_within_band_blocks=sum(t.get('within_band_status') == 'estimable' for t in tests),
                                significant_within_band_blocks=sum(t.get('within_band_q', 1.) < .05 for t in tests)))
            for test in tests:
                if record['arm'] == 'process' and test['source_feature'] in ('history_event_count_to_date', 'hearing_activity_joint'):
                    magnitudes.append(dict(key, predictor=LABEL.get(test['source_feature'], test['source_feature']),
                                           max_rms_loghazard_correction_change=test.get('max_rms_correction_change', np.nan),
                                           q=test.get('q', np.nan), within_band_q=test.get('within_band_q', np.nan),
                                           partial_block=test.get('partial_block', False)))
            for kind in ('global', 'predictors'):
                if model[kind]['status'] != 'estimable':
                    unavailable.append(dict(key, diagnostic=kind, status=model[kind]['status'], reason=model[kind].get('reason')))
    return dict(figures=figures, summary=pd.DataFrame(summary), magnitudes=pd.DataFrame(magnitudes),
                unavailable=pd.DataFrame(unavailable), captions=CAPTIONS)


def notebook_adjusted_diagnostics(options=None):
    """Verified cache + compact display, called from notebook04 section4.1."""
    from IPython.display import HTML, Image, display
    from ..runtime import ROOT, sha256, write_json
    from .analysis import OUT
    from .adjusted_diagnostics import adjusted_diagnostics
    receipt = adjusted_diagnostics(options)
    rendered = render_adjusted(receipt, OUT/'figures')
    display(HTML('<h3>Adjusted-model diagnostics: what remains?</h3><p>Saved models stay fixed; the auxiliary corrections below are never used to change predictions. '
                 'Primary comparison is the process arm at checkpoints 15/30/45/60. Context extensions have linear form and no process time terms.</p>'))
    display(rendered['summary'])
    display(HTML('<p>The table below describes remaining correction magnitude for history/hearing blocks: '
                 'the maximum, over later intervals, of the RMS change from the first interval in that source’s centered log-hazard correction, '
                 'evaluated on the same checkpoint cases. Smaller is less remaining variation in the supported direction; zero is ideal. '
                 'It has no confidence interval and is not a total HR, prediction score, or formal test of improvement between models. '
                 'Compare within a checkpoint/source; partial blocks cover only supported pieces.</p>'))
    display(rendered['magnitudes'])
    for path, caption in zip(rendered['figures'], rendered['captions']):
        display(Image(filename=str(path)))
        display(HTML('<p>'+html.escape(caption)+'</p>'))
    tables = [('Complete global tests', pd.read_csv(OUT/'adjusted_global.csv')),
              ('Complete source-block and within-band tests', pd.read_csv(OUT/'adjusted_predictors.csv')),
              ('Extra correction coefficients (not total HRs)', pd.read_csv(OUT/'adjusted_coefficients.csv')),
              ('Unavailable diagnostics', rendered['unavailable']),
              ('Omitted/unsupported basis pieces', pd.DataFrame([dict(day=r['day'], arm=r['arm'], **o) for r in receipt['results'] for o in r.get('omitted', [])]))]
    for title, table in tables:
        display(HTML('<details><summary>'+html.escape(title)+'</summary>'+table.to_html(index=False, escape=True)+'</details>'))
    receipt['presentation'] = dict(producer_sha256=sha256(ROOT/'code/court_survival/ph/adjusted_report.py'),
                                   figures={str(p.relative_to(OUT)): sha256(p) for p in rendered['figures']})
    write_json(OUT/'adjusted_diagnostics.json', receipt)
    return receipt
