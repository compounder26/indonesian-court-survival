import numpy as np
import pandas as pd
import pytest
import matplotlib
from sksurv.metrics import brier_score, integrated_brier_score

matplotlib.use('Agg')

from court_survival.pooled.references import score_constant_reference
from court_survival.pooled.metrics import survival_target


def test_constant_reference_uses_native_weights_and_has_no_discrimination():
    frame = pd.DataFrame({'event': [True, False, True, True, False, True],
                          'residual_days': [2., 15., 20., 35., 50., 60.]})
    cfg = {'support': {'min_horizon_events': 1, 'min_horizon_controls': 1,
                      'minimum_G': .1, 'min_effective_n': 1, 'max_ipcw_weight': 10},
           'metrics': {'primary_horizon': 30}}
    times = np.arange(5., 46.)
    primary, followup, percentile = score_constant_reference(frame, times, times, cfg)
    y = survival_target(frame)
    expected = np.full((len(frame), len(times)), .5)
    assert primary['brier'] == pytest.approx(brier_score(y, y, expected[:, :1], [30])[1][0])
    assert followup['followup_ibs'] == pytest.approx(integrated_brier_score(y, y, expected, times))
    np.testing.assert_allclose(percentile.brier, brier_score(y, y, expected, times)[1])
    for key in ['auc', 'uno_c_tau30_excludes_exact30']:
        assert primary[key] == pytest.approx(.5)
    for key in ['followup_mean_auc', 'harrell_c_followup', 'uno_c_followup']:
        assert followup[key] == pytest.approx(.5)


def test_reference_does_not_invent_supported_metrics():
    frame = pd.DataFrame({'event': [False, False], 'residual_days': [35., 50.]})
    primary, followup, percentile = score_constant_reference(frame, [], [36., 37.], {'metrics': {'primary_horizon': 30}})
    assert not primary['supported'] and np.isnan(primary['brier'])
    assert not followup['curve_supported'] and np.isnan(followup['followup_ibs'])
    assert percentile.brier.isna().all() and percentile.ibs.isna().all()


def test_all_summary_plots_include_km_and_random_without_duplicate_versions(monkeypatch):
    import matplotlib.pyplot as plt
    from court_survival.pooled import display
    rows = []
    for day in display.ORIGINS:
        for family in ['cox', 'rsf', 'km', 'random']:
            for spec in (['full', 'reduced'] if family in ['cox', 'rsf'] else ['full']):
                rows.append(dict(scope='complete_case', origin_days=day, specification=spec,
                    family=family, arm='context' if day == 0 or family in ['km', 'random'] else 'process',
                    evaluation_group='ALL', n=100, brier=.25, integrated_brier=.25, ibs=.25,
                    auc=.5, harrell_c_tau30=.5, uno_c_tau30_excludes_exact30=.5,
                    followup_ibs=.25, followup_mean_auc=.5, harrell_c_followup=.5,
                    uno_c_followup=.5, followup_start=5, followup_end=100))
    frame = pd.DataFrame(rows)
    seen = []
    def inspect(fig, alt, identity):
        labels = fig.axes[0].get_legend_handles_labels()[1]
        assert len(labels) == 4
        assert not any("Reduced" in label or "Full" in label for label in labels)
        assert labels.count('KM') == 1 and labels.count('Random (constant 0.5)') == 1
        seen.append(identity)
        plt.close(fig)
        return '<figure></figure>'
    monkeypatch.setattr(display, 'plot_image', inspect)
    display.render_window_comparison(frame.drop(columns='followup_ibs'), frame, frame)
    assert len(seen) == 10
