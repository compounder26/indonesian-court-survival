"""Court-type descriptions must use identical event/censoring risk sets."""
import numpy as np
import pandas as pd

from court_survival.presentation.figures import describe_complete


def test_tied_zero_time_events_km_na_and_court_comparisons(tmp_path):
    # Hand calculation: S = .8, .6, .3; H = .2, .45, .95.
    # Treating a censor as an event or dropping the event at zero fails this.
    frame = pd.DataFrame({
        'court_type': np.repeat(['PA', 'PN'], 5),
        'duration_days': [0., 1., 1., 2., 3.] * 2,
        'event_observed': [True, True, False, True, False] * 2,
    })
    tables = describe_complete(frame, output=tmp_path)
    pa = tables['km_curves'].query("court_type == 'PA'").drop_duplicates('day', keep='last')
    np.testing.assert_allclose(pa.survival, [.8, .6, .3, .3])
    na = tables['nelson_aalen_curves'].query("court_type == 'PA'").drop_duplicates('day', keep='last')
    np.testing.assert_allclose(na.cumulative_hazard, [.2, .45, .95, .95])
    np.testing.assert_allclose(na.survival, np.exp(-na.cumulative_hazard))
    summary = tables['km_summary'].set_index('court_type')
    assert summary.loc['PA', 'median_days'] == 2
    assert summary.loc['PTUN', 'n'] == 0
    assert summary.loc['DILMIL', 'n'] == 0
    tests = tables['descriptive_logrank']
    assert len(tests) == 2  # One global comparison and one court-type pair.
    np.testing.assert_allclose(tests.statistic, 0, atol=1e-12)
    np.testing.assert_allclose(tests.p_value, 1)
    assert (tmp_path / 'figures/waiting_curves.png').is_file()
    assert (tmp_path / 'figures/nelson_aalen_curves.png').is_file()
    assert (tmp_path / 'tables/descriptive_logrank.csv').is_file()
