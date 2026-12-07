import pandas as pd
import pytest

from court_survival.data.cohort import normalize_classification, traffic_mask, assert_traffic_free, select_filings


def test_traffic_variants_are_excluded_without_reclassifying_other_cases():
    labels = pd.Series(['Perkara Lalu-Lintas', 'Lalu Lintas', 'Lalu-Lintas',
        'Lalu lintas dan Angkutan Jalan', 'Lalu Lintas dan Angkutan Jalan',
        ' PERKARA  LALU–LINTAS ', 'Cerai Gugat', None, 'Lalu lintasan'])
    assert traffic_mask(labels).tolist() == [True] * 6 + [False] * 3
    assert normalize_classification('Ｐｅｒｋａｒａ Lalu‑Lintas') == 'perkara lalu lintas'
    with pytest.raises(ValueError, match='road-traffic'):
        assert_traffic_free(pd.DataFrame({'case_classification': labels}))


def test_exclusion_filters_every_linked_row_and_preserves_values():
    evidence = pd.DataFrame({'case_id': ['keep', 'traffic', 'keep'], 'value': [0., 9., None]})
    selected = select_filings(evidence, {'keep'})
    pd.testing.assert_frame_equal(selected, evidence.iloc[[0, 2]].reset_index(drop=True))
    with pytest.raises(ValueError, match='identify'):
        select_filings(pd.DataFrame({'row_id': ['orphan']}), {'keep'})






