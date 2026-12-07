import numpy as np
import pandas as pd
from scipy import sparse

from court_survival.pooled.encoding import ExpandedEncoder, gram_diagnostics


def sample():
    rng = np.random.default_rng(71)
    n = 240
    court = np.arange(n) % 48
    return pd.DataFrame({"court_type": np.where(court % 2, "PA", "PN"),
        "court_name": [f"Court {c}" for c in court],
        "province": [f"Province {c % 4}" for c in court],
        "court_class": [f"Class {c % 3}" for c in court],
        "case_classification": [f"Classify {i % 61}" for i in range(n)],
        "history_event_count_to_date": rng.poisson(3, n).astype(float),
        "past_scheduled_hearing_day_count": rng.poisson(2, n).astype(float),
        "earliest_day_recorded_judge_count": rng.choice([1., 3., np.nan], n),
        "all_ledger_income_idr_to_date": rng.lognormal(3, 1, n),
        "all_ledger_outflow_idr_to_date": rng.lognormal(2, 1, n),
        "all_ledger_transaction_count_to_date": rng.poisson(4, n).astype(float),
        "past_scheduled_hearing_row_count": rng.poisson(2, n).astype(float),
        "first_hearing_setting_delay_days": rng.integers(0, 20, n).astype(float)})


def test_all_levels_retained_including_singletons_and_no_cap():
    f = sample()
    f.loc[0, "court_name"] = "Singleton court"
    e = ExpandedEncoder("context").fit(f)
    assert set(e.category_rules_["court_name"]["levels"]) == set(f.court_name)
    assert len(e.category_rules_["case_classification"]["levels"]) == 61
    assert all(r["pooled_training_rows"] == 0 for r in e.category_rules_.values())
    x = e.transform(f)
    assert sparse.isspmatrix_csr(x)
    assert len(e.aliases_) > 0
    assert set(["court_type", "province", "court_class"]) <= {n.split("__", 1)[1].split("=")[0] for n in e.names_}


def test_unknown_missing_and_test_unseen_levels_do_not_change_encoding():
    f = sample(); f.loc[0, "province"] = None
    e = ExpandedEncoder("context").fit(f)
    names = list(e.names_)
    test = f.iloc[:4].copy(); test.loc[0, "case_classification"] = "Unseen"
    x = e.transform(test)
    assert x.shape[1] == len(names) and names == list(e.names_)
    assert e.unseen_counts(test)["case_classification"] == 1
    assert "__UNKNOWN__" in e.category_rules_["province"]["levels"]


def test_sparse_gram_diagnostics_match_dense_existing_vif():
    from court_survival.pooled.diagnostics import _blocks, _gvif
    e = ExpandedEncoder("process").fit(sample())
    x = e.transform(sample())
    ours = gram_diagnostics(x, e.names_)
    correlation = np.corrcoef(x.toarray(), rowvar=False)
    native = {"vif": pd.DataFrame({"vif": np.diag(np.linalg.inv(correlation))}),
              "gvif": _gvif(correlation, _blocks(e.names_))}
    np.testing.assert_allclose(ours["vif"].vif, native["vif"].vif, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(ours["gvif"].vif_equivalent, native["gvif"].vif_equivalent, rtol=1e-7)
    assert "first_hearing_setting_delay_days" in set(ours["gvif"].source_feature)


def test_process_has_all_context_and_eight_process_fields_and_preserves_zero():
    f = sample(); f.loc[0, "history_event_count_to_date"] = np.nan; f.loc[1, "history_event_count_to_date"] = 0
    e = ExpandedEncoder("process").fit(f)
    assert len(e.fields_) == 13
    x = e.transform(f)
    assert np.isfinite(x.data).all()
    i = list(e.names_).index("missing__history_event_count_to_date")
    assert x[0, i] != x[1, i]


def test_dropping_structural_fields_restores_all_selected_court_contrasts():
    from court_survival.pooled.encoding import centered_gram
    f=sample()
    f["court_name"]=np.resize(["A","B","C","D"],len(f))
    f["province"]=f.court_name.map({"A":"P1","B":"P1","C":"P2","D":"P2"})
    f["court_type"]="PA";f["court_class"]="I"
    e=ExpandedEncoder("context").fit(f)
    raw=e._raw_transform(f)
    selected=e.subset(["court_name"],centered_gram(raw))
    x=selected.transform(f).toarray()
    assert x.shape[1]==3
    assert len(np.unique(x,axis=0))==4
    assert selected.category_rules_["court_name"]==e.category_rules_["court_name"]
