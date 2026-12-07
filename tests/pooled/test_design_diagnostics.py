import pandas as pd


def test_large_gvif_is_displayed_without_an_exclusion_decision():
    from bs4 import BeautifulSoup
    from court_survival.pooled.display import render_design_diagnostics
    groups = pd.DataFrame([
        dict(source_feature="province", feature="Province", df=2,
             gvif=10000., adjusted_gvif=10., vif_equivalent=100.),
        dict(source_feature="court_name", feature="Court name", df=1,
             gvif=1., adjusted_gvif=1., vif_equivalent=1.)])
    before = groups.copy(deep=True)
    diagnostics = {("complete_case", 30, "cox", "process"): dict(
        gvif=groups, fitting_population="Development (train + validation)", fitting_n=100,
        vif=pd.DataFrame([dict(encoded_feature="category__province=A", source_feature="province", vif=100.)]),
        condition=pd.DataFrame([dict(component=1, eigenvalue=.001, condition_index=100.)]))}
    document = render_design_diagnostics(diagnostics)
    soup = BeautifulSoup(document, "html.parser")
    table = soup.select_one("#design_diagnostics table")
    assert [cell.get_text() for cell in table.select("th")] == [
        "Source predictor", "df", "GVIF", "GVIF^(1/(2df))", "GVIF^(1/df)"]
    assert len(table.select("tbody tr")) == 2
    assert "Province" in table.get_text() and "Court name" in table.get_text()
    assert "Development (train + validation): 100 fitting cases" in soup.get_text()
    assert "no p-value or vif/gvif threshold removes predictors" in soup.get_text().lower()
    assert "Removed feature" not in document and "Retained" not in table.get_text()
    pd.testing.assert_frame_equal(groups, before)


def test_legacy_results_are_not_relabelled_as_four_window_results(tmp_path, monkeypatch):
    import json
    import pytest
    from court_survival.pooled import report
    (tmp_path/"receipt.json").write_text(json.dumps(dict(status="complete", fit_count=23)), encoding="utf8")
    monkeypatch.setattr(report, "OUT", tmp_path)
    with pytest.raises(ValueError, match="predate"):
        report.load_results()
