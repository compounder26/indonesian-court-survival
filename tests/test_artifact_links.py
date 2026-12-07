from pathlib import Path

from court_survival.validation.artifacts import check_page_links


def test_repeated_links_check_target_once_and_keep_occurrence_counts(tmp_path,monkeypatch):
    page=tmp_path/"report.html"
    (tmp_path/"evidence.csv").write_text("n\n1\n",encoding="utf-8")
    page.write_text('<a href="evidence.csv?view=1#row">claim</a>'*1000+
                    '<a href="missing.csv">missing</a>'*2,encoding="utf-8")
    exists=Path.exists;checked=[]
    def counted(path):
        checked.append(path.name)
        return exists(path)
    monkeypatch.setattr(Path,"exists",counted)
    count,errors=check_page_links(page)
    assert count==1002 and len(errors)==2
    assert checked==["evidence.csv","missing.csv"]
