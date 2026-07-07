from touchline.data import elo_scrape


def test_refresh_writes_on_success(tmp_path, monkeypatch):
    monkeypatch.setattr(elo_scrape, "fetch_elo", lambda client=None: {"Brazil": 2000.0})
    p = tmp_path / "elo.csv"
    assert elo_scrape.refresh_elo_csv(p) is True
    assert "Brazil" in p.read_text(encoding="utf-8")


def test_refresh_failure_keeps_existing_file(tmp_path, monkeypatch):
    p = tmp_path / "elo.csv"
    p.write_text("team,elo\nBrazil,1999\n", encoding="utf-8")
    def boom(client=None):
        raise __import__("httpx").ConnectError("down")
    monkeypatch.setattr(elo_scrape, "fetch_elo", boom)
    assert elo_scrape.refresh_elo_csv(p) is False
    assert "1999" in p.read_text(encoding="utf-8")  # untouched
