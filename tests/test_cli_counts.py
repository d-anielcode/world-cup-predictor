from datetime import date

from touchline import cli
from touchline.data import statsbomb
from touchline.data.statsbomb import MatchCounts


def test_backtest_counts_command(monkeypatch, capsys):
    recs = []
    for i in range(40):
        d = date(2022, 1, 1 + (i % 27))
        recs.append(MatchCounts(d, "Strong", "Weak", 9, 3, 1, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "Weak", "Strong", 3, 9, 0, 1, 0, 0, "syn"))
    monkeypatch.setattr(cli.statsbomb, "load_wc_counts", lambda *a, **k: recs)

    rc = cli.main(["backtest-counts", "--stat", "corners", "--eval-start", "2022-01-08"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "corners" in out.lower()
    assert "brier" in out.lower()
