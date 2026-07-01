from datetime import date

from touchline import cli
from touchline.data.statsbomb import MatchCounts


def test_backtest_club_counts_command(monkeypatch, capsys):
    recs = []
    for i in range(30):
        d = date(2024, 8, 1 + (i % 27))
        recs.append(MatchCounts(d, "HighA", "HighB", 7, 6, 5, 4, 2, 1, "E0 2425",
                                home_shots=16, away_shots=15))
        recs.append(MatchCounts(d, "LowA", "LowB", 3, 2, 2, 1, 1, 0, "E0 2425",
                                home_shots=6, away_shots=5))
    for i in range(10):
        d = date(2025, 8, 1 + i)
        recs.append(MatchCounts(d, "HighA", "HighB", 7, 6, 5, 4, 2, 1, "E0 2526",
                                home_shots=16, away_shots=15))
        recs.append(MatchCounts(d, "LowA", "LowB", 3, 2, 2, 1, 1, 0, "E0 2526",
                                home_shots=6, away_shots=5))
    monkeypatch.setattr(cli.footballdata, "load_club_counts", lambda *a, **k: recs)

    rc = cli.main(["backtest-club-counts", "--league", "E0",
                   "--seasons", "2425,2526", "--stat", "sot", "--line", "6.5"])
    assert rc == 0
    out = capsys.readouterr().out.lower()
    assert "sot" in out and "brier" in out
