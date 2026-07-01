from datetime import date

from touchline.data import footballdata

CSV = (
    "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HC,AC\n"
    "E0,10/08/2024,Arsenal,Chelsea,2,1,15,9,6,3,7,4\n"
    "E0,11/08/2024,Spurs,Everton,1,1,12,10,5,4,6,5\n"
    "E0,12/08/2024,Villa,Leeds,0,0,8,7,2,1,,3\n"   # missing HC -> skipped
)


def test_parse_csv_counts():
    recs = footballdata.parse_csv_counts(CSV, "E0 2425")
    assert len(recs) == 2  # third row skipped (missing HC)
    a = recs[0]
    assert a.match_date == date(2024, 8, 10)
    assert (a.home_team, a.away_team) == ("Arsenal", "Chelsea")
    assert (a.home_corners, a.away_corners) == (7, 4)
    assert (a.home_sot, a.away_sot) == (6, 3)
    assert (a.home_shots, a.away_shots) == (15, 9)
    assert (a.home_goals, a.away_goals) == (2, 1)
    assert a.competition == "E0 2425"


def test_load_club_counts_uses_client(tmp_path):
    class FakeResp:
        text = CSV
        def raise_for_status(self): pass
    class FakeClient:
        def get(self, url): return FakeResp()
        def close(self): pass
    recs = footballdata.load_club_counts("E0", ["2425"], cache_dir=tmp_path, client=FakeClient())
    assert len(recs) == 2
    assert recs[0].competition == "E0 2425"
