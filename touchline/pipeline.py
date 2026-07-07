"""Pipeline orchestration: ingest, price, daily-report. Import-light on purpose — command modules and tests both use these."""
from __future__ import annotations

import re
import warnings

from touchline import config

from touchline.data import openfootball
from touchline.data.weather import wbgt_for_fixture
from touchline.edge.context import build_context
from touchline.edge.edge import compute_edge
from touchline.edge.model_lookup import model_prob
from touchline.edge.quotes import fixture_lines, fixture_score_lines, MarketQuoteRow
from touchline.edge.rank import rank_picks, RankedPick
from touchline.edge.staking import size_stakes
from touchline.model.price_fixture import price_fixture
from touchline.model.ratings import Ratings
from touchline.models import Match, dedupe_matches
from touchline.overlay.squad import fixture_multipliers
from touchline.report.render import render_markdown, render_json
from touchline.storage.db import Database

_YEAR_RE = re.compile(r"(\d{4})")


def run_ingest(db: Database, historical: list[Match], live: list[Match]) -> int:
    """Pure orchestration: de-duplicate then upsert provided records.

    Returns the number of distinct fixtures upserted. De-duplication collapses
    the same match arriving from multiple feeds (with team spellings or home/away
    orientation differing) into one row — see `dedupe_matches`."""
    all_matches = dedupe_matches(list(historical) + list(live))
    return db.upsert_matches(all_matches)


def _gather_historical() -> list[Match]:
    repo = openfootball.refresh_repo(config.CACHE_DIR / "openfootball")
    matches: list[Match] = []
    for f in openfootball.find_cup_files(repo):
        # Uniform "World Cup YYYY" label (matches worldcupjson) from the folder year.
        year_m = _YEAR_RE.search(f.parent.name)
        competition = f"World Cup {year_m.group(1)}" if year_m else f.parent.name
        matches.extend(openfootball.parse_cup_txt(f.read_text(encoding="utf-8"), competition))
    return matches


def run_price(
    ratings: Ratings,
    overlay: dict,
    quotes: list[MarketQuoteRow],
    fixtures: list[tuple],
    history: list[Match],
    team_games: dict[str, int],
    as_of: str,
    top_n: int | None = None,
    bankroll: float | None = None,
) -> tuple[list[RankedPick], str, str]:
    """Price fixtures, compute edges vs quotes, rank, size stakes, and render.

    `fixtures` is a list of (home, away, date, venue_name). `team_games` maps team ->
    played-match count (Elo-prior reliance proxy). `bankroll` (defaults to
    config.BANKROLL) sizes the recommended stakes. Returns (picks, markdown, json)."""
    # Surface canonicalization gaps: a quote naming a team that appears nowhere in
    # our match history will silently join to no fixture (e.g. a new Kalshi alias
    # missing from teams._ALIASES). Warn so the miss is visible instead of eaten.
    known = {t for m in history for t in (m.home_team, m.away_team)}
    unknown = {t for q in quotes for t in (q.home, q.away)} - known
    if unknown:
        warnings.warn(f"quotes reference teams not in match history "
                      f"(possible alias gap in data/teams.py): {sorted(unknown)}",
                      UserWarning, stacklevel=2)

    # Kickoff times (needed for the hourly WBGT heat estimate) live on the Match
    # records, not the fixture tuples; join them back by (home, away, date).
    kickoffs = {(m.home_team, m.away_team, m.match_date): m.kickoff for m in history}

    edges: list[tuple] = []
    for home, away, when, venue in fixtures:
        fx_quotes = [q for q in quotes if q.home == home and q.away == away]
        if not fx_quotes:
            continue
        totals, handicaps = fixture_lines(quotes, home, away)
        scores = fixture_score_lines(quotes, home, away)
        wbgt = wbgt_for_fixture(venue, kickoffs.get((home, away, when)), config.CACHE_DIR)
        ctx = build_context(home, away, when, venue, history, wbgt_c=wbgt)
        lam_mult, mu_mult = fixture_multipliers(home, away, overlay)
        # Apply the rating's learned home advantage only when the nominal home team
        # is the venue's host nation. A host listed as the *away* team still gets its
        # host edge via the host factor (ctx.away_is_host), but not this home_adv term
        # (price_fixture's home_adv only lifts the home side).
        apply_home_adv = ctx.home_is_host
        probs = price_fixture(
            ratings, home, away, apply_home_adv=apply_home_adv, ctx=ctx,
            total_lines=totals or None, handicap_lines=handicaps or None,
            score_lines=scores or None,
            lam_mult=lam_mult, mu_mult=mu_mult,
        )
        min_games = min(team_games.get(home, 0), team_games.get(away, 0))
        for q in fx_quotes:
            try:
                mp = model_prob(probs, q.market_type, q.side, q.line)
            except (KeyError, ValueError):
                continue
            e = compute_edge(mp, q.price, min_games, market_type=q.market_type)
            edges.append((home, away, q.market_type, q.side, q.line, e))
    picks = rank_picks(edges, top_n=top_n)
    bank = config.BANKROLL if bankroll is None else bankroll
    stakes = size_stakes(picks, bank)
    return picks, render_markdown(picks, as_of, stakes), render_json(picks, as_of, stakes)


def run_daily(ratings, overlay, quotes, fixtures, history, team_games, as_of, out_dir):
    """Price upcoming fixtures vs quotes and write a dated report.

    Thin wrapper over run_price; returns (markdown_path, json_path)."""
    from pathlib import Path
    _, md, js = run_price(ratings, overlay, quotes, fixtures, history, team_games, as_of=as_of)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / f"{as_of}-report.md"
    json_path = out_dir / f"{as_of}-report.json"
    md_path.write_text(md, encoding="utf-8")
    json_path.write_text(js, encoding="utf-8")
    return md_path, json_path
