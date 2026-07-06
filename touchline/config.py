from __future__ import annotations

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("TOUCHLINE_DATA_DIR", "touchline_data")).resolve()
DB_PATH = DATA_DIR / "touchline.db"
CACHE_DIR = DATA_DIR / "cache"

# Bankroll used to size recommended stakes in the edge report (dollars).
BANKROLL = float(os.environ.get("TOUCHLINE_BANKROLL", "100"))

# ESPN unofficial live scoreboard (free, no key). League slug for the 2026 WC.
ESPN_LEAGUE = os.environ.get("TOUCHLINE_ESPN_LEAGUE", "fifa.world")
# In-play measurement log (JSONL, one line per match per poll).
INPLAY_LOG = DATA_DIR / "inplay_log.jsonl"

# Kalshi (read-only). Reused from EdgeRunner env conventions.
KALSHI_BASE_URL = os.environ.get(
    "KALSHI_BASE_URL", "https://api.elections.kalshi.com/trade-api/v2"
)
KALSHI_API_KEY_ID = os.environ.get("KALSHI_API_KEY_ID", "")
KALSHI_PRIVATE_KEY_PATH = Path(
    os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
)
