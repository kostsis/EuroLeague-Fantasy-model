"""Static configuration: game rules, paths and model defaults."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
CREDITS_DIR = DATA_DIR / "credits"
OUT_DIR = DATA_DIR / "out"
ENV_FILE = ROOT / ".env"

# --- Competition -----------------------------------------------------------
COMPETITION = "E"        # EuroLeague
SEASON = 2026            # 2026-27 season (euroleague-api uses the start year)
PRIOR_SEASON = 2025      # used as a prior for player rates

# --- Fantasy platform (Fantaking / Dunkest) ---------------------------------
FANTASY_API = "https://fantaking-api.dunkest.com/api/v1"
FANTASY_LEAGUE_ID = 10   # EuroLeague league id in the fantasy platform
FANTASY_ORIGIN = "https://euroleaguefantasy.euroleaguebasketball.net"

# --- Game rules (Classic mode) ----------------------------------------------
# https://fantaking.gitbook.io/euroleague-fantasy-challenge-rules
WIN_BONUS = 0.10         # players get +10% of their score when their team wins
BENCH_MULT = 0.5         # bench players score 50%
CAPTAIN_MULT = 2.0       # captain (from the starting five) scores x2
ROSTER = {"G": 4, "F": 4, "C": 2}
N_STARTERS = 5
N_SIXTH = 1
MAX_PER_CLUB = 6
BUDGET = 100.0
FORMATIONS = [(2, 2, 1), (1, 2, 2), (2, 1, 2), (1, 3, 1), (3, 1, 1)]  # G-F-C starting five
MAX_TRADES = 4           # per round, coach counts as a trade
UNLIMITED_TRADES_AFTER_ROUND = {6, 13, 18, 23, 28, 34}

# Coach scoring: (is_win, margin_low, margin_high, points); OT results score like a 1-10 margin.
COACH_BUCKETS = [
    (True, 1, 10, 10), (True, 11, 20, 20), (True, 21, 999, 25),
    (False, 1, 10, -5), (False, 11, 20, -10), (False, 21, 999, -20),
]
