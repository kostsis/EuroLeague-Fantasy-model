"""Load and cache EuroLeague schedule and player boxscores through euroleague-api."""
from __future__ import annotations

import sys
import time
import unicodedata
import re

import pandas as pd
from euroleague_api.boxscore_data import BoxScoreData
from euroleague_api.schedule import Schedule

from . import config as C

STAT_RENAME = {
    "Points": "pts", "TotalRebounds": "reb", "Assistances": "ast", "Steals": "stl",
    "Turnovers": "tov", "BlocksFavour": "blk", "BlocksAgainst": "blka",
    "FoulsCommited": "pf", "FoulsReceived": "fd",
    "FieldGoalsMade2": "fg2m", "FieldGoalsAttempted2": "fg2a",
    "FieldGoalsMade3": "fg3m", "FieldGoalsAttempted3": "fg3a",
    "FreeThrowsMade": "ftm", "FreeThrowsAttempted": "fta",
}


def norm_name(s: str) -> str:
    """Lowercase, strip accents and non-letters: 'DONČIĆ, Luka' -> 'doncicluka'."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def _minutes(v) -> float:
    if isinstance(v, str) and ":" in v:
        try:
            m, s = v.split(":")[:2]
            return int(m) + int(s) / 60.0
        except ValueError:
            return 0.0
    return 0.0


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


# --------------------------------------------------------------------------- schedule
def load_schedule(season: int = C.SEASON, refresh: bool = False) -> pd.DataFrame:
    """One row per game: round, gamecode, home, away, date, played."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = C.CACHE_DIR / f"schedule_{season}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"])
    raw = Schedule(C.COMPETITION).get_schedule(season)
    df = pd.DataFrame({
        "round": pd.to_numeric(raw["gameday"], errors="coerce").astype("Int64"),
        "phase": raw["round"].astype(str).str.strip(),
        "gamecode": pd.to_numeric(raw["game"], errors="coerce").astype("Int64"),
        "home": raw["homecode"].astype(str).str.strip(),
        "away": raw["awaycode"].astype(str).str.strip(),
        "home_name": raw["hometeam"].astype(str).str.strip(),
        "away_name": raw["awayteam"].astype(str).str.strip(),
        "date": pd.to_datetime(raw["date"], format="%b %d, %Y", errors="coerce"),
        "time": raw["startime"].astype(str).str.strip(),
        "played": raw["played"].map(lambda v: str(v).strip().lower() == "true"),
    })
    df = df.dropna(subset=["round", "gamecode"]).sort_values(["round", "date", "time"])
    df.to_csv(path, index=False)
    return df


def team_names(schedule: pd.DataFrame) -> dict[str, str]:
    h = schedule[["home", "home_name"]].rename(columns={"home": "code", "home_name": "name"})
    a = schedule[["away", "away_name"]].rename(columns={"away": "code", "away_name": "name"})
    return pd.concat([h, a]).drop_duplicates("code").set_index("code")["name"].to_dict()


# --------------------------------------------------------------------------- boxscores
def _clean_box(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Player_ID"] = df["Player_ID"].astype(str).str.strip()
    df = df[df["Player_ID"].str.match(r"^P\d+$")]          # drop Team / Total rows
    out = pd.DataFrame({
        "season": df["Season"].astype(int),
        "round": df["Round"].astype(int),
        "gamecode": df["Gamecode"].astype(int),
        "player_id": df["Player_ID"],
        "player": df["Player"].astype(str).str.strip(),
        "team": df["Team"].astype(str).str.strip(),
        "home": df["Home"].astype(int),
        "starter": df["IsStarter"].fillna(0).astype(int),
        "min": df["Minutes"].map(_minutes),
        "pir": pd.to_numeric(df["Valuation"], errors="coerce").fillna(0.0),
    })
    for src, dst in STAT_RENAME.items():
        out[dst] = pd.to_numeric(df[src], errors="coerce").fillna(0.0).values
    # game context: opponent, scores, result
    tp = out.groupby(["gamecode", "team"], as_index=False).agg(team_pts=("pts", "sum"))
    opp = tp.merge(tp, on="gamecode", suffixes=("", "_o"))
    opp = opp[opp["team"] != opp["team_o"]].rename(columns={"team_o": "opp", "team_pts_o": "opp_pts"})
    out = out.merge(opp[["gamecode", "team", "opp", "team_pts", "opp_pts"]], on=["gamecode", "team"])
    out["win"] = (out["team_pts"] > out["opp_pts"]).astype(int)
    out["fpts"] = out["pir"] * (1 + C.WIN_BONUS * out["win"])
    return out


def _fetch_game(season: int, rnd: int, gamecode: int, retries: int = 4) -> pd.DataFrame:
    """One game's boxscore, with backoff (the API rate-limits bursts of requests)."""
    bx = BoxScoreData(C.COMPETITION)
    for attempt in range(retries + 1):
        try:
            df = bx.get_players_boxscore_stats(season, int(gamecode))
            break
        except Exception:
            if attempt == retries:
                raise
            time.sleep(3 * 2 ** attempt)
    time.sleep(0.25)
    df["Season"], df["Round"], df["Gamecode"] = season, rnd, int(gamecode)
    return df


def load_boxscores(season: int = C.SEASON, schedule: pd.DataFrame | None = None,
                   refresh: bool = False) -> pd.DataFrame:
    """All played games of a season, one row per player-game. Complete rounds are cached."""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if schedule is None:
        schedule = load_schedule(season)
    played = schedule[schedule["played"]]
    frames = []
    for rnd, games in played.groupby("round"):
        rnd = int(rnd)
        path = C.CACHE_DIR / f"box_{season}_r{rnd:02d}.csv"
        complete = bool(schedule.loc[schedule["round"] == rnd, "played"].all())
        if path.exists() and complete and not refresh:
            frames.append(pd.read_csv(path))
            continue
        _log(f"fetching boxscores season {season} round {rnd} ({len(games)} games)")
        parts = []
        for gc in games["gamecode"]:
            try:
                parts.append(_fetch_game(season, rnd, gc))
            except Exception as e:  # unplayed/postponed games raise
                _log(f"  game {gc}: skipped ({e.__class__.__name__})")
        if not parts:
            continue
        df = _clean_box(pd.concat(parts, ignore_index=True))
        if complete and len(parts) == len(games):   # never cache a partially fetched round
            df.to_csv(path, index=False)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def games_table(box: pd.DataFrame) -> pd.DataFrame:
    """One row per game: home, away, home_pts, away_pts, margin (home perspective)."""
    h = box[box["home"] == 1].drop_duplicates("gamecode")[["season", "round", "gamecode", "team", "opp", "team_pts", "opp_pts"]]
    h = h.rename(columns={"team": "home", "opp": "away", "team_pts": "home_pts", "opp_pts": "away_pts"})
    h["margin"] = h["home_pts"] - h["away_pts"]
    return h.reset_index(drop=True)
