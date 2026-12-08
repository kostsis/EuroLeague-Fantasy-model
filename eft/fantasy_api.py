"""Client for the EuroLeague Fantasy Challenge backend (Fantaking / Dunkest).

Public:   /leagues/{league}/config  -> current matchday, round start time, teams
Auth'd:   /players-lists/{list}/matchdays/{md}/players -> player credits ("quotation"), positions, injuries
          /user/fantasy-teams -> your own fantasy teams

The authenticated endpoints need the Bearer token of your logged-in browser session.
Put it in a local .env file as FANTASY_TOKEN=... (see README).
"""
from __future__ import annotations

import os
import json

import pandas as pd
import requests

from . import config as C

HEADERS = {
    "Accept": "application/json",
    "User-Agent": "eft-team-builder/0.1",
    "Origin": C.FANTASY_ORIGIN,
    "Referer": C.FANTASY_ORIGIN + "/",
}


class AuthError(RuntimeError):
    pass


def load_token() -> str | None:
    tok = os.environ.get("FANTASY_TOKEN")
    if tok:
        return tok.strip()
    if C.ENV_FILE.exists():
        for line in C.ENV_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("FANTASY_TOKEN="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val.lower().startswith("bearer "):
                    val = val[7:]
                return val or None
    return None


def _get(path: str, token: str | None = None, params: dict | None = None) -> dict:
    h = dict(HEADERS)
    if token:
        h["Authorization"] = f"Bearer {token}"
    r = requests.get(C.FANTASY_API + path, headers=h, params=params, timeout=30)
    if r.status_code == 401:
        raise AuthError("Fantasy API returned 401 - token missing or expired. Refresh FANTASY_TOKEN in .env")
    r.raise_for_status()
    return r.json()


def get_config(league_id: int = C.FANTASY_LEAGUE_ID) -> dict:
    return _get(f"/leagues/{league_id}/config")["data"]


def parse_position(p) -> str:
    """Map the API position object/string to G / F / C / HC."""
    if isinstance(p, dict):
        txt = " ".join(str(p.get(k, "")) for k in ("abbreviation", "short_name", "code", "name"))
    else:
        txt = str(p or "")
    t = txt.upper()
    if "COACH" in t or t.split()[:1] in (["HC"], ["CO"], ["ALL"]):
        return "HC"
    for word in t.split():
        if word in ("G", "GUARD", "PG", "SG"):
            return "G"
        if word in ("F", "FORWARD", "SF", "PF"):
            return "F"
        if word in ("C", "CENTER", "CENTRE"):
            return "C"
    return t[:1] if t[:1] in ("G", "F", "C") else "?"


def get_players(token: str, cfg: dict | None = None, matchday_id: int | None = None,
                per_page: int = 100) -> pd.DataFrame:
    """Full player list (incl. coaches) with credits for a matchday."""
    cfg = cfg or get_config()
    list_id = cfg["current_players_list_id"]
    md = matchday_id or cfg["current_matchday"]["id"]
    rows, page = [], 1
    while True:
        js = _get(f"/players-lists/{list_id}/matchdays/{md}/players", token,
                  {"per_page": per_page, "page": page, "sort_by": "quotation", "sort_order": "desc"})
        data = js.get("data", js if isinstance(js, list) else [])
        if isinstance(data, dict):          # some endpoints nest the list
            data = data.get("players", [])
        rows.extend(data)
        meta = js.get("meta", {}) if isinstance(js, dict) else {}
        last = meta.get("last_page")
        if not data or len(data) < per_page or (last and page >= last):
            break
        page += 1
    if rows:
        C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (C.CACHE_DIR / "fantasy_players_raw_sample.json").write_text(json.dumps(rows[:3], indent=1), encoding="utf-8")
    out = []
    for p in rows:
        team = p.get("team") or {}
        out.append({
            "fantasy_id": p.get("id"),
            "first_name": p.get("first_name") or "",
            "last_name": p.get("last_name") or "",
            "team_abbr": team.get("abbreviation"),
            "team_name": team.get("name"),
            "pos": parse_position(p.get("position")),
            "pos_raw": json.dumps(p.get("position"), ensure_ascii=False),
            "credits": float(p.get("quotation") or 0),
            "avg_fpts": p.get("avg_pts", p.get("avg_fantasy_pts")),
            "p_play_game": p.get("probability_of_playing"),
            "popularity": p.get("popularity"),
            "is_injured": bool(p.get("is_injured")),
            "started_from_bench": p.get("started_from_bench"),
        })
    return pd.DataFrame(out)


def get_my_teams(token: str, league_id: int = C.FANTASY_LEAGUE_ID, game_mode: int = 1) -> list[dict]:
    """Your fantasy teams: id, name, current matchday pts, total_pts, overall position."""
    return _get("/user/fantasy-teams", token, {"league": league_id, "game_mode": game_mode}).get("data", [])


def get_roster(token: str, team_id: int, matchday_id: int) -> dict:
    """Roster of a fantasy team for a matchday.
    data.players: current lineup (court_position 1-5 starters, 6 sixth man, 7-10 bench, 11 coach),
                  each with raw fantasy `pts`, `match_played`, `is_captain`, `quotation`.
    data.latest_snapshot: the lineup locked at the last turn (this is what the live score uses)."""
    return _get(f"/fantasy-teams/{team_id}/matchdays/{matchday_id}/roster", token).get("data", {})


# --------------------------------------------------------------------------- CSV storage
def credits_path(rnd: int):
    return C.CREDITS_DIR / f"round_{rnd:02d}.csv"


def save_credits(df: pd.DataFrame, rnd: int):
    C.CREDITS_DIR.mkdir(parents=True, exist_ok=True)
    path = credits_path(rnd)
    df.to_csv(path, index=False)
    return path


def load_credits_csv(path) -> pd.DataFrame:
    """Manual fallback. Required columns: name (or first_name/last_name), team, pos, credits.
    `team` may be the EuroLeague code (e.g. PAN), the fantasy abbreviation or the club name."""
    df = pd.read_csv(path)
    if "name" in df.columns and "last_name" not in df.columns:
        df["last_name"] = df["name"]
        df["first_name"] = ""
    if "team" in df.columns and "team_name" not in df.columns:
        df["team_name"] = df["team"]
        df["team_abbr"] = df["team"]
    df["pos"] = df["pos"].map(parse_position)
    df["credits"] = df["credits"].astype(float)
    for col, default in (("is_injured", False), ("avg_fpts", None), ("fantasy_id", None)):
        if col not in df.columns:
            df[col] = default
    return df
