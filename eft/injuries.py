"""Injury report: BasketNews daily EuroLeague injury table + manual overrides.

Source: https://basketnews.com/news-212393-euroleague-injury-report-updated-daily.html
Manual file data/injuries_manual.csv (player,team,status,note) wins over BasketNews.
"""
from __future__ import annotations

import html
import re

import pandas as pd
import requests

from . import config as C

URL = "https://basketnews.com/news-212393-euroleague-injury-report-updated-daily.html"
MANUAL = C.DATA_DIR / "injuries_manual.csv"

# How each status turns into a probability of playing. mode:
#   set  -> p_play = value                (clear statement)
#   cap  -> p_play = min(model, value)    (uncertain: never raise, only lower)
#   floor-> p_play = max(model, value)    (cleared to return after missed games)
STATUS_RULES = {
    "out": ("set", 0.0), "doubtful": ("set", 0.2), "questionable": ("set", 0.5),
    "game-time": ("set", 0.5), "uncertain": ("cap", 0.5),
    "expected": ("floor", 0.85), "ready": ("floor", 0.9), "available": ("floor", 0.9),
}

_TEAM_ROW = re.compile(r'<tr class="injury_reports__team-row[^"]*"[^>]*>.*?<a href="/teams/[^"]+">([^<]+)</a>', re.S)
_PLAYER_ROW = re.compile(
    r'<tr style="height: 50px;">\s*<td[^>]*>\s*([A-Z/]*)\s*</td>\s*<td[^>]*>\s*<a href="/players/[^"]+">([^<]+)</a>\s*</td>'
    r'\s*<td[^>]*>\s*<span class="player-status[^"]*">([^<]+)</span>\s*</td>\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>(.*?)</td>', re.S)


def _text(s: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", s)).strip()


def parse_basketnews(page: str) -> pd.DataFrame:
    events = [(m.start(), "team", m.group(1)) for m in _TEAM_ROW.finditer(page)]
    events += [(m.start(), "player", m.groups()) for m in _PLAYER_ROW.finditer(page)]
    rows, team = [], None
    for _, kind, val in sorted(events, key=lambda e: e[0]):
        if kind == "team":
            team = html.unescape(val).strip()
            continue
        pos, name, status, ret, note = val
        rr = re.search(r"Round\s+(\d+)", _text(ret))
        rows.append({"team": team, "player": html.unescape(name).strip(), "pos": pos.strip(),
                     "status": status.strip(), "return_round": int(rr.group(1)) if rr else None,
                     "return_text": _text(ret), "note": _text(note), "source": "basketnews"})
    return pd.DataFrame(rows)


def fetch_basketnews() -> pd.DataFrame:
    r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}, timeout=30)
    r.raise_for_status()
    df = parse_basketnews(r.text)
    m = re.search(r'class="date times[^"]*"[^>]*>([^<]+)<', r.text)
    df["updated"] = m.group(1).strip() if m else ""
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.CACHE_DIR / "injuries_basketnews.csv", index=False)
    return df


def load_manual() -> pd.DataFrame:
    if not MANUAL.exists():
        return pd.DataFrame(columns=["team", "player", "status", "note"])
    df = pd.read_csv(MANUAL).fillna("")
    df["source"] = "manual"
    df["return_round"] = None
    return df


def load_report(refresh: bool = True) -> pd.DataFrame:
    """BasketNews (fresh or cached) + manual rows; manual wins on the same player name."""
    cache = C.CACHE_DIR / "injuries_basketnews.csv"
    try:
        bn = fetch_basketnews() if refresh or not cache.exists() else pd.read_csv(cache)
    except Exception as e:  # network trouble: fall back to the cached copy
        print(f"WARNING: BasketNews injury report unavailable ({e}); using cache")
        bn = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["team", "player", "status"])
    man = load_manual()
    if len(man):
        bn = bn[~bn["player"].str.lower().isin(man["player"].str.lower())]
    return pd.concat([bn, man], ignore_index=True)


def status_rule(status: str, return_round, rnd: int) -> tuple[str, float]:
    s = str(status).strip().lower()
    mode, val = STATUS_RULES.get(s, ("cap", 0.5))
    if return_round is not None and not pd.isna(return_round) and int(return_round) > rnd and mode != "floor":
        return "set", 0.0            # expected back only after this round
    return mode, val
