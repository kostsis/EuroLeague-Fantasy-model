"""Link fantasy-platform players/teams to euroleague-api player ids and team codes."""
from __future__ import annotations

import difflib
import re

import pandas as pd

from .data import norm_name


def _tokens(s: str) -> list[str]:
    return [t for t in (norm_name(w) for w in re.split(r"[\s,\-\.]+", str(s))) if t]


def _sorted_key(s: str) -> str:
    """Order-independent name key: 'VEZENKOV, SASHA' and 'Sasha Vezenkov' -> 'sashavezenkov'."""
    return "".join(sorted(_tokens(s)))


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, norm_name(a), norm_name(b)).ratio()


def map_teams(fantasy: pd.DataFrame, el_names: dict[str, str]) -> dict[str, str]:
    """fantasy rows (team_abbr, team_name) -> EuroLeague code. Name similarity first, 1-to-1 greedy."""
    fteams = fantasy[["team_abbr", "team_name"]].dropna(subset=["team_abbr"]).drop_duplicates("team_abbr")
    pairs = []
    for _, r in fteams.iterrows():
        for code, name in el_names.items():
            score = _sim(r["team_name"] or "", name)
            if str(r["team_abbr"]).upper() == code:
                score += 0.15                     # abbreviation agreement is a tiebreaker only
            if str(r["team_name"]).upper() == code:
                score += 1.0                      # CSV gave the EL code directly
            pairs.append((score, r["team_abbr"], code))
    out, used = {}, set()
    for score, abbr, code in sorted(pairs, reverse=True):
        if abbr in out or code in used or score < 0.45:
            continue
        out[abbr] = code
        used.add(code)
    return out


def link_players(fantasy: pd.DataFrame, box: pd.DataFrame, team_map: dict[str, str]) -> pd.DataFrame:
    """Adds el_team and player_id (None when no EuroLeague history found, e.g. coaches)."""
    df = fantasy.copy()
    df["el_team"] = df["team_abbr"].map(team_map)
    latest = box.sort_values(["season", "round"]).groupby("player_id").tail(1)[["player_id", "player", "team"]]
    latest = latest.assign(key=latest["player"].map(_sorted_key))
    latest["last"] = latest["player"].str.split(",").str[0].map(norm_name)
    by_key = latest.groupby("key")["player_id"].apply(list).to_dict()

    ids = []
    for _, r in df.iterrows():
        if r["pos"] == "HC":
            ids.append(None)
            continue
        full = f"{r['first_name'] or ''} {r['last_name'] or ''}"
        key = _sorted_key(full)
        team_rows = latest[latest["team"] == r["el_team"]]
        team_ids = set(team_rows["player_id"])
        pid = None
        cands = by_key.get(key, [])
        if cands:                                   # exact (order-independent) name match
            in_team = [c for c in cands if c in team_ids]
            pid = (in_team or cands)[0]
        if pid is None and len(team_rows):          # fuzzy within the club (spelling variants)
            m = difflib.get_close_matches(key, team_rows["key"].tolist(), n=1, cutoff=0.75)
            if m:
                pid = team_rows.loc[team_rows["key"] == m[0], "player_id"].iloc[0]
        if pid is None and len(team_rows):          # unique surname within the club
            for tok in _tokens(r["last_name"] or full)[::-1]:
                hit = team_rows[team_rows["last"] == tok]
                if len(hit) == 1:
                    pid = hit["player_id"].iloc[0]
                    break
        ids.append(pid)
    df["player_id"] = ids
    return df
