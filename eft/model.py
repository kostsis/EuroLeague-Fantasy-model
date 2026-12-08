"""Projection model for EuroLeague Fantasy points.

Player expected fantasy points for an upcoming game:

    E[fpts] = p_play * minutes_proj * pir_per_min * opp_factor * home_factor * (1 + 0.10 * p_win)

* minutes_proj  - recency-weighted minutes in games played, blended with last season's MPG
* pir_per_min   - recency-weighted PIR/minute, shrunk toward last season's rate (or league rate)
* opp_factor    - how much PIR the opponent concedes (overall, and to the player's position) vs league
* home_factor   - league-wide home/away PIR split
* p_win         - from team ratings (ridge regression on game margins + home court advantage)
* p_play        - availability, from the number of consecutive team games the player missed

Coach expected points use the same margin distribution (Normal(mu, sd)) over the scoring buckets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .data import games_table


@dataclass
class Params:
    rate_half_life: float = 4.0          # games; recency weight for PIR per minute
    min_half_life: float = 3.0           # games; recency weight for minutes
    prior_minutes: float = 150.0         # shrinkage strength (minutes) toward last-season rate
    prior_minutes_unknown: float = 60.0  # shrinkage toward league rate for players with no prior
    unknown_rate_mult: float = 0.85      # newcomers' prior = league rate * this
    prior_mpg_weight: float = 1.5        # games-equivalent weight of last season's MPG
    shrink_on_actual_minutes: bool = False  # confidence in this season = real minutes played (not decayed)
    k_team_change: float = 0.5           # x prior weight if the player changed club since last season
    k_role_change: float = 0.5           # x prior weight if MPG changed by more than role_ratio
                                         # (backtest R4-10: MAE 5.50->5.46, top-40 14.10->14.20)
    role_ratio: float = 1.35             # MPG ratio (this season / last) counted as a role change
    opp_shrink_games: float = 6.0        # shrink opponent factor toward 1
    pos_shrink_games: float = 10.0       # shrink positional factor toward team factor
    rating_ridge: float = 3.0            # ridge penalty for team ratings
    miss_probs: tuple = (0.95, 0.70, 0.45, 0.25)  # p_play after 0,1,2,3+ consecutive missed games
    use_opponent: bool = True
    use_home: bool = True
    use_win_bonus: bool = True
    redistribute: bool = True            # give minutes of absent players to teammates
    redistribute_share: float = 0.5      # share of the freed minutes/usage passed on (backtested)
    max_minutes: float = 36.0


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


# --------------------------------------------------------------------------- team strength
class TeamModel:
    """Ridge-regression team ratings: margin_home = r_home - r_away + HCA + noise."""

    def __init__(self, games: pd.DataFrame, ridge: float = 3.0):
        teams = sorted(set(games["home"]) | set(games["away"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        X = np.zeros((len(games), n + 1))
        y = games["margin"].to_numpy(float)
        for k, (h, a) in enumerate(zip(games["home"], games["away"])):
            X[k, idx[h]] = 1.0
            X[k, idx[a]] = -1.0
            X[k, n] = 1.0
        pen = np.eye(n + 1) * ridge
        pen[n, n] = 0.0
        beta = np.linalg.solve(X.T @ X + pen, X.T @ y) if len(games) else np.zeros(n + 1)
        self.rating = {t: float(beta[idx[t]]) for t in teams}
        self.hca = float(beta[n]) if len(games) else 3.0
        resid = y - X @ beta
        sd = math.sqrt((resid ** 2).sum() / max(len(y) - 1, 1)) if len(y) > 5 else 12.0
        self.sd = float(np.clip(sd, 9.0, 15.0))

    def exp_margin(self, team: str, opp: str, is_home: bool) -> float:
        diff = self.rating.get(team, 0.0) - self.rating.get(opp, 0.0)
        return diff + (self.hca if is_home else -self.hca)

    def p_win(self, team: str, opp: str, is_home: bool) -> float:
        return _cdf(self.exp_margin(team, opp, is_home) / self.sd)

    def coach_points(self, team: str, opp: str, is_home: bool) -> float:
        mu, sd = self.exp_margin(team, opp, is_home), self.sd
        e = 0.0
        for win, lo, hi, pts in C.COACH_BUCKETS:
            if win:
                p = _cdf((hi + 0.5 - mu) / sd) - _cdf((lo - 0.5 - mu) / sd)
            else:
                p = _cdf((-lo + 0.5 - mu) / sd) - _cdf((-hi - 0.5 - mu) / sd)
            e += p * pts
        p_tie = _cdf((0.5 - mu) / sd) - _cdf((-0.5 - mu) / sd)   # goes to OT: ~50/50 of +10/-5
        return e + p_tie * 2.5


# --------------------------------------------------------------------------- matchup factors
def opponent_factors(hist: pd.DataFrame, pos_map: dict | None, p: Params):
    """PIR conceded per game by each defense relative to league, overall and per position."""
    per_game = hist.groupby(["gamecode", "opp"])["pir"].sum()
    league = per_game.mean()
    agg = per_game.groupby(level="opp").agg(["mean", "count"])
    k = p.opp_shrink_games
    team_f = ((agg["count"] * agg["mean"] / league + k) / (agg["count"] + k)).to_dict()

    pos_f: dict[tuple[str, str], float] = {}
    if pos_map:
        h = hist.assign(pos=hist["player_id"].map(pos_map)).dropna(subset=["pos"])
        gp = h.groupby(["gamecode", "opp", "pos"])["pir"].sum()
        league_p = gp.groupby(level="pos").mean()
        a = gp.groupby(level=["opp", "pos"]).agg(["mean", "count"])
        kp = p.pos_shrink_games
        for (opp, pos), row in a.iterrows():
            ratio = row["mean"] / league_p[pos]
            base = team_f.get(opp, 1.0)
            pos_f[(opp, pos)] = (row["count"] * ratio + kp * base) / (row["count"] + kp)
    return team_f, pos_f


def home_factors(box: pd.DataFrame) -> dict[int, float]:
    t = box.groupby(["gamecode", "season", "home"])["pir"].sum().groupby(level="home").mean()
    m = t.mean()
    return {1: float(t.get(1, m) / m), 0: float(t.get(0, m) / m)}


def prior_table(box_prior: pd.DataFrame) -> pd.DataFrame:
    played = box_prior[box_prior["min"] > 0]
    pr = played.sort_values("round").groupby("player_id").agg(
        pmin=("min", "sum"), ppir=("pir", "sum"), pgames=("min", "size"), pteam=("team", "last"))
    pr["prate"] = pr["ppir"] / pr["pmin"]
    pr["pmpg"] = pr["pmin"] / pr["pgames"]
    return pr


# --------------------------------------------------------------------------- projections
POS_SIM = {("G", "G"): 1.0, ("F", "F"): 1.0, ("C", "C"): 1.0, ("G", "F"): 0.5, ("F", "G"): 0.5,
           ("F", "C"): 0.6, ("C", "F"): 0.6, ("G", "C"): 0.15, ("C", "G"): 0.15}


def infer_positions(box: pd.DataFrame) -> dict[str, str]:
    """Rough G/F/C from per-minute assists vs rebounds+blocks (used only when fantasy positions are unknown)."""
    t = box[box["min"] > 0].groupby("player_id")[["min", "ast", "reb", "blk"]].sum()
    t = t[t["min"] > 0]
    big = (t["reb"] + 2 * t["blk"] - 1.5 * t["ast"]) / t["min"]
    lo, hi = big.quantile(0.40), big.quantile(0.80)
    return {pid: ("G" if v <= lo else "C" if v >= hi else "F") for pid, v in big.items()}


def redistribute_minutes(players: pd.DataFrame, roles: pd.Series, max_minutes: float = 36.0,
                         share: float = 0.5) -> pd.Series:
    """Expected-minutes change of each player (p_play - p_hist) * min_base is given to (or taken from)
    available teammates, weighted by their expected minutes and positional similarity."""
    mins = players["min_base"].astype(float).copy()
    for team, idx in players.groupby("team").groups.items():
        idx = list(idx)
        for i in idx:
            delta = (players.at[i, "p_play"] - players.at[i, "p_hist"]) * players.at[i, "min_base"]
            if abs(delta) < 0.5:
                continue
            recv = [j for j in idx if j != i and players.at[j, "p_play"] >= 0.5]
            w = np.array([players.at[j, "min_base"] * players.at[j, "p_play"]
                          * POS_SIM.get((roles[i], roles[j]), 0.3) for j in recv])
            if w.sum() <= 0:
                continue
            for j, wj in zip(recv, w / w.sum()):
                mins[j] -= share * delta * wj
    return mins.clip(lower=0, upper=max_minutes)


def project_round(box_cur: pd.DataFrame, box_prior: pd.DataFrame, schedule: pd.DataFrame, rnd: int,
                  p: Params | None = None, pos_map: dict | None = None,
                  injured: set | None = None, status: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Project every player with history for round `rnd`, using only data from earlier rounds.

    status: {player_id: (mode, value, label)} from the injury report (see injuries.status_rule).
    injured: player ids flagged injured by the fantasy game (p_play = 0).
    Returns (players, coaches) DataFrames.
    """
    status = dict(status or {})
    for pid in injured or ():
        status.setdefault(pid, ("set", 0.0, "Injured (fantasy)"))
    p = p or Params()
    hist = box_cur[box_cur["round"] < rnd]
    fixtures = schedule[schedule["round"] == rnd]
    tm = TeamModel(games_table(hist), p.rating_ridge)
    team_f, pos_f = opponent_factors(hist, pos_map, p) if p.use_opponent else ({}, {})
    home_f = home_factors(pd.concat([hist, box_prior])) if p.use_home else {1: 1.0, 0: 1.0}
    pr = prior_table(box_prior)
    league_rate = hist["pir"].sum() / max(hist["min"].sum(), 1.0)

    # team -> (opp, is_home, date)
    fx = {}
    for _, g in fixtures.iterrows():
        fx[g["home"]] = (g["away"], True, g["date"], g.get("time"))
        fx[g["away"]] = (g["home"], False, g["date"], g.get("time"))

    team_rounds = hist.groupby("team")["round"].apply(lambda s: sorted(set(s))).to_dict()
    rows = []
    for pid, g in hist.sort_values("round").groupby("player_id", sort=False):
        team = g["team"].iloc[-1]
        if team not in fx:
            continue
        opp, is_home, date, time = fx[team]
        played = g[g["min"] > 0]
        latest = g["round"].max()

        # --- rate (PIR per minute), recency weighted + shrinkage to prior
        if pid in pr.index and pr.at[pid, "pmin"] >= 100:
            prior_rate, k = pr.at[pid, "prate"], p.prior_minutes
        else:
            prior_rate, k = league_rate * p.unknown_rate_mult, p.prior_minutes_unknown
        if len(played):
            lag = latest - played["round"].to_numpy()
            w = 0.5 ** (lag / p.rate_half_life)
            num = (w * played["pir"].to_numpy()).sum()
            den = (w * played["min"].to_numpy()).sum()
            wm = 0.5 ** (lag / p.min_half_life)
            m_sum, m_w = (wm * played["min"].to_numpy()).sum(), wm.sum()
        else:
            num = den = m_sum = m_w = 0.0

        # --- role change since last season -> trust last season less (rate and minutes)
        prior_mult = 1.0
        if pid in pr.index and len(played):
            if pr.at[pid, "pteam"] != team:
                prior_mult *= p.k_team_change
            ratio = played["min"].mean() / max(pr.at[pid, "pmpg"], 1.0)
            if ratio > p.role_ratio or ratio < 1 / p.role_ratio:
                prior_mult *= p.k_role_change
        if pid in pr.index and pr.at[pid, "pmin"] >= 100:
            k *= prior_mult

        if p.shrink_on_actual_minutes and den > 0:
            n_min = played["min"].sum()
            rate = (k * prior_rate + n_min * num / den) / (k + n_min)
        else:
            rate = (k * prior_rate + num) / (k + den)

        # --- minutes
        if pid in pr.index:
            m_sum += p.prior_mpg_weight * prior_mult * pr.at[pid, "pmpg"]
            m_w += p.prior_mpg_weight * prior_mult
        min_proj = m_sum / m_w if m_w > 0 else 0.0

        # --- availability: consecutive team games missed (no minutes) at the end of the window
        last_played = played["round"].max() if len(played) else -1
        tr = team_rounds.get(team, [])
        missed = sum(1 for r in tr if r > last_played)
        p_play = p.miss_probs[min(missed, len(p.miss_probs) - 1)]

        # --- matchup
        pos = pos_map.get(pid) if pos_map else None
        of = pos_f.get((opp, pos), team_f.get(opp, 1.0)) if p.use_opponent else 1.0
        hf = home_f[1 if is_home else 0]
        pw = tm.p_win(team, opp, is_home)

        rows.append({
            "player_id": pid, "player": g["player"].iloc[-1], "team": team, "opp": opp,
            "home": int(is_home), "date": date, "time": time, "pos": pos,
            "games": len(played), "missed": missed, "p_hist": p_play, "p_play": p_play,
            "min_base": min_proj, "min_proj": min_proj, "rate": rate,
            "opp_f": of, "home_f": hf, "p_win": pw,
            "season_pir": round(played["pir"].mean(), 1) if len(played) else 0.0,
            "last3_fpts": round(played["fpts"].tail(3).mean(), 1) if len(played) else 0.0,
        })
    players = pd.DataFrame(rows)
    players["status"] = ""

    # --- injury report -> p_play
    if status:
        for i, pid in enumerate(players["player_id"]):
            if pid in status:
                mode, val, label = status[pid]
                cur = players.at[i, "p_play"]
                players.at[i, "p_play"] = val if mode == "set" else min(cur, val) if mode == "cap" else max(cur, val)
                players.at[i, "status"] = label

    # --- minutes freed by absences go to available teammates
    if p.redistribute:
        roles = players["pos"].where(players["pos"].notna(),
                                     players["player_id"].map(infer_positions(pd.concat([hist, box_prior]))))
        players["min_proj"] = redistribute_minutes(players, roles.fillna("F"), p.max_minutes, p.redistribute_share)
    players["min_extra"] = players["min_proj"] - players["min_base"]

    base = players["rate"] * players["min_proj"] * players["opp_f"] * players["home_f"]
    bonus = np.where(p.use_win_bonus & (base > 0), 1 + C.WIN_BONUS * players["p_win"], 1.0)
    players["proj"] = players["p_play"] * base * bonus
    for col, nd in (("p_hist", 2), ("p_play", 2), ("min_base", 1), ("min_proj", 1), ("min_extra", 1),
                    ("rate", 3), ("opp_f", 3), ("home_f", 3), ("p_win", 3), ("proj", 2)):
        players[col] = players[col].round(nd)
    players = players.sort_values("proj", ascending=False).reset_index(drop=True)

    coaches = []
    for team, (opp, is_home, date, time) in fx.items():
        coaches.append({
            "team": team, "opp": opp, "home": int(is_home), "date": date, "time": time,
            "p_win": round(tm.p_win(team, opp, is_home), 3),
            "exp_margin": round(tm.exp_margin(team, opp, is_home), 1),
            "proj": round(tm.coach_points(team, opp, is_home), 2),
        })
    coaches = pd.DataFrame(coaches).sort_values("proj", ascending=False).reset_index(drop=True)
    return players, coaches
