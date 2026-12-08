"""EuroLeague Fantasy team builder - command line.

  python run.py update                      refresh schedule + boxscores cache
  python run.py injuries                    today's injury report (BasketNews + data/injuries_manual.csv)
  python run.py project  [--round N]        player & coach projections for a round (injuries applied)
  python run.py myteam   [--my-team F]      rate your current 11: projections, best lineup + captain
  python run.py backtest [--tune]           walk-forward accuracy check of the model
  python run.py credits  [--round N]        download player credits (needs FANTASY_TOKEN in .env)
  python run.py build    [--my-team F]      optimal team; with --my-team keeps your roster (max 4 trades)
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict

import pandas as pd

from eft import config as C
from eft import data as D
from eft import fantasy_api as F
from eft import injuries as INJ
from eft.backtest import run as run_backtest, tune
from eft.matching import link_players, map_teams, _sorted_key, _tokens
from eft.model import Params, project_round
from eft.optimizer import optimize, optimize_two_rounds

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
MY_TEAM = C.DATA_DIR / "my_team.csv"


def load_all(refresh: bool = False):
    sch = D.load_schedule(C.SEASON, refresh=True)          # schedule is cheap: always fresh
    cur = D.load_boxscores(C.SEASON, sch, refresh=refresh)
    prior_sch = D.load_schedule(C.PRIOR_SEASON)
    prior = D.load_boxscores(C.PRIOR_SEASON, prior_sch)
    return sch, cur, prior


def next_round(sch: pd.DataFrame) -> int:
    open_rounds = sch.groupby("round")["played"].all()
    return int(open_rounds[~open_rounds].index.min())


# --------------------------------------------------------------------------- injuries
def injury_status(rnd, sch, cur, prior, refresh=True):
    """Injury report -> {player_id: (mode, value, label)} plus the linked report."""
    rep = INJ.load_report(refresh=refresh)
    if rep.empty:
        return {}, rep
    df = pd.DataFrame({"first_name": "", "last_name": rep["player"].values, "team_abbr": rep["team"].values,
                       "team_name": rep["team"].values, "pos": "?"})
    linked = link_players(df, pd.concat([cur, prior]), map_teams(df, D.team_names(sch)))
    rep = rep.assign(player_id=linked["player_id"].values, el_team=linked["el_team"].values)
    status = {}
    for _, r in rep.dropna(subset=["player_id"]).iterrows():
        mode, val = INJ.status_rule(r["status"], r.get("return_round"), rnd)
        tag = " (manual)" if r.get("source") == "manual" else ""
        status[r["player_id"]] = (mode, val, f"{r['status']}{tag}")
    return status, rep


# --------------------------------------------------------------------------- credits / roster
def get_credits(rnd: int, csv_path: str | None, refresh: bool = False) -> pd.DataFrame:
    if csv_path:
        return F.load_credits_csv(csv_path)
    path = F.credits_path(rnd)
    if path.exists() and not refresh:
        return pd.read_csv(path)
    token = F.load_token()
    if not token:
        sys.exit("No player prices for this round. Put FANTASY_TOKEN=... in .env (see README) and run "
                 "`python run.py credits`, or pass --credits prices.csv.")
    df = F.get_players(token)
    print(f"downloaded {len(df)} players -> {F.save_credits(df, rnd)}")
    return df


def linked_credits(rnd, csv_path, sch, cur, prior):
    cr = get_credits(rnd, csv_path)
    tmap = map_teams(cr, D.team_names(sch))
    linked = link_players(cr, pd.concat([cur, prior]), tmap)
    missing_team = linked[linked["el_team"].isna()]["team_abbr"].unique()
    if len(missing_team):
        print(f"WARNING: could not map fantasy teams {list(missing_team)}")
    return linked


def load_my_team(path) -> tuple[pd.DataFrame, float]:
    t = pd.read_csv(path)
    is_bank = t["name"].astype(str).str.upper() == "BANK"
    bank = float(t.loc[is_bank, "credits"].sum())
    return t[~is_bank].reset_index(drop=True), bank


def match_roster(pool: pd.DataFrame, roster: pd.DataFrame) -> set:
    """Find each roster row (name + EL team code) in the price pool -> set of keys."""
    keys = set()
    for _, r in roster.iterrows():
        cand = pool[(pool["team"] == r["team"]) & ((pool["pos"] == "HC") == (r["pos"] == "HC"))]
        key = _sorted_key(r["name"])
        hit = cand[cand["name"].map(_sorted_key) == key]
        if hit.empty:
            last = _tokens(r["name"])[-1]
            hit = cand[cand["name"].map(lambda n: last in _tokens(n))]
        if len(hit) != 1:
            print(f"WARNING: roster player '{r['name']}' ({r['team']}) matched {len(hit)} rows in the price list")
        keys |= set(hit["key"].head(1))
    return keys


def _match_keys(df: pd.DataFrame, names: list[str]) -> set:
    keys = set()
    for n in names:
        hit = df[df["name"].str.lower().str.contains(n.lower().strip(), regex=False)]
        if hit.empty:
            print(f"WARNING: no player matches '{n}'")
        keys |= set(hit["key"])
    return keys


def _fmt(df, cols):
    return df[[c for c in cols if c in df]].to_string(index=False, float_format=lambda v: f"{v:.1f}")


# --------------------------------------------------------------------------- commands
def cmd_update(a):
    sch, cur, prior = load_all(refresh=True)
    print(f"season {C.SEASON}: {cur['gamecode'].nunique()} games, rounds 1-{cur['round'].max()}; "
          f"prior season: {prior['gamecode'].nunique()} games. Next round: {next_round(sch)}")


def cmd_injuries(a):
    sch, cur, prior = load_all()
    rnd = a.round or next_round(sch)
    status, rep = injury_status(rnd, sch, cur, prior)
    upd = rep["updated"].dropna().iloc[0] if "updated" in rep and rep["updated"].notna().any() else "?"
    print(f"Injury report for round {rnd} (BasketNews updated {upd}; manual overrides: {INJ.MANUAL})")
    rep["p_play"] = rep.apply(lambda r: INJ.status_rule(r["status"], r.get("return_round"), rnd)[1], axis=1)
    print(_fmt(rep.sort_values(["el_team", "p_play"]), ["el_team", "player", "pos", "status", "p_play", "note"]))


def projections(rnd, sch, cur, prior, pos_map=None, injured=None, game_prob=None):
    """game_prob: {player_id: probability_of_playing from the fantasy game} - applied as a cap
    unless BasketNews/manual already has a status for the player."""
    status, _ = injury_status(rnd, sch, cur, prior)
    for pid, pr in (game_prob or {}).items():
        if pid not in status and pd.notna(pr) and float(pr) < 1:
            status[pid] = ("cap", float(pr), f"game p={float(pr):.2f}")
    return project_round(cur, prior, sch, rnd, Params(), pos_map, injured, status)


def cmd_project(a):
    sch, cur, prior = load_all()
    rnd = a.round or next_round(sch)
    pos_map = None
    if F.credits_path(rnd).exists():
        linked = linked_credits(rnd, None, sch, cur, prior)
        pos_map = linked.dropna(subset=["player_id"]).set_index("player_id")["pos"].to_dict()
    players, coaches = projections(rnd, sch, cur, prior, pos_map)
    cols = ["player", "team", "opp", "home", "pos", "games", "min_proj", "min_extra", "season_pir",
            "last3_fpts", "opp_f", "p_win", "p_play", "status", "proj"]
    print(f"\n=== Round {rnd} player projections (top {a.top}) ===")
    print(_fmt(players.head(a.top), cols))
    gain = players[players["min_extra"] >= 1.5].sort_values("min_extra", ascending=False)
    print(f"\n=== Minutes gained from teammates' absences ===")
    print(_fmt(gain.head(25), ["player", "team", "min_base", "min_proj", "min_extra", "proj"]))
    out = players[players["p_play"] < 0.6].sort_values("min_base", ascending=False)
    print(f"\n=== Unlikely to play (p_play < 0.6) ===")
    print(_fmt(out.head(25), ["player", "team", "min_base", "status", "p_play"]))
    print(f"\n=== Round {rnd} coach projections ===")
    print(coaches.to_string(index=False))
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    players.to_csv(C.OUT_DIR / f"round_{rnd:02d}_projections.csv", index=False)


def cmd_myteam(a):
    """Projection of the current roster and its best lineup (no market prices needed)."""
    sch, cur, prior = load_all()
    rnd = a.round or next_round(sch)
    roster, bank = load_my_team(a.my_team)
    players, coaches = projections(rnd, sch, cur, prior)
    df = roster.rename(columns={"name": "last_name"}).assign(first_name="", team_abbr=roster["team"], team_name=roster["team"])
    linked = link_players(df, pd.concat([cur, prior]), {t: t for t in roster["team"]})
    pl = linked[linked["pos"] != "HC"].merge(
        players[["player_id", "opp", "home", "date", "min_proj", "min_extra", "p_play", "status", "proj"]],
        on="player_id", how="left")
    pl["proj"] = pl["proj"].fillna(0.0)
    pl = pl.assign(key=pl["last_name"], name=pl["last_name"])
    co = linked[linked["pos"] == "HC"].drop(columns=["team"]).merge(
        coaches, left_on="el_team", right_on="team", how="left").assign(key=lambda d: d["last_name"], name=lambda d: d["last_name"])
    best = optimize(pl, co, budget=1e9)
    print(f"\n=== Your current team, round {rnd} (value {roster['credits'].sum():.1f} + bank {bank:.1f}) ===")
    print(_fmt(best, ["role", "pos", "name", "team", "opp", "home", "date", "credits", "min_proj", "status", "proj", "exp_pts"]))
    print(f"\nexpected points with best lineup: {best['exp_pts'].sum():.1f}")


def cmd_backtest(a):
    sch, cur, prior = load_all()
    last = int(cur["round"].max())
    rounds = range(a.start, (a.end or last) + 1)
    if a.tune:
        best = tune(cur, prior, sch, rounds)
        print("best params:", asdict(best))
        run_backtest(cur, prior, sch, rounds, best)
    else:
        run_backtest(cur, prior, sch, rounds)


def cmd_credits(a):
    sch = D.load_schedule(C.SEASON, refresh=True)   # stale cache would save the new prices under the old round
    rnd = a.round or next_round(sch)
    token = F.load_token()
    if not token:
        sys.exit("FANTASY_TOKEN missing - see README 'Getting your token'.")
    df = F.get_players(token)
    path = F.save_credits(df, rnd)
    print(f"{len(df)} players saved to {path}")
    print(df["pos"].value_counts().to_string())
    print(df.head(10)[["first_name", "last_name", "team_abbr", "pos", "credits", "avg_fpts", "is_injured"]].to_string(index=False))


def cmd_build(a):
    sch, cur, prior = load_all()
    rnd = a.round or next_round(sch)
    linked = linked_credits(rnd, a.credits, sch, cur, prior)
    pos_map = linked.dropna(subset=["player_id"]).set_index("player_id")["pos"].to_dict()
    injured = set(linked.loc[linked["is_injured"].astype(bool) & linked["player_id"].notna(), "player_id"])
    game_prob = None
    if "p_play_game" in linked:
        game_prob = linked.dropna(subset=["player_id"]).set_index("player_id")["p_play_game"].to_dict()
    proj, coach_proj = projections(rnd, sch, cur, prior, pos_map, injured, game_prob)

    linked["name"] = (linked["first_name"].fillna("") + " " + linked["last_name"].fillna("")).str.strip()
    linked["key"] = linked["fantasy_id"].where(linked["fantasy_id"].notna(), linked["name"] + "|" + linked["team_abbr"].astype(str)).astype(str)
    pl = linked[linked["pos"].isin(["G", "F", "C"])].drop(columns=["team"], errors="ignore").merge(
        proj[["player_id", "opp", "home", "date", "min_proj", "min_extra", "p_play", "p_win", "status", "proj"]],
        on="player_id", how="left")
    no_hist = pl["proj"].isna()
    if no_hist.any():
        # Not on any game-day roster this season (or name mismatch): conservative fallback on the
        # platform average - no evidence he will even dress
        pl.loc[no_hist, "proj"] = pd.to_numeric(pl.loc[no_hist, "avg_fpts"], errors="coerce").fillna(0) * 0.3
        pl.loc[no_hist, "status"] = "no EL games yet"
    pl["team"] = pl["el_team"].fillna(pl["team_abbr"])
    # the game's injury flag zeroes a player unless BasketNews/manual gave him a status (those are fresher)
    game_out = pl["is_injured"].astype(bool) & (no_hist | pl["status"].fillna("").str.startswith("Injured (fantasy)"))
    pl.loc[game_out, "proj"] = 0.0
    pl["game_out"] = game_out

    co = linked[linked["pos"] == "HC"].drop(columns=["team"], errors="ignore").merge(
        coach_proj, left_on="el_team", right_on="team", how="inner")
    pool = pd.concat([pl, co])

    budget, current = a.budget, None
    if a.my_team:
        roster, bank = load_my_team(a.my_team)
        current = match_roster(pool, roster)
        if budget is None:   # selling value = today's price of the players you own
            budget = pool.loc[pool["key"].isin(current), "credits"].sum() + bank
    elif a.current:
        current = _match_keys(pool, a.current.split(","))
    budget = budget if budget is not None else C.BUDGET
    lock = _match_keys(pool, a.lock.split(",")) if a.lock else None
    exclude = _match_keys(pool, a.exclude.split(",")) if a.exclude else None
    max_trades = None
    if current:
        max_trades = 99 if (rnd - 1) in C.UNLIMITED_TRADES_AFTER_ROUND else a.max_trades

    if a.lookahead > 0:
        return _build_two_rounds(a, rnd, sch, cur, prior, pos_map, injured, game_prob, pl, co, no_hist,
                                 budget, current, max_trades, lock, exclude)
    team = optimize(pl, co, budget=budget, current=current, max_trades=max_trades, lock=lock, exclude=exclude)
    team["move"] = team["key"].map(lambda k: "keep" if current and k in current else ("IN" if current else ""))
    show = ["move", "role", "pos", "name", "team", "opp", "home", "date", "credits", "min_proj", "status", "proj", "exp_pts"]
    print(f"\n=== Round {rnd} optimal team (budget {budget:.1f}) ===")
    print(_fmt(team, show))
    if current:
        out = pool[pool["key"].isin(current - set(team["key"]))]
        print("\nOUT: " + ", ".join(f"{r['name']} ({r['team']}, {r['credits']:.1f}, proj {r['proj']:.1f})" for _, r in out.iterrows()))
    starters = team[team["role"].isin(["Captain", "Starter"])]["pos"].value_counts()
    print(f"\nFormation (G-F-C): {starters.get('G', 0)}-{starters.get('F', 0)}-{starters.get('C', 0)}   "
          f"credits used: {team['credits'].sum():.1f}/{budget:.1f}   expected points: {team['exp_pts'].sum():.1f}")
    if no_hist.any():
        print(f"note: {no_hist.sum()} players had no EuroLeague history match (platform average used)")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.OUT_DIR / f"round_{rnd:02d}_team.csv"
    team.to_csv(out_path, index=False)
    print(f"saved {out_path}")


def _build_two_rounds(a, rnd, sch, cur, prior, pos_map, injured, game_prob, pl, co, no_hist,
                      budget, current, max_trades, lock, exclude):
    """Double week: plan round rnd and rnd+1 together (trades now + up to --trades-next later)."""
    proj2, coach2 = projections(rnd + 1, sch, cur, prior, pos_map, injured, game_prob)
    p2 = proj2[["player_id", "opp", "home", "proj"]].rename(columns={"opp": "opp2", "home": "home2", "proj": "proj2"})
    pl = pl.merge(p2, on="player_id", how="left")
    pl.loc[no_hist.values, "proj2"] = pl.loc[no_hist.values, "proj"]
    pl.loc[pl["game_out"], "proj2"] = 0.0
    pl["proj2"] = pl["proj2"].fillna(0.0)
    co = co.merge(coach2[["team", "opp", "proj"]].rename(columns={"opp": "opp2", "proj": "proj2"}), on="team", how="left")
    co["proj2"] = co["proj2"].fillna(0.0)
    backup = set(t.strip() for t in a.backup_teams.split(",")) if a.backup_teams else None
    nxt = 99 if rnd in C.UNLIMITED_TRADES_AFTER_ROUND else a.trades_next
    t1, t2 = optimize_two_rounds(pl, co, budget=budget, current=current, max_trades=max_trades,
                                 max_trades_next=nxt, weight_next=a.lookahead, lock=lock, exclude=exclude,
                                 backup_teams=backup)
    for t, base in ((t1, current), (t2, set(t1["key"]))):
        t["move"] = t["key"].map(lambda k: "keep" if base and k in base else ("IN" if base else ""))
    show = ["move", "role", "pos", "name", "team", "opp", "date", "credits", "status", "proj", "proj2", "exp_pts"]
    print(f"\n=== Round {rnd} team (planned with round {rnd + 1}, weight {a.lookahead}) budget {budget:.1f} ===")
    print(_fmt(t1, show))
    if current:
        out = co.pipe(lambda d: pd.concat([pl, d]))
        out = out[out["key"].isin(current - set(t1["key"]))]
        print("OUT now: " + ", ".join(f"{r['name']} ({r['team']}, {r['credits']:.1f})" for _, r in out.iterrows()))
    print(f"credits {t1['credits'].sum():.1f}/{budget:.1f}   round {rnd} expected: {t1['exp_pts'].sum():.1f}")
    show2 = ["move", "role", "pos", "name", "team", "opp2", "credits", "proj2", "exp_pts"]
    print(f"\n=== Planned round {rnd + 1} team (<= {nxt} more trades) ===")
    print(_fmt(t2, show2))
    gone = t1[~t1["key"].isin(t2["key"])]
    print("OUT then: " + (", ".join(gone["name"]) or "nobody"))
    print(f"round {rnd + 1} expected: {t2['exp_pts'].sum():.1f}   two-round total: "
          f"{t1['exp_pts'].sum() + t2['exp_pts'].sum():.1f}")
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    t1.to_csv(C.OUT_DIR / f"round_{rnd:02d}_team.csv", index=False)
    t2.to_csv(C.OUT_DIR / f"round_{rnd + 1:02d}_plan.csv", index=False)
    print(f"saved {C.OUT_DIR / f'round_{rnd:02d}_team.csv'} and round_{rnd + 1:02d}_plan.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("update")
    p = sub.add_parser("injuries"); p.add_argument("--round", type=int)
    p = sub.add_parser("project"); p.add_argument("--round", type=int); p.add_argument("--top", type=int, default=40)
    p = sub.add_parser("myteam"); p.add_argument("--round", type=int); p.add_argument("--my-team", default=str(MY_TEAM))
    p = sub.add_parser("backtest"); p.add_argument("--start", type=int, default=4); p.add_argument("--end", type=int)
    p.add_argument("--tune", action="store_true")
    p = sub.add_parser("credits"); p.add_argument("--round", type=int)
    p = sub.add_parser("build")
    p.add_argument("--round", type=int)
    p.add_argument("--budget", type=float, help="total credits (default: roster value + bank, or 100)")
    p.add_argument("--credits", help="CSV with name,team,pos,credits (instead of the API)")
    p.add_argument("--my-team", help="CSV of your current roster (data/my_team.csv) -> trade-limited rebuild")
    p.add_argument("--current", help="comma-separated names of your current 11 (alternative to --my-team)")
    p.add_argument("--max-trades", type=int, default=C.MAX_TRADES)
    p.add_argument("--lock", help="comma-separated names that must be picked")
    p.add_argument("--exclude", help="comma-separated names to avoid")
    p.add_argument("--lookahead", type=float, default=0.0,
                   help="weight of next round's points (e.g. 1 for a double week): plans both rounds together")
    p.add_argument("--trades-next", type=int, default=C.MAX_TRADES, help="trades allowed before next round")
    p.add_argument("--backup-teams", help="EL codes, e.g. 'MAD,BES': require a starter from these clubs "
                                          "(late-turn captain fallback)")
    a = ap.parse_args()
    {"update": cmd_update, "injuries": cmd_injuries, "project": cmd_project, "myteam": cmd_myteam,
     "backtest": cmd_backtest, "credits": cmd_credits, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
