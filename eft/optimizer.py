"""Integer program: best 10 players + 1 coach under the credit budget.

Decision per player i: start_i, sixth_i, bench_i (sum = picked_i), captain_i <= start_i.
Objective: sum proj_i * (start + sixth + 0.5*bench + (cap_mult-1)*captain) + coach proj.
Constraints: 4G/4F/2C, budget, <=6 per club, starting five uses an allowed formation,
optional: keep current roster with at most `max_trades` changes, locked / excluded players.
"""
from __future__ import annotations

import pandas as pd
import pulp

from . import config as C


def optimize(players: pd.DataFrame, coaches: pd.DataFrame, budget: float = C.BUDGET,
             current: set | None = None, max_trades: int | None = None,
             lock: set | None = None, exclude: set | None = None,
             max_per_club: int = C.MAX_PER_CLUB, captain_mult: float = C.CAPTAIN_MULT) -> pd.DataFrame:
    """`players` needs columns key, name, team, pos (G/F/C), credits, proj.
    `coaches` needs key, name, team, credits, proj. Keys identify picks for lock/exclude/current."""
    lock, exclude, current = lock or set(), exclude or set(), current or set()
    P = players[~players["key"].isin(exclude)].reset_index(drop=True)
    K = coaches[~coaches["key"].isin(exclude)].reset_index(drop=True)
    I, J = range(len(P)), range(len(K))
    prob = pulp.LpProblem("euroleague_fantasy", pulp.LpMaximize)
    def B(name, idx):
        return {i: pulp.LpVariable(f"{name}_{i}", cat="Binary") for i in idx}

    x, s, six, b, cap = B("pick", I), B("start", I), B("sixth", I), B("bench", I), B("capt", I)
    y = B("coach", J)
    z = B("form", range(len(C.FORMATIONS)))

    proj = P["proj"].to_numpy()
    prob += (pulp.lpSum(proj[i] * (s[i] + six[i] + C.BENCH_MULT * b[i] + (captain_mult - 1) * cap[i]) for i in I)
             + pulp.lpSum(K.at[j, "proj"] * y[j] for j in J)
             - 1e-4 * pulp.lpSum(P.at[i, "credits"] * x[i] for i in I))   # tiny tiebreak: keep credits

    for i in I:
        prob += s[i] + six[i] + b[i] == x[i]
        prob += cap[i] <= s[i]
        if P.at[i, "key"] in lock:
            prob += x[i] == 1
    for j in J:
        if K.at[j, "key"] in lock:
            prob += y[j] == 1
    prob += pulp.lpSum(s[i] for i in I) == C.N_STARTERS
    prob += pulp.lpSum(six[i] for i in I) == C.N_SIXTH
    prob += pulp.lpSum(cap[i] for i in I) == 1
    prob += pulp.lpSum(y[j] for j in J) == 1
    prob += pulp.lpSum(z.values()) == 1
    for k, pos in enumerate(("G", "F", "C")):
        idx = [i for i in I if P.at[i, "pos"] == pos]
        prob += pulp.lpSum(x[i] for i in idx) == C.ROSTER[pos]
        prob += pulp.lpSum(s[i] for i in idx) == pulp.lpSum(f[k] * z[n] for n, f in enumerate(C.FORMATIONS))
    prob += (pulp.lpSum(P.at[i, "credits"] * x[i] for i in I)
             + pulp.lpSum(K.at[j, "credits"] * y[j] for j in J)) <= budget
    for team in P["team"].dropna().unique():
        prob += pulp.lpSum(x[i] for i in I if P.at[i, "team"] == team) <= max_per_club
    if current and max_trades is not None:
        prob += (pulp.lpSum(x[i] for i in I if P.at[i, "key"] not in current)
                 + pulp.lpSum(y[j] for j in J if K.at[j, "key"] not in current)) <= max_trades

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"No feasible team: solver status {pulp.LpStatus[status]}")

    rows = []
    for i in I:
        if x[i].value() > 0.5:
            role = ("Captain" if cap[i].value() > 0.5 else "Starter" if s[i].value() > 0.5
                    else "6th man" if six[i].value() > 0.5 else "Bench")
            mult = {"Captain": captain_mult, "Starter": 1, "6th man": 1, "Bench": C.BENCH_MULT}[role]
            rows.append({**P.loc[i].to_dict(), "role": role, "exp_pts": P.at[i, "proj"] * mult})
    for j in J:
        if y[j].value() > 0.5:
            rows.append({**K.loc[j].to_dict(), "pos": "HC", "role": "Coach", "exp_pts": K.at[j, "proj"]})
    out = pd.DataFrame(rows)
    order = {"Captain": 0, "Starter": 1, "6th man": 2, "Bench": 3, "Coach": 4}
    out["_o"] = out["role"].map(order)
    return out.sort_values(["_o", "exp_pts"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


# --------------------------------------------------------------------------- two-round planning
def optimize_two_rounds(players: pd.DataFrame, coaches: pd.DataFrame, budget: float = C.BUDGET,
                        current: set | None = None, max_trades: int | None = None,
                        max_trades_next: int = C.MAX_TRADES, weight_next: float = 1.0,
                        lock: set | None = None, exclude: set | None = None,
                        backup_teams: set | None = None, max_per_club: int = C.MAX_PER_CLUB,
                        captain_mult: float = C.CAPTAIN_MULT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plan this round AND the next one together (e.g. a double week).

    `players`/`coaches` need `proj` (this round) and `proj2` (next round). Chooses roster 1 (<= max_trades
    from `current`) and roster 2 (<= max_trades_next from roster 1), each with its own lineup, maximising
    pts1 + weight_next * pts2. Prices are assumed unchanged between the two rounds.
    backup_teams: require >= 1 starter in round 1 from these clubs (a later-turn captain fallback).
    Returns (team_round1, team_round2)."""
    lock, exclude, current = lock or set(), exclude or set(), current or set()
    P = players[~players["key"].isin(exclude)].reset_index(drop=True)
    K = coaches[~coaches["key"].isin(exclude)].reset_index(drop=True)
    I, J = range(len(P)), range(len(K))
    prob = pulp.LpProblem("euroleague_fantasy_2r", pulp.LpMaximize)

    def B(name, idx):
        return {i: pulp.LpVariable(f"{name}_{i}", cat="Binary") for i in idx}

    def lineup(tag, col):
        """Roster + lineup variables and constraints for one round; returns (vars, objective)."""
        x, s, six, b, cap = (B(f"{n}{tag}", I) for n in ("pick", "start", "sixth", "bench", "capt"))
        y, z = B(f"coach{tag}", J), B(f"form{tag}", range(len(C.FORMATIONS)))
        pr = P[col].fillna(0).to_numpy()
        obj = (pulp.lpSum(pr[i] * (s[i] + six[i] + C.BENCH_MULT * b[i] + (captain_mult - 1) * cap[i]) for i in I)
               + pulp.lpSum(float(K.at[j, col]) * y[j] for j in J))
        for i in I:
            prob.addConstraint(s[i] + six[i] + b[i] == x[i])
            prob.addConstraint(cap[i] <= s[i])
        prob.addConstraint(pulp.lpSum(s.values()) == C.N_STARTERS)
        prob.addConstraint(pulp.lpSum(six.values()) == C.N_SIXTH)
        prob.addConstraint(pulp.lpSum(cap.values()) == 1)
        prob.addConstraint(pulp.lpSum(y.values()) == 1)
        prob.addConstraint(pulp.lpSum(z.values()) == 1)
        for k, pos in enumerate(("G", "F", "C")):
            idx = [i for i in I if P.at[i, "pos"] == pos]
            prob.addConstraint(pulp.lpSum(x[i] for i in idx) == C.ROSTER[pos])
            prob.addConstraint(pulp.lpSum(s[i] for i in idx)
                               == pulp.lpSum(f[k] * z[n] for n, f in enumerate(C.FORMATIONS)))
        prob.addConstraint(pulp.lpSum(P.at[i, "credits"] * x[i] for i in I)
                           + pulp.lpSum(K.at[j, "credits"] * y[j] for j in J) <= budget)
        for team in P["team"].dropna().unique():
            prob.addConstraint(pulp.lpSum(x[i] for i in I if P.at[i, "team"] == team) <= max_per_club)
        return dict(x=x, s=s, six=six, b=b, cap=cap, y=y), obj

    v1, obj1 = lineup("_a", "proj")
    v2, obj2 = lineup("_b", "proj2")
    prob += obj1 + weight_next * obj2 - 1e-4 * pulp.lpSum(P.at[i, "credits"] * v1["x"][i] for i in I)

    for i in I:
        if P.at[i, "key"] in lock:
            prob += v1["x"][i] == 1
    for j in J:
        if K.at[j, "key"] in lock:
            prob += v1["y"][j] == 1
    if current and max_trades is not None:
        prob += (pulp.lpSum(v1["x"][i] for i in I if P.at[i, "key"] not in current)
                 + pulp.lpSum(v1["y"][j] for j in J if K.at[j, "key"] not in current)) <= max_trades
    # trades between round 1 and round 2: players bought = picked in 2 but not in 1
    t = {i: pulp.LpVariable(f"tr_{i}", lowBound=0) for i in I}
    tc = {j: pulp.LpVariable(f"trc_{j}", lowBound=0) for j in J}
    for i in I:
        prob += t[i] >= v2["x"][i] - v1["x"][i]
    for j in J:
        prob += tc[j] >= v2["y"][j] - v1["y"][j]
    prob += pulp.lpSum(t.values()) + pulp.lpSum(tc.values()) <= max_trades_next
    if backup_teams:
        prob += pulp.lpSum(v1["s"][i] for i in I if P.at[i, "team"] in backup_teams) >= 1

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"No feasible plan: solver status {pulp.LpStatus[status]}")

    def extract(v, col):
        rows = []
        for i in I:
            if v["x"][i].value() > 0.5:
                role = ("Captain" if v["cap"][i].value() > 0.5 else "Starter" if v["s"][i].value() > 0.5
                        else "6th man" if v["six"][i].value() > 0.5 else "Bench")
                mult = {"Captain": captain_mult, "Starter": 1, "6th man": 1, "Bench": C.BENCH_MULT}[role]
                rows.append({**P.loc[i].to_dict(), "role": role, "exp_pts": float(P.at[i, col] or 0) * mult})
        for j in J:
            if v["y"][j].value() > 0.5:
                rows.append({**K.loc[j].to_dict(), "pos": "HC", "role": "Coach", "exp_pts": float(K.at[j, col])})
        out = pd.DataFrame(rows)
        order = {"Captain": 0, "Starter": 1, "6th man": 2, "Bench": 3, "Coach": 4}
        out["_o"] = out["role"].map(order)
        return out.sort_values(["_o", "exp_pts"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)

    return extract(v1, "proj"), extract(v2, "proj2")
