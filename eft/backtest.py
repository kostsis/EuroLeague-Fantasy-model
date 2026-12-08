"""Walk-forward backtest: project round r with data from rounds < r, compare to what happened."""
from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd

from .model import Params, project_round


def _metrics(df: pd.DataFrame, col: str, top: int = 40) -> dict:
    err = df[col] - df["actual"]
    top_actual = df.nlargest(top, col)["actual"].mean()
    return {
        "MAE": err.abs().mean(),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "corr": df[col].corr(df["actual"]),
        f"top{top}_actual": top_actual,
    }


def run(box_cur, box_prior, schedule, rounds, params: Params | None = None,
        pos_map: dict | None = None, verbose: bool = True, oracle_absences: bool = False) -> pd.DataFrame:
    """oracle_absences: feed the model the real absences of round r as an 'Out' injury report
    (tests the minutes-redistribution logic as if the injury report were perfect)."""
    params = params or Params()
    frames = []
    for r in rounds:
        status = None
        if oracle_absences:
            played_r = set(box_cur[(box_cur["round"] == r) & (box_cur["min"] > 0)]["player_id"])
            prev = box_cur[(box_cur["round"] < r) & (box_cur["min"] > 0)]["player_id"].unique()
            status = {pid: ("set", 0.0, "Out") for pid in prev if pid not in played_r}
        proj, _ = project_round(box_cur, box_prior, schedule, r, params, pos_map, status=status)
        act = box_cur[box_cur["round"] == r].groupby("player_id")["fpts"].sum().rename("actual")
        df = proj.merge(act, left_on="player_id", right_index=True, how="left")
        df["actual"] = df["actual"].fillna(0.0)      # not dressed = 0 fantasy points
        # baselines: season average fpts in games played, and last-3 average
        hist = box_cur[(box_cur["round"] < r) & (box_cur["min"] > 0)]
        df["base_season"] = df["player_id"].map(hist.groupby("player_id")["fpts"].mean()).fillna(0)
        df["base_last3"] = df["last3_fpts"]
        df["round"] = r
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    rows = []
    for col, label in (("proj", "model"), ("base_season", "season avg"), ("base_last3", "last-3 avg")):
        per_round = [_metrics(g, col) for _, g in all_df.groupby("round")]
        m = {k: np.mean([d[k] for d in per_round]) for k in per_round[0]}
        rows.append({"predictor": label, **{k: round(v, 3) for k, v in m.items()}})
    summary = pd.DataFrame(rows)
    if verbose:
        print(f"Backtest rounds {list(rounds)}  (n={len(all_df)} player-games)")
        print(summary.to_string(index=False))
    return summary


def tune(box_cur, box_prior, schedule, rounds, pos_map=None) -> Params:
    """Small grid search over the most influential parameters (by MAE, top-40 as tiebreak)."""
    grid = {
        "rate_half_life": [2.5, 4.0, 8.0],
        "min_half_life": [2.0, 3.0, 5.0],
        "prior_minutes": [80.0, 150.0, 300.0],
        "opp_shrink_games": [3.0, 6.0, 12.0],
    }
    best, best_key = None, None
    keys = list(grid)
    for vals in itertools.product(*grid.values()):
        p = replace(Params(), **dict(zip(keys, vals)))
        s = run(box_cur, box_prior, schedule, rounds, p, pos_map, verbose=False)
        m = s[s["predictor"] == "model"].iloc[0]
        key = (m["MAE"], -m["top40_actual"])
        if best_key is None or key < best_key:
            best, best_key = p, key
            print(f"  new best MAE={m['MAE']:.3f} top40={m['top40_actual']:.2f}  {dict(zip(keys, vals))}")
    return best
