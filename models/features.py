from __future__ import annotations
import math
import numpy as np
import pandas as pd

POS_MAP = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
POSITION_NAMES = ["GKP", "DEF", "MID", "FWD"]
GOAL_POINTS = {"GKP": 6, "DEF": 6, "MID": 5, "FWD": 4}
CLEAN_SHEET_POINTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}


def compute_no_bonus_points(row: pd.Series, position: str) -> float:
    pts = 0
    mins = row.get("minutes_played", 0) or 0
    goals = row.get("goals", 0) or 0
    assists = row.get("assists", 0) or 0
    pens_missed = row.get("penalties_missed", 0) or 0
    saves = row.get("saves", 0) or 0
    goals_conceded = row.get("goals_conceded", 0) or 0
    team_gc = row.get("team_goals_conceded", goals_conceded) or 0

    if mins >= 60:
        pts += 2
    elif mins > 0:
        pts += 1

    pts += GOAL_POINTS.get(position, 0) * goals
    pts += 3 * assists

    if mins >= 60 and team_gc == 0:
        pts += CLEAN_SHEET_POINTS.get(position, 0)

    if position in ("GKP", "DEF"):
        pts -= (int(goals_conceded) // 2)

    if position == "GKP":
        pts += int(saves) // 3

    pts -= 2 * int(pens_missed)
    return float(pts)


def attach_match_side(df_pms: pd.DataFrame, df_matches: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    pm = df_pms.merge(players[["player_id", "team_id", "element_type"]], on="player_id", how="left")
    mcols = [
        "match_id", "gameweek", "home_team", "away_team", "home_team_elo", "away_team_elo",
        "home_score", "away_score", "finished"
    ]
    pm = pm.merge(df_matches[mcols], on="match_id", how="left")
    pm["position"] = pm["element_type"].map(POS_MAP)
    pm["is_home"] = (pm["team_id"] == pm["home_team"]).astype(int)
    pm["opponent_team_id"] = np.where(pm["is_home"] == 1, pm["away_team"], pm["home_team"])
    pm["team_elo"] = np.where(pm["is_home"] == 1, pm["home_team_elo"], pm["away_team_elo"])
    pm["opp_elo"] = np.where(pm["is_home"] == 1, pm["away_team_elo"], pm["home_team_elo"])
    pm["elo_diff"] = pm["team_elo"] - pm["opp_elo"]
    pm["goals_conceded"] = np.where(pm["is_home"] == 1, pm["away_score"], pm["home_score"]).fillna(0)
    pm["target_points"] = pm.apply(lambda r: compute_no_bonus_points(r, r.get("position", "")), axis=1)
    return pm


def rolling_player_features(pm: pd.DataFrame, windows=(3, 6, 10)) -> pd.DataFrame:
    pm = pm.sort_values(["player_id", "gameweek", "match_id"]).copy()
    feats = [
        "minutes_played", "goals", "assists", "xg", "xa", "shots_on_target",
        "total_shots", "touches_opposition_box", "tackles", "interceptions", "recoveries"
    ]
    for w in windows:
        grp = pm.groupby("player_id", group_keys=False)
        for f in feats:
            if f in pm.columns:
                pm[f"{f}_roll{w}"] = grp[f].apply(lambda s: s.shift(1).rolling(window=w, min_periods=1).mean())
        pm[f"form_roll{w}"] = grp["target_points"].apply(lambda s: s.shift(1).rolling(window=w, min_periods=1).mean())
        pm[f"mins_roll{w}"] = grp["minutes_played"].apply(lambda s: s.shift(1).rolling(window=w, min_periods=1).mean())
    grp = pm.groupby("player_id", group_keys=False)
    pm["played_last"] = (grp["minutes_played"].shift(1) > 0).astype(int)

    keep_cols = [
        "player_id", "match_id", "gameweek", "position", "team_id", "opponent_team_id", "is_home",
        "elo_diff", "team_elo", "opp_elo", "target_points"
    ] + [c for c in pm.columns if ("roll" in c or c == "played_last")]
    return pm[keep_cols].dropna(subset=["position"]) 
